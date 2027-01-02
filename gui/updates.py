"""Updating the app from Settings: check, download, restart.

This module is the whole mechanism and needs no Qt (the release workflow imports it too); the buttons' state machine
that runs it on a thread is gui/update_controller.py.

Where updates come from. The rolling release (``releases/download/rolling``) carries ``update-manifest.json``, written
by the release workflow (tools/make_update_manifest.py). It names the app version the build was made from and, for each
kind of install, the file that updates it with its size and SHA-256. The app compares that version with its own
``APP_VERSION`` and offers an update when the published rolling build is newer.

Nothing here runs by itself. Every request starts from a button in Settings (Check for updates, then Download update),
and the app only ever downloads from the release it names, under a file name it has validated. When the app carries a
public key (``UPDATE_PUBLIC_KEY``), the manifest must also carry a valid signature (``update-manifest.json.sig``).

How each install is updated, by Restart to update:
  AppImage   the new AppImage takes over the original path so shortcuts still work. The old one is kept as
             ``<name>.previous`` until the new version has run for a while.
  .deb       the package is installed with ``pkexec apt-get install`` after the app has closed (it asks for the
             person's password through the desktop's own prompt), then the app starts again.
  Windows    the installer is run silently after the app has closed; it replaces the program files, leaves the
  installer  project folder alone and starts the app again.
  Windows ZIP   the helper replaces the program files after exit and leaves the home directory in place.
Source checkouts and read-only portable folders get a manual update notice.

Closing first matters: the files that make up the running program are replaced, so a small helper process waits for the
app to exit, does the replacing and relaunches. The new version reports back by comparing its own version with the one
that was expected (``update-pending.json``).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from . import APP_REPO_URL, APP_SLUG, APP_VERSION, UPDATE_PUBLIC_KEY
from . import portable_update
from .signing import verify_base64
from .storage import atomic_json
from .version import APPIMAGE, DEB, FROZEN, INSTALLER, SOURCE, appimage_path, install_kind, portable_root

RELEASE_BASE = f"{APP_REPO_URL}/releases/download/rolling"
RELEASES_PAGE = f"{APP_REPO_URL}/releases"
MANIFEST_NAME = "update-manifest.json"
SIGNATURE_NAME = MANIFEST_NAME + ".sig"
MANIFEST_SCHEMA = 1
MAX_MANIFEST_BYTES = 256 * 1024
MAX_UPDATE_BYTES = 4 * 1024 ** 3
DEB_LAUNCHER = "/usr/bin/trance-llm"
PENDING_NAME = "update-pending.json"
LOG_NAME = "update.log"
ASSET_KEYS = {APPIMAGE: "appimage", DEB: "deb", INSTALLER: "windows-installer", FROZEN: "windows-portable"}
_SUFFIXES = {"appimage": ".AppImage", "deb": ".deb", "windows-installer": ".exe", "windows-portable": ".zip"}
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+~-]{0,120}$")
_VERSION = re.compile(r"^v?(\d+(?:\.\d+){0,3})(?:-([0-9A-Za-z.]+))?(?:\+[0-9A-Za-z.]+)?$")
_LOOPBACK = ("127.0.0.1", "localhost", "::1")


class UpdateError(Exception):
    """Something the person can be told in one sentence."""


class Cancelled(Exception):
    pass


# --- versions ---------------------------------------------------------------------------------------------------

def parse_version(text) -> tuple:
    """A sortable key for ``1.2.3``, ``v1.2`` or ``1.2.3-beta.1``. A release sorts after its own pre-releases and
    ``1.2`` equals ``1.2.0``. Raises ValueError for anything else."""
    match = _VERSION.match(str(text).strip())
    if not match: raise ValueError(f"not a version number: {text!r}")
    numbers = [int(part) for part in match.group(1).split(".")]
    numbers += [0] * (4 - len(numbers))
    pre = match.group(2)
    if pre is None: return tuple(numbers), (1,)
    return tuple(numbers), (0, tuple((0, int(p)) if p.isdigit() else (1, p) for p in pre.split(".")))


def is_newer(remote, local=APP_VERSION) -> bool:
    return parse_version(remote) > parse_version(local)


# --- the manifest -----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class UpdateInfo:
    """The file that updates this kind of install."""
    version: str
    name: str
    size: int
    sha256: str
    key: str
    commit: str = ""
    built: str = ""
    signed: bool = False


@dataclass(frozen=True)
class CheckResult:
    latest: str                     # the version the release is at
    newer: bool                     # whether that is newer than this app
    update: UpdateInfo | None       # what to download; None when up to date or when this copy cannot install it itself


def release_base(base_url: str | None = None) -> str:
    return (base_url or os.environ.get("TRANCE_UPDATE_URL") or RELEASE_BASE).rstrip("/")


def _checked_url(url: str) -> str:
    parts = urlparse(url)
    if parts.scheme == "https" or (parts.scheme == "http" and parts.hostname in _LOOPBACK): return url
    raise UpdateError("Updates are only downloaded over https.")


def _open(url: str, *, headers: dict | None = None, timeout: float = 20):
    request = urllib.request.Request(_checked_url(url), headers={"User-Agent": f"{APP_SLUG}/{APP_VERSION}", **(headers or {})})
    return urllib.request.urlopen(request, timeout=timeout)


def _network_error(error: Exception) -> UpdateError:
    if isinstance(error, urllib.error.HTTPError):
        error.close()
        if error.code == 404: return UpdateError("No update information has been published yet.")
        return UpdateError(f"GitHub answered with an error ({error.code}). Try again in a little while.")
    if isinstance(error, (urllib.error.URLError, TimeoutError, OSError)):
        return UpdateError("Could not reach GitHub. Check your internet connection and try again.")
    return UpdateError(str(error))


def _fetch(url: str, limit: int) -> bytes:
    try:
        with _open(url) as response: data = response.read(limit + 1)
    except UpdateError: raise
    except Exception as error: raise _network_error(error) from error
    if len(data) > limit: raise UpdateError("The update information is larger than expected, so it was ignored.")
    return data


def parse_manifest(raw: bytes, *, kind: str | None, signature: str | None = None, public_key: str = "") -> CheckResult:
    """Read a manifest; verify its signature first when a public key is set. Raises UpdateError when it cannot be trusted."""
    signed = False
    if public_key:
        if not signature or not verify_base64(public_key, raw, signature):
            raise UpdateError("The update's signature could not be verified, so it was not used.")
        signed = True
    try: manifest = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as error: raise UpdateError("The update information is not readable.") from error
    if not isinstance(manifest, dict) or type(manifest.get("schema")) is not int or manifest["schema"] != MANIFEST_SCHEMA:
        raise UpdateError("The update information is from a newer format than this version understands. Download the latest release by hand.")
    version = manifest.get("version")
    try: newer = is_newer(version)
    except ValueError as error: raise UpdateError("The update information has no valid version.") from error
    key = ASSET_KEYS.get(kind or "")
    if not newer or key is None: return CheckResult(str(version), newer, None)
    assets = manifest.get("assets")
    asset = assets.get(key) if isinstance(assets, dict) else None
    if kind == FROZEN and asset is None: return CheckResult(str(version), True, None)
    if not isinstance(asset, dict): raise UpdateError(f"Version {version} is out, but it has no update for this kind of install yet.")
    name, size, digest = asset.get("name"), asset.get("size"), asset.get("sha256")
    if kind == FROZEN and name != portable_update.ARCHIVE:
        raise UpdateError("Unexpected portable update filename.")
    if not isinstance(name, str) or not _SAFE_NAME.match(name) or not name.endswith(_SUFFIXES[key]):
        raise UpdateError("The update information names a file that was not expected.")
    if not isinstance(size, int) or isinstance(size, bool) or not 0 < size <= MAX_UPDATE_BYTES:
        raise UpdateError("The update information has an invalid file size.")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise UpdateError("The update information has an invalid checksum.")
    return CheckResult(str(version), True, UpdateInfo(str(version), name, size, digest, key, str(manifest.get("commit", ""))[:40],
                                                      str(manifest.get("built", ""))[:40], signed))


def check_for_update(base_url: str | None = None, *, kind: str | None = None, public_key: str | None = None) -> CheckResult:
    """Fetch the manifest (and its signature) and say whether a newer version exists for this kind of install."""
    base = release_base(base_url)
    key_text = UPDATE_PUBLIC_KEY if public_key is None else public_key
    raw = _fetch(f"{base}/{MANIFEST_NAME}", MAX_MANIFEST_BYTES)
    signature = _fetch(f"{base}/{SIGNATURE_NAME}", 4096).decode("ascii", "replace") if key_text else None
    return parse_manifest(raw, kind=install_kind() if kind is None else kind, signature=signature, public_key=key_text)


# --- downloading ------------------------------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""): digest.update(block)
    return digest.hexdigest()


def staging_dir(state_dir: Path, kind: str | None = None) -> Path:
    """Where a downloaded update waits. An AppImage is staged beside the running one so the swap is a rename on one
    filesystem; the other kinds are handed to an installer, so they wait in the app's own state folder."""
    kind = kind or install_kind()
    image = appimage_path()
    return image.resolve().parent if kind == APPIMAGE and image else Path(state_dir) / "updates"


def staged_path(info: UpdateInfo, folder: Path) -> Path:
    # Never download over a user's AppImage, even if it already has the release filename.
    return folder / (f".{info.name}.update" if info.key == "appimage" else info.name)


def download_update(info: UpdateInfo, destination: Path, *, base_url: str | None = None, progress=None, cancelled=None) -> Path:
    """Download ``info`` into ``destination`` and return the verified file. A partial download is kept and resumed.

    The file is only given its final name after its size and SHA-256 match the manifest, so a file with that name is
    always a complete, checked one.
    """
    destination.mkdir(parents=True, exist_ok=True)
    final = staged_path(info, destination)
    # The rolling Windows ZIP keeps the same name between releases. Never resume bytes from an older one.
    suffix = f".{info.sha256[:16]}.part" if info.key == "windows-portable" else ".part"
    part = final.with_name(final.name + suffix)
    if any(p.is_symlink() or (p.exists() and (not p.is_file() or p.stat().st_nlink != 1)) for p in (final, part)):
        raise UpdateError("Update files must be regular files without links.")
    current = appimage_path()
    if info.key == "appimage" and current and current.resolve() in (final.resolve(), part.resolve()):
        raise UpdateError("The running AppImage uses a reserved update filename. Rename the current copy first.")
    report = progress or (lambda done, total: None)
    if final.is_file() and final.stat().st_size == info.size and sha256_file(final) == info.sha256:
        if info.key == "appimage": final.chmod(0o755)
        report(info.size, info.size); return final
    have = part.stat().st_size if part.is_file() else 0
    if have > info.size: part.unlink(); have = 0
    if shutil.disk_usage(destination).free < info.size - have + (64 << 20):
        raise UpdateError(f"Not enough free space in {destination} for the update ({info.size // (1 << 20)} MB).")
    url = f"{release_base(base_url)}/{info.name}"
    try:
        if have < info.size:
            try: response = _open(url, headers={"Range": f"bytes={have}-"} if have else None, timeout=30)
            except urllib.error.HTTPError as error:
                if error.code == 416 and have:
                    error.close()
                    response = _open(url, timeout=30)
                    have = 0
                else: raise
            with response:
                if response.status == 206:
                    expected = f"bytes {have}-{info.size - 1}/{info.size}"
                    if response.headers.get("Content-Range") != expected:
                        raise UpdateError("The server sent an unexpected update range. Try again.")
                elif response.status == 200:
                    have = 0
                else:
                    raise UpdateError(f"Unexpected update response ({response.status}).")
                if cancelled and cancelled(): raise Cancelled()
                with open(part, "ab" if have else "wb") as out:
                    done = have; report(done, info.size)
                    while True:
                        if cancelled and cancelled(): raise Cancelled()
                        block = response.read(1 << 20)
                        if not block: break
                        if done + len(block) > info.size:
                            raise UpdateError("The update is larger than the size in the manifest.")
                        out.write(block); done += len(block); report(done, info.size)
    except (Cancelled, UpdateError): raise
    except Exception as error: raise _network_error(error) from error
    if part.stat().st_size != info.size: raise UpdateError("The download ended early. Press Download update to continue it.")
    if sha256_file(part) != info.sha256:
        part.unlink(missing_ok=True)
        raise UpdateError("The downloaded file did not match its checksum and was deleted. Try again.")
    if cancelled and cancelled(): raise Cancelled()
    if info.key == "appimage": part.chmod(0o755)
    os.replace(part, final)
    return final


# --- applying ---------------------------------------------------------------------------------------------------

# Runs after the app has exited (it is started detached, so it outlives the app). Arguments: the app's pid, the mode
# (launch or deb), the package to install, a log file, then the command that starts the app again.
LINUX_HELPER = r'''pid=$1; mode=$2; payload=$3; log=$4; shift 4
n=0
while kill -0 "$pid" 2>/dev/null; do
  n=$((n + 1)); [ "$n" -gt 300 ] && exit 1
  sleep 0.2
done
if [ "$mode" = deb ]; then
  if pkexec apt-get install -y "$payload" >"$log" 2>&1; then rm -f "$payload"; echo "installed" >>"$log"; else echo "failed" >>"$log"; fi
fi
exec "$@"
'''


def launch_environment(environ=None) -> dict:
    """The environment for starting the app again: the library paths this copy added are dropped, and so is everything that
    tells a program it is a child of the running copy (AppImage variables, PyInstaller's markers)."""
    from .runtime import external_environment
    env = external_environment(environ)
    for name in [n for n in env if n.startswith("_PYI") or n in ("APPIMAGE", "APPDIR", "ARGV0", "OWD", "_MEIPASS2")]: env.pop(name)
    env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
    return env


def swap_appimage(current: Path, staged: Path) -> Path:
    """Keep the previous image and put the verified download at the existing launcher path."""
    current = current.resolve()
    if staged.is_symlink() or staged.resolve().parent != current.parent or staged.name == current.name:
        raise UpdateError("The downloaded AppImage is not beside the running one.")
    previous = current.with_name(current.name + ".previous")
    if os.path.lexists(previous):
        raise UpdateError(f"A previous backup already exists. Move it before updating: {previous}")
    # A hard link keeps the old image available right up to the atomic replacement.
    try:
        os.link(current, previous)
        linked = True
    except FileExistsError:
        raise UpdateError(f"A previous backup already exists. Move it before updating: {previous}")
    except OSError:
        # Removable drives may not support hard links.
        if os.path.lexists(previous): raise
        os.rename(current, previous)
        linked = False
    try:
        os.replace(staged, current)
    except OSError:
        if linked: previous.unlink()
        else: os.replace(previous, current)
        raise
    return current


def windows_helper_command(setup: Path, pid: int, log: Path) -> list[str]:
    """PowerShell waits for the app to exit, then runs the installer silently and waits for it. /RELAUNCH=1 makes the
    installer start the app again when it is done (see packaging/windows/trance-llm.iss)."""
    def quote(text) -> str: return "'" + str(text).replace("'", "''") + "'"
    log_argument = quote('/LOG="' + str(log) + '"')
    script = ("$ErrorActionPreference = 'SilentlyContinue'; "
              f"Wait-Process -Id {int(pid)} -Timeout 60; "
              f"if (Get-Process -Id {int(pid)}) {{ exit 1 }}; "
              f"Start-Process -FilePath {quote(setup)} -Wait -ArgumentList "
              f"'/SILENT','/SUPPRESSMSGBOXES','/NORESTART','/CLOSEAPPLICATIONS','/RELAUNCH=1',{log_argument}")
    return ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden", "-Command", script]


def _identity(path: Path):
    stat = path.lstat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]


def apply_update(info: UpdateInfo, staged: Path, state_dir: Path, *, kind: str | None = None, args=(), pid: int | None = None) -> None:
    """Hand the downloaded update to a helper that finishes it once this process has exited. Call it as the app quits."""
    kind = kind or install_kind()
    pid = os.getpid() if pid is None else pid
    log = Path(state_dir) / LOG_NAME
    env = launch_environment()
    if (ASSET_KEYS.get(kind) != info.key or staged != staged_path(info, staged.parent) or staged.is_symlink()
            or not staged.is_file() or staged.stat().st_nlink != 1 or staged.stat().st_size != info.size
            or sha256_file(staged) != info.sha256):
        raise UpdateError("The staged update is missing or has changed. Download the update again.")
    if kind == FROZEN:
        root = portable_root()
        if not root: raise UpdateError(UNSUPPORTED_REASONS[FROZEN])
        if Path(state_dir).resolve().is_relative_to(root / "_internal"):
            raise UpdateError("Move your home outside the program’s _internal folder before updating.")
        portable_update.validate_archive(staged, root)
    current = appimage_path() if kind == APPIMAGE else None
    if kind == APPIMAGE and current is None:
        raise UpdateError("This copy is not running from an AppImage file.")
    if current: current = current.resolve()
    if kind == DEB and not shutil.which("pkexec"):
        raise UpdateError(f"This system has no pkexec to ask for permission. Install the downloaded package yourself: sudo apt install {staged}")
    # Only this exact file can be cleaned up on successful startup.
    cleanup = current.name + ".previous" if current else staged.name
    pending = Path(state_dir) / PENDING_NAME
    atomic_json(pending, {"version": info.version, "kind": kind, "from": APP_VERSION,
                          "cleanup": cleanup, "identity": _identity(current or staged), "target": (current or staged).name})
    try:
        if kind == FROZEN:
            portable_update.launch(root, staged, info.sha256, pid, log, env, args)
        else:
            _launch_update(kind, current, staged, pid, log, args, env)
    except Exception:
        pending.unlink(missing_ok=True)
        raise


def _launch_update(kind, current, staged, pid, log, args, env):
    if kind == APPIMAGE:
        try: swap_appimage(current, staged)
        except OSError as error:
            log.write_text(f"Could not replace {current}: {error}\n", encoding="utf-8")
            _spawn_linux(pid, "launch", "", log, [str(current), *args], env)
            return
        try:
            _spawn_linux(pid, "launch", "", log, [str(current), *args], env)
        except OSError:
            os.replace(current.with_name(current.name + ".previous"), current)
            raise
    elif kind == DEB:
        _spawn_linux(pid, "deb", str(staged), log, [DEB_LAUNCHER, *args], env)
    elif kind == INSTALLER:
        flags = sum(getattr(subprocess, name, 0) for name in ("DETACHED_PROCESS", "CREATE_NEW_PROCESS_GROUP", "CREATE_NO_WINDOW"))
        subprocess.Popen(windows_helper_command(staged, pid, log), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, creationflags=flags, env=env, close_fds=True)
    else:
        raise UpdateError("This copy cannot install updates itself.")


def _spawn_linux(pid: int, mode: str, payload: str, log: Path, command: list[str], env: dict):
    subprocess.Popen(["/bin/sh", "-c", LINUX_HELPER, "trance-update", str(pid), mode, payload, str(log), *command],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True, env=env, close_fds=True)


@dataclass(frozen=True)
class StartupNotice:
    ok: bool
    text: str
    receipt: dict | None = None


def startup_report(state_dir: Path) -> StartupNotice | None:
    """On launch: if an update was pending, say whether this is the version it was meant to install."""
    pending = Path(state_dir) / PENDING_NAME
    try:
        data = json.loads(pending.read_text(encoding="utf-8"))
        if not isinstance(data, dict): return None
        version = str(data.get("version", ""))
        installed = not is_newer(version)
        # If the new image exits before the cleanup timer fires, try again on its next launch.
        if not (installed and data.get("kind") == APPIMAGE and data.get("identity")):
            pending.unlink(missing_ok=True)
    except (OSError, ValueError, RecursionError): return None
    if installed: return StartupNotice(True, f"Updated to version {APP_VERSION}.", data)
    return StartupNotice(False, f"The update to version {version} did not install, so version {APP_VERSION} is still running. "
                                f"Details are in {Path(state_dir) / LOG_NAME}.")


def cleanup_after_update(state_dir: Path, kind: str | None = None, receipt=None):
    """Leave other backups, replacement files and subsequent downloads alone."""
    kind = kind or install_kind()
    if not receipt or receipt.get("kind") != kind or kind not in ASSET_KEYS: return
    name = receipt.get("cleanup")
    if not isinstance(name, str) or Path(name).name != name: return
    if kind == APPIMAGE:
        image = appimage_path()
        if not image: return
        image = image.resolve()
        if image.name != receipt.get("target"): return
        # Releases before the fixed-path swap used the old version's filename for the backup.
        if name != image.name + ".previous" and not name.endswith(".AppImage.previous"): return
        path = image.with_name(name)
    else:
        if not _SAFE_NAME.fullmatch(name) or not name.endswith(_SUFFIXES[ASSET_KEYS[kind]]): return
        path = Path(state_dir) / "updates" / name
    try:
        if not path.is_symlink() and _identity(path) == receipt.get("identity"):
            path.unlink()
    except (OSError, ValueError):
        pass  # Cleanup is optional, including when the installer already removed its package.
    if kind == APPIMAGE:
        pending = Path(state_dir) / PENDING_NAME
        try:
            if json.loads(pending.read_text(encoding="utf-8")) == receipt: pending.unlink()
        except (OSError, ValueError, RecursionError):
            pass


# --- what the person sees ---------------------------------------------------------------------------------------

UNSUPPORTED_REASONS = {
    FROZEN: "Automatic updates need a complete portable ZIP release, a writable Windows app folder and Windows PowerShell. You can also download the ZIP from Releases.",
    SOURCE: "You are running from source. Update it with git pull.",
    APPIMAGE: "The folder this AppImage is in cannot be written to, so it cannot replace itself. Move it to a writable folder, or download the new version from the releases page.",
}
