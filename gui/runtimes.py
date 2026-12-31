"""Find, download and manage the llama.cpp runtime used for GGUF models.

Resolution order (first hit wins): a path the user chose, a runtime this app
downloaded, a runtime bundled with the app (none today, but the slot exists so
bundling later is a packaging change, not a code change), then ``llama-server``
on PATH.

Which build gets downloaded: the newest *numbered* llama.cpp release (v1.1.1 and so on), found with a plain web
request rather than the rate-limited GitHub API. A numbered release is a changelog and a pointer (nightly-tag.txt) to
the ``bNNNN`` build whose binaries it ships, so the download is that build. The person can also opt in to the newest
``bNNNN`` build of all, which comes straight from development. Each file is checked against the SHA-256 GitHub lists
for it before it is unpacked, so a damaged or truncated download is rejected.

The app still carries one *pinned* build with hashes of its own (see ``tools/pin_llama_runtime.py``). It is the build
this version of the app was tested with: the fallback when GitHub cannot be reached, and a floor, because a download or
update never goes to anything older.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QObject, QThread, QTimer, Signal

from . import hardware
from .runtime import BUNDLE, external_environment

PINNED_TAG = "b12317"
RELEASE_BASE = "https://github.com/ggml-org/llama.cpp/releases/download"
SERVER_NAME = "llama-server.exe" if os.name == "nt" else "llama-server"


@dataclass(frozen=True)
class Asset:
    name: str
    sha256: str


@dataclass(frozen=True)
class Flavor:
    id: str
    label: str
    detail: str
    assets: tuple
    approx_mb: int


_SHA = {
    f"llama-{PINNED_TAG}-bin-ubuntu-x64.tar.gz": "8c9287285c949ba03bc39065221dd10e741e85508208af96b5c1ba5b9d5761e3",
    f"llama-{PINNED_TAG}-bin-ubuntu-arm64.tar.gz": "1146da2c1b9f5501a500255fac8345cf3d763dca312d77a7da5568e27744fddf",
    f"llama-{PINNED_TAG}-bin-ubuntu-vulkan-x64.tar.gz": "b2eaef4559b3815228b6115fc11204b323a42a3d2139c975add2922509ee33ae",
    f"llama-{PINNED_TAG}-bin-ubuntu-vulkan-arm64.tar.gz": "cd0a26b9862541f56cc00f303a407b503b9ed0b37a222401b73f17abd1bf5ce9",
    f"llama-{PINNED_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz": "c872818ef519140e2dd003765668fbd852446c224a29e95d086847d9733fe2c9",
    f"llama-{PINNED_TAG}-bin-ubuntu-cuda-13.5-x64.tar.gz": "f78e642cb9b4a694a8ac8a864741238dcf4e61fa2e029f5b8f659633c331709a",
    f"cudart-llama-{PINNED_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz": "fc9aeae93fea730e4c3fb9c813b9dbaf50acbadd6d9177a94cc7f4460e53a074",
    f"cudart-llama-{PINNED_TAG}-bin-ubuntu-cuda-13.5-x64.tar.gz": "da597a61b1965446791297a4f0d89cc1f0c1c4454d5f02e25d9791a32290b5d7",
    f"llama-{PINNED_TAG}-bin-macos-arm64.tar.gz": "ac453373fa09110df9edab032a00936dd834f85421c5333cb3a1ff9cbdc410ea",
    f"llama-{PINNED_TAG}-bin-macos-x64.tar.gz": "0b2bb073bdf5bbe4e49587dc7665c2e0fe2c30b550313aadfae9eb1fffad4f32",
    f"llama-{PINNED_TAG}-bin-win-cpu-x64.zip": "96e5008bde3367ef049a0f327e0674b149a4e3385af90b3f046cc7fe0301d322",
    f"llama-{PINNED_TAG}-bin-win-vulkan-x64.zip": "968a487604622f4194d0451d77a92b6a7cff1c29338e88841dd38472c81013ca",
    f"llama-{PINNED_TAG}-bin-win-cuda-12.4-x64.zip": "b6678853912e0cd1ac5adb2258db6b021c1833c4d139001fa1bb3ed7481745ea",
    f"llama-{PINNED_TAG}-bin-win-cuda-13.5-x64.zip": "8c9542f737e3cb2e6592069cb62ff5158cf39de747e225cdd4bb7e7528561969",
    "cudart-llama-bin-win-cuda-12.4-x64.zip": "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
    "cudart-llama-bin-win-cuda-13.5-x64.zip": "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
}


def _flavor(id, label, detail, mb, *names):
    return Flavor(id, label, detail, tuple(Asset(n, _SHA[n]) for n in names), mb)


_T = PINNED_TAG
_CPU = ("cpu", "CPU only", "Works everywhere, but is the slowest option.")
_VULKAN = ("vulkan", "Vulkan (NVIDIA, AMD, Intel)", "Small download with good speed on most graphics cards.")
FLAVORS = {
    ("linux", "x64"): [
        _flavor(*_CPU, 23, f"llama-{_T}-bin-ubuntu-x64.tar.gz"),
        _flavor(*_VULKAN, 36, f"llama-{_T}-bin-ubuntu-vulkan-x64.tar.gz"),
        _flavor("cuda12", "NVIDIA CUDA 12", "For NVIDIA cards with older drivers. Includes the CUDA runtime.", 792,
                f"llama-{_T}-bin-ubuntu-cuda-12.8-x64.tar.gz", f"cudart-llama-{_T}-bin-ubuntu-cuda-12.8-x64.tar.gz"),
        _flavor("cuda13", "NVIDIA CUDA 13", "For Turing or newer NVIDIA GPUs with 580-series or newer drivers. Includes the CUDA runtime.", 621,
                f"llama-{_T}-bin-ubuntu-cuda-13.5-x64.tar.gz", f"cudart-llama-{_T}-bin-ubuntu-cuda-13.5-x64.tar.gz"),
    ],
    ("linux", "arm64"): [
        _flavor(*_CPU, 23, f"llama-{_T}-bin-ubuntu-arm64.tar.gz"),
        _flavor(*_VULKAN, 36, f"llama-{_T}-bin-ubuntu-vulkan-arm64.tar.gz"),
    ],
    ("macos", "arm64"): [
        _flavor("metal", "Apple silicon (Metal)", "Uses the Mac's GPU.", 17, f"llama-{_T}-bin-macos-arm64.tar.gz"),
    ],
    ("macos", "x64"): [
        _flavor(*_CPU, 17, f"llama-{_T}-bin-macos-x64.tar.gz"),
    ],
    ("windows", "x64"): [
        _flavor(*_CPU, 25, f"llama-{_T}-bin-win-cpu-x64.zip"),
        _flavor(*_VULKAN, 38, f"llama-{_T}-bin-win-vulkan-x64.zip"),
        _flavor("cuda12", "NVIDIA CUDA 12", "For NVIDIA cards with older drivers. Includes the CUDA runtime.", 709,
                f"llama-{_T}-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-12.4-x64.zip"),
        _flavor("cuda13", "NVIDIA CUDA 13", "For Turing or newer NVIDIA GPUs with 580-series or newer drivers. Includes the CUDA runtime.", 605,
                f"llama-{_T}-bin-win-cuda-13.5-x64.zip", "cudart-llama-bin-win-cuda-13.5-x64.zip"),
    ],
}


def current_platform() -> tuple[str, str]:
    system = {"linux": "linux", "darwin": "macos", "win32": "windows"}.get(sys.platform, sys.platform)
    machine = platform.machine().lower()
    arch = "arm64" if machine in ("arm64", "aarch64") else "x64" if machine in ("x86_64", "amd64") else machine
    return system, arch


def recommend(flavors, *, nvidia: bool, vulkan: bool, cards=()) -> str:
    """Choose a compatible build, favoring Vulkan on pre-Turing GPUs."""
    ids = [f.id for f in flavors]
    if not ids: return ""
    if "metal" in ids: return "metal"
    if nvidia:
        # All visible CUDA devices must be supported when llama.cpp splits layers.
        minimum = (528, 33) if sys.platform == "win32" else (525, 60, 13)
        modern = cards and all(c.driver >= (580,) and c.capability >= (7, 5) for c in cards)
        if modern and "cuda13" in ids: return "cuda13"
        legacy = any((c.capability and c.capability < (7, 5)) or "mx130" in c.name.lower() for c in cards)
        if legacy and vulkan and "vulkan" in ids: return "vulkan"
        if "cuda12" in ids and all(c.driver >= minimum and (not c.capability or c.capability >= (5,)) for c in cards):
            return "cuda12"
    if vulkan and "vulkan" in ids: return "vulkan"
    return "cpu" if "cpu" in ids else ids[0]


@dataclass(frozen=True)
class RuntimeInfo:
    path: Path
    source: str          # "custom", "managed", "bundled" or "path"
    version: str = ""
    flavor: str = ""

    def describe(self) -> str:
        extra = " \u00b7 ".join(p for p in (self.version, self.flavor) if p)
        names = {"custom": "Your chosen llama-server", "managed": "Downloaded runtime", "bundled": "Bundled runtime",
                 "path": "llama-server found on PATH"}
        return names[self.source] + (f" ({extra})" if extra else "")


@dataclass(frozen=True)
class InstalledRuntime:
    """One runtime the app can see, as shown in Settings."""
    key: str             # "managed:<folder>", "custom", "bundled" or "path"
    source: str
    name: str
    path: Path           # the llama-server program
    folder: Path         # what "Open folder" shows
    size_bytes: int = 0  # only measured for downloads
    removable: bool = False
    active: bool = False
    update_tag: str = ""   # the build an in-place update would install (only for downloads that are older than this app's build)
    version: str = ""      # the llama.cpp build installed, for example "b12317" (empty when it is not known)


def folder_size(folder: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(folder):
        for name in files:
            try: total += os.lstat(os.path.join(root, name)).st_size
            except OSError: pass
    return total


def find_server(directory: Path) -> Path | None:
    for root, _dirs, files in os.walk(directory):
        if SERVER_NAME in files:
            return Path(root) / SERVER_NAME
    return None


_VERSION_CACHE: dict = {}


def probe_version(binary: Path) -> str:
    """Ask a llama-server binary for its build number (cached; may take a moment on GPU builds)."""
    try:
        key = (str(binary), binary.stat().st_mtime)
    except OSError:
        return ""
    if key not in _VERSION_CACHE:
        version = ""
        try:
            out = subprocess.run([str(binary), "--version"], capture_output=True, text=True, timeout=15,
                                 cwd=str(binary.parent), env=external_environment(), check=False)
            text = (out.stdout or "") + (out.stderr or "")
            match = re.search(r"build (\d+)", text)
            version = f"b{match.group(1)}" if match else ""
        except (OSError, subprocess.SubprocessError):
            pass
        _VERSION_CACHE[key] = version
    return _VERSION_CACHE[key]


# ---- safe extraction -------------------------------------------------------------------------------------------

def build_number(tag: str) -> int | None:
    """llama.cpp tags are `b` plus a rising build number (b12317); None for anything else."""
    match = re.fullmatch(r"b(\d+)", tag or "")
    return int(match.group(1)) if match else None


class InstallError(Exception):
    pass


def _inside(root: Path, target: Path) -> bool:
    root, target = os.path.realpath(root), os.path.realpath(target)
    return os.path.commonpath([root, target]) == root


def _strip_prefix(entries: list[tuple[str, bool]]) -> str:
    """The single top-level folder every entry lives under, or "" when entries sit at the archive root.

    ``entries`` are (name, is_directory) pairs. The folder itself counts as inside it.
    """
    tops = set()
    for name, is_dir in entries:
        parts = Path(name).parts
        if not parts: continue
        if len(parts) == 1 and not is_dir: return ""     # a file at the root: nothing to strip
        tops.add(parts[0])
    return next(iter(tops)) if len(tops) == 1 else ""


def _check_name(name: str) -> None:
    parts = Path(name).parts
    if ".." in parts or Path(name).is_absolute() or name.startswith(("/", "\\")):
        raise InstallError(f"Unsafe path in archive: {name}")


def safe_extract(archive: Path, dest: Path) -> None:
    """Unpack .tar.gz or .zip into ``dest``, dropping one shared top folder and refusing path escapes."""
    dest.mkdir(parents=True, exist_ok=True)
    if archive.name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive, "r:gz") as tar:
            members = tar.getmembers()
            for member in members: _check_name(member.name)
            prefix = _strip_prefix([(m.name, m.isdir()) for m in members])
            for member in members:
                parts = Path(member.name).parts
                if prefix and parts and parts[0] == prefix: parts = parts[1:]
                if not parts: continue
                if member.isdev() or member.isfifo():
                    continue
                target = dest.joinpath(*parts)
                if not _inside(dest, target):
                    raise InstallError(f"Unsafe path in archive: {member.name}")
                if member.issym() or member.islnk():
                    link = os.path.normpath(os.path.join(os.path.dirname(target), member.linkname)) if member.issym() \
                        else str(dest.joinpath(*Path(member.linkname).parts[1 if prefix else 0:]))
                    if not _inside(dest, Path(link)):
                        raise InstallError(f"Unsafe link in archive: {member.name}")
                member.name = "/".join(parts)
                if member.islnk(): member.linkname = "/".join(Path(member.linkname).parts[1 if prefix else 0:])
                if hasattr(tarfile, "data_filter"): tar.extract(member, dest, filter="data")
                else: tar.extract(member, dest)
    elif archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as zf:
            infos = zf.infolist()
            for info in infos: _check_name(info.filename)
            prefix = _strip_prefix([(i.filename, i.is_dir()) for i in infos])
            for info in infos:
                parts = Path(info.filename).parts
                if prefix and parts and parts[0] == prefix: parts = parts[1:]
                if not parts: continue
                target = dest.joinpath(*parts)
                if not _inside(dest, target):
                    raise InstallError(f"Unsafe path in archive: {info.filename}")
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True); continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out)
                mode = (info.external_attr >> 16) & 0o777
                if mode: os.chmod(target, mode)
    else:
        raise InstallError(f"Unsupported archive type: {archive.name}")


# ---- finding the latest release ---------------------------------------------------------------------------------

REPO_URL = "https://github.com/ggml-org/llama.cpp"
CHANNELS = ("release", "newest")      # numbered releases only (the default), or the newest bNNNN build of all
_SHA256 = re.compile(r"[0-9a-f]{64}")


class DiscoveryError(Exception):
    """Looking for a newer build failed; the message says why in words a person can act on."""


@dataclass(eq=False)
class Release:
    """A llama.cpp build a download or update could install, with the checksums GitHub lists for its files."""
    tag: str                                   # the build the files belong to: "b12977"
    version: str = ""                          # the numbered release that points at it ("v1.1.1"), empty for a plain build
    assets: dict = field(default_factory=dict)         # file name -> SHA-256
    channel: str = "release"
    checked: float = 0.0                       # when it was looked up (time.time())

    def label(self) -> str:
        return f"{self.version} \u00b7 {self.tag}" if self.version else self.tag

    def to_json(self) -> dict:
        return {"tag": self.tag, "version": self.version, "assets": dict(self.assets), "channel": self.channel, "checked": self.checked}

    @staticmethod
    def from_json(data) -> "Release | None":
        """A saved release, or None when it is missing or not shaped as expected (the file is only trusted for what it passes)."""
        try:
            tag, version, assets, channel, checked = data["tag"], data.get("version", ""), data["assets"], data.get("channel", "release"), data.get("checked", 0.0)
            if build_number(tag) is None or channel not in CHANNELS or not isinstance(version, str) or not isinstance(checked, (int, float)): return None
            if version and not re.fullmatch(r"v\d+\.\d+\.\d+", version): return None
            if not isinstance(assets, dict) or not assets or not all(isinstance(k, str) and isinstance(v, str) and _SHA256.fullmatch(v) for k, v in assets.items()): return None
            return Release(tag, version, dict(assets), channel, float(checked))
        except (KeyError, TypeError, AttributeError):
            return None


def _fetch(url: str, timeout: float = 12) -> tuple[str, bytes]:
    """GET a page: its final address (after redirects) and up to 4 MB of its body."""
    request = urllib.request.Request(url, headers={"User-Agent": "TranceLLM-runtime-installer"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.geturl(), response.read(4_000_000)
    except urllib.error.HTTPError as error:
        error.close()
        if error.code in (403, 429): raise DiscoveryError("GitHub is limiting requests right now. Try again in a few minutes.") from error
        raise DiscoveryError(f"GitHub answered {error.code} for {urllib.parse.urlsplit(url).path}.") from error
    except (urllib.error.URLError, OSError) as error:
        raise DiscoveryError(f"Could not reach github.com ({getattr(error, 'reason', error)}). Check your connection.") from error


def parse_assets(page: str, tag: str) -> dict:
    """File name -> SHA-256 for a release's files, from the page GitHub shows beside it (one list entry per file)."""
    assets = {}
    for block in re.split(r"<li\b", page)[1:]:
        name = re.search(rf'/releases/download/{re.escape(tag)}/([^"/?#]+)"', block)
        digest = _SHA256.search(block[block.find("sha256:") + 7:]) if "sha256:" in block else None
        if name and digest: assets.setdefault(urllib.parse.unquote(name.group(1)), digest.group(0))
    return assets


def discover(channel: str = "release", repo: str = REPO_URL, fetch=_fetch) -> Release:
    """Find the newest build to offer. ``fetch`` is how a page is read (a test passes its own).

    "release": the newest numbered release, then the build its nightly-tag.txt names. "newest": the newest bNNNN build
    that has files. Either way the files and checksums come from that build's own page.
    """
    version, text = "", lambda body: body.decode("utf-8", "replace")
    if channel == "release":
        final, _ = fetch(f"{repo}/releases/latest")
        match = re.search(r"/releases/tag/(v\d+\.\d+\.\d+)/?$", final)
        if not match: raise DiscoveryError("GitHub did not point to a numbered release.")
        version = match.group(1)
        _, body = fetch(f"{repo}/releases/download/{version}/nightly-tag.txt")
        tag = text(body).strip()
        if build_number(tag) is None: raise DiscoveryError(f"Release {version} does not say which build it ships.")
        candidates = [tag]
    elif channel == "newest":
        _, body = fetch(f"{repo}/releases.atom")
        candidates = list(dict.fromkeys(re.findall(r'/releases/tag/(b\d+)"', text(body))))[:6]     # the newest may still be building
        if not candidates: raise DiscoveryError("GitHub's list of builds was empty.")
    else:
        raise DiscoveryError(f"Unknown release channel {channel!r}.")
    for tag in candidates:
        _, page = fetch(f"{repo}/releases/expanded_assets/{tag}")
        assets = parse_assets(text(page), tag)
        if assets: return Release(tag, version, assets, channel, time.time())
    raise DiscoveryError(f"Build {candidates[0]} has no downloads yet. Try again in a little while.")


# ---- installer -------------------------------------------------------------------------------------------------

class _Cancelled(Exception):
    pass


def _publish_runtime(stage: Path, dest: Path):
    """Keep an installed build recoverable until its replacement is in place."""
    if not os.path.lexists(dest):
        os.replace(stage, dest)
        return
    backup = dest.with_name(f".{dest.name}.previous")
    if (not dest.is_dir() or dest.is_symlink() or (hasattr(dest, "is_junction") and dest.is_junction())
            or os.path.lexists(backup)):
        raise InstallError(f"Cannot safely replace the existing runtime. Check {dest} and {backup}.")
    os.replace(dest, backup)
    try:
        os.replace(stage, dest)
    except OSError:
        os.replace(backup, dest)
        raise
    shutil.rmtree(backup, ignore_errors=True)


class _InstallThread(QThread):
    progress = Signal(object, object, str)
    planned = Signal(object, str)         # the Release this install uses (None for the built-in build), and a note for the person
    done = Signal(str)
    failed = Signal(str)

    def __init__(self, flavor: Flavor, root: Path, base_url: str, plan, parent=None):
        """`plan(flavor)` decides what to install -> (tag, assets, release, note). It may look things up on the network,
        so it runs here, not on the UI thread."""
        super().__init__(parent)
        self.flavor, self.root, self.base_url, self.plan = flavor, root, base_url, plan
        self._cancel = threading.Event()

    def cancel(self):
        self._cancel.set()

    def run(self):
        try:
            self.done.emit(str(self._install()))
        except _Cancelled:
            self.failed.emit("")
        except urllib.error.HTTPError as error:
            error.close()
            self.failed.emit(f"The download server answered {error.code} for this file.")
        except urllib.error.URLError as error:
            self.failed.emit(f"Could not reach github.com ({error.reason}). Check your connection and try again.")
        except (OSError, InstallError, tarfile.TarError, zipfile.BadZipFile) as error:
            self.failed.emit(str(error) or error.__class__.__name__)
        except Exception as error:
            self.failed.emit(f"Could not install the runtime: {error}")

    def _install(self) -> Path:
        # Finish cleaning up the staging directory before the next download can start.
        work = None
        try:
            self.progress.emit(0, 0, "Looking for the latest release\u2026")
            tag, assets, release, note = self.plan(self.flavor)
            if self._cancel.is_set(): raise _Cancelled
            self.planned.emit(release, note)
            dest = self.root / f"{tag}-{self.flavor.id}"
            work = dest.parent / f".{dest.name}.partial"
            shutil.rmtree(work, ignore_errors=True)
            stage = work / "stage"; stage.mkdir(parents=True)
            count = len(assets)
            for index, asset in enumerate(assets, 1):
                archive = work / asset.name
                self._download(asset, archive, tag, index, count)
                self.progress.emit(0, 0, f"Unpacking {index}/{count}\u2026")
                safe_extract(archive, stage)
                archive.unlink()
            binary = find_server(stage)
            if binary is None:
                raise InstallError("The download did not contain llama-server.")
            binary.chmod(binary.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            meta = {"tag": tag, "flavor": self.flavor.id, "binary": binary.relative_to(stage).as_posix(), "installed": time.time(),
                    "release": release.version if release is not None else ""}
            (stage / "runtime.json").write_text(json.dumps(meta), encoding="utf-8")
            if self._cancel.is_set(): raise _Cancelled
            _publish_runtime(stage, dest)
            return dest
        finally:
            if work is not None: shutil.rmtree(work, ignore_errors=True)

    def _download(self, asset: Asset, archive: Path, tag: str, index: int, count: int):
        url = f"{self.base_url}/{tag}/{asset.name}"
        request = urllib.request.Request(url, headers={"User-Agent": "TranceLLM-runtime-installer"})
        digest, done = hashlib.sha256(), 0
        with urllib.request.urlopen(request, timeout=30) as response, open(archive, "wb") as out:
            total = int(response.headers.get("Content-Length") or 0)
            while True:
                if self._cancel.is_set(): raise _Cancelled
                chunk = response.read(1 << 20)
                if not chunk: break
                out.write(chunk); digest.update(chunk); done += len(chunk)
                self.progress.emit(done, total, f"Downloading {index}/{count}")
        if digest.hexdigest() != asset.sha256:
            raise InstallError(f"Checksum mismatch for {asset.name}; the file was discarded.")


class _CheckThread(QThread):
    found = Signal(object)
    failed = Signal(str)

    def __init__(self, discover, channel: str, parent=None):
        super().__init__(parent); self.discover, self.channel = discover, channel

    def run(self):
        try: self.found.emit(self.discover(self.channel))
        except DiscoveryError as error: self.failed.emit(str(error))
        except Exception as error:                                   # a lookup must never take the app down
            self.failed.emit(f"Unexpected problem while checking: {error}")


class _VersionThread(QThread):
    found = Signal()

    def __init__(self, binary: Path, parent=None):
        super().__init__(parent); self.binary = binary

    def run(self):
        probe_version(self.binary); self.found.emit()


def recommended_flavor(flavors):
    cards, vulkan = hardware.graphics()
    return recommend(flavors, nvidia=bool(cards), vulkan=vulkan, cards=cards)


class RuntimeManager(QObject):
    """Owns runtime discovery and installation; the UI only reads state and calls these methods."""
    changed = Signal()
    progress = Signal(object, object, str)
    install_failed = Signal(str)

    def __init__(self, state_dir: Path, get_custom, set_custom, parent=None, *, runtime_dir=None, flavors=None, tag=PINNED_TAG,
                 base_url=RELEASE_BASE, bundled_dir: Path | None = None, path_lookup=shutil.which,
                 get_active=lambda: "", set_active=lambda value: None,
                 discover=None, get_latest=lambda: None, set_latest=lambda value: None,
                 get_channel=lambda: "release", set_channel=lambda value: None):
        """`tag` is the build this app was tested with (with its hashes in `flavors`). `discover(channel)` looks for a
        newer one (see `discover`); without it the manager only ever offers `tag`, which is how a catalog of its own
        (a test, a package) keeps to itself. `get_latest`/`set_latest` keep the last result between launches and
        `get_channel`/`set_channel` the person's choice of channel."""
        super().__init__(parent)
        self.root = (runtime_dir or Path(state_dir) / "runtimes") / "llama.cpp"
        self._get_custom, self._set_custom = get_custom, set_custom
        self._get_active, self._set_active = get_active, set_active   # which download to prefer when several exist
        self.flavors = FLAVORS.get(current_platform(), []) if flavors is None else flavors
        if not hardware.ready() and parent is not None:
            hardware.start()
            self._hardware_timer = QTimer(self)
            self._hardware_timer.timeout.connect(self._hardware_ready)
            self._hardware_timer.start(150)
        self.tag, self.base_url = tag, base_url
        self.bundled_dir = Path(bundled_dir) if bundled_dir else BUNDLE / "llama.cpp"
        self._path_lookup = path_lookup
        self._thread: _InstallThread | None = None
        self._probe: _VersionThread | None = None
        self._installing_flavor = ""                    # the flavor id being downloaded right now, or ""
        self._replacing = ""                            # folder name of the download an update in progress will replace, or ""
        self._replacing_was_active, self._replacing_previous = False, ""
        self._discover, self._set_latest, self._get_channel, self._set_channel = discover, set_latest, get_channel, set_channel
        self.latest = self._saved_latest(get_latest())          # the newest build a check found (or None)
        self._check: _CheckThread | None = None
        self.check_error = ""                           # why the last check failed, or ""
        self.install_note = ""                          # something to tell the person about the install that just ran
        self.last_install_key = ""                      # the `installed()` key of the download that finished last (empty after a failure)

    # -- discovery
    def _downloads(self) -> list[tuple[Path, dict]]:
        """Every valid download, newest first, as (folder, metadata)."""
        found = []
        for meta_file in self.root.glob("*/runtime.json"):
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                if (meta_file.parent / meta["binary"]).is_file() and isinstance(meta["installed"], (int, float)):
                    found.append((meta_file.parent, meta))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return sorted(found, key=lambda item: item[1]["installed"], reverse=True)

    def _managed(self) -> RuntimeInfo | None:
        downloads = self._downloads()
        if not downloads: return None
        chosen = next((d for d in downloads if d[0].name == self._get_active()), downloads[0])
        folder, meta = chosen
        return RuntimeInfo(folder / meta["binary"], "managed", meta.get("tag", ""), meta.get("flavor", ""))

    def resolve(self) -> RuntimeInfo | None:
        custom = self._get_custom()
        if custom and Path(custom).is_file():
            return RuntimeInfo(Path(custom), "custom", probe_version(Path(custom)) if self._cached(Path(custom)) else "")
        managed = self._managed()
        if managed: return managed
        bundled = find_server(self.bundled_dir) if self.bundled_dir.is_dir() else None
        if bundled: return RuntimeInfo(bundled, "bundled", self.tag)
        found = self._path_lookup("llama-server")
        if found:
            path = Path(found)
            return RuntimeInfo(path, "path", probe_version(path) if self._cached(path) else "")
        return None

    @staticmethod
    def _cached(path: Path) -> bool:
        try: return (str(path), path.stat().st_mtime) in _VERSION_CACHE
        except OSError: return False

    def _flavor_label(self, flavor_id: str) -> str:
        for catalog in (self.flavors, *FLAVORS.values()):
            for flavor in catalog:
                if flavor.id == flavor_id: return flavor.label
        return flavor_id or "unknown"

    def installed(self) -> list[InstalledRuntime]:
        """Everything the resolver could use, with the one in use marked."""
        active = self.resolve()
        rows = []
        for folder, meta in self._downloads():
            binary = folder / meta["binary"]
            rows.append(InstalledRuntime(f"managed:{folder.name}", "managed", f"llama.cpp {meta.get('tag', '')} \u00b7 {self._flavor_label(meta.get('flavor', ''))}",
                                         binary, folder, folder_size(folder), True, bool(active and active.path == binary),
                                         self._update_for(folder, meta), meta.get("tag", "")))
        custom = self._get_custom()
        if custom and Path(custom).is_file():
            path = Path(custom); version = probe_version(path) if self._cached(path) else ""
            rows.append(InstalledRuntime("custom", "custom", "Your chosen llama-server" + (f" \u00b7 {version}" if version else ""),
                                         path, path.parent, 0, False, bool(active and active.path == path), "", version))
        bundled = find_server(self.bundled_dir) if self.bundled_dir.is_dir() else None
        if bundled:
            rows.append(InstalledRuntime("bundled", "bundled", f"Bundled with the app \u00b7 {self.tag}", bundled, bundled.parent, 0, False,
                                         bool(active and active.path == bundled), "", self.tag))
        found = self._path_lookup("llama-server")
        if found:
            path = Path(found); version = probe_version(path) if self._cached(path) else ""
            rows.append(InstalledRuntime("path", "path", "llama-server on your PATH" + (f" \u00b7 {version}" if version else ""),
                                         path, path.parent, 0, False, bool(active and active.path == path), "", version))
        return rows

    # -- which build to offer
    def _saved_latest(self, data) -> "Release | None":
        release = Release.from_json(data) if self._discover is not None else None
        return release if release is not None and release.channel == self.channel else None

    @property
    def channel(self) -> str:
        value = self._get_channel()
        return value if value in CHANNELS else "release"

    def set_channel(self, channel: str):
        """Follow numbered releases ("release") or the newest build of all ("newest"). What was found for the other one is dropped."""
        if channel not in CHANNELS or channel == self.channel: return
        self._set_channel(channel)
        self.latest, self.check_error = None, ""
        self._set_latest(None)
        self.changed.emit()

    @property
    def can_check(self) -> bool:
        return self._discover is not None and bool(self.flavors)

    @property
    def offer_tag(self) -> str:
        """The build a download or an update installs: the newest one a check found, but never older than the build this
        app was tested with."""
        latest = self.latest
        if latest is not None and (build_number(latest.tag) or 0) >= (build_number(self.tag) or 0): return latest.tag
        return self.tag

    def offered_tag(self) -> str:
        """What to show beside a runtime that is not installed yet: the build it would install, or "" when that is not
        known (the latest release is only looked up when asked, or when a download starts)."""
        if self._discover is not None and self.latest is None: return ""
        return self.offer_tag

    def _assets_for(self, flavor: Flavor, release: "Release | None") -> tuple | None:
        """The files of `flavor` at `release`, each with the checksum to hold the download to; None when the release does not
        have them all. The built-in build keeps the hashes the app carries."""
        if release is None or release.tag == self.tag: return flavor.assets
        assets = []
        for asset in flavor.assets:
            name = asset.name.replace(self.tag, release.tag)
            if name not in release.assets: return None
            assets.append(Asset(name, release.assets[name]))
        return tuple(assets)

    def _update_for(self, folder: Path, meta: dict) -> str:
        """The build this download could be updated to, or "".

        It is offered when the download is an older build of a flavor still on offer here, the build on offer (see
        `offer_tag`) has the files for it, and that build of the flavor is not already installed.
        """
        old, new = build_number(meta.get("tag", "")), build_number(self.offer_tag)
        flavor = meta.get("flavor", "")
        if old is None or new is None or old >= new: return ""
        entry = next((f for f in self.flavors if f.id == flavor), None)
        if entry is None: return ""
        release = self.latest if self.offer_tag != self.tag else None
        if self._assets_for(entry, release) is None: return ""
        if (self.root / f"{self.offer_tag}-{flavor}").exists(): return ""
        return self.offer_tag

    def describe_update(self, tag: str) -> str:
        """Tooltip words for an Update button: what is installed and how it is checked."""
        if tag == self.tag: return (f"Install llama.cpp {tag}, the build this version of Trance was tested with. The download is checked "
                                    "against hashes built into the app, and this runtime is kept until the new one is ready.")
        label = self.latest.label() if self.latest is not None and self.latest.tag == tag else tag
        return (f"Install llama.cpp {label} in place of this build. Each file is checked against the SHA-256 GitHub lists for that release, "
                "and this runtime is kept until the new one is ready.")

    # -- checking for updates
    @property
    def checking(self) -> bool:
        """True from the moment a check starts until its answer has been applied (not merely until its thread ends)."""
        return self._check is not None

    def check_for_updates(self):
        """Look up the newest build in the background; `changed` fires when there is an answer (or an error)."""
        if not self.can_check or self.checking: return
        self.check_error = ""
        self._check = _CheckThread(self._discover, self.channel, self)
        self._check.found.connect(self._check_found); self._check.failed.connect(self._check_failed)
        self._check.start(); self.changed.emit()

    def _remember(self, release: "Release | None"):
        self.latest = release
        self._set_latest(release.to_json() if release is not None else None)

    def _check_found(self, release):
        self._check.wait()
        self._check.deleteLater()
        self._check = None
        self._remember(release); self.changed.emit()

    def _check_failed(self, message):
        self._check.wait()
        self._check.deleteLater()
        self._check = None
        self.check_error = message; self.changed.emit()

    def check_summary(self) -> tuple[str, str]:
        """(a sentence for the Runtimes page, "info" | "ok" | "bad") about what the last check found."""
        if self.checking: return "Checking GitHub for the latest release\u2026", "info"
        if self.check_error: return f"Could not check for updates: {self.check_error}", "bad"
        latest = self.latest
        if latest is None:
            return ("Downloads install the latest release. Check for updates to see which one it is and whether your runtime is behind.", "info")
        name = f"llama.cpp {latest.label()}" if latest.version else f"llama.cpp build {latest.tag}"
        ago = self._ago(latest.checked)
        if any(r.update_tag for r in self.installed() if r.source == "managed"):
            return f"{name} is available. Update the runtime below. {ago}", "info"
        if any(r.source == "managed" for r in self.installed()):
            return f"You have the latest: {name}. {ago}", "ok"
        return f"Latest: {name}. Download installs it. {ago}", "info"

    @staticmethod
    def _ago(when: float) -> str:
        if not when: return ""
        seconds = max(0, time.time() - when)
        if seconds < 90: return "Checked just now."
        if seconds < 5400: return f"Checked {int(seconds // 60)} min ago."
        if seconds < 129600: return f"Checked {int(seconds // 3600)} h ago."
        return f"Checked {int(seconds // 86400)} days ago."

    def _plan(self, flavor: Flavor, fresh: bool) -> tuple:
        """Decide what to install: (tag, assets, release, note). Runs in the install thread (it may use the network).

        A download that starts fresh looks up the latest release first, so it installs what is newest rather than what was
        newest at the last check; an update installs what its button offered. Whatever cannot be used (no connection, a
        release without this flavor's files, one older than the tested build) falls back to the tested build, with a note.
        """
        release, note = self.latest, ""
        if fresh and self._discover is not None:
            try: release = self._discover(self.channel)
            except DiscoveryError as error:
                note = f"Could not look up the latest release ({error}). "
        if release is not None and (build_number(release.tag) or 0) < (build_number(self.tag) or 0): release = None
        assets = self._assets_for(flavor, release) if release is not None else None
        if assets is not None and release is not None:
            return release.tag, assets, release, (note + f"Using the one found earlier: {release.label()}.").strip() if note else ""
        if release is not None: note = f"Release {release.label()} has no {flavor.label} files. "
        if self._discover is None: return self.tag, flavor.assets, None, ""
        return self.tag, flavor.assets, None, (note + f"Installed the build this app was tested with ({self.tag}).").strip()

    def use(self, key: str):
        """Prefer a particular runtime: a download (also ends any custom-path override)."""
        if key.startswith("managed:") and any(f.name == key[8:] for f, _ in self._downloads()):
            self._set_active(key[8:])
            if self._get_custom(): self._set_custom("")
            self.refresh()

    def remove_install(self, key: str):
        """Delete one downloaded runtime (never anything outside the downloads folder)."""
        if self.installing or not key.startswith("managed:"): return
        folder = self.root / key[8:]
        if folder.parent != self.root or not folder.is_dir(): return
        shutil.rmtree(folder, ignore_errors=True)
        if self._get_active() == key[8:]: self._set_active("")
        self.refresh()

    def refresh(self):
        """Re-evaluate what is installed; probes versions of external binaries off the UI thread."""
        info = self.resolve()
        if info and info.source in ("custom", "path") and not info.version and (self._probe is None or not self._probe.isRunning()):
            if self._probe is not None: self._probe.deleteLater()
            self._probe = _VersionThread(info.path, self); self._probe.found.connect(self.changed); self._probe.start()
        self.changed.emit()

    # -- state for the UI
    @property
    def installing(self) -> bool:
        return self._thread is not None   # includes an install result waiting for the UI to apply it

    @property
    def installing_flavor(self) -> str:
        """The flavor id of the download in progress, or \"\" when nothing is downloading."""
        return self._installing_flavor if self.installing else ""

    def install_key(self, flavor_id: str) -> str:
        """The key `installed()` gives a download of this flavor at the build on offer."""
        return f"managed:{self.offer_tag}-{flavor_id}"

    def recommended(self) -> str:
        return recommended_flavor(self.flavors)

    def _hardware_ready(self):
        if hardware.ready():
            self._hardware_timer.stop()
            self.changed.emit()

    def status(self) -> str:
        info = self.resolve()
        if info: return info.describe() + f"\n{info.path}"
        if not self.flavors: return "No prebuilt runtime is available for this system. Choose an existing llama-server."
        return "Not installed. GGUF models need the llama.cpp runtime."

    # -- actions
    def set_custom(self, path: str):
        self._set_custom(path); self.refresh()

    def clear_custom(self):
        self._set_custom(""); self.refresh()

    def start_install(self, flavor_id: str, *, fresh: bool = True):
        """Download and install a flavor. `fresh` looks up the latest release first; an update passes False and installs
        the build it offered."""
        if self.installing: return
        flavor = next((f for f in self.flavors if f.id == flavor_id), None)
        if flavor is None:
            self.install_failed.emit("That runtime is not available for this system."); return
        self.root.mkdir(parents=True, exist_ok=True)
        self._installing_flavor = flavor.id; self.install_note = ""; self.last_install_key = ""
        self._thread = _InstallThread(flavor, self.root, self.base_url, lambda f: self._plan(f, fresh), self)
        self._thread.progress.connect(self.progress)
        self._thread.planned.connect(self._planned)
        self._thread.done.connect(self._installed)
        self._thread.failed.connect(self._install_failed)
        self._thread.start(); self.changed.emit()

    def _planned(self, release, note):
        """The install thread decided what to install: remember a newer release it found, and any note about the choice."""
        self.install_note = note
        if release is not None and (self.latest is None or release.tag != self.latest.tag): self._remember(release)
        self.changed.emit()

    @property
    def updating_key(self) -> str:
        """The `installed()` key of the download being updated right now, or \"\"."""
        return f"managed:{self._replacing}" if self.installing and self._replacing else ""

    def update(self, key: str):
        """Replace a downloaded runtime with the build on offer (see `offer_tag`) of the same flavor.

        The new build is downloaded, checked against its hash and unpacked beside the old one; only then is the
        old folder deleted, and the new one takes over the old one's place (in use stays in use). If anything fails or
        the update is cancelled, the old runtime is left exactly as it was.
        """
        if self.installing or not key.startswith("managed:"): return
        row = next((r for r in self.installed() if r.key == key), None)
        if row is None or not row.update_tag: return
        meta = next((m for f, m in self._downloads() if f.name == key[8:]), {})
        self._replacing, self._replacing_was_active, self._replacing_previous = key[8:], row.active, self._get_active()
        self.start_install(meta.get("flavor", ""), fresh=False)
        if self._thread is None: self._replacing = ""         # it did not start (not "is it still running": a small download can already be done)

    def cancel_install(self):
        if self.installing: self._thread.cancel()

    def _finish_install(self):
        thread = self._thread
        thread.wait()
        # The planning callback captures this manager. Break that cycle before
        # Qt deletes the child, or it can destroy its own parent during cleanup.
        thread.plan = None
        thread.deleteLater()
        self._thread = None
        self._installing_flavor = ""

    def _installed(self, _dest):
        self._finish_install()
        self.last_install_key = f"managed:{Path(_dest).name}"
        replacing, was_active, previous = self._replacing, self._replacing_was_active, self._replacing_previous
        self._replacing = ""
        if replacing:                                  # an update: the new build takes the old one's place
            old = self.root / replacing
            if old.parent == self.root and old != Path(_dest) and old.is_dir(): shutil.rmtree(old, ignore_errors=True)
            self._set_active(Path(_dest).name if (was_active or previous == replacing) else previous)
        else:
            if self._get_custom(): self._set_custom("")   # a fresh download is an explicit choice; stop preferring the old path
            self._set_active(Path(_dest).name)           # and use what was just installed
        self.refresh()

    def _install_failed(self, message):
        self._finish_install(); self._replacing = ""
        self.changed.emit()
        if message: self.install_failed.emit(message)

    def close(self):
        if self.installing:
            self._thread.cancel(); self._thread.wait(5000)
        check = self._check
        if check is not None and check.isRunning():            # a lookup is a few web requests: give it a moment, then stop waiting for it
            if not check.wait(4000): check.terminate(); check.wait(1000)
