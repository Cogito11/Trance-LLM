"""What is running: the version, and how it was installed.

The version has one source, ``APP_VERSION`` in ``gui/__init__.py`` (the build scripts and the updater read it too).
How the app was installed decides how it can be updated later (see gui/updates.py): an AppImage is one file that is
replaced in place, the .deb is upgraded through apt, the Windows installer runs the newer installer, and the Windows
ZIP replaces its program files. Source checkouts stay under version control.

The .deb and the Windows installer each drop a one-word file, ``install-kind.txt``, next to the program; that is how a
packaged app tells those two apart from the portable zip, which is the same program folder without the file.
"""
from __future__ import annotations

import os
import platform
import sys
from pathlib import Path

from . import APP_NAME, APP_VERSION

APPIMAGE, FROZEN, SOURCE, DEB, INSTALLER = "appimage", "frozen", "source", "deb", "installer"
MARKER_NAME = "install-kind.txt"
_MARKERS = {"deb": DEB, "installer": INSTALLER}


def package_marker() -> str:
    """The word in ``install-kind.txt`` beside the running program, or an empty string when there is none."""
    if not getattr(sys, "frozen", False): return ""
    try: return (Path(sys.executable).resolve().parent / MARKER_NAME).read_text(encoding="utf-8").strip().lower()
    except OSError: return ""


def install_kind() -> str:
    if os.environ.get("APPIMAGE"): return APPIMAGE
    if getattr(sys, "frozen", False): return _MARKERS.get(package_marker(), FROZEN)
    return SOURCE


def appimage_path() -> Path | None:
    """The AppImage file that is running, or None. This is the file an in-place update would replace."""
    path = os.environ.get("APPIMAGE")
    return Path(path) if path else None


def can_update_in_place() -> bool:
    """Whether the running copy is a single file that could be swapped for a newer one: an AppImage in a writable folder."""
    path = appimage_path()
    return bool(path and path.is_file() and os.access(path.parent, os.W_OK))


def portable_root() -> Path | None:
    """Only recognize the unpacked Windows desktop distribution, never an unmarked development build."""
    if sys.platform != "win32" or not getattr(sys, "frozen", False) or install_kind() != FROZEN: return None
    exe = Path(sys.executable)
    root = exe.resolve().parent
    if (exe.name.lower() != "trancellm.exe" or not exe.is_file() or exe.is_symlink()
            or os.path.lexists(root / MARKER_NAME) or not (root / "_internal/engine/trance.exe").is_file()
            or not os.access(root, os.W_OK)):
        return None
    from .portable_update import FILES, powershell
    for name in FILES:
        item = root / name
        if item.is_symlink() or getattr(item, "is_junction", lambda: False)(): return None
        if name != "_internal" and item.is_dir(): return None
    return root if powershell() else None


def can_update() -> bool:
    """Whether this copy can install a newer version from Settings."""
    kind = install_kind()
    if kind == FROZEN: return portable_root() is not None
    return can_update_in_place() if kind == APPIMAGE else kind in (DEB, INSTALLER)


_FORMATS = {APPIMAGE: "AppImage", FROZEN: "Portable app", SOURCE: "Source", DEB: "Debian package (.deb)", INSTALLER: "Windows installer"}


def install_format() -> str:
    """How the running copy was packaged, in the words the About block shows."""
    return _FORMATS[install_kind()]


def system_description() -> str:
    """The operating system and CPU architecture, for example ``Linux x86_64``."""
    system = {"Linux": "Linux", "Windows": "Windows", "Darwin": "macOS"}.get(platform.system(), platform.system())
    return f"{system} {platform.machine()}"


def install_description() -> str:
    where = {APPIMAGE: "AppImage", FROZEN: "portable app", SOURCE: "running from source", DEB: "Debian package", INSTALLER: "Windows installer"}[install_kind()]
    return f"{APP_NAME} {APP_VERSION} \u00b7 {where} \u00b7 {system_description()}"
