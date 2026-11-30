"""What is running: the version, and how it was installed.

The version has one source, ``APP_VERSION`` in ``gui/__init__.py`` (the build scripts read it too). How the app was
installed matters for updating it later: an AppImage is one file that can be replaced in place, a frozen build or a
source checkout cannot be updated that way.
"""
from __future__ import annotations

import os
import platform
import sys
from pathlib import Path

from . import APP_NAME, APP_VERSION

APPIMAGE, FROZEN, SOURCE = "appimage", "frozen", "source"


def install_kind() -> str:
    if os.environ.get("APPIMAGE"): return APPIMAGE
    return FROZEN if getattr(sys, "frozen", False) else SOURCE


def appimage_path() -> Path | None:
    """The AppImage file that is running, or None. This is the file an in-place update would replace."""
    path = os.environ.get("APPIMAGE")
    return Path(path) if path else None


def can_update_in_place() -> bool:
    """Whether the running copy is a single file that could be swapped for a newer one: an AppImage in a writable folder."""
    path = appimage_path()
    return bool(path and path.is_file() and os.access(path.parent, os.W_OK))


def install_format() -> str:
    """How the running copy was packaged, in the words the About block shows."""
    return {APPIMAGE: "AppImage", FROZEN: "Packaged app", SOURCE: "Source"}[install_kind()]


def system_description() -> str:
    """The operating system and CPU architecture, for example ``Linux x86_64``."""
    system = {"Linux": "Linux", "Windows": "Windows", "Darwin": "macOS"}.get(platform.system(), platform.system())
    return f"{system} {platform.machine()}"


def install_description() -> str:
    kind = install_kind()
    where = {APPIMAGE: "AppImage", FROZEN: "packaged app", SOURCE: "running from source"}[kind]
    return f"{APP_NAME} {APP_VERSION} \u00b7 {where} \u00b7 {system_description()}"
