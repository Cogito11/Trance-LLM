"""Home layout and selection. Safe to import before runtime paths are bound."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile

from .version import APPIMAGE, DEB, INSTALLER, SOURCE, install_kind

MARKER = Path("Settings/home.txt")
HOME_FORMAT = "TranceLLM home v1"

FOLDERS = {
    "Models": "Downloaded and trained models",
    "Configs": "Training configurations",
    "Datasets": "Training and validation text",
    "Chats": "History, attachments and comparisons",
    "Workspace": "Files for chat projects",
    "Presets": "Saved presets",
    "Training": "Run history, logs and snapshots",
    "Runtimes": "Downloaded inference engines",
    "Settings": "Preferences and app state",
}


def default_home() -> Path:
    kind = install_kind()
    if kind in (DEB, INSTALLER):
        from PySide6.QtCore import QStandardPaths
        docs = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
        base = Path(docs) if docs else Path.home()
    elif kind == APPIMAGE:
        base = Path(os.environ["APPIMAGE"]).resolve().parent
    elif kind == SOURCE:
        base = Path(__file__).resolve().parents[1]
    else:
        base = Path(sys.executable).resolve().parent
    return base / "TranceLLM"


def _key() -> str:
    # An update can rename the executable. Portable copies in different directories
    # should still make independent choices, even on the same computer.
    if install_kind() in (INSTALLER, DEB):
        return "homes/installed"
    anchor = os.path.normcase(str(default_home().parent))
    return "homes/" + hashlib.sha256(os.fsencode(anchor)).hexdigest()


def remembered_home() -> Path | None:
    from PySide6.QtCore import QSettings
    value = QSettings("Trance", "LLM").value(_key(), "")
    return Path(value) if value else None


def remember_home(path: Path):
    from PySide6.QtCore import QSettings
    settings = QSettings("Trance", "LLM")
    settings.setValue(_key(), str(path))
    settings.sync()
    if settings.status() != QSettings.Status.NoError:
        raise OSError("Could not save your home location. Check your user settings permissions.")


def is_home(path: Path) -> bool:
    marker = path / MARKER
    try:
        if not marker.is_file() or marker.stat().st_size > 128:
            return False
        return marker.read_text(encoding="utf-8").strip() == HOME_FORMAT
    except (OSError, UnicodeError):
        return False


def validate_home(path: Path, *, create=False, explicit=False):
    """Check the location without creating anything while navigating setup."""
    path = path.resolve()
    if not explicit and not is_home(path):
        if not create:
            raise ValueError("This folder is missing or is not a TranceLLM home. Choose another location.")
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise ValueError("This location is already in use. Choose an empty folder or an existing TranceLLM home.")
        if any(is_home(parent) for parent in path.parents):
            raise ValueError("Choose a location outside the existing TranceLLM home.")
    for name in FOLDERS:
        folder = path / name
        if folder.exists() and not folder.is_dir():
            raise ValueError(f"A file is blocking creation of {folder}.")
    return path


def prepare_home(path: Path, *, create=False, explicit=False):
    """Initialize a dedicated home, or verify and repair an already selected one."""
    path = validate_home(path, create=create, explicit=explicit)
    created = []
    try:
        for folder in (path, *(path / name for name in FOLDERS)):
            if not folder.exists():
                folder.mkdir(parents=True)
                created.append(folder)
            with tempfile.TemporaryFile(dir=folder):
                pass
        if not is_home(path):
            with (path / MARKER).open("x", encoding="utf-8") as marker:
                marker.write(HOME_FORMAT + "\n")
    except OSError:
        # A failed setup must be retryable. Only remove empty folders we created.
        for folder in reversed(created):
            try:
                folder.rmdir()
            except OSError:
                pass
        raise


def free_space(path: Path) -> str:
    try:
        while not path.exists() and path.parent != path:
            path = path.parent
        return f"{shutil.disk_usage(path).free / 1e9:,.1f} GB free"
    except OSError:
        return "Free space unavailable"


def folder_sizes(root: Path) -> dict[str, int | None]:
    """Logical bytes owned by the home. Never walk linked model caches."""
    result = {}
    for name in FOLDERS:
        pending = [root / name]
        size = 0
        try:
            while pending:
                directory = pending.pop()
                if directory.is_symlink() or (hasattr(directory, "is_junction") and directory.is_junction()):
                    continue
                with os.scandir(directory) as entries:
                    for entry in entries:
                        if entry.is_dir(follow_symlinks=False):
                            pending.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            size += entry.stat(follow_symlinks=False).st_size
            result[name] = size
        except OSError:
            result[name] = None
    return result


def backup_home(root: Path, destination: Path):
    """Create a separate, directly reopenable backup. Mark it complete last."""
    if destination.resolve().is_relative_to(root.resolve()):
        raise ValueError("Choose a backup location outside your home folder.")
    def skip(directory, names):
        if Path(directory) == root / "Settings":
            return {"studio.lock", MARKER.name, "update-pending.json"}
        return set()

    destination.mkdir()
    for name in FOLDERS:
        source = root / name
        if source.is_symlink() or (hasattr(source, "is_junction") and source.is_junction()):
            raise ValueError(f"Cannot back up a linked home folder: {source}")
        shutil.copytree(source, destination / name, symlinks=True, ignore=skip)
    shutil.copy2(root / MARKER, destination / MARKER)


def relocate_preferences(settings: dict, root: Path):
    """Rebase paths owned by a restored or moved home. Preserve external locations."""
    old = settings.get("home_dir")
    if not isinstance(old, str) or not Path(old).is_absolute() or Path(old) == root:
        return
    previous = Path(old)

    def rebase(value):
        if isinstance(value, str) and Path(value).is_relative_to(previous):
            return str(root / Path(value).relative_to(previous))
        return value

    for key in ("default_model", "download_dir", "llama_server_path", "dictation_model", "read_aloud_model",
                "whisper_model", "moonshine_model", "piper_model"):
        if key in settings:
            settings[key] = rebase(settings[key])
    for key in ("model_folders", "gguf_paths"):
        if isinstance(settings.get(key), list):
            settings[key] = [rebase(path) for path in settings[key]]
    if isinstance(settings.get("model_sampling"), dict):
        settings["model_sampling"] = {rebase(path): prefs for path, prefs in settings["model_sampling"].items()}
    for record in settings.get("downloads") or []:
        if isinstance(record, dict) and "root" in record:
            record["root"] = rebase(record["root"])
            record["paths"] = [rebase(path) for path in record.get("paths", [])]
    settings["home_dir"] = str(root)


def partial_downloads(root: Path, records: list[dict]) -> dict[str, set[Path]]:
    """Only unfinished GGUF downloads tracked inside this home's Models folder."""
    from . import huggingface as hub
    models = root / "Models"
    partials = {}
    for record in records:
        if record.get("kind") != "model" or record.get("state") not in ("paused", "failed"):
            continue
        try:
            if Path(record["root"]).resolve() != models: continue
            for item in record["files"] + record.get("companions", []):
                target = hub.destination(models, record["repo_id"], hub.RepoFile(item["path"], 0))
                part = target.with_name(target.name + ".part")
                if part.is_file() and part.resolve() == part:
                    partials.setdefault(record["id"], set()).add(part)
        except (KeyError, TypeError, AttributeError, OSError, ValueError, hub.HubError):
            continue
    return partials
