"""Workspace deliverables. Chat history stores references, never the file contents."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile

from .workspace import WorkspaceError


def presented_files(message):
    """Deduplicate repeated presentations and ignore malformed saved metadata."""
    files = {}
    for record in message.get("tools") or []:
        if record.get("name") != "present_files" or record.get("status") != "ok": continue
        entries = record.get("presented")
        if not isinstance(entries, list): continue
        for item in entries[:20]:
            if (isinstance(item, dict) and isinstance(item.get("path"), str)
                    and 0 < len(item["path"]) <= 4096
                    and all(type(item.get(k)) is int for k in ("device", "inode", "size", "modified"))
                    and 0 <= item["size"] < 2**63):
                files[item["path"]] = item
    return list(files.values())


def checked_file(workspace, item):
    path, current = workspace.presented_file(item["path"])
    if current != item:
        raise WorkspaceError(f"'{path.name}' has changed since it was presented. Ask to present the current file again.")
    return path


def save_files(opener, entries, destination, multiple):
    """Check again after the picker. Bulk saves never overwrite another file."""
    workspace = opener()
    paths = [(checked_file(workspace, item), item) for item in entries]
    for path, item in paths:
        if not multiple and destination.exists() and destination.samefile(path):
            raise WorkspaceError("Choose a different destination from the original file.")
        with path.open("rb") as source:
            stat = os.fstat(source.fileno())
            if stat.st_nlink != 1 or (stat.st_dev, stat.st_ino) != (item["device"], item["inode"]):
                raise WorkspaceError("The workspace file changed. Present it again.")
            if multiple:
                for n in range(1, 10001):
                    target = destination / (path.name if n == 1 else f"{path.stem} ({n}){path.suffix}")
                    try:
                        output = target.open("xb")
                        break
                    except FileExistsError: continue
                else: raise WorkspaceError(f"Too many copies of {path.name}.")
            else:
                output = tempfile.NamedTemporaryFile(dir=destination.parent, delete=False)
                target = Path(output.name)
            try:
                with output:
                    shutil.copyfileobj(source, output)
                checked_file(workspace, item)
                if not multiple: os.replace(target, destination)
            except Exception:
                target.unlink(missing_ok=True)
                raise
    return f"Saved {len(paths)} files to {destination}" if multiple else f"Saved {destination.name}"
