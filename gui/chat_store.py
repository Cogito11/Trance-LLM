"""One JSON document per conversation. Directory membership comes from disk.

The sidebar index stores order, expansion state, folder identities and rebuildable chat summaries.
All file names are single path components. User data never supplies a full path.
"""
from __future__ import annotations

from contextlib import ExitStack
import json
import os
from pathlib import Path

from . import chat_order, media
from .storage import atomic_json, read_json
from .workspace import safe_name, valid_name

_RESERVED = {"media", "comparisons"}
_INDEX = ".sidebar.json"
_LEGACY = {"chats.json", "folders.json"}
_RESERVED_FILES = _LEGACY | {"settings.json"}


def _link(path):
    return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())


def _valid_folder(name, root):
    return (valid_name(name) and not name.startswith(".") and len(name.encode()) <= 240
            and not (root and name.casefold() in _RESERVED))


def _valid_message(m):
    return (isinstance(m, dict) and m.get("role") in ("user", "assistant")
            and isinstance(m.get("content", ""), str)
            and all(m.get(k) is None or (isinstance(m[k], list) and all(isinstance(v, dict) for v in m[k]))
                    for k in ("files", "images", "tools", "activity"))
            and all(type(r.get("at", 0)) is int for r in m.get("tools") or []))


def _valid_versions(message):
    others = message.get("alternatives", [])
    index = message.get("version_index", 0)
    return (isinstance(others, list) and type(index) is int and 0 <= index <= len(others)
            and (not others or message["role"] == "assistant")
            and all(_valid_message(v) and v["role"] == "assistant"
                    and "alternatives" not in v and "version_index" not in v for v in others))


def _valid_chat(chat):
    return (isinstance(chat, dict) and isinstance(chat.get("id"), str) and bool(chat["id"])
            and all(isinstance(chat.get(k, ""), str) for k in ("title", "workspace", "workspace_path"))
            and isinstance(chat.get("messages"), list)
            and all(_valid_message(m) and _valid_versions(m) for m in chat["messages"]))


def _signature(stat):
    return [stat.st_size, stat.st_mtime_ns, stat.st_ino]


def _summary(chat, stat):
    files = set()
    for message in chat["messages"]:
        files.update(media.message_files(message))
    return dict(signature=_signature(stat), files=sorted(files),
                header={k: chat[k] for k in ("id", "title", "workspace", "workspace_path") if k in chat},
                interrupted=any(m.get("status") == "generating" for m in chat["messages"]))


def _cached_header(record, entry):
    if not isinstance(record, dict) or record.get("interrupted") is not False:
        return None
    header, files = record.get("header"), record.get("files")
    if (not isinstance(header, dict) or not header.get("id")
            or not header.keys() <= {"id", "title", "workspace", "workspace_path"}
            or not all(isinstance(v, str) for v in header.values())
            or not isinstance(files, list) or not all(isinstance(v, str) for v in files)):
        return None
    if record.get("signature") == _signature(entry.stat(follow_symlinks=False)):
        return header.copy()
    return None


def _filename(chat):
    title = str(chat.get("title") or "Conversation").replace("/", "-").replace("\\", "-")
    name = safe_name((title.strip(" .") or "Conversation") + ".json")
    if not valid_name(name) or name.casefold() in _RESERVED_FILES:
        name = "Chat - " + name
    return name


def _available(directory, name, current=None):
    """Keep titles readable, adding a number only for collisions."""
    path = directory / name
    n = 2
    while path != current and os.path.lexists(path):
        path = directory / f"{Path(name).stem} ({n}){Path(name).suffix}"
        n += 1
    return path


class ChatStore:
    def __init__(self, root: Path):
        self.root = root
        self.paths = {}
        self.dirs = {"": root}
        self.problems = []
        self._titles = {}
        self.summaries = {}
        self.index_dirty = False

    def _check(self, path):
        if not path.is_relative_to(self.root):
            raise ValueError("Invalid chat location.")
        while True:
            if _link(path):
                raise ValueError(f"Chat storage cannot use a link: {path}")
            if path == self.root:
                break
            path = path.parent

    def _read(self, path, default):
        try:
            self._check(path)
            return read_json(path, default)
        except (OSError, ValueError, RecursionError) as exc:
            self.problems.append(f"{path.name}: {exc}")
            return default

    def read_chat(self, key, path):
        """Read a snapshot without changing any store state. Also used by the search worker."""
        self._check(path)
        try:
            with path.open(encoding="utf-8") as source:
                chat = json.load(source)
        except RecursionError as exc:
            raise ValueError(f"Invalid chat: {path.name}") from exc
        if not _valid_chat(chat) or (key is not None and key != chat["id"]):
            raise ValueError(f"Invalid or replaced chat: {path.name}")
        chat.pop("pinned", None)
        return chat

    def hydrate(self, chat):
        if "messages" in chat:
            return
        key = chat["id"]
        path = self.paths[key]
        full = self.read_chat(key, path)
        stat = path.stat()
        if _signature(stat) != self.summaries[key]["signature"]:
            self.summaries[key] = _summary(full, stat)
            self._titles[key] = full.get("title")
            self.index_dirty = True
        chat_order.place(full, chat.get("sidebar_folder", ""))
        chat.clear()
        chat.update(full)

    def load(self, *, lazy=False):
        """With lazy loading, only interrupted chats need their messages for startup recovery."""
        self.summaries.clear()
        self.index_dirty = False
        self.paths.clear()
        self._titles.clear()
        self.dirs = {"": self.root}
        self.problems.clear()
        if _link(self.root):
            self.problems.append("The Chats directory cannot be a link.")
            return [], []
        if not self.root.exists():
            return [], []
        index = self._read(self.root / _INDEX, {})
        if not isinstance(index, dict):
            index = {}
        catalog = index.get("catalog", {})
        if not isinstance(catalog, dict):
            catalog = {}
        order = index.get("order", [])
        order = [key for key in order if isinstance(key, str)] if isinstance(order, list) else []
        saved = index.get("folders", [])
        records = {f["path"]: f for f in saved if isinstance(f, dict) and isinstance(f.get("path"), str)} if isinstance(saved, list) else {}
        chats, folders = [], []

        def scan(parent):
            directory = self.dirs[parent]
            try:
                with os.scandir(directory) as listing:
                    entries = sorted(listing, key=lambda entry: entry.name.casefold())
            except OSError as exc:
                self.problems.append(str(exc))
                return
            for entry in entries:
                if entry.name.startswith(".") or _link(entry):
                    continue
                path = directory / entry.name
                if entry.is_dir(follow_symlinks=False):
                    if not _valid_folder(path.name, not parent):
                        continue
                    folder = chat_order.new_folder(path.name, parent)
                    record = records.get(path.relative_to(self.root).as_posix(), {})
                    key = record.get("id")
                    if isinstance(key, str) and key and key not in self.dirs:
                        folder.update(id=key, open=record.get("open") is not False)
                    folders.append(folder)
                    self.dirs[folder["id"]] = path
                    scan(folder["id"])
                elif path.suffix.lower() == ".json" and entry.is_file(follow_symlinks=False):
                    if not parent and path.name.casefold() in _RESERVED_FILES:
                        continue
                    record = catalog.get(path.relative_to(self.root).as_posix())
                    try:
                        chat = _cached_header(record, entry) if lazy else None
                        if chat is None:
                            chat = self.read_chat(None, path)
                            if not chat["messages"]:
                                continue
                            record = _summary(chat, entry.stat(follow_symlinks=False))
                            self.index_dirty = True
                            if lazy and not record["interrupted"]:
                                chat = record["header"].copy()
                    except (OSError, ValueError) as exc:
                        self.problems.append(f"{path.name}: {exc}")
                        continue
                    if chat["id"] in self.paths:
                        self.problems.append(f"Skipped invalid or duplicate chat: {path.name}")
                        continue
                    self.summaries[chat["id"]] = record
                    chat_order.place(chat, parent)
                    chats.append(chat)
                    self.paths[chat["id"]] = path
                    self._titles[chat["id"]] = chat.get("title")
        scan("")
        ranks = {key: n for n, key in enumerate(order)}
        chats.sort(key=lambda c: ranks.get(c["id"], len(ranks)))
        ranks = {path: n for n, path in enumerate(records)}
        folders.sort(key=lambda f: ranks.get(self.dirs[f["id"]].relative_to(self.root).as_posix(), len(ranks)))
        if (self.root / "chats.json").exists() or (self.root / "folders.json").exists():
            self._migrate(chats, folders)
        return chats, folders

    def _migrate(self, chats, folders):
        """Import the flat layout once. Keep the originals until every file and the index are durable."""
        history, groups = self.root / "chats.json", self.root / "folders.json"
        previous_errors = len(self.problems)
        old, saved = self._read(history, []), self._read(groups, [])
        if not isinstance(old, list) or not isinstance(saved, list) or len(self.problems) != previous_errors:
            self.problems.append("Could not import the old history. The originals are unchanged.")
            return
        imported, added = [], []
        try:
            with ExitStack() as undo:
                for item in saved:
                    if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"]:
                        continue
                    key = item["id"]
                    if key in self.dirs:
                        continue
                    name = str(item.get("name") or "Folder")
                    if not _valid_folder(name, True):
                        name = safe_name(name)
                        if not _valid_folder(name, True):
                            name = "Folder"
                    path = _available(self.root, name)
                    path.mkdir()
                    undo.callback(path.rmdir)
                    added.append(dict(id=key, name=path.name, open=item.get("open") is not False, parent=""))
                    self.dirs[key] = path
                    undo.callback(self.dirs.pop, key)
                for chat in old:
                    if not _valid_chat(chat):
                        self.problems.append("An invalid chat was skipped. The original history is in chats.json.bak.")
                        continue
                    if not chat["messages"] or chat["id"] in self.paths:
                        continue
                    chat.pop("pinned", None)
                    key = chat["id"]
                    parent = chat.get("sidebar_folder")
                    if not isinstance(parent, str) or parent not in self.dirs:
                        chat_order.place(chat, "")
                    self._write(chat)
                    undo.callback(self.paths[key].unlink)
                    undo.callback(self.paths.pop, key)
                    undo.callback(self._titles.pop, key)
                    undo.callback(self.summaries.pop, key)
                    imported.append(chat)
                for source in (history, groups):
                    if source.exists():
                        archive = _available(self.root, source.name + ".bak")
                        source.rename(archive)
                        undo.callback(archive.rename, source)
                self.save_order(chats + imported, folders + added)
                undo.pop_all()
            chats.extend(imported)
            folders.extend(added)
        except (OSError, ValueError) as exc:
            self.problems.append(f"History import incomplete: {exc}")

    def save_order(self, chats, folders, dirs=None, paths=None):
        self._check(self.root)
        if dirs is None:
            dirs = self.dirs
        rows = [dict(id=f["id"], open=f["open"], path=dirs[f["id"]].relative_to(self.root).as_posix()) for f in folders]
        paths = self.paths if paths is None else paths
        order = [c["id"] for c in chats]
        catalog = {paths[key].relative_to(self.root).as_posix(): self.summaries[key]
                   for key in order if key in paths and key in self.summaries}
        atomic_json(self.root / _INDEX, dict(order=order, folders=rows, catalog=catalog))
        self.index_dirty = False

    def _check_unchanged(self, key, path):
        self._check(path)
        if not path.is_file():
            raise OSError(f"Chat moved outside the app. Reopen to refresh: {path}")
        if _signature(path.stat()) != self.summaries[key]["signature"]:
            raise OSError(f"Chat changed outside the app. Reopen to refresh: {path}")

    def _write(self, chat):
        if "messages" not in chat:
            raise ValueError("Open the conversation before saving it.")
        key = chat["id"]
        old = self.paths.get(key)
        directory = self.dirs[chat.get("sidebar_folder", "")]
        self._check(directory)
        if old:
            self._check_unchanged(key, old)
        if old and self._titles[key] == chat.get("title"):
            path = old
        else:
            path = _available(directory, _filename(chat), old)
        data = dict(chat)
        data.pop("sidebar_folder", None)
        atomic_json(path, data)
        if old and path != old:
            try:
                old.unlink()
            except OSError:
                path.unlink()
                raise
        self.paths[key], self._titles[key] = path, chat.get("title")
        self.summaries[key] = _summary(chat, path.stat())
        self.index_dirty = True

    def save(self, chat, chats, folders):
        key = chat["id"]
        new = key not in self.paths
        self._write(chat)
        if new:
            try:
                self.save_order(chats, folders)
            except (OSError, ValueError):
                self.paths.pop(key).unlink()
                self._titles.pop(key)
                self.summaries.pop(key, None)
                raise

    def delete(self, key, chats, folders):
        path = self.paths.get(key)
        if path:
            self._check_unchanged(key, path)
            # Stage deletion beside the file so a failed index write can be undone.
            staged = _available(path.parent, ".chat.deleting")
            path.rename(staged)
            try:
                self.save_order(chats, folders)
                staged.unlink()
            except (OSError, ValueError):
                staged.rename(path)
                raise
            del self.paths[key], self._titles[key]
            self.summaries.pop(key, None)

    def organise(self, chats, folders):
        """Apply one sidebar operation. Reverse physical moves if any step fails."""
        by_id = {f["id"]: f for f in folders}
        dirs = {"": self.root}
        seen = set()
        def locate(key):
            if key not in dirs:
                folder = by_id[key]
                name, parent = folder["name"], folder.get("parent", "")
                if not _valid_folder(name, not parent):
                    raise ValueError("Choose a valid folder name. Media and comparisons are reserved at the top level.")
                token = parent, name.casefold()
                if token in seen:
                    raise ValueError(f"A folder called {name} already exists here.")
                seen.add(token)
                dirs[key] = locate(parent) / name
            return dirs[key]
        for key in by_id:
            locate(key)

        self._check(self.root)
        self.root.mkdir(parents=True, exist_ok=True)
        paths = self.paths.copy()
        with ExitStack() as undo:
            def move(old, new):
                self._check(old)
                self._check(new)
                if os.path.lexists(new) and not (old == new and old.name != new.name):
                    raise ValueError(f"{new.name} already exists here.")
                old.rename(new)
                undo.callback(new.rename, old)

            for key, directory in dirs.items():
                if not key:
                    continue
                old = self.dirs.get(key)
                if old is None:
                    self._check(directory)
                    directory.mkdir()
                    undo.callback(directory.rmdir)
                elif old != directory or old.name != directory.name:
                    parent = by_id[key].get("parent", "")
                    # Renaming or reparenting a directory carries its whole subtree.
                    if old.parent != self.dirs[parent] or old.name != directory.name:
                        move(old, directory)
            for chat in chats:
                key = chat["id"]
                if key not in paths:
                    continue
                old = paths[key]
                folder = chat.get("sidebar_folder", "")
                directory = dirs[folder]
                if old.parent != self.dirs.get(folder):
                    name = _filename(chat) if old.name.casefold() in _RESERVED_FILES else old.name
                    paths[key] = _available(directory, name)
                    move(old, paths[key])
                elif str(directory) != str(old.parent):
                    paths[key] = directory / old.name
            for key in self.dirs.keys() - dirs.keys():
                old = self.dirs[key]
                self._check(old)
                old.rmdir()  # never recursively delete unknown files
                undo.callback(old.mkdir)
            self.save_order(chats, folders, dirs, paths)
            undo.pop_all()
        self.paths, self.dirs = paths, dirs
