"""One chat's folder inside the home's Workspace folder: the only files a model can reach. No Qt here.

Every path a model names is relative to that folder. Absolute paths, "..", links, and names that Windows would
read as something else are refused here, whatever the model or the chat history says.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile

MAX_READ_BYTES = 1 << 20            # the largest file a model (or a utility) can open
MAX_WRITE_BYTES = 256 * 1024        # the largest file a model can create or leave behind
MAX_FILES = 200                     # a chat's folder stops growing here
MAX_FOLDERS = 100
MAX_SEARCH_BYTES = 20 << 20         # how much one search reads before it gives up
MAX_SEARCH_MATCHES = 60
MAX_DEPTH = 6
MAX_COPY_BYTES = 100 << 20          # what a branched or duplicated chat takes with it

_RESERVED = {"con", "prn", "aux", "nul", "conin$", "conout$", *(f"{port}{n}" for port in ("com", "lpt") for n in "0123456789\u00b9\u00b2\u00b3")}
# Not allowed in a name: what Windows refuses, control characters, and the marks that reorder text on screen (which
# would let the name in the approval popup read differently from the file that gets written).
_UNUSABLE = re.compile(r'[<>:"|?*\x00-\x1f\x7f-\x9f\u061c\u200e\u200f\u2028\u2029\u202a-\u202e\u2066-\u2069\ud800-\udfff]')


class WorkspaceError(ValueError):
    """Why a file request was refused, in words the model can act on."""


def folder_name(title: str, chat_id: str) -> str:
    """A readable folder name that stays unique to one chat: words from its title and part of its id."""
    words = re.sub(r"[^\w]+", "-", str(title or "")).strip("-_").lower()
    if words in ("", "new-conversation", "temporary-chat"): words = "chat"
    return f"{words.encode('utf-8')[:40].decode('utf-8', 'ignore').strip('-_') or 'chat'}-{_suffix(chat_id)}"


def _suffix(chat_id: str) -> str:
    text = str(chat_id)
    return text[:8] if re.fullmatch(r"[0-9a-f]{8,}", text) else hashlib.sha256(text.encode()).hexdigest()[:8]


def folder_for(chat: dict) -> str:
    """The chat's folder name. The one saved with the chat wins, so renaming the chat does not move its files; a saved
    name that is not a plain folder belonging to this chat is replaced (history is data from disk)."""
    name, chat_id = chat.get("workspace"), chat.get("id", "")
    if not (isinstance(name, str) and re.fullmatch(r"[\w-]{1,80}", name) and name.endswith("-" + _suffix(chat_id))):
        name = chat["workspace"] = folder_name(chat.get("title", ""), chat_id)
    return name


def rename_folder(base: Path, chat: dict, title: str) -> None:
    """Rename a chat's folder to match a new title, keeping the part that identifies the chat.

    Call this while ``chat`` still has its old title. A folder that does not exist yet just gets the new name. If the
    folder cannot be renamed (open in another program, say) this raises and the chat keeps the old folder name.
    """
    old, new = folder_for(chat), folder_name(title, chat.get("id", ""))
    if old == new: return
    source, target = Path(base) / old, Path(base) / new
    if source.is_dir() and not _is_link(source):
        if os.path.lexists(target): raise WorkspaceError(f"A folder named {new} already exists.")
        try: os.rename(source, target)
        except OSError as error: raise WorkspaceError(f"Could not rename the folder: {error.strerror or error}") from error
    chat["workspace"] = new


def _parts(relative) -> list[str]:
    if not isinstance(relative, str) or not relative.strip():
        raise WorkspaceError("Give a file path, such as notes.md or site/index.html.")
    text = relative.strip().replace("\\", "/")
    if text.startswith(("/", "~")) or re.match(r"^[A-Za-z]:", text):
        raise WorkspaceError("Use a path inside the workspace, such as notes.md. Absolute paths are not allowed.")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if not parts: raise WorkspaceError("Give a file name.")
    if len(parts) > MAX_DEPTH: raise WorkspaceError(f"Use at most {MAX_DEPTH - 1} folders in a path.")
    for part in parts:
        if part == "..": raise WorkspaceError("Paths cannot leave the workspace ('..' is not allowed).")
        if _UNUSABLE.search(part) or part != part.rstrip(" ."):
            raise WorkspaceError(f"{part!r} is not a usable file name.")
        if part.split(".")[0].rstrip().casefold() in _RESERVED:
            raise WorkspaceError(f"'{part}' is a reserved name on Windows. Choose another.")
        if len(part.encode("utf-8")) > 120: raise WorkspaceError("That file name is too long.")
    return parts


def _is_link(path: Path) -> bool:
    return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())


@dataclass(frozen=True)
class Change:
    """A change that has been checked but not made: what the person is asked to approve."""
    kind: str                   # "create", "edit", "folder" or "rename"
    path: str                   # relative, with forward slashes
    before: bytes | None
    after: bytes
    new_path: str = ""          # where "rename" puts the file

    @property
    def before_text(self) -> str:
        return "" if self.before is None else self.before.decode("utf-8-sig").replace("\r\n", "\n")

    @property
    def after_text(self) -> str:
        return self.after.decode("utf-8-sig").replace("\r\n", "\n")


class Workspace:
    def __init__(self, base: Path, name: str):
        if not re.fullmatch(r"[\w-]{1,80}", name or ""): raise WorkspaceError("This chat has no usable workspace folder.")
        # The person may keep Workspace itself on another drive through a link; nothing below it may be a link.
        self.root = Path(base).resolve() / name
        self.name = name

    def _locate(self, relative) -> tuple[Path, str]:
        parts = _parts(relative)
        current = self.root
        try:
            if _is_link(current): raise WorkspaceError("This chat's workspace folder is a link, so it cannot be used.")
            for part in parts:
                if current.exists() and not current.is_dir():
                    raise WorkspaceError(f"'{current.name}' is a file, not a folder.")
                current = current / part
                if _is_link(current): raise WorkspaceError("Links cannot be opened from the workspace.")
            if not current.resolve().is_relative_to(self.root):
                raise WorkspaceError("Paths cannot leave the workspace.")
        except (OSError, RuntimeError) as error:
            raise WorkspaceError(f"That path cannot be used: {getattr(error, 'strerror', None) or error}") from error
        return current, "/".join(parts)

    def _read_bytes(self, path: Path, shown: str) -> bytes:
        try:
            info = os.lstat(path)
            if not stat.S_ISREG(info.st_mode): raise WorkspaceError(f"'{shown}' is not a file.")
            if info.st_nlink > 1: raise WorkspaceError("Linked files cannot be opened from the workspace.")
            if info.st_size > MAX_READ_BYTES: raise WorkspaceError(f"'{shown}' is larger than {MAX_READ_BYTES >> 20} MB.")
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
            with os.fdopen(os.open(path, flags), "rb") as source:
                data = source.read(MAX_READ_BYTES + 1)
        except FileNotFoundError:
            raise WorkspaceError(f"There is no file named '{shown}' in the workspace.") from None
        except OSError as error:
            raise WorkspaceError(f"Could not read '{shown}': {error.strerror or error}") from error
        if len(data) > MAX_READ_BYTES: raise WorkspaceError(f"'{shown}' is larger than {MAX_READ_BYTES >> 20} MB.")
        if b"\0" in data: raise WorkspaceError(f"'{shown}' is not a text file.")
        try: data.decode("utf-8-sig")
        except UnicodeDecodeError: raise WorkspaceError(f"'{shown}' is not UTF-8 text.") from None
        return data

    def scan(self) -> tuple[list[tuple[str, int]], list[str], bool]:
        """(files as (relative path, bytes), folders, whether there was more than the limit of either). Links are left out."""
        if _is_link(self.root): raise WorkspaceError("This chat's workspace folder is a link, so it cannot be used.")
        files, folders, truncated, pending = [], [], False, [(self.root, "")]
        while pending:
            directory, prefix = pending.pop(0)
            try:
                with os.scandir(directory) as found: entries = sorted(found, key=lambda e: e.name.casefold())
            except FileNotFoundError: continue
            except OSError as error: raise WorkspaceError(f"Could not list the workspace: {error.strerror or error}") from error
            for entry in entries:
                if _is_link(Path(entry.path)): continue
                if entry.is_dir(follow_symlinks=False):
                    if len(folders) >= MAX_FOLDERS: truncated = True; continue
                    folders.append(prefix + entry.name)
                    if prefix.count("/") < MAX_DEPTH - 1: pending.append((Path(entry.path), f"{prefix}{entry.name}/"))
                elif entry.is_file(follow_symlinks=False):
                    if len(files) >= MAX_FILES: truncated = True; continue
                    files.append((prefix + entry.name, entry.stat(follow_symlinks=False).st_size))
        return files, folders, truncated

    def list_files(self) -> tuple[list[tuple[str, int]], bool]:
        files, _folders, truncated = self.scan()
        return files, truncated

    def search(self, query, case_sensitive: bool = False) -> tuple[list[str], bool]:
        """Lines and file names that contain ``query`` as plain text, and whether the search stopped early.
        Files that cannot be read as text (binary, too large, linked) are passed over."""
        if not isinstance(query, str) or not query.strip(): raise WorkspaceError("Give the 'query' to search for.")
        fold = (lambda text: text) if case_sensitive is True else str.casefold
        needle, found, read = fold(query), [], 0
        files, truncated = self.list_files()
        for relative, size in files:
            if needle in fold(relative): found.append(f"{relative} (file name)")
            if size <= MAX_READ_BYTES:
                read += size
                if read > MAX_SEARCH_BYTES: return found[:MAX_SEARCH_MATCHES], True
                try: text = self._read_bytes(self.root / relative, relative).decode("utf-8-sig")
                except WorkspaceError: continue
                for number, line in enumerate(text.split("\n"), 1):
                    at = fold(line).find(needle)
                    if at < 0: continue
                    start = max(0, at - 80)
                    found.append(f"{relative}:{number}: {'\u2026' if start else ''}{line[start:start + 200].rstrip()}")
                    if len(found) > MAX_SEARCH_MATCHES: break
            if len(found) > MAX_SEARCH_MATCHES: return found[:MAX_SEARCH_MATCHES], True
        return found, truncated

    def read(self, relative) -> str:
        path, shown = self._locate(relative)
        return self._read_bytes(path, shown).decode("utf-8-sig").replace("\r\n", "\n")

    @staticmethod
    def _encode(text: str) -> bytes:
        try: data = text.encode("utf-8")
        except UnicodeEncodeError: raise WorkspaceError("The content is not valid text.") from None
        if b"\0" in data: raise WorkspaceError("Only text files can be written.")
        if len(data) > MAX_WRITE_BYTES: raise WorkspaceError(f"The file would be larger than {MAX_WRITE_BYTES >> 10} KB.")
        return data

    def plan_create(self, relative, content) -> Change:
        if not isinstance(content, str): raise WorkspaceError("'content' must be text.")
        path, shown = self._locate(relative)
        if path.exists():
            raise WorkspaceError(f"'{shown}' already exists. Change it with edit_file, or choose another name.")
        if len(self.list_files()[0]) >= MAX_FILES:
            raise WorkspaceError(f"This workspace already holds {MAX_FILES} files.")
        return Change("create", shown, None, self._encode(content))

    def plan_edit(self, relative, old_text, new_text) -> Change:
        if not isinstance(old_text, str) or not isinstance(new_text, str) or not old_text:
            raise WorkspaceError("Give 'old_text' (copied exactly from the file) and 'new_text'.")
        path, shown = self._locate(relative)
        before = self._read_bytes(path, shown)
        text = before.decode("utf-8-sig")
        newline = "\r\n" if "\r\n" in text else "\n"
        plain, old, new = (value.replace("\r\n", "\n") for value in (text, old_text, new_text))
        count = plain.count(old)
        if count == 0: raise WorkspaceError(f"'old_text' was not found in '{shown}'. Read the file and copy the text exactly.")
        if count > 1: raise WorkspaceError(f"'old_text' appears {count} times in '{shown}'. Include more surrounding lines so it appears once.")
        if old == new: raise WorkspaceError("'new_text' is the same as 'old_text'; nothing would change.")
        after = self._encode(plain.replace(old, new, 1).replace("\n", newline))
        if before.startswith(b"\xef\xbb\xbf"): after = b"\xef\xbb\xbf" + after
        return Change("edit", shown, before, after)

    def plan_folder(self, relative) -> Change:
        path, shown = self._locate(relative)
        if os.path.lexists(path): raise WorkspaceError(f"'{shown}' already exists.")
        if len(self.scan()[1]) + len(shown.split("/")) > MAX_FOLDERS:
            raise WorkspaceError(f"This workspace already holds {MAX_FOLDERS} folders.")
        return Change("folder", shown, None, b"")

    def plan_rename(self, relative, new_relative) -> Change:
        """Rename or move one file within the workspace, never onto another."""
        source, shown = self._locate(relative)
        target, new_shown = self._locate(new_relative)
        try: info = os.lstat(source)
        except OSError: raise WorkspaceError(f"There is no file named '{shown}' in the workspace.") from None
        if not stat.S_ISREG(info.st_mode): raise WorkspaceError(f"'{shown}' is not a file. Only files can be renamed.")
        if info.st_nlink > 1: raise WorkspaceError("Linked files cannot be renamed.")
        if shown == new_shown: raise WorkspaceError("The new name is the same as the old one.")
        # "Notes.md" to "notes.md" finds itself already there on Windows and macOS; that is a rename, not an overwrite.
        same = shown.casefold() == new_shown.casefold() and target.exists() and os.path.samefile(source, target)
        if os.path.lexists(target) and not same: raise WorkspaceError(f"'{new_shown}' already exists. Choose another name.")
        return Change("rename", shown, None, b"", new_shown)

    def apply(self, change: Change) -> None:
        """Make an approved change. Everything is checked again: time has passed since it was planned."""
        path, shown = self._locate(change.path)
        try:
            if change.kind == "folder":
                self.plan_folder(change.path)
                path.mkdir(parents=True)
                return
            if change.kind == "rename":
                self.plan_rename(change.path, change.new_path)          # still a file, and nothing has taken the new name
                target = self._locate(change.new_path)[0]
                target.parent.mkdir(parents=True, exist_ok=True)
                self._locate(change.new_path)
                os.rename(path, target)
                return
            if change.kind == "create":
                path.parent.mkdir(parents=True, exist_ok=True)
                self._locate(change.path)
                try:
                    with path.open("xb") as target: target.write(change.after)
                except FileExistsError:
                    raise WorkspaceError(f"'{shown}' was created by something else in the meantime, so it was left alone.") from None
                return
            if self._read_bytes(path, shown) != change.before:
                raise WorkspaceError(f"'{shown}' changed while the edit was waiting, so it was left alone. Read it again.")
            mode = stat.S_IMODE(os.lstat(path).st_mode)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as target:
                temporary = Path(target.name)
                target.write(change.after)
            try:
                os.chmod(temporary, mode)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        except OSError as error:
            raise WorkspaceError(f"Could not write '{shown}': {error.strerror or error}") from error

    def copy_to(self, other: "Workspace") -> None:
        """Give a branched or duplicated chat its own copy of these files."""
        files, folders, truncated = self.scan()
        if not files and not folders: return
        if truncated or sum(size for _, size in files) > MAX_COPY_BYTES:
            raise WorkspaceError("The workspace is too large to copy.")
        for relative in folders: (other.root / relative).mkdir(parents=True, exist_ok=True)
        for relative, _size in files:
            source, target = self.root / relative, other.root / relative
            if os.lstat(source).st_nlink > 1: continue             # a hard link reads as refused here, so it must not turn into a plain copy
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target, follow_symlinks=False)
