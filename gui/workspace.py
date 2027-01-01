"""A chat's workspace folder and the boundaries for its file tools. No Qt here.

It is a folder inside the home's Workspace folder, the chat's own unless the person picked another one there, or a
folder elsewhere on the computer that they chose. Every path a model names is relative to it. Absolute paths, "..", links, and names that Windows would
read as something else are refused here, whatever the model or the chat history says.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import unicodedata
import zipfile

from . import document_formats

MAX_READ_BYTES = 4 << 20            # maximum plain text file size
MAX_WRITE_BYTES = 256 * 1024        # maximum text supplied for a new file or document
MAX_EDITS = 32
MAX_FILES = 200                     # a chat's folder stops growing here
MAX_FOLDERS = 100
MAX_SEARCH_BYTES = 20 << 20         # how much one search reads before it gives up
MAX_SEARCH_MATCHES = 60
MAX_DEPTH = 6
MAX_COPY_BYTES = 100 << 20          # what a branched or duplicated chat takes with it
ATTACHMENTS = "attachments"         # where the person's attached files are copied; the model works on these copies like any file
MAX_PICTURE_BYTES = 20 << 20
PICTURE_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp")
# A folder the person chose elsewhere is often a project: bigger and deeper than one made here.
EXTERNAL_FILES, EXTERNAL_FOLDERS, EXTERNAL_DEPTH = 2_000, 500, 12
EXTERNAL_SKIPPED = ("node_modules", "__pycache__", "venv")       # left out of listings and searches of such a folder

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


def valid_name(name) -> bool:
    """Whether ``name`` can be a folder directly inside Workspace."""
    return (isinstance(name, str) and 0 < len(name) <= 120 and name not in (".", "..") and name == name.rstrip(" .")
            and not re.search(r"[\\/]", name) and not _UNUSABLE.search(name) and name.split(".")[0].casefold() not in _RESERVED)


def own_folder(chat: dict, name) -> bool:
    """Whether ``name`` is a folder made for this chat, going by the part of its id in the name."""
    return isinstance(name, str) and bool(re.fullmatch(r"[\w-]{1,80}", name)) and name.endswith("-" + _suffix(chat.get("id", "")))


def folder_for(chat: dict) -> str:
    """The chat's folder name inside Workspace. The one saved with the chat wins, so renaming the chat does not move its
    files. A saved name that is neither this chat's own folder nor one the person picked (``workspace_chosen``) is
    replaced, as is anything that is not a plain folder name (history is data from disk)."""
    name, chat_id = chat.get("workspace"), chat.get("id", "")
    if chat.get("workspace_chosen"):
        if valid_name(name): return name
        chat.pop("workspace_chosen")
    if not (isinstance(name, str) and re.fullmatch(r"[\w-]{1,80}", name) and name.endswith("-" + _suffix(chat_id))):
        name = chat["workspace"] = folder_name(chat.get("title", ""), chat_id)
    return name


def _same(one: Path, other: Path) -> bool:
    try: return os.path.samefile(one, other)
    except (OSError, ValueError): return False


def _within(path: Path, folder: Path) -> bool:
    """Whether ``path`` is ``folder`` or inside it, however either is spelled (``/users`` for ``/Users`` on macOS)."""
    return path.is_relative_to(folder) or any(_same(part, folder) for part in (path, *path.parents))


def folder_problem(path, protected=()) -> str:
    """Why a folder elsewhere on the computer cannot be a workspace, or "" when it can. ``protected`` are the app's own
    folders; nothing that holds them, or lies inside them, may be handed to a model."""
    if str(path).replace("/", "\\").startswith("\\\\"): return "Network and device paths cannot be used."
    try:
        real = Path(path).resolve(strict=True)
        if not Path(path).is_absolute() or not real.is_dir(): return "That is not a folder."
    except (OSError, RuntimeError, ValueError): return "That folder cannot be opened."
    if real.parent == real: return "A whole drive is too broad. Choose a folder."
    home = Path.home().resolve()
    if _within(home, real): return "Your home folder is too broad. Choose a folder inside it."
    if any(part.startswith(".") for part in real.parts[1:]): return "Hidden folders often hold keys and settings, so they cannot be used."
    for kept in protected:
        kept = Path(kept).resolve()
        if _within(real, kept) or _within(kept, real): return "That folder holds the app\u2019s own files. Choose another."
    if os.name == "nt":
        system = [os.environ.get(k) for k in ("SystemRoot", "ProgramFiles", "ProgramFiles(x86)", "ProgramData", "APPDATA", "LOCALAPPDATA")]
    else:
        system = ["/bin", "/boot", "/dev", "/etc", "/lib", "/proc", "/run", "/sbin", "/sys", "/usr", "/var", "/private",
                  "/System", "/Library", "/Applications", str(home / "Library")]
    # The temporary folder, removable drives and on some systems the home folder sit under one of these, and are
    # ordinary places for files. (A listed folder that is itself inside one of these stays refused.)
    allowed = [Path(tempfile.gettempdir()).resolve(), Path("/run/media"), home]
    for folder in filter(None, system):
        folder = Path(folder).resolve()
        if _within(folder, real) or (_within(real, folder) and not any(_within(real, ok) and not _within(folder, ok) for ok in allowed)):
            return "That folder belongs to the system or to installed programs."
    return ""


def create_workspace(base: Path, wanted: str) -> str:
    """Make a new, empty folder in Workspace named after ``wanted``; returns the name it got."""
    words = re.sub(r"[^\w-]+", "-", str(wanted or "")).strip("-_").lower()
    words = words.encode("utf-8")[:60].decode("utf-8", "ignore").strip("-_") or "workspace"
    if words.split(".")[0] in _RESERVED: words += "-folder"
    Path(base).mkdir(parents=True, exist_ok=True)
    for number in range(1, 1000):
        name = words if number == 1 else f"{words}-{number}"
        try: (Path(base) / name).mkdir()
        except FileExistsError: continue
        except OSError as error: raise WorkspaceError(f"Could not create the folder: {error.strerror or error}") from error
        return name
    raise WorkspaceError("There are too many folders with that name.")


def _walk(root: Path):
    """Every ordinary file under ``root`` as (path, stat), never following a link."""
    pending = [root]
    while pending:
        try:
            with os.scandir(pending.pop()) as found: entries = list(found)
        except OSError: continue
        for entry in entries:
            path = Path(entry.path)
            if _is_link(path): continue
            if entry.is_dir(follow_symlinks=False): pending.append(path)
            elif entry.is_file(follow_symlinks=False):
                try: yield path, entry.stat(follow_symlinks=False)
                except OSError: continue


def measure(folder: Path) -> tuple[int, int, float]:
    """(files, bytes, when the newest was written) of a workspace folder."""
    count, size, newest = 0, 0, 0.0
    for _path, info in _walk(Path(folder)):
        count += 1; size += info.st_size; newest = max(newest, info.st_mtime)
    return count, size, newest


def list_workspaces(base: Path) -> list[dict]:
    """The folders in Workspace, most recently written first."""
    out = []
    try:
        with os.scandir(base) as found: entries = list(found)
    except OSError: return []
    for entry in entries:
        path = Path(entry.path)
        if _is_link(path) or not entry.is_dir(follow_symlinks=False) or not valid_name(entry.name): continue
        count, size, newest = measure(path)
        out.append({"name": entry.name, "files": count, "bytes": size, "modified": newest})
    return sorted(out, key=lambda row: (-row["modified"], row["name"].casefold()))


def _remove_tree(folder: Path) -> None:
    with os.scandir(folder) as found: entries = list(found)
    for entry in entries:
        path = Path(entry.path)
        if _is_link(path):                      # remove the link itself, never what it points at
            try: path.unlink()
            except OSError: path.rmdir()
        elif entry.is_dir(follow_symlinks=False): _remove_tree(path)
        else:
            try: path.unlink()
            except PermissionError: os.chmod(path, stat.S_IWRITE | stat.S_IREAD); path.unlink()
    folder.rmdir()


def delete_workspace(base: Path, name: str) -> None:
    """Permanently delete one folder of Workspace and everything in it."""
    if not valid_name(name): raise WorkspaceError("That is not a workspace folder.")
    folder = Path(base) / name
    if _is_link(folder): raise WorkspaceError(f"{name} is a link, so it was left alone.")
    try:
        if folder.is_dir(): _remove_tree(folder)
    except OSError as error: raise WorkspaceError(f"Could not delete all of {name}: {error.strerror or error}") from error


def export_workspaces(base: Path, names: list[str], target: Path) -> int:
    """Write the chosen workspace folders into one zip file; returns how many files went in."""
    folders = [(name, Path(base) / name) for name in names if valid_name(name)]
    target, count = Path(target), 0
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as output:
            temporary = Path(output.name)
            excluded = {temporary.resolve(), target.resolve()}
            with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, strict_timestamps=False) as archive:
                for name, folder in folders:
                    if _is_link(folder): continue
                    for path, info in _walk(folder):
                        if info.st_nlink > 1 or path.resolve() in excluded: continue
                        archive.write(path, f"{name}/{path.relative_to(folder).as_posix()}")
                        count += 1
        temporary.replace(target)
        temporary = None
    except (OSError, ValueError) as error:
        raise WorkspaceError(f"Could not export: {getattr(error, 'strerror', None) or error}") from error
    finally:
        if temporary is not None: temporary.unlink(missing_ok=True)
    return count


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


def _listed(folder: Path, name: str) -> bool:
    """Whether ``folder`` holds an entry really called ``name`` (case and accent encoding aside)."""
    wanted = unicodedata.normalize("NFC", name).casefold()
    with os.scandir(folder) as found:
        return any(unicodedata.normalize("NFC", entry.name).casefold() == wanted for entry in found)


def _parts(relative, depth: int = MAX_DEPTH) -> list[str]:
    if not isinstance(relative, str) or not relative.strip():
        raise WorkspaceError("Give a file path, such as notes.md or site/index.html.")
    text = relative.strip().replace("\\", "/")
    if text.startswith(("/", "~")) or re.match(r"^[A-Za-z]:", text):
        raise WorkspaceError("Use a path inside the workspace, such as notes.md. Absolute paths are not allowed.")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if not parts: raise WorkspaceError("Give a file name.")
    if len(parts) > depth: raise WorkspaceError(f"Use at most {depth - 1} folders in a path.")
    for part in parts:
        if part == "..": raise WorkspaceError("Paths cannot leave the workspace ('..' is not allowed).")
        if _UNUSABLE.search(part) or part != part.rstrip(" ."):
            raise WorkspaceError(f"{part!r} is not a usable file name.")
        if part.split(".")[0].rstrip().casefold() in _RESERVED:
            raise WorkspaceError(f"'{part}' is a reserved name on Windows. Choose another.")
        if len(part.encode("utf-8")) > 120: raise WorkspaceError("That file name is too long.")
    return parts


def safe_name(name: str) -> str:
    """A file name for an attached file: the person's own name, changed only where the workspace would refuse it."""
    name = _UNUSABLE.sub("_", str(name or "").replace("\\", "/").rsplit("/", 1)[-1]).strip().strip(".").strip() or "file"
    stem, dot, suffix = name.rpartition(".")
    if not dot: stem, suffix = name, ""
    if stem.split(".")[0].rstrip().casefold() in _RESERVED: stem = f"{stem}_"
    suffix = suffix.encode("utf-8")[:20].decode("utf-8", "ignore")
    stem = stem.encode("utf-8")[:90].decode("utf-8", "ignore").rstrip(" .") or "file"
    return f"{stem}.{suffix}" if suffix else stem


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

    preview: str | None = None
    edits: tuple[tuple[str, str], ...] = ()
    source_stamp: tuple | None = None

    @property
    def before_text(self) -> str:
        return "" if self.before is None else self.before.decode("utf-8-sig").replace("\r\n", "\n")

    @property
    def after_text(self) -> str:
        if self.preview is not None: return self.preview
        return self.after.decode("utf-8-sig").replace("\r\n", "\n")


@dataclass
class Inventory:
    files: list[tuple[str, int]] = field(default_factory=list)
    folders: list[str] = field(default_factory=list)
    populated: set[str] = field(default_factory=set)
    skipped: int = 0
    more_files: bool = False
    more_folders: bool = False


class Workspace:
    external = False

    def __init__(self, base: Path, name: str):
        if not valid_name(name): raise WorkspaceError("This chat has no usable workspace folder.")
        # The person may keep Workspace itself on another drive through a link; nothing below it may be a link.
        self.root = Path(base).resolve() / name
        self.name = name

    @classmethod
    def at(cls, folder) -> "Workspace":
        """A folder elsewhere that the person chose (check it with `folder_problem` first). Hidden files and folders in it
        stay out of reach, and it is never created, renamed or deleted here."""
        self = cls.__new__(cls)
        self.external = True
        self.root = Path(folder).resolve()
        self.name = self.root.name
        return self

    @property
    def max_files(self) -> int:
        return EXTERNAL_FILES if self.external else MAX_FILES

    def check_root(self):
        if _is_link(self.root) or self.root.resolve() != self.root:
            raise WorkspaceError("This chat's workspace folder is a link, so it cannot be used.")
        if self.external and not self.root.is_dir():
            raise WorkspaceError("The chosen workspace folder is no longer there.")
        if self.root.exists() and not self.root.is_dir():
            raise WorkspaceError(f"'{self.root.name}' is a file, not a folder.")

    def _locate(self, relative) -> tuple[Path, str]:
        parts = _parts(relative, EXTERNAL_DEPTH if self.external else MAX_DEPTH)
        if self.external:
            if any(part.startswith(".") for part in parts): raise WorkspaceError("Hidden files and folders cannot be used in this workspace.")
            if not self.root.is_dir(): raise WorkspaceError("The chosen workspace folder is no longer there.")
        current = self.root
        try:
            if _is_link(current): raise WorkspaceError("This chat's workspace folder is a link, so it cannot be used.")
            for part in parts:
                if current.exists() and not current.is_dir():
                    raise WorkspaceError(f"'{current.name}' is a file, not a folder.")
                current = current / part
                if _is_link(current): raise WorkspaceError("Links cannot be opened from the workspace.")
                # Windows short names ("ATTACH~1") and characters macOS ignores are second spellings of a real name,
                # which would slip past the rules about names. Only a name as the folder lists it is accepted.
                if ("~" in part or not part.isascii()) and os.path.lexists(current) and not _listed(current.parent, part):
                    raise WorkspaceError(f"Use '{part}' exactly as list_files shows it.")
            if not current.resolve().is_relative_to(self.root):
                raise WorkspaceError("Paths cannot leave the workspace.")
        except (OSError, RuntimeError) as error:
            raise WorkspaceError(f"That path cannot be used: {getattr(error, 'strerror', None) or error}") from error
        return current, "/".join(parts)

    def _locate_new_file(self, relative) -> tuple[Path, str]:
        """Where a new or renamed file may go."""
        path, shown = self._locate(relative)
        if shown.rstrip().casefold() == ATTACHMENTS:           # a file of this name would stop anything else being attached
            raise WorkspaceError(f"'{ATTACHMENTS}' is the folder attached files are copied into. Give a file name inside it, or another name.")
        return path, shown

    def add_attachment(self, name: str, data: bytes) -> str:
        """Keep a copy of a file the person attached; returns its path. An identical copy already there is used again,
        and a different file of the same name is left alone."""
        wanted = safe_name(name)
        stem, dot, suffix = wanted.rpartition(".")
        if not dot: stem, suffix = wanted, ""
        for number in range(1, 1000):
            candidate = wanted if number == 1 else f"{stem}-{number}{dot}{suffix}"
            path, shown = self._locate(f"{ATTACHMENTS}/{candidate}")
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                self._locate(shown)
                try:
                    with path.open("xb") as target: target.write(data)
                    return shown
                except FileExistsError:
                    info = os.lstat(path)
                    if stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size == len(data) and path.read_bytes() == data:
                        return shown
            except OSError as error:
                raise WorkspaceError(f"Could not save '{candidate}': {error.strerror or error}") from error
        raise WorkspaceError(f"There are too many files named like '{wanted}'.")

    def presented_file(self, relative):
        """Return display metadata for an existing ordinary file, never its contents."""
        path, shown = self._locate(relative)
        try: info = os.lstat(path)
        except OSError: raise WorkspaceError(f"'{shown}' is no longer available in this workspace.") from None
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise WorkspaceError(f"'{shown}' must be a regular, unlinked file.")
        return path, dict(path=shown, size=info.st_size, modified=info.st_mtime_ns,
                          device=info.st_dev, inode=info.st_ino)

    def has_file(self, relative) -> bool:
        """Whether ``relative`` is an ordinary file the workspace tools could be pointed at."""
        try:
            info = os.lstat(self._locate(relative)[0])
        except (OSError, WorkspaceError): return False
        return stat.S_ISREG(info.st_mode) and info.st_nlink == 1

    def picture(self, relative) -> tuple[Path, str]:
        """The file behind a picture the model asked to see, checked like any other read."""
        path, shown = self._locate(relative)
        try: info = os.lstat(path)
        except OSError: raise WorkspaceError(f"There is no file named '{shown}' in the workspace.") from None
        if not stat.S_ISREG(info.st_mode): raise WorkspaceError(f"'{shown}' is not a file.")
        if info.st_nlink > 1: raise WorkspaceError("Linked files cannot be opened from the workspace.")
        if info.st_size > MAX_PICTURE_BYTES: raise WorkspaceError(f"'{shown}' is larger than {MAX_PICTURE_BYTES >> 20} MB.")
        return path, shown

    def _read_bytes(self, path: Path, shown: str, *, binary=False, limit=None) -> bytes:
        if limit is None: limit = MAX_READ_BYTES
        try:
            info = os.lstat(path)
            if not stat.S_ISREG(info.st_mode): raise WorkspaceError(f"'{shown}' is not a file.")
            if info.st_nlink > 1: raise WorkspaceError("Linked files cannot be opened from the workspace.")
            if info.st_size > limit: raise WorkspaceError(f"'{shown}' is larger than {limit >> 20} MB.")
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
            with os.fdopen(os.open(path, flags), "rb") as source:
                data = source.read(limit + 1)
        except FileNotFoundError:
            raise WorkspaceError(f"There is no file named '{shown}' in the workspace.") from None
        except OSError as error:
            raise WorkspaceError(f"Could not read '{shown}': {error.strerror or error}") from error
        if len(data) > limit: raise WorkspaceError(f"'{shown}' is larger than {limit >> 20} MB.")
        if binary: return data
        if b"\0" in data: raise WorkspaceError(f"'{shown}' is not a text file.")
        try: data.decode("utf-8-sig")
        except UnicodeDecodeError: raise WorkspaceError(f"'{shown}' is not UTF-8 text.") from None
        return data

    def scope(self, relative):
        self.check_root()
        if relative in ("", ".", "./"): return self.root, ""
        path, shown = self._locate(relative)
        if self.external and any(part in EXTERNAL_SKIPPED for part in shown.split("/")):
            raise WorkspaceError("That folder is excluded from file listings and search.")
        if not path.exists(): raise WorkspaceError(f"'{shown}' does not exist.")
        return path, shown

    def inventory(self, folder="", depth=None, extensions=(), file_offset=0):
        """A deterministic window of files. Skip earlier entries before fetching sizes."""
        base, shown = self.scope(folder)
        if shown and not base.is_dir(): raise WorkspaceError(f"'{shown}' is not a folder.")
        prefix = shown + "/" if shown else ""
        maximum = EXTERNAL_DEPTH if self.external else MAX_DEPTH
        stop = min(maximum, prefix.count("/") + depth) if depth else maximum
        result = Inventory()
        pending = deque([(base, prefix)])
        while pending:
            directory, prefix = pending.popleft()
            try:
                with os.scandir(directory) as found: entries = sorted(found, key=lambda e: (e.name.casefold(), e.name))
            except FileNotFoundError: continue
            except OSError as error: raise WorkspaceError(f"Could not list the workspace: {error.strerror or error}") from error
            for entry in entries:
                if _is_link(Path(entry.path)): continue
                if self.external and entry.name.startswith("."): continue
                if entry.is_dir(follow_symlinks=False):
                    if self.external and entry.name in EXTERNAL_SKIPPED: continue
                    if len(result.folders) >= (EXTERNAL_FOLDERS if self.external else MAX_FOLDERS):
                        result.more_folders = True
                        continue
                    result.folders.append(prefix + entry.name)
                    if prefix.count("/") < stop - 1: pending.append((Path(entry.path), f"{prefix}{entry.name}/"))
                elif entry.is_file(follow_symlinks=False):
                    if extensions and not entry.name.casefold().endswith(extensions): continue
                    if result.skipped < file_offset:
                        result.skipped += 1
                    elif len(result.files) >= self.max_files:
                        result.more_files = True
                        return result
                    else:
                        result.files.append((prefix + entry.name, entry.stat(follow_symlinks=False).st_size))
                else: continue
                if prefix: result.populated.add(prefix[:-1])
        return result

    def scan(self) -> tuple[list[tuple[str, int]], list[str], bool]:
        listing = self.inventory()
        return listing.files, listing.folders, listing.more_files or listing.more_folders

    def list_files(self) -> tuple[list[tuple[str, int]], bool]:
        files, _folders, truncated = self.scan()
        return files, truncated

    def read(self, relative, *, csv_sheet=None, page=None, slide=None, sheet=None) -> str:
        path, shown = self._locate(relative)
        for selection, suffix in ((page, ".pdf"), (slide, ".pptx"), (sheet, ".xlsx")):
            if selection is not None and path.suffix.lower() != suffix:
                raise WorkspaceError(f"That document selector requires a {suffix} file.")
        if document_formats.supported(shown):
            data = self._read_bytes(path, shown, binary=True, limit=document_formats.MAX_BYTES)
            try: return document_formats.extract(shown, data, csv_sheet=csv_sheet, page=page, slide=slide, sheet=sheet)
            except ValueError as error: raise WorkspaceError(f"Cannot read '{shown}': {error}") from error
        return self._read_bytes(path, shown).decode("utf-8-sig").replace("\r\n", "\n")

    @staticmethod
    def _encode(text: str) -> bytes:
        try: data = text.encode("utf-8")
        except UnicodeEncodeError: raise WorkspaceError("The content is not valid text.") from None
        if b"\0" in data: raise WorkspaceError("Only text files can be written.")
        if len(data) > MAX_WRITE_BYTES: raise WorkspaceError(f"The file would be larger than {MAX_WRITE_BYTES >> 10} KB.")
        return data

    def _new_file(self, relative, content) -> str:
        if not isinstance(content, str): raise WorkspaceError("'content' must be text.")
        path, shown = self._locate_new_file(relative)
        if path.exists():
            raise WorkspaceError(f"'{shown}' already exists. Choose another name.")
        if not self.external and len(self.list_files()[0]) >= MAX_FILES:
            raise WorkspaceError(f"This workspace already holds {MAX_FILES} files.")
        return shown

    def plan_create(self, relative, content) -> Change:
        shown = self._new_file(relative, content)
        if document_formats.supported(shown):
            raise WorkspaceError("Use create_document for PDF and Office formats.")
        return Change("create", shown, None, self._encode(content))

    def plan_document(self, relative, content) -> Change:
        from .document_writer import create
        shown = self._new_file(relative, content)
        self._encode(content)
        try: data = create(shown, content)
        except ValueError as error: raise WorkspaceError(str(error)) from error
        if len(data) > document_formats.MAX_BYTES: raise WorkspaceError("The document exceeds 20 MB.")
        return Change("create", shown, None, data, preview=content)

    def plan_edit(self, relative, old_text, new_text) -> Change:
        return self.plan_edits(relative, [{"old_text": old_text, "new_text": new_text}])

    def plan_edits(self, relative, edits) -> Change:
        """Resolve every substitution against the same snapshot, then commit as a single file."""
        if not isinstance(edits, list) or not 1 <= len(edits) <= MAX_EDITS:
            raise WorkspaceError(f"Give 'edits' as a list of 1 to {MAX_EDITS} replacements.")
        path, shown = self._locate(relative)
        if document_formats.supported(shown):
            raise WorkspaceError("Use create_document to save a revised copy under a new name.")
        before = self._read_bytes(path, shown)
        text = before.decode("utf-8-sig")
        plain = text.replace("\r\n", "\n")
        spans = []
        for i, pair in enumerate(edits, 1):
            if (not isinstance(pair, dict) or set(pair) != {"old_text", "new_text"}
                    or not all(isinstance(v, str) for v in pair.values()) or not pair["old_text"]):
                raise WorkspaceError(f"Edit {i}: give nonempty 'old_text' and a string 'new_text'.")
            old, new = (pair[k].replace("\r\n", "\n") for k in ("old_text", "new_text"))
            start = plain.find(old)
            if start < 0:
                raise WorkspaceError(f"Edit {i}: 'old_text' was not found in '{shown}'. Copy it from the original file.")
            if plain.find(old, start + 1) >= 0:
                count = plain.count(old)
                times = f"{count} times" if count > 1 else "in overlapping positions"
                raise WorkspaceError(f"Edit {i}: 'old_text' appears {times} in '{shown}'. Include more surrounding text.")
            if old == new: raise WorkspaceError(f"Edit {i}: 'new_text' is the same as 'old_text', so nothing would change.")
            spans.append((start, start + len(old), i, old, new))
        spans.sort()
        pieces, cursor = [], 0
        if "\r\n" in text:
            offsets = iter(re.finditer("\r\n", text))
            following = next(offsets, None)
            skipped = 0

            def original(pos):
                nonlocal following, skipped
                while following and following.start() < pos + skipped:
                    skipped += 1
                    following = next(offsets, None)
                return pos + skipped
        else:
            def original(pos): return pos

        newline = "\r\n" if "\r\n" in text else "\n"
        for start, end, i, old, new in spans:
            if start < cursor: raise WorkspaceError(f"Edit {i} overlaps another edit. Combine those changes into one.")
            pieces.extend((text[original(cursor):original(start)], new.replace("\n", newline)))
            cursor = end
        pieces.append(text[original(cursor):])
        after = self._encode("".join(pieces))
        if before.startswith(b"\xef\xbb\xbf"): after = b"\xef\xbb\xbf" + after
        if after == before: raise WorkspaceError("The replacements cancel each other out.")
        return Change("edit", shown, before, after, edits=tuple((old, new) for _, _, _, old, new in spans))

    def plan_folder(self, relative) -> Change:
        path, shown = self._locate(relative)
        if os.path.lexists(path): raise WorkspaceError(f"'{shown}' already exists.")
        if not self.external and len(self.scan()[1]) + len(shown.split("/")) > MAX_FOLDERS:
            raise WorkspaceError(f"This workspace already holds {MAX_FOLDERS} folders.")
        return Change("folder", shown, None, b"")

    def plan_rename(self, relative, new_relative) -> Change:
        """Rename or move one file within the workspace, never onto another."""
        source, shown = self._locate(relative)
        target, new_shown = self._locate_new_file(new_relative)
        try: info = os.lstat(source)
        except OSError: raise WorkspaceError(f"There is no file named '{shown}' in the workspace.") from None
        if not stat.S_ISREG(info.st_mode): raise WorkspaceError(f"'{shown}' is not a file. Only files can be renamed.")
        if info.st_nlink > 1: raise WorkspaceError("Linked files cannot be renamed.")
        if shown == new_shown: raise WorkspaceError("The new name is the same as the old one.")
        # "Notes.md" to "notes.md" finds itself already there on Windows and macOS; that is a rename, not an overwrite.
        same = shown.casefold() == new_shown.casefold() and target.exists() and os.path.samefile(source, target)
        if os.path.lexists(target) and not same: raise WorkspaceError(f"'{new_shown}' already exists. Choose another name.")
        stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        return Change("rename", shown, None, b"", new_shown, source_stamp=stamp)

    def apply(self, change: Change) -> None:
        """Make an approved change. Everything is checked again: time has passed since it was planned."""
        path, shown = self._locate(change.path)
        try:
            if change.kind == "folder":
                self.plan_folder(change.path)
                path.mkdir(parents=True)
                return
            if change.kind == "rename":
                current = self.plan_rename(change.path, change.new_path)
                if current.source_stamp != change.source_stamp:
                    raise WorkspaceError(f"'{shown}' changed while the rename was waiting, so it was left alone.")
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
