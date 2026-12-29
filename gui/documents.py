"""Files attached to a message: reading them, and what the model is told about them. No Qt here.

A message of yours may carry ``"files": [{"file": "3fa9.txt", "name": "data.csv", "chars": 1234, "bytes": 1300,
"path": "attachments/data.csv"}]``. ``file`` names the app's own copy in ``<state>/media/`` (what the chat history
relies on); ``path`` is the copy in the chat's workspace, which the workspace tools can open, and may be missing.
"""
from __future__ import annotations

import codecs
from pathlib import Path
import re

from .workspace import MAX_READ_BYTES
from . import document_formats

MAX_DOCUMENT_BYTES = MAX_READ_BYTES      # anything attached can also be opened by read_file
MAX_DOCUMENTS = 10                       # at most this many files on one message
CHARS_PER_TOKEN = 3                      # on the low side, as code and tables take more tokens than prose
FILE_SHARE = 0.3                         # of the context window: the largest file that is put into the prompt
TOTAL_SHARE = 0.4                        # of the context window: all the files put into one prompt, newest first

# The language a code fence is labelled with, where it is not the extension itself.
_LANGUAGES = {"py": "python", "js": "javascript", "ts": "typescript", "md": "markdown", "rb": "ruby", "rs": "rust",
              "sh": "bash", "yml": "yaml", "h": "c", "hpp": "cpp", "cc": "cpp", "kt": "kotlin", "cs": "csharp", "txt": ""}


def decode(data: bytes) -> str | None:
    """The text in ``data``, or None when it is not a text file. UTF-8, UTF-16 with its mark, else Windows-1252."""
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        try: text = data.decode("utf-16")
        except UnicodeDecodeError: return None
    else:
        if b"\0" in data or data.startswith(b"%PDF-"): return None
        for encoding in ("utf-8-sig", "cp1252"):
            try: text = data.decode(encoding); break
            except UnicodeDecodeError: continue
        else: return None
    controls = len(re.findall(r"[\x00-\x08\x0b\x0e-\x1a\x1c-\x1f]", text))
    return None if controls > len(text) // 100 else text


def load_document(source: str) -> dict:
    """Keep original PDF/Office bytes alongside their extracted text. Normalize plain files to UTF-8."""
    path = Path(source)
    name = path.name
    rich = document_formats.supported(name)
    limit = document_formats.MAX_BYTES if rich else MAX_DOCUMENT_BYTES
    try:
        if not path.is_file(): raise ValueError(f"{name} is not a file.")
        with path.open("rb") as handle: data = handle.read(limit + 1)
    except OSError as error: raise ValueError(f"Could not read {name}: {error.strerror or error}") from error
    too_large = f"{name} is larger than {limit >> 20} MB."
    if len(data) > limit: raise ValueError(too_large)
    if rich:
        try: text = document_formats.extract(name, data)
        except ValueError as error: raise ValueError(f"{name}: {error}") from error
        return {"data": data, "name": name, "chars": len(text), "text": text, "extension": path.suffix.lower()[1:]}
    if data.startswith(b"%PDF-"): raise ValueError(f"Save {name} with a .pdf extension first.")
    text = decode(data)
    if text is None: raise ValueError(f"{name} is not a text file.")
    try: utf8 = data if data.decode("utf-8-sig") == text else text.encode("utf-8")
    except UnicodeError: utf8 = text.encode("utf-8", "replace")
    if len(utf8) > MAX_DOCUMENT_BYTES: raise ValueError(too_large)
    return {"data": utf8, "name": name, "chars": len(text)}


def budget(window: int) -> tuple[int, int]:
    """(largest single file, all files together) that go into a prompt, in characters, for a context window in tokens."""
    return int(window * FILE_SHARE) * CHARS_PER_TOKEN, int(window * TOTAL_SHARE) * CHARS_PER_TOKEN


def tokens(chars: int) -> str:
    """"~900 tokens", "~12k tokens": roughly how much of the window a file would take."""
    count = max(1, chars // 4)
    return f"~{count:,} tokens" if count < 10_000 else f"~{round(count / 1000):,}k tokens"


def _fenced(name: str, text: str) -> str:
    fence = "`" * max(3, 1 + max((len(run) for run in re.findall("`+", text)), default=0))
    suffix = Path(name).suffix.lower().lstrip(".")
    language = _LANGUAGES.get(suffix, suffix if re.fullmatch(r"[a-z0-9+#-]{1,12}", suffix) else "")
    return f"{fence}{language}\n{text.rstrip(chr(10))}\n{fence}"


def _shown(name) -> str:
    """A file name as it may appear in a note: one line."""
    return " ".join(str(name).split()) or "file"


def _note(entry: dict, text: str | None, path: str, can_read: bool) -> str:
    name, size = _shown(entry.get("name")), f"{entry.get('chars', 0):,} characters"
    if text is not None:
        # The workspace copy can be edited, so say which version these words are.
        saved = f"; a copy is saved in the workspace as {path}, and this is the text as it was attached" if path else ""
        return f"[Attached file: {name}, {size}{saved}]\n{_fenced(name, text)}"
    if not path:
        return f"[Attached file: {name}, {size}. Its contents are not included here, and there is no copy in the workspace to open.]"
    if can_read:
        return (f"[Attached file: {name}, {size}. Its contents are not included here. It is saved in the workspace as {path}: "
                "open it with read_file before answering questions about it.]")
    return (f"[Attached file: {name}, {size}. Its contents are not included here. It is saved in the workspace as {path}, "
            "but reading files is turned off, so you cannot see it. If you need it, ask the user to turn on Read files in the Tools tab.]")


def expand(prompt: list[dict], read, *, inline: bool, window: int, can_read: bool, present, pictures_can_be_read: bool = False):
    """Turn the ``files`` (and saved picture paths) on a prompt's turns into words in front of what was typed.

    ``read(entry)`` gives a file's text, or None when it is gone. ``present(path)`` says whether the workspace copy is
    there. Newer files are included first, so a long chat cannot fill the window with old ones. Returns
    ``(prompt, unseen)``: ``unseen`` names files of the last turn the model can neither see nor open.
    """
    per_file, total = budget(window)
    included: dict[tuple[int, int], str] = {}
    if inline:
        used = 0
        for t in range(len(prompt) - 1, -1, -1):
            for n, entry in enumerate(prompt[t].get("files") or []):
                if entry.get("chars", 0) > per_file or used + entry.get("chars", 0) > total: continue
                text = read(entry)
                if text is None or len(text) > per_file or used + len(text) > total: continue
                included[t, n] = text; used += len(text)
    out, unseen = [], []
    for t, turn in enumerate(prompt):
        files, pictures = turn.get("files") or [], turn.get("picture_paths") or []
        turn = {k: v for k, v in turn.items() if k not in ("files", "picture_paths")}
        notes = []
        for n, entry in enumerate(files):
            text = included.get((t, n))
            path = entry.get("path", "")
            if path and not present(path): path = ""
            if text is None and not path and read(entry) is None:
                notes.append(f"[Attached file: {_shown(entry.get('name'))} (no longer available)]"); continue
            notes.append(_note(entry, text, path, can_read))
            if t == len(prompt) - 1 and text is None and not (path and can_read): unseen.append(_shown(entry.get("name")))
        if pictures_can_be_read and can_read:
            saved = [path for path in pictures if present(path)]
            if saved: notes.append(f"[Attached pictures are also saved in the workspace: {', '.join(saved)}]")
        if notes: turn["content"] = "\n\n".join([*notes, *([turn["content"]] if turn.get("content") else [])])
        out.append(turn)
    return out, unseen
