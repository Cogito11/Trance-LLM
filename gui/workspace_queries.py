"""Bounded, resumable workspace reads and literal searches. Runs in the tool worker."""
from __future__ import annotations

from . import document_formats
from .utilities import ToolError
from .workspace import (EXTERNAL_DEPTH, MAX_READ_BYTES, MAX_SEARCH_BYTES, MAX_SEARCH_MATCHES,
                        WorkspaceError)

READ_CHARS = 12_000
RESULT_CHARS = 16_000
MAX_CONTEXT = 3
MAX_LIMIT = 100
_BODY = RESULT_CHARS - 400


def integer(args, key, default, low=0, high=MAX_READ_BYTES + 1):
    value = args.get(key, default)
    if type(value) is not int or not low <= value <= high:
        raise ToolError(f"Give '{key}' as a whole number from {low} to {high}.")
    return value


def _extensions(args):
    values = args.get("extensions", [])
    if (not isinstance(values, list) or len(values) > 24 or
            any(not isinstance(v, str) or not v.strip().lstrip(".") or len(v) > 32 or
                any(c in v for c in "*/\\") for v in values)):
        raise ToolError('Use an array of up to 24 file extensions, e.g. ["py", "md"].')
    return tuple("." + v.strip().lstrip(".").casefold() for v in values)


def listing(workspace, args):
    depth = integer(args, "depth", EXTERNAL_DEPTH, 1, EXTERNAL_DEPTH)
    offset = integer(args, "offset", 0)
    limit = integer(args, "limit", MAX_LIMIT, 1, MAX_LIMIT)
    extensions = _extensions(args)
    folder = args.get("path", "")
    inventory = workspace.inventory(folder, depth, extensions, file_offset=offset)
    rows = [f"{path} ({size:,} bytes)" for path, size in inventory.files]
    if not extensions and not inventory.more_files:
        for name in inventory.folders:
            if name not in inventory.populated:
                suffix = "" if "depth" in args or inventory.more_folders else " (empty folder)"
                rows.append(f"{name}/{suffix}")
    # Folders follow the last file. An offset may already include some of them.
    rows = rows[offset - inventory.skipped:]
    shown, used = [], 0
    for line in rows[:limit]:
        if used + len(line) + 1 > _BODY: break
        shown.append(line)
        used += len(line) + 1
    end = offset + len(shown)
    if not shown:
        shown.append("No entries in this range." if folder or offset or extensions else "The workspace is empty.")
    if len(shown) < len(rows) or inventory.more_files: shown.append(f"[More entries. Repeat with offset={end}]")
    if inventory.more_folders: shown.append("[Scan limit reached. Narrow the folder or extensions.]")
    return "\n".join(shown)


def read_range(workspace, path, args):
    start = integer(args, "start_line", 1, 1)
    end = integer(args, "end_line", MAX_READ_BYTES + 1, start)
    column = integer(args, "start_column", 1, 1)
    budget = integer(args, "max_chars", READ_CHARS, 1, READ_CHARS)
    selectors = {k: integer(args, k, 1, 1, document_formats.MAX_PARTS) for k in ("page", "slide") if k in args}
    if "sheet" in args:
        sheet = args["sheet"]
        if not isinstance(sheet, str) or not sheet.strip(): raise ToolError("Give a worksheet name.")
        selectors["sheet"] = sheet
    if len(selectors) > 1: raise ToolError("Choose just one page, slide or sheet.")
    text = workspace.read(path, **selectors)
    total = text.count("\n") + 1
    if start > total: raise ToolError(f"The file has only {total} lines.")
    end = min(total, end)
    pos = 0
    for _ in range(start - 1): pos = text.index("\n", pos) + 1
    first_end = text.find("\n", pos)
    length = (first_end if first_end >= 0 else len(text)) - pos
    if column > max(1, length): raise ToolError(f"Line {start} has only {length} characters.")
    pos += column - 1
    # Prefer complete lines. A single long line continues at its exact next character.
    lines = text[pos:pos + budget + 1].split("\n", end - start + 1)
    lines = lines[:end - start + 1]
    if len("\n".join(lines)) > budget:
        if len(lines) == 1:
            return lines[0][:budget] + f"\n[Continue with start_line={start} and start_column={column + budget}]"
        lines.pop()
    last = start + len(lines) - 1
    body = "\n".join(lines)
    if last < end:
        body += f"\n[Lines {start}-{last} of {total}. Read again with start_line={last + 1} and start_column=1.]"
    return body or ("(Empty line.)" if text else "(The file is empty.)")


def _snippet(line, at=0):
    start = max(0, at - 80)
    return ("…" if start else "") + line[start:start + 200] + ("…" if start + 200 < len(line) else "")


def _hits(text, path, fold, needle, context):
    # Do not materialize every line of a multi-megabyte file unless context was requested.
    lines = text.split("\n") if context else None
    start = 0
    number = 0
    while start <= len(text):
        end = text.find("\n", start)
        if end < 0: end = len(text)
        line = text[start:end]
        number += 1
        start = end + 1
        value = fold(line)
        at = value.find(needle)
        if at < 0: continue
        prefix = f"{path}:{number}" if path else f"Line {number}"
        count = value.count(needle)
        # Lazily format only hits that fit the requested page.
        yield count, prefix, number, line, at, lines


def search(opener, args, can_read):
    query = args.get("query")
    if not isinstance(query, str) or not query.strip() or len(query) > 500 or "\n" in query or "\r" in query:
        raise ToolError("Give a single line of literal search text in 'query' (1–500 characters).")
    unknown = set(args) - {"text", "path", "query", "case_sensitive", "names_only", "extensions",
                           "context_lines", "limit", "offset", "file_offset"}
    if unknown: raise ToolError("Unsupported search option. Use 'path' for a file or folder, or 'text' for supplied text.")
    if "text" in args and "path" in args: raise ToolError("Use either text or path, never both.")
    for key in ("case_sensitive", "names_only"):
        if key in args and type(args[key]) is not bool: raise ToolError(f"Use true or false for '{key}'.")
    names_only = args.get("names_only", False)
    if names_only and args.get("context_lines"): raise ToolError("Omit context_lines when searching names only.")
    fold = (lambda value: value) if args.get("case_sensitive") else str.casefold
    needle = fold(query)
    offset = integer(args, "offset", 0, high=MAX_SEARCH_BYTES * 2)
    limit = integer(args, "limit", MAX_SEARCH_MATCHES, 1, MAX_SEARCH_MATCHES)
    context = integer(args, "context_lines", 0, 0, MAX_CONTEXT)
    file_offset = integer(args, "file_offset", 0)
    extensions = _extensions(args)
    truncated = False
    next_file = None
    inline = "text" in args
    if inline:
        if extensions or file_offset or names_only: raise ToolError("File filters cannot be used with supplied text.")
        text = args["text"]
        if not isinstance(text, str) or len(text) > 500_000: raise ToolError("Supply up to 500,000 characters of text.")
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        files, single = [("", 0)], True
    else:
        if context and not can_read: raise ToolError("Turn on Read files for surrounding lines, or omit context_lines.")
        ws = opener()
        if "path" in args and not args["path"]: raise ToolError("Give a file or folder path, or omit path for the workspace.")
        target, shown = ws.scope(args.get("path", ""))
        single = bool(shown and not target.is_dir())
        if single:
            if extensions or file_offset: raise ToolError("Use file filters only for a folder or the workspace.")
            files = [(shown, 0)]
        else:
            batch = ws.inventory(shown, extensions=extensions, file_offset=file_offset)
            files, truncated = batch.files, batch.more_folders
            if batch.more_files: next_file = file_offset + len(files)

    page, size = [], 0
    occurrences = rows = skipped = scanned = 0

    def append(line):
        nonlocal size
        if size + len(line) + 1 <= _BODY:
            page.append(line)
            size += len(line) + 1
        else:
            # No later, shorter row may jump ahead of the continuation offset.
            size = _BODY

    for index, (path, length) in enumerate(files, file_offset):
        if not names_only and not single and length <= (document_formats.MAX_BYTES if document_formats.supported(path) else MAX_READ_BYTES):
            if scanned + length > MAX_SEARCH_BYTES:
                next_file = index
                break
            scanned += length
        if (not single or names_only) and needle in fold(path):
            occurrences += fold(path).count(needle)
            rows += 1
            if offset < rows and len(page) < limit: append(f"{path} (file name)")
        if names_only: continue
        if not inline:
            try: text = ws.read(path)
            except WorkspaceError:
                if single: raise
                skipped += 1
                continue
        for count, prefix, number, line, at, lines in _hits(text, path, fold, needle, context):
            occurrences += count
            rows += 1
            if rows <= offset or len(page) >= limit or size >= _BODY: continue
            hit = f"{prefix}: {_snippet(line, at)}"
            if lines is not None:
                hit = "\n".join(hit if j == number else f"  {j} | {_snippet(lines[j-1])}"
                                for j in range(max(1, number-context), min(len(lines), number+context)+1))
            append(hit)
    if occurrences:
        title = f"{occurrences} match{'es' if occurrences != 1 else ''} in {rows} result{'s' if rows != 1 else ''}."
        if offset >= rows: title += " No results at this offset."
    else:
        title = "No matches in the scanned files." if truncated or skipped or next_file is not None else "No matches."
    if file_offset or next_file is not None: title += " Counts cover this scan batch."
    if offset + len(page) < rows:
        page.append(f"[More results. Repeat with offset={offset + len(page)}]")
    elif next_file is not None:
        page.append(f"[Scan incomplete. Repeat with file_offset={next_file} and offset=0.]")
    if skipped: page.append(f"[Skipped {skipped} unreadable, binary or oversized file(s).]")
    if truncated: page.append("[Scan limit reached. Narrow the folder or extensions.]")
    return "\n".join([title, *page])
