"""Read-only presentations of recorded tool calls for the Qt transcript.

Never resolve a path, rerun a tool or render returned text as rich text.
"""
from __future__ import annotations

import difflib
import html
import json
import re

from .highlight import highlight_html
from .markdown import tool_divider_html
from .theme import COLORS as C
from .time_tools import duration


LIMIT = 4000
MORE = "Preview shortened. Copy for full text."
MONO = "DejaVu Sans Mono,Menlo,Consolas,monospace"


def _escape(value):
    return html.escape(str(value), quote=False).replace("\n", "<br>")


def _line(text, color="text", size=13, *, bold=False, top=4):
    text = str(text)
    value = _escape(text[:LIMIT]) + ("…" if len(text) > LIMIT else "")
    if bold: value = f"<b>{value}</b>"
    return (f'<p style="margin:0;margin-top:{top}px;font-size:{size}px;'
            f'color:{C[color]};line-height:130%">{value}</p>')


def _label(title):
    return _line(title, "text_subtle", 12, bold=True, top=9)


def _note(text):
    return _line(text, "text_subtle", 12)


def _code(text, language="text"):
    code = highlight_html(text[:LIMIT], language)
    return (f'<table width="100%" cellspacing="0" cellpadding="8" style="margin-top:5px">'
            f'<tr><td bgcolor="{C["control"]}"><pre style="margin:0;white-space:pre-wrap;line-height:135%">'
            f'<span style="font-family:{MONO};font-size:12px;color:{C["text"]}">{code}</span>'
            '</pre></td></tr></table>' + (_note(MORE) if len(text) > LIMIT else ""))


def _rows(pairs):
    rows = []
    for i, (label, value) in enumerate(pairs):
        bg = C["control"] if i % 2 == 0 else C["surface"]
        rows.append(f'<tr bgcolor="{bg}"><td width="32%">{_line(label, "text_subtle", 12, top=0)}</td>'
                    f'<td>{_line(value, size=12, top=0)}</td></tr>')
    if not rows: return ""
    return ('<table width="100%" cellspacing="0" cellpadding="6" style="margin-top:6px">'
            + "".join(rows) + "</table>")


def _value(value):
    if isinstance(value, str): return value
    if isinstance(value, bool): return "Yes" if value else "No"
    if isinstance(value, list) and all(isinstance(v, str) for v in value): return ", ".join(value)
    return json.dumps(value, ensure_ascii=False)


def _fields(args, skip=()):
    pairs = []
    for key, value in args.items():
        if key in skip: continue
        if len(pairs) >= 12: break
        caption = key.replace("_", " ").capitalize().replace(" id", " ID")
        text = _value(value)
        pairs.append((caption[:80], text[:240] + ("…" if len(text) > 240 else "")))
    return _rows(pairs)


def toolbar(target, raw, record, copied, live=None):
    def tab(mode, label, active):
        bg, fg = ("accent", "on_accent") if active else ("control", "text_subtle")
        return (f'<td width="{94 if mode == "formatted" else 52}" bgcolor="{C[bg]}"><p align="center" style="margin:0;font-size:12px">'
                f'<a href="toolview:{target}:{mode}" style="color:{C[fg]};text-decoration:none">'
                f'<b>&nbsp;{label}&nbsp;</b></a></p></td>')

    actions = []
    if not raw:
        for field, label in (("arguments", "input"), ("review", "review"), ("result", "result")):
            if not record.get(field) and not (live and live.field == field and live.tail): continue
            done = copied == (id(record), field)
            text = "✓&nbsp;Copied" if done else "⧉&nbsp;Copy&nbsp;" + label
            color = C["success" if done else "text_subtle"]
            actions.append(f'<a href="toolcopy:{target}:{field}" title="Copy full {label}" '
                           f'style="text-decoration:none;color:{color}">{text}</a>')
    return ('<table width="100%" cellpadding="4" cellspacing="0" style="margin-top:8px"><tr>'
            + tab("formatted", "Formatted", not raw) + tab("raw", "Raw", raw)
            + '<td><p align="right" style="font-size:11px;margin:0">'
            + " &nbsp; ".join(actions) + "</p></td></tr></table>")


def _diff_color(kind):
    # Subtle background tints derived from the current palette, including light mode.
    base, ink = C["base"], C[kind]
    return "#" + "".join(f"{(7 * int(base[i:i+2], 16) + int(ink[i:i+2], 16)) // 8:02x}"
                         for i in (1, 3, 5))


def _diff(old, new):
    if old == new: return _note("No text change")
    def excerpt(text):
        lines = text[:LIMIT].splitlines()
        return _code("\n".join(lines[:12])) + (_note(MORE) if len(lines) > 12 or len(text) > LIMIT else "")

    # Bound both axes of the sequence comparison, including repeated lines.
    before, after = old[:12001].splitlines(keepends=True), new[:12001].splitlines(keepends=True)
    if len(old) + len(new) > 12000 or len(before) + len(after) > 350:
        return _label("Before") + excerpt(old) + _label("After") + excerpt(new or "(Deleted)")
    groups = difflib.SequenceMatcher(None, before, after, autojunk=False).get_grouped_opcodes(2)
    rows = []
    remaining = LIMIT
    for group in groups:
        if rows: rows.append('<tr><td>' + _note("⋯") + '</td></tr>')
        for op, a, b, c, d in group:
            spans = []
            if op == "equal": spans.append((" ", "text_subtle", before[a:b]))
            if op in ("replace", "delete"): spans.append(("-", "danger", before[a:b]))
            if op in ("replace", "insert"): spans.append(("+", "success", after[c:d]))
            for sign, color, lines in spans:
                if remaining <= 0: break
                bg = C["control"] if sign == " " else _diff_color(color)
                text = "\n".join(sign + "  " + line.rstrip("\r\n") for line in lines)
                if old.endswith("\n") != new.endswith("\n") and not lines[-1].endswith("\n"):
                    text += "  [no final newline]"
                body = html.escape(text[:remaining])
                remaining -= len(text)
                rows.append(f'<tr><td bgcolor="{bg}"><pre style="margin:0;white-space:pre-wrap;line-height:135%">'
                            f'<span style="font-family:{MONO};font-size:12px;color:{C[color]}">{body}</span>'
                            '</pre></td></tr>')
        if remaining <= 0: break
    return ('<table width="100%" cellspacing="0" cellpadding="4" style="margin-top:5px">'
            + "".join(rows) + "</table>" + (_note(MORE) if remaining <= 0 else ""))


def _edits(args, status):
    edits = args.get("edits", [args])
    if not isinstance(edits, list) or not edits: raise ValueError
    parts = [_line(args["path"], bold=True)]
    total = 0
    for i, change in enumerate(edits):
        if i >= 8 or total >= 12000:
            parts.append(_note(f"{len(edits) - i} more replacements. Open Raw or copy the full input."))
            break
        old, new = change["old_text"], change["new_text"]
        if not isinstance(old, str) or not isinstance(new, str): raise ValueError
        total += len(old) + len(new)
        old, new = old.replace("\r\n", "\n"), new.replace("\r\n", "\n")
        title = "Applied change" if status == "ok" else "Requested change"
        if len(edits) > 1: title += f" {i + 1} of {len(edits)}"
        parts.extend((_label(title), _diff(old, new)))
    return "".join(parts)


def _question(args, answer, ok):
    question = _label("Question") + _line(args["question"], size=15, bold=True)
    choices = args.get("options", [])
    if not isinstance(choices, list): raise ValueError
    for option in choices[:4]:
        option = " ".join(str(option).split())
        selected = ok and answer == option
        question += _line(("✓  " if selected else "○  ") + str(option)[:150],
                          "success" if selected else "text_subtle", bold=selected)
    if ok:
        question += _label("Your answer") + _line(answer, "accent", 14, bold=True)
    return question


def _files(text):
    rows = []
    for line in text.splitlines()[:24]:
        match = re.fullmatch(r"(.+) \(([\d,]+ bytes|empty folder)\)", line)
        rows.append((match[2], match[1]) if match else ("Folder" if line.endswith("/") else "Details", line))
    return _rows(rows) + (_note(MORE) if len(text.splitlines()) > 24 else "")


def _search(args, result):
    query = args["query"]
    if not isinstance(query, str) or not query: raise ValueError
    header, _, excerpts = result.partition("\n")
    body = _line(f"“{query}”", bold=True, size=15) + _note(header)
    if len(query) > 500: raise ValueError
    pattern = re.compile(re.escape(query), 0 if args.get("case_sensitive") else re.I)
    lines = []
    for line in excerpts.splitlines()[:30]:
        parts, start = [], 0
        for match in pattern.finditer(line):
            parts.append(html.escape(line[start:match.start()]))
            parts.append(f'<span style="background-color:{C["selection"]};color:{C["selection_text"]}">'
                         f'<b>{html.escape(match[0])}</b></span>')
            start = match.end()
        parts.append(html.escape(line[start:]))
        lines.append("".join(parts))
    if lines:
        body += (f'<pre style="margin:0;margin-top:6px;white-space:pre-wrap;line-height:155%">'
                 f'<span style="font-family:{MONO};font-size:12px;color:{C["text"]}">'
                 + "\n".join(lines) + "</span></pre>")
    return body + (_note(MORE) if len(excerpts.splitlines()) > 30 else "")


def _inventory(name, text):
    data = json.loads(text)
    models = name == "list_models"
    items = data["models" if models else "chats"]
    if not isinstance(items, list): raise ValueError
    out = []
    for row in items[:30]:
        if models:
            title = row["name"] + ("  ·  Loaded" if row.get("loaded") else "")
            details = [row.get("format"), row.get("quantization"), *row.get("capabilities", [])]
            if row.get("estimated_context"): details.append(f'{row["estimated_context"]:,} context')
            if row.get("estimated_memory_mib"): details.append(f'~{row["estimated_memory_mib"]:,} MiB')
            out.append(_line(title, bold=True, top=9))
            out.append(_note("  ·  ".join(str(x) for x in details if x)))
        else:
            out.append(_line(row["title"] + ("  ·  Current chat" if row.get("current") else ""),
                             "accent" if row.get("current") else "text"))
    if not items: out.append(_note("No entries"))
    if data.get("next_offset") is not None: out.append(_note("More entries available"))
    return "".join(out)


def _summary(text):
    rows = []
    for line in text.splitlines()[:24]:
        if not line: continue
        label, sep, value = line.removeprefix("- ").partition(": ")
        rows.append((label, value) if sep else ("Summary", line))
    return _rows(rows) + (_note(MORE) if len(text.splitlines()) > 24 else "")


def _document(content, language):
    """Preview the submitted outline, without loading the generated document."""
    if language not in ("pdf", "docx", "pptx"): return _code(content, "text")
    lines = content[:LIMIT].splitlines()
    preview = []
    for i, line in enumerate(lines[:50]):
        if language == "pptx" and line.strip() == "---":
            preview.append(tool_divider_html())
        elif line.startswith("# ") or (language == "pptx" and (not i or lines[i-1].strip() == "---")):
            preview.append(_line(line.removeprefix("# "), bold=True, size=15))
        elif line.startswith("- ") or language == "pptx":
            preview.append(_line("•  " + line.removeprefix("- ")))
        else:
            preview.append(_line(line))
    if len(lines) > 50 or len(content) > LIMIT: preview.append(_note(MORE))
    return "".join(preview)


def _clock(args, text, ok):
    body = _line(args["label"], bold=True) if args.get("label") else ""
    if "seconds" in args:
        seconds = args["seconds"]
        if type(seconds) is not int: raise ValueError
        body += _line(("-" if seconds < 0 else "") + duration(abs(seconds)), "accent", 18, bold=True)
    if "at" in args: body += _line(args["at"], "accent", 17, bold=True)
    body += _fields(args, ("label", "at", "seconds", "prompt"))
    if "prompt" in args: body += _label("Scheduled prompt") + _line(args["prompt"])
    if ok and text.startswith("#"):
        lines = text.splitlines()
        rows = []
        for line in lines[:32]:
            who, sep, when = line.partition(" · ")
            if not sep: return body, False
            rows.append((who, when.partition(". ")[0]))
        body += _label("At the time of the call") + _rows(rows)
        if "Closing TranceLLM cancels" in text: body += _note("Closes with TranceLLM")
        if "Missed runs are skipped." in text: body += _note("Missed runs are skipped.")
        return body, True
    return body, False


def _format(name, args, text, status, original):
    """Return the summary and whether it already includes the recorded result."""
    ok = status == "ok"
    if name == "present_files":
        return _label("Files in chat" if ok else "Requested files") + "".join(_line(path) for path in args["files"][:20]), ok
    if name == "ask_user":
        return _question(args, text, ok), ok
    if name == "edit_file":
        return _edits(args, status), False
    if name in ("read_file", "create_file", "create_document"):
        path = args["path"]
        language = path.rsplit(".", 1)[-1].lower() if "." in path else ""
        body = _line(path, bold=True) + _fields(args, ("path", "content"))
        if name == "read_file":
            return body + (_code(text, language) if ok else ""), ok
        if name == "create_document":
            return body + _document(args["content"], language), False
        return body + _code(args["content"] or "(Empty file)", language), False
    if name == "rename_file":
        return _rows([("From", args["path"]), ("To", args["new_path"])]), ok
    if name == "create_folder":
        return _label("Folder") + _line(args["path"], bold=True), ok
    if name == "terminal_command":
        body = _fields(args, ("command",))
        if original: body += _label("Original command") + _code(original, "bash")
        body += _label("Edited command" if original else "Command") + _code(args["command"], "bash")
        exit_line, _, output = text.partition("\n")
        if re.fullmatch(r"Exit code -?\d+", exit_line):
            body += _line(exit_line, "success" if ok else "danger", 12, bold=True, top=9)
            if output: body += _code(output.rstrip("\n"))
            return body, True
        return body, False
    if name == "list_files" and ok:
        return _line(args.get("path") or "Workspace", bold=True) + _files(text), True
    if name == "search" and ok:
        return _search(args, text), True
    if name in ("list_models", "list_chats") and ok:
        return _inventory(name, text), True
    if name in ("create_chat", "send_message", "consult_model", "get_response"):
        body = _fields(args, ("prompt", "return_response"))
        if args.get("prompt"): body += _label("Prompt") + _line(args["prompt"])
        if ok:
            receipt = re.match(r"chat_id=(\S+) request_id=(\S+)\n", text)
            if receipt:
                body += _note(f"Chat {receipt[1]}  ·  Request {receipt[2]}")
                text = text[receipt.end():]
            body += _label("Response" if args.get("return_response", True) else "Receipt") + _line(text)
        return body, ok
    if name == "rename_chat":
        title = _label("New chat title") + _line(args["title"], size=15, bold=True)
        if ok:
            warning = text.partition('". ')[2].removesuffix("Now answer the user’s message.").removesuffix("Now answer the user's message.")
            if warning.strip(): title += _note(warning)
        return title, ok
    if name in ("calculate", "convert_units") and ok:
        left, sep, right = text.partition(" = ")
        return (_line(left, "text_subtle", 14) if sep else "") + _line(right if sep else text, "accent", 20, bold=True), True
    if name in ("random_number", "date_math") and ok:
        return _fields(args) + _line(text.removeprefix("Result: "), "accent", 16, bold=True, top=9), True
    if name in ("analyze_csv", "count_text", "format_json") and ok:
        source = _line(args["path"], bold=True) if args.get("path") else _note("Supplied text")
        if name == "format_json": return source + _code(text.removeprefix("Valid JSON:\n"), "json"), True
        return source + _summary(text), True
    if name in ("set_timer", "set_alarm", "stopwatch", "schedule_task", "manage_timers"):
        return _clock(args, text, ok)
    return _fields(args), False


def formatted(record, *, include_result=True):
    """Keep previews bounded even for incomplete, old or malformed history."""
    raw = record.get("arguments") or "{}"
    result = str(record.get("result") or "")
    status = record.get("status")
    name = str(record.get("name") or "")
    if record.get("incomplete") and isinstance(raw, str):
        from .live_tools import PartialArguments
        partial = PartialArguments()
        partial.feed(raw)
        body = _label("Incomplete request · Not run") + draft_body(name, partial.read(), raw[-LIMIT:])
        return tool_divider_html() + body + _note(result[:LIMIT])
    try:
        if not isinstance(raw, str) or len(raw) > 1_600_000: raise ValueError
        args = json.loads(raw)
        if not isinstance(args, dict): raise ValueError
        body, shown = _format(name, args, result[:LIMIT], status, record.get("proposed_command"))
    except (AttributeError, KeyError, TypeError, ValueError, IndexError, OverflowError, RecursionError):
        body = _note("Could not format this call. Open Raw for the recorded fields.")
        shown = False
    if record.get("review"):
        body += _label("Auto Review · Original command" if record.get("proposed_command") else "Auto Review")
        body += _line(record["review"])
    if status == "ok" and name in ("edit_file", "create_file", "create_document") and not shown:
        size = re.search(r"\(([\d,]+ bytes)\)\.$", result)
        if size:
            body += _note("Saved  ·  " + size[1])
            shown = True
    if not shown and include_result:
        title, color = {"error": ("Error", "danger"), "declined": ("Declined", "warning"),
                        "cancelled": ("Cancelled", "text_subtle"), "pending": ("Pending", "text_subtle")
                        }.get(status, ("Result", "text_subtle"))
        body += _line(title, color, 12, bold=True, top=9)
        if status == "error": result = result.removeprefix("Error: ")
        body += _line(result[:LIMIT] or ("Waiting for result…" if status == "pending" else "No result"))
    if len(result) > LIMIT: body += _note(MORE)
    return tool_divider_html() + body


def draft_body(name, args, tail):
    """Show only values already received. In particular a missing replacement is not a deletion."""
    try:
        if not args: return _code(tail, "json") if tail else _note("Waiting for parameters…")
        if name == "present_files":
            return _label("Workspace files") + "".join(_line(path) for path in args.get("files", [])[:20])
        if name == "edit_file":
            edits = args.get("edits", [args])
            body = _line(args.get("path", ""), bold=True)
            if not edits: return body + _note("Waiting for the first change…")
            edit = edits[-1]
            body += _label(f"Change {len(edits)} · In progress")
            if "old_text" not in edit: return body + _fields(edit)
            if "new_text" not in edit: return body + _label("Original text") + _code(edit["old_text"])
            return body + _diff(edit["old_text"], edit["new_text"])
        if name in ("create_file", "create_document"):
            path = args.get("path", "")
            body = _line(path, bold=True)
            if not args.get("content"): return body + _note("Waiting for content…")
            language = path.rsplit(".", 1)[-1].lower()
            content = args["content"]
            if name == "create_document":
                return body + _document("\n".join(content.splitlines()[-50:]), language)
            return body + _code(content, language)
        if name == "ask_user" and args.get("question"):
            return _question(args, "", False)
        if name == "terminal_command":
            body = _fields(args, ("command",))
            if "command" in args: body += _label("Command") + _code(args["command"], "bash")
            return body
        if name in ("consult_model", "create_chat", "send_message", "schedule_task", "search",
                    "count_text", "format_json", "analyze_csv"):
            body = _fields(args, ("prompt", "text"))
            if "prompt" in args: body += _label("Prompt") + _line(args["prompt"])
            if "text" in args: body += _code(args["text"], "json" if name == "format_json" else "text")
            return body
        if name == "calculate" and "expression" in args:
            return _line(args["expression"], "accent", 16, bold=True)
        return _fields(args)
    except (AttributeError, TypeError, ValueError, KeyError, IndexError):
        return _code(tail, "json")


def streaming(live):
    record = live.record
    if live.terminal:
        body = formatted(record, include_result=False)
        body += _label("Live output")
        body += _code(live.tail) if live.tail else _note("Waiting for output…")
    else:
        body = tool_divider_html() + draft_body(record["name"], live.arguments.read(), live.tail)
    if live.buffer.tell() > LIMIT: body += _note("Showing recent text. Copy for the full stream so far.")
    return body
