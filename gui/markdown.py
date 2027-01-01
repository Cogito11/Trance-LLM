"""Turn chat-model markdown into themed rich text, using Qt's own markdown reader (no extra packages).

Qt produces usable HTML but with hard-coded light-theme colors, no code-block background and tables that
vanish on a dark theme, so the output is restyled from the app's color tokens. Beyond plain markdown this adds:

* callouts: GitHub alerts (``> [!NOTE]``, TIP, IMPORTANT, WARNING, CAUTION) and the common Obsidian types
  become tinted boxes, and an ordinary ``> quote`` gets a quiet bar down its left side;
* code blocks: a card with the language in a top bar, a Copy link on the right, and syntax colouring (gui/highlight.py);
* spacing: Qt gives headings and lists no breathing room at all, so every block's margins are set from one scale
  (see ``_SPACING``) that makes headings group with what follows them and sections visibly separate;
* math: ``$...$``, ``$$...$$``, ``\\(...\\)`` and ``\\[...\\]`` are shown as readable Unicode (see gui/latex.py);
* a quieter "thinking" style for a model's reasoning.

Raw HTML in the model's text is shown as text instead of being interpreted, and the model's own single line
breaks are kept (small models often write poems and lists that way).
"""
from __future__ import annotations

import html
import json
import re
from functools import lru_cache
from urllib.parse import quote

from PySide6.QtGui import QTextDocument

from .highlight import highlight_html, parse_language
from .latex import to_text
from .theme import COLORS as C

COPY_SCHEME = "copy:"                          # the Copy link of a code block: ``copy:<the code, percent-encoded>``
CODE_HEAD_PAD, CODE_BODY_PAD = 7, 12           # a code block's padding above and below its top bar and its code
TABLE_PAD = (7, 5)                             # a table's cell padding in a reply, and in reasoning

_OPEN, _CLOSE = "\ue000", "\ue001"            # private-use markers that carry a placeholder through the markdown reader
_FENCE = re.compile(r"^\s*(```+|~~~+)")
_CODE_SPAN = re.compile(r"(`+[^`\n]*`+)")
_BR = re.compile(r"<br\s*/?>", re.IGNORECASE)
_TAG_START = re.compile(r"<(?=[A-Za-z/!?])")
_PRE_RUN = re.compile(r"(?:<pre\b[^>]*>.*?</pre>\s*)+", re.DOTALL)
_QUOTE = re.compile(r"^\s{0,3}>")
_CALLOUT_HEAD = re.compile(r"^\s{0,3}>\s*\[!([A-Za-z]+)\][+-]?[ \t]*(.*)$")
_DISPLAY_MATH = (re.compile(r"\$\$(.+?)\$\$", re.DOTALL), re.compile(r"\\\[(.+?)\\\]", re.DOTALL))
_INLINE_MATH = (re.compile(r"\\\((.+?)\\\)"), re.compile(r"(?<![\\$\w])\$(?!\s)([^$\n]+?)(?<![\s\\])\$(?!\d)"))
_PLACEHOLDER_BLOCK = re.compile(r"<p[^>]*>\s*" + _OPEN + r"([BCK])(\d+)" + _CLOSE + r"\s*</p>")
_PLACEHOLDER_ANY = re.compile(_OPEN + r"([BCIK])(\d+)" + _CLOSE)

_HEADINGS = {
    "reply": {1: "24px", 2: "20px", 3: "17px", 4: "15px", 5: "14px", 6: "13px"},
    "thinking": {1: "16px", 2: "15px", 3: "14px", 4: "13px", 5: "12px", 6: "12px"},
}
# Vertical space in px as (above, below). Margins between neighbouring blocks collapse to the larger of the two, so
# a heading's big "above" separates it from the previous section while its small "below" keeps it with its own
# content (proximity: a heading belongs to what follows it, not to what came before).
_SPACING = {
    "paragraph": (0, 10), "list": (4, 10), "nested_list": (2, 2), "item": (3, 3), "table": (4, 14), "code": (6, 14),
    "quote": (4, 14), "callout": (6, 14), "rule": (22, 0), "math": (10, 10),
    "heading": {1: (28, 6), 2: (26, 6), 3: (20, 6), 4: (16, 6), 5: (14, 5), 6: (14, 5)},
}
_RULED = (1, 2)                                 # headings of these levels get a thin rule beneath them

# type -> (color token, default title, icon). Colors follow GitHub's alerts where the two systems disagree.
_CALLOUTS = {
    "note": ("info", "Note", "\u2139"), "info": ("info", "Info", "\u2139"), "todo": ("info", "To do", "\u2610"),
    "abstract": ("info", "Summary", "\u2261"), "summary": ("info", "Summary", "\u2261"), "tldr": ("info", "TL;DR", "\u2261"),
    "tip": ("success", "Tip", "\u2726"), "hint": ("success", "Hint", "\u2726"), "success": ("success", "Success", "\u2714"),
    "check": ("success", "Check", "\u2714"), "done": ("success", "Done", "\u2714"),
    "important": ("important", "Important", "\u2605"), "example": ("important", "Example", "\u25b8"),
    "question": ("important", "Question", "?"), "help": ("important", "Help", "?"), "faq": ("important", "FAQ", "?"),
    "warning": ("warning", "Warning", "\u26a0"), "attention": ("warning", "Attention", "\u26a0"),
    "caution": ("danger", "Caution", "\u2716"), "danger": ("danger", "Danger", "\u2716"), "error": ("danger", "Error", "\u2716"),
    "failure": ("danger", "Failure", "\u2716"), "fail": ("danger", "Failure", "\u2716"), "missing": ("danger", "Missing", "\u2716"),
    "bug": ("danger", "Bug", "\u2716"), "quote": ("text_muted", "Quote", "\u275d"), "cite": ("text_muted", "Quote", "\u275d"),
}
_MATH_FONT = "font-family:'DejaVu Serif','Times New Roman',serif; font-style:italic"


class _Extras:
    """Things pulled out of the text before the markdown reader sees it, restored afterwards."""

    def __init__(self):
        self.inline: list[str] = []
        self.block: list[str] = []
        self.callouts: list[tuple[str, str, str]] = []          # (kind, title, body); kind "" is a plain quote
        self.code: list[tuple[str, str]] = []                    # (the fence's info string, the code)


def _token(kind: str, n: int) -> str:
    return f"{_OPEN}{kind}{n}{_CLOSE}"


_FENCE_OPEN = re.compile(r"^(?P<indent>[ \t]*)(?P<fence>`{3,}|~{3,})[ \t]*(?P<info>[^\n]*?)[ \t]*$")


def _dedent(line: str, width: int) -> str:
    """Remove up to ``width`` leading spaces (a fence inside a list item is indented, and so is its code)."""
    n = 0
    while n < width and n < len(line) and line[n] == " ": n += 1
    return line[n:]


def _extract_code(text: str, extras: _Extras) -> str:
    """Pull fenced code blocks out of the text and leave a placeholder paragraph for each.

    Qt's markdown reader throws the language away and cannot give a code block a header, so fences are handled
    here. A fence closes on a line of the same character that is at least as long as the opening one; a block that
    never closes (a reply that is still streaming) runs to the end of the text, so it renders as it is written.
    """
    lines, out, n = text.replace("\r\n", "\n").split("\n"), [], 0
    while n < len(lines):
        opening = _FENCE_OPEN.match(lines[n])
        if not opening or (opening.group("fence")[0] == "`" and "`" in opening.group("info")):
            out.append(lines[n]); n += 1; continue
        indent, fence = opening.group("indent"), opening.group("fence")
        closing = re.compile(r"^[ \t]*" + re.escape(fence[0]) + "{" + str(len(fence)) + r",}[ \t]*$")
        body, n = [], n + 1
        while n < len(lines) and not closing.match(lines[n]):
            body.append(_dedent(lines[n], len(indent.expandtabs(4)))); n += 1
        n += 1                                                  # the closing fence (or just past the end)
        extras.code.append((opening.group("info"), "\n".join(body)))
        out += ["", indent + _token("K", len(extras.code) - 1), ""]
    return "\n".join(out)


def _escape_line(line: str, extras: _Extras) -> str:
    """Math to placeholders; tag-like text shown literally (outside inline code); <br> becomes a break."""
    is_row = line.lstrip().startswith("|")
    parts = _CODE_SPAN.split(line)
    for n in range(0, len(parts), 2):                      # even parts are outside `code spans`
        piece = parts[n]
        for pattern in _INLINE_MATH:
            def stash(match):
                extras.inline.append(match.group(1)); return _token("I", len(extras.inline) - 1)
            piece = pattern.sub(stash, piece)
        piece = _BR.sub(" " if is_row else "  \n", piece)
        parts[n] = _TAG_START.sub("&lt;", piece)
    return "".join(parts)


def _extract_callouts(lines: list[str], extras: _Extras) -> list[str]:
    out, n = [], 0
    while n < len(lines):
        head = _CALLOUT_HEAD.match(lines[n])
        if head and head.group(1).lower() in _CALLOUTS:
            body, n = [], n + 1
            while n < len(lines) and _QUOTE.match(lines[n]):
                body.append(re.sub(r"^\s{0,3}>\s?", "", lines[n])); n += 1
            extras.callouts.append((head.group(1).lower(), head.group(2).strip(), "\n".join(body).strip("\n")))
            out += ["", _token("C", len(extras.callouts) - 1), ""]
        elif _QUOTE.match(lines[n]):                            # an ordinary quote: a bar down the left, not a tinted box
            body = []
            while n < len(lines) and _QUOTE.match(lines[n]):
                body.append(re.sub(r"^\s{0,3}>\s?", "", lines[n])); n += 1
            extras.callouts.append(("", "", "\n".join(body).strip("\n")))
            out += ["", _token("C", len(extras.callouts) - 1), ""]
        else:
            out.append(lines[n]); n += 1
    return out


def _prepare_normal(lines: list[str], extras: _Extras, allow_callouts: bool) -> list[str]:
    if allow_callouts: lines = _extract_callouts(lines, extras)
    text = "\n".join(lines)
    for pattern in _DISPLAY_MATH:
        def stash(match):
            extras.block.append(match.group(1)); return f"\n\n{_token('B', len(extras.block) - 1)}\n\n"
        text = pattern.sub(stash, text)
    lines = text.split("\n")
    out = []
    for n, line in enumerate(lines):
        line = _escape_line(line, extras)
        following = lines[n + 1] if n + 1 < len(lines) else ""
        if line.strip() and following.strip() and not line.endswith("  ") and not _FENCE.match(following):
            line += "  "                                    # a single newline in the model's text is a line break
        out.append(line)
    return out


# -- links to a section of the reply ("[Setup](#setup)") --------------------------------------------------------------
# Some models mark the target themselves, with an empty HTML anchor or a "{#name}" after a heading. Those marks are not
# shown; `named_targets` says which words each one stands for.
_ANCHOR_TAG = re.compile(r"""<a\s+(?:name|id)\s*=\s*["']?([^"'<>\s]+)["']?\s*(?:/>|>\s*</a>)""", re.IGNORECASE)
_HEADING_ID = re.compile(r"^([ \t]{0,3}#{1,6}[ \t]+.*?)[ \t]*\{#([\w:.-]+)\}[ \t]*$", re.MULTILINE)


def _hide_anchors(text: str) -> str:
    parts = _CODE_SPAN.split(text)
    for n in range(0, len(parts), 2): parts[n] = _ANCHOR_TAG.sub("", parts[n])
    return _HEADING_ID.sub(r"\1", "".join(parts))


def named_targets(text: str) -> dict[str, str]:
    """{name: the words it marks} for the anchors a text defines itself, outside code."""
    lines = _extract_code(text, _Extras()).split("\n")
    plain = lambda line: re.sub(r"^[ \t]*(?:#{1,6}[ \t]+|[-*+][ \t]+|>[ \t]*)?|[*_`]+|\{#[\w:.-]+\}", "", _ANCHOR_TAG.sub("", line)).strip()
    found = {}
    for n, line in enumerate(lines):
        outside = _CODE_SPAN.sub("", line)                       # an anchor written inside `code` is only being talked about
        names = [m.group(1) for m in _ANCHOR_TAG.finditer(outside)] + [m.group(2) for m in _HEADING_ID.finditer(outside)]
        if not names: continue
        words = next((plain(later) for later in lines[n:n + 4] if plain(later)), "")
        if words:
            for name in names: found.setdefault(name, words)
    return found


def prepare(text: str, extras: _Extras | None = None, allow_callouts: bool = True) -> str:
    """Make model text safe and faithful before it goes to the markdown reader."""
    extras = extras if extras is not None else _Extras()
    out, normal, fence = [], [], ""
    for line in text.replace("\r\n", "\n").split("\n"):
        marker = _FENCE.match(line)
        if marker:
            token = marker.group(1)[:3]
            if not fence:
                out += _prepare_normal(normal, extras, allow_callouts); normal = []
                fence = token; out.append(line); continue
            if token == fence:
                fence = ""; out.append(line); continue
        if fence: out.append(line)                          # code is left exactly as written
        else: normal.append(line)
    out += _prepare_normal(normal, extras, allow_callouts)
    return "\n".join(out)


def _mix(foreground: str, background: str, weight: float) -> str:
    f, b = (tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in (foreground, background))
    return "#" + "".join(f"{round(x * weight + y * (1 - weight)):02x}" for x, y in zip(f, b))


def _signature() -> tuple:
    return tuple(C[k] for k in ("text", "text_muted", "text_subtle", "accent", "accent_hi", "control", "raised", "hover", "border",
                                "border_strong", "border_hover", "surface", "info", "success", "warning", "important", "danger"))


def _scaled(pair: tuple[int, int], style: str) -> tuple[int, int]:
    """A (above, below) spacing pair for the style; the quiet "thinking" text is set a little tighter."""
    k = 1.0 if style == "reply" else 0.7
    return round(pair[0] * k), round(pair[1] * k)


def _gap(name: str, style: str) -> str:
    above, below = _scaled(_SPACING[name], style)
    return f"margin-top:{above}px;margin-bottom:{below}px"


def _math_html(source: str, block: bool, style: str) -> str:
    text = to_text(source)
    if block:
        size = "14px" if style == "thinking" else "17px"
        lines = "<br>".join(html.escape(line) for line in text.split("\n"))
        return f'<p align="center" style="{_gap("math", style)};font-size:{size}"><span style="{_MATH_FONT}">{lines}</span></p>'
    return f'<span style="{_MATH_FONT}">{html.escape(text.replace(chr(10), " "))}</span>'


_FIRST_TOP = re.compile(r"margin-top:\s*\d+px")
_LAST_BOTTOM = re.compile(r"margin-bottom:\s*\d+px(?!.*margin-bottom:)", re.DOTALL)


def _trim_edges(markup: str) -> str:
    """No space above the first block or below the last one: the box or label around the text provides it."""
    markup = _FIRST_TOP.sub("margin-top:0px", markup, count=1)
    return _LAST_BOTTOM.sub("margin-bottom:0px", markup, count=1)


def _callout_html(kind: str, title: str, body: str, style: str, depth: int) -> str:
    inner = _trim_edges(_body(body, style, depth + 1)) if body.strip() else ""
    if kind == "":                                          # a plain quote: a quiet bar, no tint, no title
        return (f'<table width="100%" cellspacing="0" cellpadding="0" style="{_gap("quote", style)}"><tr>'
                f'<td style="border-left:3px solid {C["border_hover"]}; padding:2px 0px 2px 14px">'
                f'<div style="color:{C["text_subtle"]}">{inner}</div></td></tr></table>')
    token, default_title, icon = _CALLOUTS[kind]
    color = C.get(token, C["text_muted"])
    tint = _mix(color, C["surface"], 0.14)
    heading = html.escape(title or default_title)
    return (f'<table width="100%" cellspacing="0" cellpadding="0" style="{_gap("callout", style)}"><tr>'
            f'<td width="4" bgcolor="{color}"></td><td bgcolor="{tint}" style="padding:10px 14px">'
            f'<p style="margin-top:0px;margin-bottom:{4 if inner else 0}px;color:{color}"><b>{icon} {heading}</b></p>{inner}</td></tr></table>')


# ---- code blocks -------------------------------------------------------------------------------------------------

def _copy_link(payload: str, copied: bool = False) -> str:
    """The Copy link in a code block's top bar. A link, because that is the one clickable thing a text view offers."""
    if copied:
        return (f'<a href="{COPY_SCHEME}{payload}" style="color:{C["success"]};text-decoration:none" title="Copied to the clipboard">'
                f'\u2713&nbsp;Copied</a>')
    return (f'<a href="{COPY_SCHEME}{payload}" style="color:{C["text_subtle"]};text-decoration:none" title="Copy this code">'
            f'\u29c9&nbsp;Copy</a>')


def _code_html(info: str, code: str, style: str) -> str:
    key, label = parse_language(info)
    code = code.strip("\n")
    quiet = style == "thinking"
    size, bar = ("12px", "11px") if quiet else ("13px", "12px")
    payload = quote(code, safe="")
    mono = "font-family:'DejaVu Sans Mono','Menlo','Consolas',monospace"
    # No borders or backgrounds here: Qt can only draw square, bevelled ones. The transcript paints a rounded card behind
    # this table (see Transcript._code_cards), from where its first and last paragraphs land.
    edge = 'margin-top:0px;margin-bottom:0px'
    return (f'<table width="100%" cellspacing="0" cellpadding="0" style="{_gap("code", style)};font-style:normal"><tr>'
            f'<td style="padding:{CODE_HEAD_PAD}px 14px"><p style="{edge}"><span style="color:{C["text_muted"]};font-size:{bar};font-weight:600">'
            f'{html.escape(label)}</span></p></td>'
            f'<td align="right" style="padding:{CODE_HEAD_PAD}px 14px"><p align="right" style="{edge}"><span style="font-size:{bar}">{_copy_link(payload)}</span></p></td></tr>'
            f'<tr><td colspan="2" style="padding:{CODE_BODY_PAD}px 16px">'
            f'<pre style="margin:0;white-space:pre-wrap;line-height:135%"><span style="{mono};font-size:{size};color:{C["text"]};font-style:normal">'
            f'{highlight_html(code, key)}</span></pre></td></tr></table>')


def mark_copied(markup: str, code: str) -> str:
    """Show "Copied" on the Copy link of this code (the cached HTML itself never changes)."""
    payload = quote(code, safe="")
    return markup.replace(_copy_link(payload), _copy_link(payload, copied=True))


# ---- styling Qt's HTML -------------------------------------------------------------------------------------------

_HEADING = re.compile(r'<h([1-6]) style="([^"]*)">\s*<span style="[^"]*">(.*?)</span></h\1>', re.DOTALL)
_PARAGRAPH = re.compile(r'(<p style=" )margin-top:6px; margin-bottom:6px;')        # Qt's ordinary paragraph; code and table cells use 0
_LIST = re.compile(r'<(ul|ol) style="margin-top:\s*\d+px; margin-bottom:\s*\d+px;([^"]*?)-qt-list-indent:\s*(\d+);')
_ITEM = re.compile(r'(<li\b[^>]*? style=" )margin-top:\s*\d+px; margin-bottom:\s*\d+px;')
_TABLE = re.compile(r"<table\b[^>]*>.*?</table>", re.DOTALL)
_ZERO_MARGINS = re.compile(r"margin-top:\s*\d+px; margin-bottom:\s*\d+px;")
_BLOCK = re.compile("|".join((_HEADING.pattern, _TABLE.pattern, _PRE_RUN.pattern, r"<hr\s*/?>")), re.DOTALL)


def _rule_html(style: str, *, spacing: str | None = None, color: str | None = None) -> str:
    """A thin horizontal line. ``<hr>`` would run edge to edge in bright white, so it is drawn as a one-pixel table."""
    return (f'<table width="100%" cellspacing="0" cellpadding="0" style="{spacing or _gap("rule", style)}"><tr>'
            f'<td bgcolor="{color or C["border_strong"]}"><p style="margin:0;font-size:1px;line-height:1px">&nbsp;</p></td></tr></table>')


_TOOL_PREVIEW = 4000


@lru_cache(maxsize=64)
def _tool_preview(text: str):
    """Only reformat complete JSON objects and arrays. Plain results retain their spelling."""
    if len(text) <= _TOOL_PREVIEW and text.lstrip().startswith(("{", "[")):
        try:
            formatted = json.dumps(json.loads(text), ensure_ascii=False, allow_nan=False, indent=2)
            return formatted[:_TOOL_PREVIEW + 1], "json"
        except (ValueError, RecursionError):
            pass
    return text, "text"


def tool_field_html(title: str, text: str, target: str, copied: bool, *, empty: str, name: str = "", streaming=False) -> str:
    """Display a bounded preview. The link identifies the field, not a copy of its contents."""
    action = ""
    if text:
        color = C["success" if copied else "text_subtle"]
        caption = "✓&nbsp;Copied" if copied else "⧉&nbsp;Copy"
        action = (f'<a href="{target}" title="Copy full {title.lower()}" '
                  f'style="color:{color};text-decoration:none">{caption}</a>')
    suffix = f' <span style="color:{C["text_muted"]}"> · {html.escape(name)}</span>' if name else ""
    above = 10 if name else 0
    head = (f'<table width="100%" cellspacing="0" cellpadding="0" style="margin-top:{above}px;margin-bottom:5px"><tr>'
            f'<td><p style="margin:0;font-size:12px;color:{C["text_subtle"]}"><b>{title}</b>{suffix}</p></td>'
            f'<td><p align="right" style="margin:0;font-size:12px">{action}</p></td></tr></table>')
    if not text:
        return head + f'<p style="margin:0;font-size:12px;color:{C["text_muted"]}">{empty}</p>'
    preview, language = (text[-_TOOL_PREVIEW:], "text") if streaming else _tool_preview(text[:_TOOL_PREVIEW + 1])
    body = highlight_html(preview[:_TOOL_PREVIEW], language)
    more = (f'<p style="margin:0;color:{C["text_muted"]};font-size:11px">Preview shortened. Copy for full text.</p>'
            if len(preview) > _TOOL_PREVIEW else "")
    return (head + f'<pre style="margin:0;white-space:pre-wrap;line-height:135%"><span '
            f'style="font-family:DejaVu Sans Mono,Menlo,Consolas,monospace;font-size:12px;color:{C["text"]}">'
            f'{body}</span></pre>' + more)


def tool_divider_html():
    return _rule_html("thinking", spacing="margin-top:10px;margin-bottom:10px", color=C["border"])


def _heading_html(match: re.Match, style: str) -> str:
    level = int(match.group(1))
    above, below = _scaled(_SPACING["heading"][level], style)
    color = C["text"] if level <= 4 else C["text_subtle"]
    ruled = level in _RULED and style == "reply"
    heading = (f'<h{level} style="margin-top:{above}px; margin-bottom:{3 if ruled else below}px; margin-left:0px; margin-right:0px;">'
               f'<span style="font-size:{_HEADINGS[style][level]}; font-weight:700; color:{color}">{match.group(3)}</span></h{level}>')
    if ruled:
        heading += _rule_html(style, spacing=f"margin-top:2px;margin-bottom:{below + 2}px", color=C["border"])
    return heading


def _table_html(markup: str, style: str) -> str:
    """Tables: even padding and space above and below. Like code blocks, their outline, grid and header tint are painted by
    the transcript (see Transcript._paint_tables), which knows them by their padding."""
    pad = TABLE_PAD[style == "thinking"]
    opening = f'<table cellspacing="0" cellpadding="{pad}" style="{_gap("table", style)}">'
    markup = _ZERO_MARGINS.sub("margin-top:0px; margin-bottom:0px;", markup)        # padding does the spacing, not paragraph margins
    return opening + markup[markup.index(">") + 1:]


def _list_html(match: re.Match, style: str) -> str:
    nested = int(match.group(3)) > 1
    above, below = _scaled(_SPACING["nested_list" if nested else "list"], style)
    return f'<{match.group(1)} style="margin-top:{above}px; margin-bottom:{below}px;{match.group(2)}-qt-list-indent: {match.group(3)};'


def _style_text(body: str, style: str) -> str:
    body = _PARAGRAPH.sub(lambda m: m.group(1) + _gap("paragraph", style) + ";", body)
    body = _LIST.sub(lambda m: _list_html(m, style), body)
    body = _ITEM.sub(lambda m: m.group(1) + _gap("item", style) + ";", body)
    body = body.replace("font-family:'monospace';", f"font-family:'monospace'; background-color:{C['control']}; font-style:normal;")
    body = body.replace("color:#0000ff;", f"color:{C['accent']};")
    return body


def _style(body: str, style: str) -> str:
    """Style each Qt block in place. Generated HTML never passes through the text rules."""
    def code(match):
        raw = re.sub(r"</pre>\s*<pre\b[^>]*>", "\n", match.group(0))
        return _code_html("", html.unescape(re.sub(r"<[^>]+>", "", raw)), style)

    parts, cursor = [], 0
    for block in _BLOCK.finditer(body):
        if cursor < block.start(): parts.append(_style_text(body[cursor:block.start()], style))
        markup = block.group(0)
        if block.group(1):
            parts.append(_heading_html(block, style))
        elif markup.startswith("<table"):
            # Preserve preformatted code in table cells without restyling the code card.
            parts.append(_PRE_RUN.sub(code, _table_html(markup, style)))
        elif markup.startswith("<pre"):
            parts.append(code(block))
        else:
            parts.append(_rule_html(style))
        cursor = block.end()
    if cursor < len(body): parts.append(_style_text(body[cursor:], style))
    return "".join(parts)


def _body(text: str, style: str, depth: int = 0) -> str:
    """The themed HTML for markdown text, without its outer wrapper (callouts render their contents with this)."""
    extras = _Extras()
    text = _hide_anchors(_extract_code(text, extras))
    document = QTextDocument()
    document.setMarkdown(prepare(text, extras, allow_callouts=depth < 2), QTextDocument.MarkdownFeature.MarkdownDialectGitHub)
    match = re.search(r"<body[^>]*>(.*)</body>", document.toHtml(), re.DOTALL)
    result = _style(match.group(1) if match else "", style)

    def block(m: re.Match) -> str:
        n = int(m.group(2))
        if m.group(1) == "K": return _code_html(*extras.code[n], style)
        return _callout_html(*extras.callouts[n], style, depth) if m.group(1) == "C" else _math_html(extras.block[n], True, style)

    def anything(m: re.Match) -> str:                       # placeholders that did not end up alone in a paragraph (inside a list, say)
        n = int(m.group(2))
        if m.group(1) == "K": return _code_html(*extras.code[n], style)
        if m.group(1) == "C": return _callout_html(*extras.callouts[n], style, depth)
        return _math_html(extras.block[n] if m.group(1) == "B" else extras.inline[n], False, style)

    return _PLACEHOLDER_ANY.sub(anything, _PLACEHOLDER_BLOCK.sub(block, result))


def _render_uncached(text: str, signature: tuple, style: str) -> str:
    inner = _FIRST_TOP.sub("margin-top:0px", _body(text, style), count=1)      # the label above the reply provides the space
    if style == "thinking":
        inner = _trim_edges(inner)                                              # the box around the reasoning pads it evenly: no stray space under its last block
        wrap = f"color:{C['text_muted']}; font-size:12px; line-height:140%; font-style:italic"
    else:
        wrap = f"color:{C['text']}; line-height:150%"
    return f'<div style="{wrap}">{inner}</div>'


_render = lru_cache(maxsize=256)(_render_uncached)
# Keep intermediate replies out of the cache for complete messages.
_render_live = lru_cache(maxsize=2)(_render_uncached)
_render_long = lru_cache(maxsize=6)(_render_uncached)


def to_html(text: str, style: str = "reply", *, live=False) -> str:
    """Themed HTML for a model reply ("reply") or its reasoning ("thinking"); cached, since a transcript is
    re-drawn for every streamed chunk."""
    if not text.strip(): return ""
    render = _render_live if live else _render if len(text) <= 24_000 else _render_long
    return render(text, _signature(), style)
