"""File cards in the transcript. Keep labels and links in the document for
selection and keyboard navigation. Paint the chrome using the laid-out cells.
"""
from __future__ import annotations

import html
from pathlib import Path
import re

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPen, QTextCursor

from .icons import draw_line_icon
from .library import format_size
from .theme import COLORS as C


ACTIONS = (("save", "Save as…", "download"), ("folder", "Show in folder", "folder"), ("copy", "Copy path", "copy"))
CARD_LINK = re.compile(r"presented:([0-9]{1,9}):([0-9]{1,6}):(open|all)")
TITLE_PAD, TOP_PAD, ACTION_PAD = 66, 15, 13
TABLE = '<table width="100%" cellspacing="0" cellpadding="0" style="margin-top:12px">'


def markup(index, files, width):
    if not files: return ""
    def link(number, action, label, color="text_subtle"):
        return (f'<a href="presented:{index}:{number}:{action}" '
                f'style="color:{C[color]};text-decoration:none">{label}</a>')

    rows = []
    if len(files) > 1:
        rows.append(f'{TABLE}<tr><td style="padding:9px 0"><p style="margin:0;font-size:13px">'
                    f'<b>{len(files)} files</b></p></td>'
                    f'<td style="padding:9px 12px"><p align="right" style="margin:0;font-size:12px">'
                    f'{link(0, "all", "Save all…", "text")}</p></td></tr></table>')
    indent = TITLE_PAD if width >= 330 else 14
    icons_only = width < 270
    icon_pad = 0 if icons_only else 22
    for number, entry in enumerate(files):
        path = Path(entry["path"])
        kind = path.suffix[1:9].upper() or "FILE"
        detail = f"{kind} · {format_size(entry['size'])}"
        if path.parent != Path("."): detail += f" · {path.parent}"
        buttons = []
        for action, label, _ in ACTIONS:
            if icons_only: label = "&nbsp;"
            elif width < 310: label = {"save": "Save", "folder": "Folder", "copy": "Copy"}[action]
            elif width < 400 and action == "folder": label = "Folder"
            buttons.append(f'<td width="{34 if action == "copy" else 33}%" style="padding:{ACTION_PAD}px 0 {ACTION_PAD}px {icon_pad}px">'
                           f'<p align="center" style="font-size:12px;margin:0">{link(number, action, label)}</p></td>')
        rows.append(f'{TABLE}<tr><td colspan="2" style="padding:{TOP_PAD}px 0 {TOP_PAD}px {indent}px">'
                    f'<p style="font-size:14px;margin:0;color:{C["text"]}"><b>{html.escape(path.name)}</b></p>'
                    f'<p style="font-size:12px;margin:4px 0 0 0;color:{C["text_subtle"]}">{html.escape(detail)}</p></td>'
                    f'<td valign="middle" style="padding:0 48px 0 22px"><p align="right" style="font-size:13px;margin:0;white-space:nowrap">'
                    f'<b>{link(number, "open", "Open", "on_accent")}</b></p></td></tr>'
                    f'<tr>{"".join(buttons)}</tr></table>')
    return "".join(rows)


def identify(table):
    """Only the rightmost cell of a file header contains an Open or Save all link."""
    if (table.rows(), table.columns()) not in ((1, 2), (2, 3)): return None
    block = table.cellAt(0, table.columns()-1).firstCursorPosition().block()
    it = block.begin()
    if it.atEnd(): return None
    match = CARD_LINK.fullmatch(it.fragment().charFormat().anchorHref())
    if match: return int(match[1]), int(match[2]), match[3]


def _file_color(name):
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf": return "danger"
    if suffix in (".xls", ".xlsx", ".csv", ".tsv"): return "success"
    if suffix in (".ppt", ".pptx"): return "warning"
    if suffix in (".png", ".jpeg", ".jpg", ".webp", ".gif"): return "important"
    return "info"


def visible(document, tables, offset, height):
    """Return the bounds and action targets used for both painting and clicks."""
    layout = document.documentLayout()
    for position, (index, number, key) in tables:
        cursor = QTextCursor(document)
        cursor.setPosition(position)
        table = cursor.currentTable()
        if table is None: continue
        def box(row, column, *, last=False, text=False):
            cell = table.cellAt(row, column)
            block = (cell.lastCursorPosition() if last else cell.firstCursorPosition()).block()
            area = layout.blockBoundingRect(block).translated(offset)
            if text:
                if not block.text().strip(): return None
                return block.layout().lineAt(0).naturalTextRect().translated(area.topLeft())
            return area
        title = box(0, 0)
        if title.top() > height + TOP_PAD: continue
        label = box(0, table.columns()-1, text=True)
        if key == "all":
            button = label.adjusted(-32, -8, 12, 8)
            if button.bottom() >= 0:
                yield (index, number), None, None, [("all", button, "Save all files…", label)]
            continue
        bottom = box(1, 2)
        if bottom.bottom() < -ACTION_PAD: continue
        indent = table.cellAt(0, 0).format().toTableCellFormat().leftPadding()
        left, top = title.left() - indent, title.top() - TOP_PAD
        rect = QRectF(QPointF(left, top), bottom.bottomRight() + QPointF(0, ACTION_PAD))
        divider = bottom.top() - ACTION_PAD
        name = table.cellAt(0, 0).firstCursorPosition().block().text()
        primary = label.adjusted(-15, -9, 34, 9)
        parts = [("open", primary, f"Open {name}", label)]
        for col, (action, tip, _) in enumerate(ACTIONS):
            text = box(1, col, text=True)
            # Qt reserves a full column for Open. Give icon-only buttons equal space.
            right = box(1, col).right() if text else rect.left() + rect.width() * (col+1) / len(ACTIONS)
            area = QRectF(QPointF(left, divider), QPointF(right, rect.bottom()))
            parts.append((action, area, tip, text))
            left = right
        yield (index, number), rect, _file_color(name) if indent == TITLE_PAD else None, parts


def paint(painter, cards, hover, pressed):
    def rounded(rect, radius, fill, border=None):
        painter.setPen(QPen(QColor(C[border]), 1) if border else Qt.PenStyle.NoPen)
        painter.setBrush(QColor(fill))
        painter.drawRoundedRect(rect.adjusted(.5, .5, -.5, -.5), radius, radius)

    for target, rect, color, parts in cards:
        if rect is not None:
            rounded(rect, 12, C["surface"], "border_strong")
            split = parts[1][1].top()
            if color:
                center = QPointF(rect.left() + 34, (rect.top() + split) / 2)
                wash = QColor(C[color])
                wash.setAlpha(32)
                rounded(QRectF(center.x()-20, center.y()-20, 40, 40), 9, wash)
                draw_line_icon(painter, "file", center, C[color], size=23, width=1.25)
            painter.setPen(QPen(QColor(C["border_strong"]), 1))
            painter.drawLine(QPointF(rect.left()+1, split+.5), QPointF(rect.right()-1, split+.5))
            for _, area, _, _ in parts[2:]:
                x = area.left() + .5
                painter.drawLine(QPointF(x, split+11), QPointF(x, rect.bottom()-11))
        for i, (action, area, _, label) in enumerate(parts):
            hot = hover and hover[:2] == (target, action)
            down = hot and pressed and pressed[:2] == (target, action)
            fill = C["pressed" if down else "hover"]
            if action == "open":
                rounded(area, 7, C["accent_hi" if hot and not down else "accent"])
                draw_line_icon(painter, "open", QPointF(label.right()+16, label.center().y()), C["on_accent"], size=14)
            else:
                if action == "all":
                    rounded(area, 7, fill if hot else C["surface"], "border_hover" if hot else "border_strong")
                elif hot:
                    rounded(area.adjusted(4, 4, -4, -4), 6, fill)
                icon = "download" if action == "all" else ACTIONS[i-1][2]
                center = area.center() if label is None else QPointF(label.left()-14, label.center().y())
                draw_line_icon(painter, icon, center,
                               C["accent" if hot else "text_subtle"], size=15)
