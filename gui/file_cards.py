"""File cards in the transcript. Keep labels and links in the document for
selection and keyboard navigation. Paint the chrome using the laid-out cells.
"""
from __future__ import annotations

import html
from pathlib import Path
import re

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPen, QTextCursor
from PySide6.QtWidgets import QMenu

from .icons import draw_line_icon, sidebar_icon
from .library import format_size
from .theme import COLORS as C


ACTIONS = (("save", "Save as…", "download"), ("folder", "Show in folder", "folder"), ("copy", "Copy path", "copy"))
CARD_LINK = re.compile(r"presented:([0-9]{1,9}):([0-9]{1,6}):(menu|all)")
TITLE_PAD, TOP_PAD = 66, 15
OPEN_PAD, COMPACT_PAD = 42, 18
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
    indent = TITLE_PAD if width >= 370 else 14
    open_pad = OPEN_PAD if width >= 290 else COMPACT_PAD
    for number, entry in enumerate(files):
        path = Path(entry["path"])
        kind = path.suffix[1:9].upper() or "FILE"
        detail = f"{kind} · {format_size(entry['size'])}"
        if path.parent != Path("."): detail += f" · {path.parent}"
        rows.append(f'{TABLE}<tr><td style="padding:{TOP_PAD}px 0 {TOP_PAD}px {indent}px">'
                    f'<p style="font-size:14px;margin:0;color:{C["text"]}"><b>{html.escape(path.name)}</b></p>'
                    f'<p style="font-size:12px;margin:4px 0 0 0;color:{C["text_subtle"]}">{html.escape(detail)}</p></td>'
                    f'<td width="1%" valign="middle" style="padding:0 {open_pad}px 0 22px"><p align="right" style="font-size:13px;margin:0;white-space:nowrap">'
                    f'<b>{link(number, "open", "Open", "on_accent")}</b></p></td>'
                    f'<td width="1%" valign="middle" style="padding:0 22px 0 7px">'
                    f'<p align="right" style="font-size:18px;margin:0;white-space:nowrap">'
                    f'<b>{link(number, "menu", "⋯", "text")}</b></p></td></tr></table>')
    return "".join(rows)


def identify(table):
    """Identify a file or group header by the link in its last cell."""
    if table.rows() != 1 or table.columns() not in (2, 3): return None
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
        def box(column, *, last=False, text=False):
            cell = table.cellAt(0, column)
            block = (cell.lastCursorPosition() if last else cell.firstCursorPosition()).block()
            area = layout.blockBoundingRect(block).translated(offset)
            if text:
                return block.layout().lineAt(0).naturalTextRect().translated(area.topLeft())
            return area

        title = box(0)
        if title.top() > height + TOP_PAD: continue
        if key == "all":
            label = box(1, text=True)
            button = label.adjusted(-32, -8, 12, 8)
            if button.bottom() >= 0:
                yield (index, number), None, None, [("all", button, "Save all files…", label)]
            continue
        bottom = box(0, last=True).bottom() + TOP_PAD
        if bottom < 0: continue
        indent = table.cellAt(0, 0).format().toTableCellFormat().leftPadding()
        rect = QRectF(QPointF(title.left() - indent, title.top() - TOP_PAD), QPointF(box(2).right() + 22, bottom))
        name = table.cellAt(0, 0).firstCursorPosition().block().text()
        label, dots = box(1, text=True), box(2, text=True)
        open_pad = table.cellAt(0, 1).format().toTableCellFormat().rightPadding()
        primary = label.adjusted(-15, -9, open_pad - 8, 9)
        menu = QRectF(0, 0, 34, primary.height())
        menu.moveCenter(dots.center())
        parts = [("open", primary, f"Open {name}", label), ("menu", menu, f"More actions for {name}", dots)]
        yield (index, number), rect, _file_color(name) if indent == TITLE_PAD else None, parts


def paint(painter, cards, hover, pressed):
    def rounded(rect, radius, fill, border=None):
        painter.setPen(QPen(QColor(C[border]), 1) if border else Qt.PenStyle.NoPen)
        painter.setBrush(QColor(fill))
        painter.drawRoundedRect(rect.adjusted(.5, .5, -.5, -.5), radius, radius)

    for target, rect, color, parts in cards:
        if rect is not None:
            rounded(rect, 12, C["surface"], "border_strong")
            if color:
                center = QPointF(rect.left() + 34, rect.center().y())
                wash = QColor(C[color])
                wash.setAlpha(32)
                rounded(QRectF(center.x()-20, center.y()-20, 40, 40), 9, wash)
                draw_line_icon(painter, "file", center, C[color], size=23, width=1.25)
        for action, area, _, label in parts:
            hot = hover and hover[:2] == (target, action)
            down = hot and pressed and pressed[:2] == (target, action)
            fill = C["pressed" if down else "hover"]
            if action == "open":
                rounded(area, 7, C["accent_hi" if hot and not down else "accent"])
                if area.right() - label.right() > COMPACT_PAD:
                    draw_line_icon(painter, "open", QPointF(label.right()+16, label.center().y()), C["on_accent"], size=14)
            else:
                rounded(area, 7, fill if hot else C["surface"], "border_hover" if hot else "border_strong")
                if action == "all":
                    draw_line_icon(painter, "download", QPointF(label.left()-14, label.center().y()),
                                   C["accent" if hot else "text_subtle"], size=15)


def show_menu(viewport, button, choose):
    from .widgets import round_popup

    menu = QMenu(viewport)
    round_popup(menu)
    menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    for action, label, icon in ACTIONS:
        item = menu.addAction(sidebar_icon(icon), label)
        item.setIconVisibleInMenu(True)
        item.setData(action)
    menu.triggered.connect(lambda item: choose(item.data()))
    size = menu.sizeHint()
    point = viewport.mapToGlobal(button.bottomRight().toPoint()) + QPoint(-size.width(), 4)
    if point.y() + size.height() > viewport.screen().availableGeometry().bottom():
        point.setY(viewport.mapToGlobal(button.topRight().toPoint()).y() - size.height() - 4)
    menu.popup(point)
