"""Desktop presentation widgets; charts use QPainter, with no web renderer."""
from __future__ import annotations

import html
import math
import re
import unicodedata
from urllib.parse import unquote

from pathlib import Path

from PySide6.QtCore import QEvent, Qt, QTimer, QUrl, Signal, QPoint, QPointF, QRect, QRectF, QSize
from PySide6.QtGui import (QTextLayout, QColor, QCursor, QDesktopServices, QFont, QFontMetrics, QFontMetricsF, QGuiApplication, QIcon, QImage, QImageReader, QPainter, QPainterPath, QPen,
                           QPixmap, QTextCursor, QTextDocument, QTextTable, QTextOption)
from PySide6.QtWidgets import (QApplication, QStyleOptionViewItem, QSlider, QVBoxLayout, QComboBox, QDoubleSpinBox, QSpinBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QListWidget, QMenu, QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy,
                               QStackedWidget, QStyle, QStyledItemDelegate, QTextBrowser, QToolTip, QWidget)

from . import media
from .markdown import CODE_BODY_PAD, CODE_HEAD_PAD, COPY_SCHEME, TABLE_PAD, mark_copied, named_targets, to_html as to_markdown_html
from .library import format_size
from .theme import STYLE, COLORS as C  # STYLE re-exported for existing imports


REPLYING_ROLE = Qt.ItemDataRole.UserRole + 1     # on a chat row: a reply is being written into this chat right now
KIND_ROLE = Qt.ItemDataRole.UserRole + 2         # what a sidebar row is: "chat", "folder" or "section"; UserRole holds its id
DEPTH_ROLE = Qt.ItemDataRole.UserRole + 3        # nesting level
OPEN_ROLE = Qt.ItemDataRole.UserRole + 4       # whether a folder is open
INDENT = 14


class ChatItemDelegate(QStyledItemDelegate):
    """Nested chat and folder rows with a reply indicator and a menu button."""
    DOTS = 28
    MARK = 18                                      # room kept for the dot
    CHEVRON = 42                                   # the chevron and folder at the start of a folder row

    def _marked(self, option):
        return bool(option.state & (QStyle.StateFlag.State_MouseOver | QStyle.StateFlag.State_Selected)) \
            and bool(option.state & QStyle.StateFlag.State_Enabled)

    def _buttons(self, option, kind) -> int:
        """The width the buttons at the right of a row take up, while they show."""
        if not self._marked(option) or kind == "section": return 0
        return self.DOTS

    def sizeHint(self, option, index):
        # Only the height matters. Left alone, a row is as wide as its whole title, and a title longer than the sidebar
        # makes the row wider than the visible list: the ⋯ at the row's right edge then sits off screen where it cannot
        # be seen, hovered or clicked. A zero width lets the list give every row exactly the viewport's width.
        size = super().sizeHint(option, index)
        size.setWidth(0)
        if index.data(KIND_ROLE) == "section": size.setHeight(26)
        return size

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        kind = index.data(KIND_ROLE) or "chat"
        if kind == "section": option.text = ""; return                                   # painted here, small
        replying, buttons = bool(index.data(REPLYING_ROLE)), self._buttons(option, kind)
        lead = self.CHEVRON if kind == "folder" else 0  # chat indentation is already in option.rect
        room = option.rect.width() - 16 - lead - buttons - (self.MARK if replying else 0)
        if lead or buttons or replying:       # leave room so long titles never run under the buttons or the marker
            option.text = option.fontMetrics.elidedText(option.text, Qt.TextElideMode.ElideRight, room)
        if kind == "folder": option.text = ""                                            # painted beside the chevron

    def paint(self, painter, option, index):
        kind = index.data(KIND_ROLE) or "chat"
        if kind == "section":
            painter.save()
            font = QFont(option.font); font.setPixelSize(10); font.setBold(True); painter.setFont(font)
            painter.setPen(QColor(C["text_muted"]))
            painter.drawText(option.rect.adjusted(8, 4, -8, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, str(index.data()))
            painter.restore(); return
        depth = index.data(DEPTH_ROLE) or 0
        lead = INDENT * depth + (26 if depth and kind == "chat" else 0)
        lead = min(lead, max(0, option.rect.width() - (125 if kind == "folder" else 95)))
        if lead:
            shifted = QStyleOptionViewItem(option); shifted.rect = option.rect.adjusted(lead, 0, 0, 0)
            super().paint(painter, shifted, index)
        else: super().paint(painter, option, index)
        marked, buttons = self._marked(option), self._buttons(option, kind)
        painter.save(); painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        middle = option.rect.center().y() + 0.5
        if kind == "folder":
            left = option.rect.left() + lead + 6
            draw_line_icon(painter, "chevron_down" if index.data(OPEN_ROLE) else "chevron_right", QPointF(left + 6, middle), C["text_muted"], size=11, width=1.4)
            draw_line_icon(painter, "folder", QPointF(left + 22, middle), C["text_muted"], size=14, width=1.3)
            replying = bool(index.data(REPLYING_ROLE))
            text = option.rect.adjusted(self.CHEVRON + lead, 0, -(buttons or 6) - (self.MARK if replying else 0), 0)
            painter.setPen(QColor(C["text"]))
            painter.drawText(text, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                             option.fontMetrics.elidedText(str(index.data()), Qt.TextElideMode.ElideRight, text.width()))
        if index.data(REPLYING_ROLE):                 # an accent dot: the reply is being written here, whichever chat is open
            painter.setPen(Qt.PenStyle.NoPen); painter.setBrush(QColor(C["accent"]))
            painter.drawEllipse(QPointF(option.rect.right() - (buttons or 6) - 8, middle), 3.5, 3.5)
        if marked:
            hovered = getattr(option.widget, "dots_row", -1) == index.row()
            area = QRect(option.rect.right() - self.DOTS, option.rect.top(), self.DOTS, option.rect.height())
            if hovered:
                face = QRect(area.center().x() - 11, area.center().y() - 11, 22, 22)
                painter.setPen(Qt.PenStyle.NoPen); painter.setBrush(QColor(C["pressed"])); painter.drawRoundedRect(face, 6, 6)
            painter.setPen(QColor(C["text"] if hovered else C["text_muted"]))
            painter.drawText(area, Qt.AlignmentFlag.AlignCenter, "\u22ef")
        painter.restore()


class ConversationList(QListWidget):
    """A draggable sidebar tree rendered as a flat list of visible rows."""
    folder_toggled = Signal(str)                 # a folder id
    chat_dropped = Signal(str, str, str, bool)   # chat id, target kind ("chat", "folder", "section", "end"), target id, below its middle
    folder_dropped = Signal(str, str, object)    # folder id, destination id, before/after or None to nest

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setItemDelegate(ChatItemDelegate(self))
        self.dots_row = -1                      # the row whose ⋯ button the pointer is over, or -1
        self._selection_locked = False
        self.draggable = True                   # off while the list is filtered by a search
        self._press = None                      # (kind, id, point) of a row being pressed
        self._drag = None                       # (kind, id) once it is being dragged
        self._drop = None                       # (row or -1 for the end, below its middle)
        self._scroller = QTimer(self); self._scroller.setInterval(40); self._scroller.timeout.connect(self._auto_scroll)

    def set_selection_locked(self, locked: bool):
        """While a reply is being written the open chat cannot change, but each chat's ⋯ menu stays usable.

        (The list used to be disabled instead, which also killed the ⋯ hover and click.)
        """
        if locked == self._selection_locked: return
        self._selection_locked = locked
        self.setProperty("locked", locked)                  # lets the style sheet stop hover-highlighting rows that will not open
        self.style().unpolish(self); self.style().polish(self)
        self.viewport().update()

    def selection_locked(self) -> bool:
        return self._selection_locked

    @staticmethod
    def kind(item) -> str:
        return item.data(KIND_ROLE) or "chat"

    # ---- the buttons on a row --------------------------------------------------------------------------------------

    def _button_at(self, position) -> str:
        item = self.itemAt(position)
        if item is None or self.kind(item) == "section": return ""
        row = self.visualItemRect(item)
        if position.x() >= row.right() - ChatItemDelegate.DOTS: return "dots"
        return ""

    def _set_hover(self, position):
        name = self._button_at(position) if position is not None else ""
        row = self.row(self.itemAt(position)) if name else -1
        if row != self.dots_row:
            self.dots_row = row
            self.viewport().setCursor(Qt.CursorShape.PointingHandCursor if name else Qt.CursorShape.ArrowCursor)
            self.viewport().update()

    def sync_hover(self):
        """Re-read what is under the pointer. The rows move under a resting pointer when the list is rebuilt or scrolled."""
        self._set_hover(self.viewport().mapFromGlobal(QCursor.pos()) if self.viewport().underMouse() else None)

    def scrollContentsBy(self, dx, dy):
        super().scrollContentsBy(dx, dy)
        self.sync_hover()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.EnabledChange: self._set_hover(None)    # a disabled list has no live ⋯ and must not keep a pointing hand

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self._set_hover(None)

    def keyPressEvent(self, event):
        if self._drag is not None and event.key() == Qt.Key.Key_Escape:
            self._end_drag(); event.accept(); return
        item = self.currentItem()
        if item is not None and self.kind(item) == "folder" and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.folder_toggled.emit(item.data(Qt.ItemDataRole.UserRole)); event.accept(); return
        if self._selection_locked and event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down, Qt.Key.Key_PageUp, Qt.Key.Key_PageDown,
                                                       Qt.Key.Key_Home, Qt.Key.Key_End):
            event.accept(); return                          # arrow keys would open another chat mid-reply
        super().keyPressEvent(event)

    # ---- clicking and dragging -------------------------------------------------------------------------------------

    def mousePressEvent(self, event):
        # A context-menu action should not switch away from an unsent draft
        # or clear a temporary chat before the user chooses an action.
        if event.button() == Qt.MouseButton.RightButton:
            event.accept()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event); return
        position = event.position().toPoint()
        item = self.itemAt(position)
        event.accept()
        if item is None: return
        button = self._button_at(position)
        if button == "dots":                                # the ⋯ button opens the same menu as right-click
            self.customContextMenuRequested.emit(position); return
        if self.kind(item) == "section": return
        # The row is opened when the button is let go, so that dragging a chat does not open it.
        self._press = (self.kind(item), item.data(Qt.ItemDataRole.UserRole), position)

    def mouseMoveEvent(self, event):
        position = event.position().toPoint()
        if self._press is not None and event.buttons() & Qt.MouseButton.LeftButton:
            if self._drag is None and self.draggable and (position - self._press[2]).manhattanLength() >= QApplication.startDragDistance():
                self._drag = self._press[:2]
                self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor); self._scroller.start()
            if self._drag is not None:
                self._drop = self._target(position); self.viewport().update()
            return
        super().mouseMoveEvent(event)
        self._set_hover(position)

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            super().mouseReleaseEvent(event); return
        press, drag, drop = self._press, self._drag, self._drop
        self._press = None
        position = event.position().toPoint()
        event.accept()
        if drag is not None:
            self._end_drag()
            if drop is not None and self.viewport().rect().adjusted(-20, -20, 20, 20).contains(position): self._dropped(drag, drop)
            return
        if press is None: return
        item = self.itemAt(position)
        if item is None or item.data(Qt.ItemDataRole.UserRole) != press[1] or self.kind(item) != press[0]: return
        if press[0] == "folder": self.folder_toggled.emit(press[1])
        elif not self._selection_locked:                    # the row itself does nothing until the reply has finished
            self.setFocus(Qt.FocusReason.MouseFocusReason); self.setCurrentItem(item)

    def _end_drag(self):
        self._press = self._drag = self._drop = None
        self._scroller.stop()
        self.viewport().setCursor(Qt.CursorShape.ArrowCursor); self.viewport().update()

    def _target(self, position):
        """(row, below its middle) a drag at `position` would drop on, row -1 meaning after everything; None if nowhere."""
        item = self.itemAt(position)
        if item is None:
            return (-1, True) if self.count() and position.y() > self.visualItemRect(self.item(self.count() - 1)).bottom() else None
        rect = self.visualItemRect(item)
        below = position.y() > rect.center().y()
        if self._drag[0] == "folder":
            if self.kind(item) == "section": return (self.row(item), None)
            if self.kind(item) != "folder": return None
            if abs(position.y() - rect.center().y()) <= 6: below = None
        return (self.row(item), below)

    def _dropped(self, drag, drop):
        kind, key = drag
        row, below = drop
        item = self.item(row) if row >= 0 else None
        if kind == "folder":
            target = item.data(Qt.ItemDataRole.UserRole) if item and self.kind(item) == "folder" else ""
            self.folder_dropped.emit(key, target, below)
            return
        if item is None: self.chat_dropped.emit(key, "end", "", True)
        else: self.chat_dropped.emit(key, self.kind(item), item.data(Qt.ItemDataRole.UserRole) or "", below)

    def _auto_scroll(self):
        """Dragging near the top or bottom edge scrolls the list."""
        if self._drag is None: return
        position = self.viewport().mapFromGlobal(QCursor.pos())
        bar = self.verticalScrollBar()
        step = -1 if 0 <= position.y() < 24 else 1 if self.viewport().height() - 24 < position.y() <= self.viewport().height() else 0
        if step: bar.setValue(bar.value() + step * max(1, bar.singleStep()))

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._drag is None or self._drop is None: return
        row, below = self._drop
        item = self.item(row if row >= 0 else self.count() - 1)
        if item is None or item.isHidden(): return
        rect = self.visualItemRect(item)
        painter = QPainter(self.viewport()); painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(C["accent"]), 2))
        if row >= 0 and (below is None or self._drag[0] == "chat" and self.kind(item) != "chat"):        # into a folder or under a heading: ring the row
            painter.drawRoundedRect(QRectF(rect).adjusted(2, 2, -2, -2), 6, 6)
        else:
            y = rect.bottom() if below else rect.top() + 1
            painter.drawLine(QPointF(rect.left() + 6, y), QPointF(rect.right() - 6, y))
        painter.end()


class DropdownButton(QPushButton):
    """A button that looks like a drop-down: the label on the left (elided when long) and a chevron on the right.

    It opens whatever the owner connects to `clicked`. The label is painted rather than set as the button text so
    that a long model name is cut with an ellipsis instead of widening the header.
    """
    CHEVRON = 30                                   # room kept on the right for the chevron
    COMPACT_MIN, COMPACT_MAX = 92, 240             # a compact button (the one beside Send) stays between these widths and elides a long name

    def __init__(self, parent=None, *, compact: bool = False):
        super().__init__(parent)
        self.setObjectName("dropdown")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._label, self._placeholder, self._compact = "", False, compact
        if compact:
            self.CHEVRON = 24
            font = self.font(); font.setPixelSize(12); self.setFont(font)       # the same size as the Send button's text
            self.setMaximumWidth(self.COMPACT_MAX)

    def set_label(self, text: str, *, placeholder: bool = False):
        self._label, self._placeholder = text, placeholder
        self.setAccessibleName(text)
        self.updateGeometry(); self.update()

    def label(self) -> str:
        return self._label

    def sizeHint(self) -> QSize:
        hint = super().sizeHint()
        floor = 30 if self._compact else 38
        return QSize(self.fontMetrics().horizontalAdvance(self._label) + (24 if self._compact else 18) + self.CHEVRON, max(hint.height(), floor))

    def minimumSizeHint(self) -> QSize:
        return QSize(self.COMPACT_MIN if self._compact else 140, max(super().minimumSizeHint().height(), 30 if self._compact else 38))

    def paintEvent(self, event):
        super().paintEvent(event)                  # no button text is set: the style sheet draws just the box
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.isEnabled(): color = C["text_disabled"]
        elif self._placeholder: color = C["text_subtle"]
        else: color = C["text"]
        painter.setPen(QColor(color))
        area = self.rect().adjusted(12 if self._compact else 14, 0, -self.CHEVRON, 0)
        painter.drawText(area, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                         self.fontMetrics().elidedText(self._label, Qt.TextElideMode.ElideRight, area.width()))
        cx, cy = self.width() - (14 if self._compact else 17), self.height() / 2       # chevron
        painter.setPen(QPen(QColor(C["text_disabled"] if not self.isEnabled() else C["text_muted"]), 1.6,
                            Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.drawPolyline([QPointF(cx - 4, cy - 2), QPointF(cx, cy + 2), QPointF(cx + 4, cy - 2)])


class PaneToggle(QPushButton):
    """The button that hides or shows a side panel.

    Its icon is a miniature window with the panel drawn down one side: the panel is filled while it is showing and
    left as an outline while it is hidden. It is painted, in the theme's colors, rather than set as text or an image.
    """

    def __init__(self, side: str, parent=None):
        super().__init__(parent)
        assert side in ("left", "right")
        self.side, self._open = side, True
        self.setObjectName("paneToggle")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(38, 38)                  # the same height as the other buttons in the chat header

    def set_open(self, open_: bool):
        self._open = open_
        self.update()

    def is_open(self) -> bool:
        return self._open

    def paintEvent(self, event):
        super().paintEvent(event)                  # the style sheet draws the box; the icon goes on top
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor(C["text_disabled"] if not self.isEnabled() else C["text"] if self.underMouse() else C["text_subtle"])
        frame = QRectF(0, 0, 18, 14); frame.moveCenter(QRectF(self.rect()).center())
        pane = QRectF(frame.left() if self.side == "left" else frame.right() - 6, frame.top(), 6, frame.height())
        if self._open:
            fill = QColor(color); fill.setAlpha(110)
            painter.setPen(Qt.PenStyle.NoPen); painter.setBrush(fill)
            clip = QPainterPath(); clip.addRoundedRect(frame, 3, 3)
            painter.save(); painter.setClipPath(clip); painter.drawRect(pane); painter.restore()
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(color, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.drawRoundedRect(frame, 3, 3)
        edge = pane.right() if self.side == "left" else pane.left()
        painter.drawLine(QPointF(edge, frame.top()), QPointF(edge, frame.bottom()))


def line_icon(kind: str) -> QPainterPath:
    """The outline of one small icon, drawn in a 16 x 16 box (stroke it; do not fill it)."""
    p = QPainterPath()
    if kind == "copy":
        p.addRoundedRect(QRectF(1.5, 5.5, 9, 9), 2, 2)                                 # the front sheet
        p.moveTo(5.5, 5.5); p.lineTo(5.5, 3.5); p.quadTo(5.5, 1.5, 7.5, 1.5)           # the sheet behind it
        p.lineTo(12.5, 1.5); p.quadTo(14.5, 1.5, 14.5, 3.5); p.lineTo(14.5, 8.5)
        p.quadTo(14.5, 10.5, 12.5, 10.5); p.lineTo(10.5, 10.5)
    elif kind == "check":
        p.moveTo(3, 8.5); p.lineTo(6.5, 12); p.lineTo(13, 4.5)
    elif kind == "edit":
        p.moveTo(2.5, 13.5); p.lineTo(3.2, 10.2); p.lineTo(11.3, 2.1); p.quadTo(12, 1.4, 12.8, 2.1)
        p.lineTo(13.9, 3.2); p.quadTo(14.6, 3.9, 13.9, 4.6); p.lineTo(5.8, 12.7); p.closeSubpath()
        p.moveTo(9.8, 3.7); p.lineTo(12.3, 6.2)
    elif kind == "branch":
        for cx, cy in ((4.5, 3.2), (4.5, 12.8), (11.5, 4.6)): p.addEllipse(QPointF(cx, cy), 1.7, 1.7)
        p.moveTo(4.5, 4.9); p.lineTo(4.5, 11.1)                                         # the trunk
        p.moveTo(11.5, 6.3); p.lineTo(11.5, 7); p.quadTo(11.5, 8.6, 9.9, 8.6); p.lineTo(6.1, 8.6)   # the branch rejoining it
        p.quadTo(4.5, 8.6, 4.5, 10)
    elif kind == "trash":
        p.moveTo(2.5, 4); p.lineTo(13.5, 4); p.moveTo(6, 4); p.lineTo(6, 2.5); p.lineTo(10, 2.5); p.lineTo(10, 4)
        p.moveTo(3.8, 4.5); p.lineTo(4.6, 13); p.quadTo(4.7, 14.2, 5.9, 14.2); p.lineTo(10.1, 14.2)
        p.quadTo(11.3, 14.2, 11.4, 13); p.lineTo(12.2, 4.5)
        p.moveTo(6.8, 7); p.lineTo(6.8, 11.2); p.moveTo(9.2, 7); p.lineTo(9.2, 11.2)
    elif kind == "regenerate":                                                           # a circle of arrow, open at the top right
        circle = QRectF(2.5, 2.5, 11, 11)
        p.arcMoveTo(circle, 40); p.arcTo(circle, 40, 285)
        p.moveTo(10.2, 0.9); p.lineTo(12.6, 3.7); p.lineTo(9.1, 4.7)                     # the arrowhead, at the end of the arc's start
    elif kind == "arrow":                                                                # points right
        p.moveTo(2.5, 8); p.lineTo(13, 8); p.moveTo(8.6, 3.6); p.lineTo(13, 8); p.lineTo(8.6, 12.4)
    elif kind == "download":                                                             # an arrow into a tray
        p.moveTo(8, 2); p.lineTo(8, 10.2); p.moveTo(4.8, 7.2); p.lineTo(8, 10.4); p.lineTo(11.2, 7.2)
        p.moveTo(2.5, 11.5); p.lineTo(2.5, 13.5); p.lineTo(13.5, 13.5); p.lineTo(13.5, 11.5)
    elif kind == "plus":
        p.moveTo(8, 3.5); p.lineTo(8, 12.5); p.moveTo(3.5, 8); p.lineTo(12.5, 8)
    elif kind == "chevron_down":
        p.moveTo(3.5, 6); p.lineTo(8, 10.5); p.lineTo(12.5, 6)
    elif kind == "chevron_right":
        p.moveTo(6, 3.5); p.lineTo(10.5, 8); p.lineTo(6, 12.5)
    elif kind == "close":
        p.moveTo(3.5, 3.5); p.lineTo(12.5, 12.5); p.moveTo(12.5, 3.5); p.lineTo(3.5, 12.5)
    elif kind == "search":
        p.addEllipse(QPointF(6.75, 6.75), 4.75, 4.75)
        p.moveTo(10.25, 10.25); p.lineTo(14, 14)
    elif kind == "folder":
        p.moveTo(2, 12.5); p.lineTo(2, 3.5); p.lineTo(6.2, 3.5); p.lineTo(7.8, 5.2); p.lineTo(14, 5.2); p.lineTo(14, 12.5); p.closeSubpath()
    elif kind == "new_folder":
        p.moveTo(2, 12.5); p.lineTo(2, 3.5); p.lineTo(6.2, 3.5); p.lineTo(7.8, 5.2); p.lineTo(14, 5.2); p.lineTo(14, 12.5); p.closeSubpath()
        p.moveTo(8, 6.9); p.lineTo(8, 10.9); p.moveTo(6, 8.9); p.lineTo(10, 8.9)
    elif kind == "speaker":                                                              # a cone and two sound waves
        p.moveTo(2, 6); p.lineTo(4.6, 6); p.lineTo(8, 3.2); p.lineTo(8, 12.8); p.lineTo(4.6, 10); p.lineTo(2, 10); p.closeSubpath()
        p.moveTo(10.2, 5.8); p.quadTo(11.8, 8, 10.2, 10.2); p.moveTo(12.1, 4); p.quadTo(15, 8, 12.1, 12)
    return p


def draw_line_icon(painter: QPainter, kind: str, center: QPointF, color, size: float = 16.0, width: float = 1.5):
    """Stroke one of the `line_icon` shapes with its middle at `center`."""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.translate(center.x() - size / 2, center.y() - size / 2); painter.scale(size / 16, size / 16)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(QColor(color), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    painter.drawPath(line_icon(kind))
    painter.restore()


def sidebar_icon(kind):
    pixmap = QPixmap(32, 32)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    draw_line_icon(painter, kind, QPointF(16, 16), C["text_subtle"], size=32)
    painter.end()
    pixmap.setDevicePixelRatio(2)
    return QIcon(pixmap)


class LineIconButton(QPushButton):
    """A small square button that shows one of the `line_icon` drawings, or a round one with the drawing inside a circle
    (``circle=True``: the plus button that attaches pictures)."""
    def __init__(self, kind: str, size: int = 30, parent=None, *, circle: bool = False):
        super().__init__(parent)
        self.setObjectName("iconButton"); self._kind, self._circle = kind, circle
        self.setFixedSize(size, size); self.setCursor(Qt.CursorShape.PointingHandCursor)

    def _paint_circle(self):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        on, hover = self.isEnabled(), self.underMouse() and self.isEnabled()
        painter.setPen(QPen(QColor(C["accent"] if hover else C["border_strong"] if on else C["border"]), 1.2))
        painter.setBrush(QColor(C["hover"]) if hover else Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QRectF(self.rect()).adjusted(1, 1, -1, -1))
        color = C["accent"] if hover else C["text"] if on else C["text_disabled"]
        draw_line_icon(painter, self._kind, QPointF(self.width() / 2, self.height() / 2), color, size=13, width=1.7)
        painter.end()

    def paintEvent(self, event):
        if self._circle: self._paint_circle(); return               # drawn entirely here: no square style background behind a circle
        super().paintEvent(event)                                   # the style draws the hover background
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        on = self.isCheckable() and self.isChecked()                # a switch that is on: an accent wash and an accent icon, like the Think button
        if on:
            wash = QColor(C["accent"]); wash.setAlphaF(0.16 if self.isEnabled() else 0.08)
            painter.setPen(QPen(QColor(C["accent"]) if self.isEnabled() else QColor(C["border"]), 1)); painter.setBrush(wash)
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 8, 8)
        color = C["accent"] if on and self.isEnabled() else C["text_disabled"] if not self.isEnabled() else C["text"] if self.underMouse() else C["text_muted"]
        draw_line_icon(painter, self._kind, QPointF(self.width() / 2, self.height() / 2), color, size=16, width=1.6)
        painter.end()


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp")
THUMB = 56                                         # a picture waiting in the message box, in pixels square


def rounded_thumbnail(image: QImage, height: int, radius: int = 10, max_width: int = 0) -> QImage:
    """A picture scaled to `height` (and no wider than `max_width`, if given) with rounded corners, for a bubble or the message box."""
    scaled = image.scaledToHeight(height, Qt.TransformationMode.SmoothTransformation)
    if max_width and scaled.width() > max_width:
        scaled = image.scaledToWidth(max_width, Qt.TransformationMode.SmoothTransformation)
    out = QImage(scaled.size(), QImage.Format.Format_ARGB32_Premultiplied); out.fill(Qt.GlobalColor.transparent)
    painter = QPainter(out); painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    clip = QPainterPath(); clip.addRoundedRect(QRectF(out.rect()), radius, radius)
    painter.setClipPath(clip); painter.drawImage(0, 0, scaled); painter.end()
    return out


class AttachmentStrip(QWidget):
    """What is attached to the message being written: rounded thumbnails for pictures and a small card for each text
    file, above the box, each with a close button. They wrap onto further rows when the box is narrow.

    Hidden while there is nothing. ``set_items`` takes dicts with ``name`` and either a ``thumb`` QImage, or
    ``kind="file"`` and a ``detail`` line; ``removed`` reports the position of the one whose button was pressed.
    """
    removed = Signal(int)
    GAP, CLOSE, FILE_WIDTH = 8, 18, 180

    def __init__(self, parent=None):
        super().__init__(parent)
        self._items: list[dict] = []
        self._hover = -1
        self._rects: list[QRectF] = []
        self.setFixedHeight(THUMB + 8); self.setMouseTracking(True); self.setVisible(False)

    @staticmethod
    def _tile(image) -> QImage | None:
        """A picture as the square, rounded tile shown here: scaled to cover the square, then cut from its middle."""
        if not isinstance(image, QImage) or image.isNull(): return None
        cover = image.scaled(THUMB, THUMB, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
        return rounded_thumbnail(cover.copy((cover.width() - THUMB) // 2, (cover.height() - THUMB) // 2, THUMB, THUMB), THUMB, 9)

    def set_items(self, items: list[dict]):
        self._items = [{**item, "tile": self._tile(item.get("thumb"))} for item in items]       # cut once here, not on every repaint
        self._hover = -1
        self.setVisible(bool(items)); self._arrange(); self.update()

    def _arrange(self):
        x, y, rects = 2, 6, []
        for item in self._items:
            width = self.FILE_WIDTH if item.get("kind") == "file" else THUMB
            if rects and x + width + 6 > self.width(): x, y = 2, y + THUMB + self.GAP
            rects.append(QRectF(x, y, width, THUMB)); x += width + self.GAP
        self._rects = rects
        self.setFixedHeight(y + THUMB + 2)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width(): self._arrange()

    def _rect(self, i: int) -> QRectF:
        return self._rects[i]

    def _close_rect(self, i: int) -> QRectF:
        r = self._rect(i)
        return QRectF(r.right() - self.CLOSE / 2 - 2, r.top() - self.CLOSE / 2 + 2, self.CLOSE, self.CLOSE)

    def _at(self, point) -> int:
        for i in range(len(self._items)):
            if self._close_rect(i).contains(QPointF(point)): return i
        return -1

    def _paint_file(self, painter: QPainter, rect: QRectF, item: dict):
        painter.setPen(Qt.PenStyle.NoPen); painter.setBrush(QColor(C["control"]))
        painter.drawRoundedRect(rect, 9, 9)
        badge = QRectF(rect.left() + 8, rect.top() + 9, 36, rect.height() - 18)
        painter.setBrush(QColor(C["surface"])); painter.drawRoundedRect(badge, 6, 6)
        name = str(item.get("name", "file"))
        kind = name.rsplit(".", 1)[-1][:4].upper() if "." in name.strip(".") else "TXT"
        font = QFont(self.font()); font.setPixelSize(10); font.setBold(True); painter.setFont(font)
        painter.setPen(QColor(C["accent"])); painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, kind)
        left, width = badge.right() + 8, rect.right() - badge.right() - 18
        font = QFont(self.font()); font.setPixelSize(12); painter.setFont(font)
        painter.setPen(QColor(C["text"]))
        painter.drawText(QRectF(left, rect.top() + 9, width, 19), Qt.AlignmentFlag.AlignVCenter,
                         painter.fontMetrics().elidedText(name, Qt.TextElideMode.ElideMiddle, int(width)))
        font.setPixelSize(10); painter.setFont(font); painter.setPen(QColor(C["text_muted"]))
        painter.drawText(QRectF(left, rect.top() + 29, width, 17), Qt.AlignmentFlag.AlignVCenter,
                         painter.fontMetrics().elidedText(str(item.get("detail", "")), Qt.TextElideMode.ElideRight, int(width) + 8))

    def paintEvent(self, event):
        painter = QPainter(self); painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for i, item in enumerate(self._items):
            rect = self._rect(i)
            if item.get("kind") == "file": self._paint_file(painter, rect, item)
            elif item.get("tile") is not None: painter.drawImage(rect.topLeft(), item["tile"])
            painter.setPen(QPen(QColor(C["border_strong"]), 1)); painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), 9, 9)
            close = self._close_rect(i)
            painter.setPen(QPen(QColor(C["border_strong"]), 1)); painter.setBrush(QColor(C["hover"] if self._hover == i else C["surface"]))
            painter.drawEllipse(close)
            draw_line_icon(painter, "close", close.center(), C["text"] if self._hover == i else C["text_muted"], size=10, width=1.5)
        painter.end()

    def mouseMoveEvent(self, event):
        hover = self._at(event.position().toPoint())
        if hover != self._hover: self._hover = hover; self.update()
        self.setCursor(Qt.CursorShape.PointingHandCursor if hover >= 0 else Qt.CursorShape.ArrowCursor)

    def leaveEvent(self, event):
        self._hover = -1; self.update()

    def mouseReleaseEvent(self, event):
        i = self._at(event.position().toPoint())
        if i >= 0 and event.button() == Qt.MouseButton.LeftButton: self.removed.emit(i)

    def event(self, event):
        if event.type() == QEvent.Type.ToolTip:
            i = self._at(event.pos())
            if i >= 0: QToolTip.showText(event.globalPos(), "Remove " + self._items[i].get("name", "picture"), self); return True
        return super().event(event)


class _Chevron(QWidget):
    """The arrow at the right of a section header: down while the section is open, right while it is folded."""
    def __init__(self, header):
        super().__init__(header)
        self._header = header; self.setFixedSize(16, 16); self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def paintEvent(self, event):
        painter = QPainter(self); painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        draw_line_icon(painter, "chevron_down" if self._header._expanded else "chevron_right", QPointF(8, 8),
                       C["text"] if self._header.underMouse() else C["text_muted"], size=14, width=1.6)
        painter.end()


class CollapsibleSection(QFrame):
    """A titled group of settings in a rounded outline that can be folded away by clicking its header.

    Put what belongs in the section into ``body`` (a layout). ``trailing`` is a widget kept at the right of the header
    (a Reset link) that still works while the section is folded. ``toggled`` reports the new state, True when open.
    """
    toggled = Signal(bool)

    def __init__(self, title: str, trailing: QWidget | None = None, *, expanded: bool = True, parent=None):
        super().__init__(parent)
        self.setObjectName("settingsSection"); self.title = title; self._expanded = True
        box = QVBoxLayout(self); box.setContentsMargins(0, 0, 0, 0); box.setSpacing(0)
        self.header = _SectionHeader(title, trailing); self.header.clicked.connect(lambda: self.set_expanded(not self._expanded))
        box.addWidget(self.header)
        self.content = QWidget(); self.content.setObjectName("settingsSectionBody")
        self.body = QVBoxLayout(self.content); self.body.setContentsMargins(10, 2, 10, 12); self.body.setSpacing(9)
        box.addWidget(self.content)
        self.set_expanded(expanded)

    def is_expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, expanded: bool):
        changed = expanded != self._expanded
        self._expanded = expanded
        self.content.setVisible(expanded); self.header.set_expanded(expanded)
        if changed: self.toggled.emit(expanded)


class _SectionHeader(QWidget):
    """The clickable title row of a `CollapsibleSection`: title, an optional trailing widget, and a chevron."""
    clicked = Signal()

    def __init__(self, title: str, trailing: QWidget | None):
        super().__init__()
        self.setObjectName("settingsSectionHeader"); self._expanded = True; self._title = title
        self.setCursor(Qt.CursorShape.PointingHandCursor); self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(f"{title.title()} section")
        row = QHBoxLayout(self); row.setContentsMargins(12, 9, 10, 6); row.setSpacing(6)
        self._label = QLabel(title); self._label.setObjectName("eyebrow"); self._label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        row.addWidget(self._label); row.addStretch(1)
        if trailing is not None: row.addWidget(trailing)
        self._chevron = _Chevron(self); row.addWidget(self._chevron)
        self.set_expanded(True)

    def set_expanded(self, expanded: bool):
        self._expanded = expanded
        self.setToolTip(("Fold " if expanded else "Unfold ") + self._title.title()); self._chevron.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()): self.clicked.emit()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter): self.clicked.emit()
        else: super().keyPressEvent(event)

    def enterEvent(self, event):
        self._chevron.update()

    def leaveEvent(self, event):
        self._chevron.update()


class SendStopButton(QPushButton):
    """One button for both jobs: "Send" with an arrow while idle, "Stop" with a square while a reply is being written.

    The arrow and the square are painted in the theme's colors (see `restyle`), after the word.
    """
    ICON, GAP = 14, 5                              # the icon is drawn GAP pixels in from the left of its box: that is the space after the word
    LABELS = {"send": "Send", "stop": "Stop"}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("primary")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft)       # puts the icon after the word, whatever the language
        self.setIconSize(QSize(self.ICON + self.GAP, self.ICON))
        self._mode = "send"
        self.set_mode("send")

    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str):
        assert mode in self.LABELS
        self._mode = mode
        self.setText(self.LABELS[mode])
        self.setIcon(self._icon(mode))
        self.setAccessibleName("Stop response" if mode == "stop" else "Send message")
        self.setToolTip("Stop the reply that is being written" if mode == "stop" else "Send message (Enter)")

    def sizeHint(self) -> QSize:
        """Both words get the room of the wider one, so the button does not change size when it changes job."""
        hint, metrics, flags = super().sizeHint(), self.fontMetrics(), Qt.TextFlag.TextShowMnemonic.value      # measured the way the style measures a button's text
        widest = max(metrics.size(flags, text).width() for text in self.LABELS.values())
        return QSize(hint.width() - metrics.size(flags, self.text()).width() + widest, hint.height())

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def restyle(self):
        """The icon colors come from the palette; redraw them after a theme change."""
        self.setIcon(self._icon(self._mode))

    def _icon(self, mode: str) -> QIcon:
        icon, scale = QIcon(), 2
        for state, color in ((QIcon.Mode.Normal, C["on_accent"]), (QIcon.Mode.Disabled, C["accent_disabled_text"])):
            pixmap = QPixmap((self.ICON + self.GAP) * scale, self.ICON * scale); pixmap.fill(Qt.GlobalColor.transparent); pixmap.setDevicePixelRatio(scale)
            painter = QPainter(pixmap); painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            centre = QPointF(self.GAP + self.ICON / 2, self.ICON / 2)
            if mode == "stop":
                painter.setPen(Qt.PenStyle.NoPen); painter.setBrush(QColor(color))
                painter.drawRoundedRect(QRectF(centre.x() - 4.5, centre.y() - 4.5, 9, 9), 1.8, 1.8)
            else:
                draw_line_icon(painter, "arrow", centre, color, size=self.ICON, width=1.9)
            painter.end(); icon.addPixmap(pixmap, state)
        return icon


class ThinkButton(QPushButton):
    """The Think switch under the message box.

    For a model with one thinking mode it is a plain toggle that reads "Think". For a model with several thinking
    levels (``set_levels``) a click opens a drop-up list above the button instead, and the button then reads
    "Think: Medium" (or whichever level is picked). A model that can also have thinking switched off gets an Off row.
    """
    OFF = "off"
    level_changed = Signal(str)                    # the level that was picked, or OFF

    def __init__(self, parent=None):
        super().__init__("Think", parent)
        self.setObjectName("thinkToggle"); self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._levels, self._level, self._can_off = (), "", False
        self.clicked.connect(self._clicked)

    # ---- levels
    def has_levels(self) -> bool:
        return bool(self._levels)

    def levels(self) -> tuple:
        return self._levels

    def level(self) -> str:
        """The picked level (or OFF); empty for a button that is a plain toggle."""
        return self._level if self._levels else ""

    def set_levels(self, levels, level: str = "", can_off: bool = False):
        """Make the button a level picker (or, with no levels, a plain toggle again). Does not emit level_changed."""
        self._levels, self._can_off = tuple(levels), bool(can_off) and bool(levels)
        if not self._levels:
            self._level = ""
            self.setText("Think")
            return
        choices = self._levels + ((self.OFF,) if self._can_off else ())
        self._level = level if level in choices else "medium" if "medium" in choices else self._levels[len(self._levels) // 2]
        self._sync()

    def set_level(self, level: str):
        if self._levels and level in self._levels + ((self.OFF,) if self._can_off else ()):
            self._level = level
            self._sync()

    def _sync(self):
        on = self._level != self.OFF
        self.setText(f"Think: {self._level.capitalize()}" if on else "Think")
        self.setChecked(on)

    # ---- behaviour
    def nextCheckState(self):
        if not self._levels: super().nextCheckState()      # a level picker is not flipped by a click: it opens its list

    def _clicked(self):
        if not self._levels: return
        menu = QMenu(self); round_popup(menu); menu.setObjectName("thinkMenu")
        picked = {}
        for level in ((self.OFF,) if self._can_off else ()) + self._levels:
            action = menu.addAction(level.capitalize()); action.setCheckable(True); action.setChecked(level == self._level)
            picked[action] = level
        height = menu.sizeHint().height()
        chosen = menu.exec(self.mapToGlobal(QPoint(0, -height - 6)))           # opens upward from the button
        level = picked.get(chosen)
        if level is not None:
            self.set_level(level); self.level_changed.emit(level)
        self.setChecked(self._level != self.OFF)                                # keep the look in step with the pick


class PageStack(QStackedWidget):
    """A stack of pages that asks for the same width whichever page is showing.

    Every page can be narrowed to `MIN_WIDTH`, so the window has one minimum width on every screen and can always be
    snapped to half of a screen. A page that needs more room than it is given (Train's side-by-side panels, say) scrolls
    sideways instead of holding the whole window wide: each page lives inside a scroll area that only shows a scroll
    bar when the page really cannot fit. The pages themselves are what `widget`, `currentWidget` and `indexOf` hand
    back, as if the scroll areas were not there. `resized` lets the window re-fit anything that depends on how much room
    the page has.
    """
    resized = Signal()
    MIN_WIDTH = 420                                # the narrowest any page is made to be

    def __init__(self, parent=None):
        super().__init__(parent)
        self.currentChanged.connect(lambda _index: self.updateGeometry())

    def addWidget(self, page: QWidget) -> int:
        scroller = QScrollArea(); scroller.setObjectName("pageScroll"); scroller.setFrameShape(QFrame.Shape.NoFrame)
        scroller.setWidgetResizable(True); scroller.setWidget(page)
        page.setAutoFillBackground(False)           # QScrollArea paints its widget; the page keeps drawing nothing of its own
        return super().addWidget(scroller)

    @staticmethod
    def _page(scroller: QWidget | None) -> QWidget | None:
        return scroller.widget() if isinstance(scroller, QScrollArea) else scroller

    def widget(self, index: int) -> QWidget | None:
        return self._page(super().widget(index))

    def currentWidget(self) -> QWidget | None:
        return self._page(super().currentWidget())

    def indexOf(self, page: QWidget) -> int:
        return next((n for n in range(self.count()) if self.widget(n) is page), -1)

    def minimumSizeHint(self) -> QSize:
        page = self.currentWidget()
        if page is None: return super().minimumSizeHint()
        return QSize(self.MIN_WIDTH, page.minimumSizeHint().height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.resized.emit()


class ShrinkableLabel(QLabel):
    """A label that gives up width instead of holding its layout wide: squeezed, its text ends in an ellipsis.

    It still asks for the whole text when there is room, so a layout that sizes things by `sizeHint` is unchanged."""
    MIN_WIDTH = 64

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)

    def minimumSizeHint(self) -> QSize:
        hint = super().sizeHint()
        return QSize(min(self.MIN_WIDTH, hint.width()), hint.height())

    def paintEvent(self, event):
        room = self.contentsRect().width()
        if QFontMetrics(self.font()).horizontalAdvance(self.text()) <= room:
            if self.toolTip() == self.text(): self.setToolTip("")           # only the tip this label gave itself, never one set from outside
            return super().paintEvent(event)
        if not self.toolTip(): self.setToolTip(self.text())
        painter = QPainter(self)
        painter.setPen(self.palette().color(self.foregroundRole())); painter.setFont(self.font())
        painter.drawText(self.contentsRect(), int(self.alignment()), QFontMetrics(self.font()).elidedText(self.text(), Qt.TextElideMode.ElideRight, room))


class SidePanel(QFrame):
    """A side panel that is `width` wide when there is room and never holds the window wide when there is not.

    The window hides it (see `MainWindow._apply_panes`) once the page beside it would drop below `PageStack.MIN_WIDTH`;
    a plain fixed-width panel would instead add its whole width to the window's minimum.
    """
    def __init__(self, width: int, parent=None):
        super().__init__(parent)
        self._width = width
        self.setMaximumWidth(width)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)

    def sizeHint(self) -> QSize:
        return QSize(self._width, super().sizeHint().height())

    def minimumSizeHint(self) -> QSize:
        return QSize(0, super().minimumSizeHint().height())


class ReflowGrid(QGridLayout):
    """A grid whose minimum width is what its *stacked* arrangement needs, whichever arrangement it is in right now.

    A row that reflows reports the width of the arrangement it currently has. That made the window's minimum depend on
    its history: asked to jump straight to half the screen (as snapping does), the window was held at the minimum of
    the wide arrangement, and only afterwards found it could have been narrower. `floor` returns the narrow minimum.
    """
    def __init__(self, floor, parent=None):
        super().__init__(parent)
        self._floor = floor

    def minimumSize(self) -> QSize:
        size = super().minimumSize()
        return QSize(min(size.width(), self._floor()), size.height())


class ReflowRow(QWidget):
    """A row of buttons with one group at each end. When the row is too narrow for both groups, they stack.

    The first group stays at the left, the second moves to a line of its own at the right. Left as one row, a page's
    buttons would set how narrow the whole window can get. The row flips to stacked as soon as the two groups no longer
    fit side by side, so the window is free to keep shrinking, and back to one row once there is room for it again.
    """
    HYSTERESIS = 24

    def __init__(self, start, end, parent=None, *, spacing: int = 16):
        super().__init__(parent)
        self.start, self.end, self._stacked = QHBoxLayout(), QHBoxLayout(), False
        self.start.setSpacing(spacing); self.end.setSpacing(spacing)
        for widget in start: self.start.addWidget(widget)
        for widget in end: self.end.addWidget(widget)
        self.grid = ReflowGrid(lambda: max(self.start.minimumSize().width(), self.end.minimumSize().width()), self); self.grid.setContentsMargins(0, 0, 0, 0); self.grid.setColumnStretch(1, 1)
        self.grid.setHorizontalSpacing(spacing); self.grid.setVerticalSpacing(spacing)
        self._place()

    def _place(self):
        for layout in (self.start, self.end): self.grid.removeItem(layout)
        self.grid.addLayout(self.start, 0, 0, Qt.AlignmentFlag.AlignLeft)
        if self._stacked: self.grid.addLayout(self.end, 1, 0, 1, 3, Qt.AlignmentFlag.AlignRight)
        else: self.grid.addLayout(self.end, 0, 2, Qt.AlignmentFlag.AlignRight)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        needed = self.start.sizeHint().width() + self.end.sizeHint().width() + 2 * self.grid.horizontalSpacing()
        stacked = self._stacked
        if not stacked and self.width() <= needed: stacked = True
        elif stacked and self.width() > needed + self.HYSTERESIS: stacked = False
        if stacked != self._stacked:
            self._stacked = stacked; self._place(); self.updateGeometry()

    def is_stacked(self) -> bool:
        return self._stacked


class NoWheelComboBox(QComboBox):
    """A drop-down that only changes when it is opened and a row is chosen, never from the mouse wheel.

    Qt lets the wheel flip through a closed combo box's items, which silently changes a setting while the person is
    only scrolling the page. Ignoring the event hands it to the surrounding scroll area instead, so the page scrolls
    as expected. The open list is a separate popup window and keeps its own wheel scrolling.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)      # the default (WheelFocus) lets the wheel take keyboard focus too

    def wheelEvent(self, event):
        event.ignore()


def discard(widget) -> None:
    """Take a widget out of its window for good, so it cannot reappear as a window of its own.

    hide() comes first on purpose. A layout that has just added a widget queues "show it" for the next turn of the event
    loop; if the widget was detached (setParent(None)) before that turn, the queued show would open it as a separate
    top-level window. Hidden explicitly, that show is skipped.
    """
    widget.hide(); widget.setParent(None); widget.deleteLater()


class NoWheelSpinBox(QSpinBox):
    """A number box that changes only when it is typed into or its arrows are clicked, never from the mouse wheel.

    Same reason as NoWheelComboBox: the generation panel scrolls, and a wheel that lands on a box while the person is
    scrolling would quietly change temperature, top K or the context size. Ignoring the event hands it to the scroll area.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)      # the default (WheelFocus) lets the wheel take keyboard focus too

    def wheelEvent(self, event):
        event.ignore()


class NoWheelDoubleSpinBox(QDoubleSpinBox):
    """The decimal version of NoWheelSpinBox."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event):
        event.ignore()


class Composer(QPlainTextEdit):
    submitted = Signal()
    files_added = Signal(list)             # what was pasted or dropped into the box to attach: file paths (str) and QImages

    def __init__(self, parent=None, *, auto_size=False):
        super().__init__(parent)
        self._auto_size = auto_size
        self._sizing = False
        if auto_size:
            self.textChanged.connect(self._fit_content)
            self.document().documentLayout().documentSizeChanged.connect(self._fit_content)
            self._fit_content()

    def _fit_content(self):
        if not self._auto_size or self._sizing: return
        self._sizing = True
        try:
            lines = 0
            block = self.document().begin()
            while block.isValid() and lines < 7:
                # Force layout so wrapped lines count even after a large paste.
                self.document().documentLayout().blockBoundingRect(block)
                lines += max(1,block.layout().lineCount())
                block = block.next()
            height = math.ceil(lines*self.fontMetrics().lineSpacing()+2*self.document().documentMargin()+12)
            self.setFixedHeight(max(40,min(136,height)))
        finally:
            self._sizing = False

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if getattr(self,"_auto_size",False): self._fit_content()

    @staticmethod
    def _attachable(source) -> list:
        """What a clipboard or drop holds that can be attached: local files, else an image (a screenshot). Whether a
        file is a picture or text is for the window to decide."""
        files = [u.toLocalFile() for u in source.urls() if u.isLocalFile() and Path(u.toLocalFile()).is_file()] if source.hasUrls() else []
        if files: return files
        if source.hasImage():
            image = source.imageData()
            if isinstance(image, QImage) and not image.isNull(): return [image]
        return []

    def canInsertFromMimeData(self, source):
        return bool(self._attachable(source)) or super().canInsertFromMimeData(source)

    def insertFromMimeData(self, source):
        attached = self._attachable(source)
        if attached: self.files_added.emit(attached); return
        super().insertFromMimeData(source)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.submitted.emit()
            event.accept()
        else:
            super().keyPressEvent(event)


FOOTER_MARK = "\u2063"                      # an invisible character: it marks the line a reply's footer is drawn on
FOOTER_BUTTON = 28                           # the footer's icon buttons are this many pixels square
FOOTER_ACTIONS = (("copy", "Copy"), ("regenerate", "Regenerate"), ("edit", "Edit"), ("branch", "Branch"), ("delete", "Delete"))
RESPOND_LABEL = "Generate response"          # the button under a message of yours that nothing has answered yet
RESPOND_PAD = 10                             # its room at each side of the icon and the words
FOOTER_GAP = 0                               # extra room between the buttons and the speed that follows them: none, the speed keeps the buttons' own rhythm
BUBBLE_MARK = "\u2064"                      # an invisible character: it starts the paragraph of a message that is drawn in a bubble
THINK_MARK = "\u2062"                       # an invisible character: it starts the header of a thinking box, whose outline is painted around the table that holds it
THINK_PAD, THINK_PAD_FONT, THINK_RADIUS = 12, 9, 10      # a thinking box's side padding, the font size (px) of the blank lines that pad it above and below, and its corner radius
BUBBLE_PAD_X, BUBBLE_PAD_V, BUBBLE_RADIUS = 16, 15, 16     # the space between a bubble's edge and the text's ink: at the sides, and above and below
BUBBLE_SHARE = 0.8                           # a bubble is at most this share of the width, so it reads as yours rather than as a full-width block
AUDIO_MARK = "\u2060"                       # an invisible character: it marks the line a reply's audio player is drawn on
PLAYER_HEIGHT, PLAYER_WIDTH, PLAYER_BUTTON = 44, 440, 30     # the audio player's row: its height, its widest, and the round play button
IMAGE_HEIGHT = 120                           # a picture in your message, in pixels tall
MORE_MARK = "\u2061"                       # an invisible character: it marks the line under reasoning that is only partly shown
MESSAGE_MARK = "\u206a"                     # an invisible character: it sits where each message starts, so the chat can jump to one
MARKS = (FOOTER_MARK, BUBBLE_MARK, THINK_MARK, AUDIO_MARK, MORE_MARK, MESSAGE_MARK)
# A long conversation is not laid out whole: redrawing it takes time in proportion to what is shown.
WINDOW_CHARS, WINDOW_MESSAGES = 40_000, 40          # how much of a chat is drawn at first, and added each time you scroll back
THINK_PAGE = 16_000                                 # characters of reasoning shown at a time
THINK_PREVIEW_LINES = 3                              # how many wrapped lines a folded box shows while the model is still thinking
CODE_RADIUS = 8
PAGE_SIDE = 28                               # the text's distance from the viewport's edge: the page's margin plus the document's


def _fragments(block):
    """The pieces of one paragraph that share a format."""
    iterator = block.begin()
    while not iterator.atEnd():
        yield iterator.fragment(); iterator += 1


def reply_status(message: dict) -> str:
    """The words that say why a reply ended early (or was changed), shown beside its speed."""
    reason = (message.get("metrics") or {}).get("reason")
    words = []
    if reason == "cancelled": words.append("stopped")
    elif reason == "length": words.append("response limit reached" if message.get("token_limit") else "context window full")
    if message.get("edited"): words.append("edited")
    return " \u00b7 ".join(words)


def _slug(words: str) -> str:
    """The name GitHub would give a heading, which is what models usually write after the "#"."""
    return re.sub(r"[^\w\- ]", "", words.strip().casefold()).replace(" ", "-")


def _bare(words: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", words).casefold() if ch.isalnum())


def find_section(wanted: str, sections: list) -> int | None:
    """The position of the section ``wanted`` names, from ``[(position, words, rank)]``. Models are not exact about these
    names, so closer forms are tried first and looser ones after."""
    name, key = wanted.strip().casefold(), _bare(wanted)
    if not key: return None
    seen, slugs = {}, []
    for _position, words, _rank in sections:
        slug = _slug(words); number = seen.get(slug, 0); seen[slug] = number + 1
        slugs.append(f"{slug}-{number}" if number else slug)
    ordered = sorted(range(len(sections)), key=lambda n: sections[n][2])
    unnumbered = lambda text: text.lstrip("0123456789")
    parts = set(re.findall(r"[^\W_]+", name))
    for same in (lambda n: slugs[n] == name,
                 lambda n: _bare(sections[n][1]) == key,
                 lambda n: unnumbered(key) and unnumbered(_bare(sections[n][1])) == unnumbered(key),
                 lambda n: min(len(key), len(_bare(sections[n][1]))) >= 4 and (_bare(sections[n][1]).startswith(key) or key.startswith(_bare(sections[n][1]))),
                 lambda n: parts and parts <= set(re.findall(r"[^\W_]+", sections[n][1].casefold()))):
        for n in ordered:
            if same(n): return sections[n][0]
    return None


class Transcript(QTextBrowser):
    """The conversation view: plain text for you, rendered markdown for the model, and a collapsible thinking block.

    With ``actions=True`` each finished reply ends with a footer: its speed (hover for the tokens and seconds behind
    it) and the Copy, Edit, Branch and Delete buttons, plus Regenerate on the newest reply. A message of yours that
    nothing has answered (a branch ends on one, so does a chat whose reply was deleted) gets a Generate response button. The footer is painted over a blank line that `render` leaves
    for it, so it scrolls and wraps with the text; `message_action` reports Edit, Branch, Delete, Regenerate and Generate
    response, and Copy is handled here. Without ``actions`` a reply's note is shown as plain text instead (the comparison page does this).
    """
    message_action = Signal(str, int)              # "edit" / "branch" / "delete" / "regenerate" / "respond", and the index of the message in the list given to render

    view_changed = Signal()                    # redrawn, or jumped: what is on screen may be different

    def __init__(self, parent=None, *, actions: bool = False):
        super().__init__(parent)
        self._actions, self._locked = actions, False
        self._generation_blocked = ""              # why Regenerate and Generate response cannot be used right now (the engine is busy), or ""
        self._footers = []                         # (message index, document position of its footer line), in order
        self._bubbles = []                         # document positions of the paragraphs drawn in a bubble
        self._bubble_width = 0                     # the width the bubbles were laid out for
        self._thinks = []                          # document positions of the thinking boxes' headers
        self._think_width = 0                      # the width the thinking boxes were laid out for, or 0 when there are none
        self._rendering = False                    # true while `render` is replacing the document: the viewport resizes itself then, and that is not the reader resizing it
        self._reflow = QTimer(self); self._reflow.setSingleShot(True); self._reflow.setInterval(60); self._reflow.timeout.connect(self.restyle)
        self._players = []                         # (message index, document position of its audio player line), in order
        self._audio = None                         # the window's AudioPlayback; without one a reply's audio is not drawn (the comparison view has none)
        self._media_state: Path | None = None      # the folder that holds pictures and audio (see gui.media)
        self._thumbs: dict[str, QImage] = {}       # pictures shown in your messages, rounded and sized, by stored name
        self._scrub = None                         # (message index, part) while the pointer drags a player's position bar
        self._hover = self._pressed = None         # (message index, part) under the pointer / being pressed
        self._reply_copied = -1                    # index of the reply whose text was just copied
        self._armed = -1                           # index of the reply whose Delete button has been clicked once
        self._first, self._window_of = 0, None     # the first message drawn, and the list it is an index into
        self._end = None                           # one past the last message drawn, after jumping back in a long chat; None = through the newest
        self._places = {}                          # message index -> document position where it starts
        self._jumped = None                        # (message index, scroll position) of the last jump, until the view moves
        self._click = None                         # where the pointer was last released, to know which reply a link is in
        self._think_pages: dict[int, int] = {}     # id(message) -> pages of its reasoning being shown
        self._mores = []                           # (message index, document position) under partly shown reasoning
        self._codes = []                           # document positions of the code blocks' top bars
        self._tables = []                          # document positions inside the other tables that are outlined
        self._loading = False                      # more of the chat is about to be drawn
        self.viewport().setMouseTracking(True)
        self.setOpenLinks(False)           # links never navigate this view; see _link_clicked
        self.setOpenExternalLinks(False)
        self.setObjectName("transcript")
        self.setReadOnly(True)
        self.anchorClicked.connect(self._link_clicked)
        # Scroll-follow: stay glued to the newest text while the reader is at the end, and leave the view alone once
        # they scroll up. Qt lays a redrawn document out lazily, so the scroll range changes *after* setHtml returns;
        # position is therefore decided by remembered intent (_stick) and re-applied whenever the range changes.
        self._stick, self._programmatic, self._restore = True, False, None
        self._copied = ""                  # the code that was just copied, so its Copy link can say "Copied" for a moment
        bar = self.verticalScrollBar()
        bar.valueChanged.connect(self._value_changed)
        bar.rangeChanged.connect(self._range_changed)

    def set_media(self, state: Path, audio):
        """Say where pictures and speech are kept and which player plays them, so messages that hold some can show them."""
        self._media_state, self._audio = Path(state), audio
        if audio is not None: audio.changed.connect(self.viewport().update)

    def _thumb(self, name: str):
        """A stored picture as the thumbnail shown in a bubble, or None when the file is gone."""
        if name not in self._thumbs:
            path = media.path_of(self._media_state, name) if self._media_state else None
            reader = QImageReader(str(path)) if path else None
            if reader is not None: reader.setAutoTransform(True)
            image = reader.read() if reader is not None else QImage()
            self._thumbs[name] = rounded_thumbnail(image, IMAGE_HEIGHT, 12, max_width=320) if not image.isNull() else QImage()
        return self._thumbs[name] if not self._thumbs[name].isNull() else None

    def loadResource(self, kind, name):
        if name.scheme() == "media":
            image = self._thumb(name.path())
            if image is not None: return image
        return super().loadResource(kind, name)

    def _images_html(self, message: dict) -> str:
        """The pictures of one of your messages, right-aligned above its bubble; a click opens one in the system's viewer."""
        cells = []
        for item in message.get("images") or []:
            name = item.get("file") if isinstance(item, dict) else None
            if not isinstance(name, str): continue
            if self._thumb(name) is not None: cells.append(f'<a href="image:{name}"><img src="media:{name}"></a>')
            else: cells.append(f'<span style="color:{C["text_muted"]};font-size:12px">[picture no longer available]</span>')
        if not cells: return ""
        return f'<p align="right" style="margin-top:0px;margin-bottom:8px;margin-right:0px;line-height:100%">' + "&nbsp;&nbsp;".join(cells) + "</p>"

    def _files_html(self, message: dict) -> str:
        """The text files of one of your messages, listed on the right above its bubble; a click opens the app's copy."""
        lines = []
        for item in message.get("files") or []:
            name = item.get("file") if isinstance(item, dict) else None
            if not isinstance(name, str): continue
            label = html.escape(" ".join(str(item.get("name") or "file").split()))
            size = format_size(item["bytes"]) if isinstance(item.get("bytes"), int) else ""
            gone = self._media_state is not None and media.path_of(self._media_state, name) is None
            link = label if gone else f'<a href="file:{name}" style="color:{C["text"]};text-decoration:none">{label}</a>'
            detail = "no longer available" if gone else size
            lines.append(f'{link}<span style="color:{C["text_muted"]}">&nbsp;&nbsp;{detail}</span>')
        if not lines: return ""
        return f'<p align="right" style="margin-top:0px;margin-bottom:8px;margin-right:0px;font-size:12px;line-height:150%">' + "<br>".join(lines) + "</p>"

    @staticmethod
    def _strip(text: str) -> str:
        for mark in MARKS: text = text.replace(mark, "")
        return text

    @staticmethod
    def _has_input(message: dict) -> bool:
        """Whether a message of yours has anything to answer: some text, a picture or a file."""
        return bool(str(message.get("content", "")).strip()) or bool(message.get("images")) or bool(message.get("files"))

    def follow_end(self):
        """Resume following the newest text (a new chat was opened, or a message was just sent)."""
        self._stick, self._restore = True, None
        if self._end is not None: self._end, self._window_of = None, None        # draw the newest part again

    def _value_changed(self, value):
        if self._programmatic: return
        self._restore = None                                   # the reader moved: forget any position we were holding for them
        self._stick = self._end is None and value >= self.verticalScrollBar().maximum() - 6
        if not self._rendering: self._load_what_is_in_sight(value)

    def wheelEvent(self, event):
        super().wheelEvent(event)
        if event.angleDelta().y() > 0 and self.verticalScrollBar().value() <= 0: self._load_what_is_in_sight(0)      # already at the top: the value cannot change

    # ---- drawing long conversations a part at a time ----------------------------------------------------------------

    @staticmethod
    def _cost(message: dict) -> int:
        """Roughly how much there is to lay out for one message."""
        thinking = len(message.get("thinking", "")) if message.get("thinking_open") else 0
        return 100 + len(message.get("content", "")) + min(thinking, THINK_PAGE) + 200 * len(message.get("tools") or [])

    def _window_start(self, messages: list, end: int) -> int:
        """Where drawing starts if it stops at `end`: one window's worth back, at least two messages, on a message of yours."""
        start, total = end, 0
        while start > 0:
            total += self._cost(messages[start - 1])
            if end - start >= 2 and (total > WINDOW_CHARS or end - start >= WINDOW_MESSAGES): break
            start -= 1
        if start > 0 and start < len(messages) and messages[start].get("role") != "user": start -= 1
        return start

    def _set_window(self, messages: list):
        if messages is not self._window_of:                      # another chat (or a new list): start from its end
            self._window_of, self._first = messages, self._window_start(messages, len(messages))
            self._think_pages.clear()
            self._end = None
        elif self._stick and (len(messages) - self._first > 2 * WINDOW_MESSAGES or sum(map(self._cost, messages[self._first:])) > 2 * WINDOW_CHARS):
            self._first = self._window_start(messages, len(messages))      # it grew while being followed: let the oldest part go
        self._first = max(0, min(self._first, len(messages) - 1))

    def _load_what_is_in_sight(self, value: int):
        """Scrolling to the top draws earlier messages; scrolling to the end of partly shown reasoning draws more of it."""
        if self._loading: return
        if self._first > 0 and value <= 40:
            self._loading = True; QTimer.singleShot(0, self.show_earlier); return
        if self._end is not None and value >= self.verticalScrollBar().maximum() - 40:
            self._loading = True; QTimer.singleShot(0, self.show_later); return
        layout, height = self.document().documentLayout(), self.viewport().height()
        for index, position in self._mores:
            rect = layout.blockBoundingRect(self.document().findBlock(position))
            if rect.bottom() - value > 0 and rect.top() - value < height:
                self._loading = True; QTimer.singleShot(0, lambda i=index: self.show_more_reasoning(i)); return

    def _redraw_keeping(self, from_bottom: bool):
        """Redraw with the reader's place held: counted from the end when text was added above them, from the top when below."""
        bar = self.verticalScrollBar()
        value, distance = bar.value(), bar.maximum() - bar.value()
        self._stick, self._restore = False, None
        self.restyle()
        self._programmatic = True
        try: bar.setValue(bar.maximum() - distance if from_bottom else value)
        finally: self._programmatic = False

    def show_earlier(self):
        self._loading = False
        messages = getattr(self, "_last", ([],))[0]
        if self._first <= 0 or messages is not self._window_of: return
        self._first = self._window_start(messages, self._first)
        self._redraw_keeping(from_bottom=True)

    def show_later(self):
        """The other way from `show_earlier`, after jumping back: draw the next part of the chat."""
        self._loading = False
        messages = getattr(self, "_last", ([],))[0]
        if self._end is None or messages is not self._window_of: return
        self._end = self._window_end(messages, self._end)
        self._redraw_keeping(from_bottom=False)

    def _window_end(self, messages: list, start: int):
        """Where drawing stops if it starts at `start`: one window's worth on, at least two messages. None at the end."""
        end, total = start, 0
        while end < len(messages) and (end - start < 2 or (total <= WINDOW_CHARS and end - start < WINDOW_MESSAGES)):
            total += self._cost(messages[end]); end += 1
        return None if end >= len(messages) else end

    # ---- moving between messages (see gui/ticks.py) ------------------------------------------------------------------

    def messages(self) -> list:
        return getattr(self, "_last", ([],))[0]

    def partly_drawn(self) -> bool:
        return self._first > 0 or self._end is not None

    def _top_of(self, position: int) -> float:
        return self.document().documentLayout().blockBoundingRect(self.document().findBlock(position)).top()

    def current_message(self) -> int:
        """The message being read: the one covering the top of the view (the newest, at the end)."""
        if not self._places: return -1
        bar = self.verticalScrollBar()
        if self._jumped and self._jumped[1] == bar.value() and self._jumped[0] in self._places: return self._jumped[0]
        if self._end is None and bar.maximum() and bar.value() >= bar.maximum() - 6: return max(self._places)
        line, found = bar.value() + 48, min(self._places)
        for index, position in self._places.items():
            if self._top_of(position) > line: break
            found = index
        return found

    def jump_to(self, index: int):
        """Scroll so that a message starts at the top of the view, drawing that part of a long chat first if need be."""
        messages = self.messages()
        if not 0 <= index < len(messages): return
        if index not in self._places:
            start = index if index == 0 or messages[index].get("role") == "user" else index - 1
            self._window_of, self._first, self._end = messages, start, self._window_end(messages, start)
            self._stick, self._restore = False, None
            self.restyle()
        if index not in self._places: return
        bar = self.verticalScrollBar()
        self._restore = None
        bar.setValue(max(0, min(bar.maximum(), round(self._top_of(self._places[index])) - 8)))
        self._stick = self._end is None and bar.value() >= bar.maximum() - 6
        self._jumped = (index, bar.value())
        self.view_changed.emit()

    # -- links to a section ("[Setup](#setup)") ----------------------------------------------------------------------

    def _sections(self, index: int):
        """(position, words, rank) of what a link could mean in one drawn message: headings (rank 0, or 1 inside a box
        such as the thinking box), and lines that are bold all through, which some models use as headings (rank 2)."""
        start = self._places[index]
        stop = min((p for p in self._places.values() if p > start), default=self.document().characterCount())
        block = self.document().findBlock(start)
        while block.isValid() and block.position() < stop:
            words = self._strip(block.text()).strip()
            if words:
                if block.blockFormat().headingLevel():
                    yield block.position(), words, 1 if QTextCursor(block).currentTable() else 0
                elif len(words) <= 120 and all(f.charFormat().fontWeight() >= QFont.Weight.DemiBold for f in _fragments(block)):
                    yield block.position(), words, 2
            block = block.next()

    def go_to_section(self, fragment: str) -> bool:
        """Scroll to the section a link names, looking in the reply the link is in before the others."""
        if not self._places: return False
        point, self._click = self._click, None
        clicked = (self.cursorForPosition(point) if point is not None else self.textCursor()).position()
        here = max((i for i, position in self._places.items() if position <= clicked), default=min(self._places))
        for index in sorted(self._places, key=lambda i: (i != here, i > here, abs(i - here))):
            message = self.messages()[index]
            wanted = named_targets(str(message.get("content", ""))).get(fragment, fragment)
            position = find_section(wanted, list(self._sections(index)))
            if position is None: continue
            bar = self.verticalScrollBar()
            self._restore = self._jumped = None
            bar.setValue(max(0, min(bar.maximum(), round(self._top_of(position)) - 8)))
            self._stick = self._end is None and bar.value() >= bar.maximum() - 6
            self.view_changed.emit()
            return True
        return False

    def scroll_to_end(self):
        self.follow_end(); self.restyle()
        self.view_changed.emit()

    def show_more_reasoning(self, index: int):
        self._loading = False
        message = self._message(index)
        if not message: return
        self._think_pages[id(message)] = self._think_pages.get(id(message), 1) + 1
        self._redraw_keeping(from_bottom=message.get("status") == "generating")     # while it is being written the newest part is shown

    def _range_changed(self, _low, high):
        if self._programmatic: return
        bar = self.verticalScrollBar()
        self._programmatic = True
        try:
            if self._stick: bar.setValue(high)
            elif self._restore is not None:
                bar.setValue(min(self._restore, high))
                if high >= self._restore: self._restore = None
        finally: self._programmatic = False

    def restyle(self):
        """Redraw with the current theme colors (the HTML bakes them in)."""
        messages, title, text = getattr(self, "_last", ([], "", ""))
        self.render(messages, title, text)

    def _link_clicked(self, url):
        if url.scheme() == "earlier":
            self.show_earlier()
        elif url.scheme() == "later":
            self.show_later()
        elif not url.scheme() and not url.path() and url.hasFragment():
            if not self.go_to_section(url.fragment()):
                QToolTip.showText(QCursor.pos(), "There is no section by that name in this reply", self)
        elif url.scheme() == "more":
            if url.path().isdigit(): self.show_more_reasoning(int(url.path()))
        elif url.scheme() == "think":
            messages = getattr(self, "_last", ([],))[0]
            try: message = messages[int(url.path())]
            except (ValueError, IndexError): return
            message["thinking_open"] = not self.thinking_opened(message)      # from what is showing now, so the first click on a block that opened by itself closes it
            self.restyle()
        elif url.scheme() == "tool":
            messages = getattr(self, "_last", ([],))[0]
            try:
                index, number = (int(part) for part in url.path().split(":"))
                record = messages[index]["tools"][number]
            except (ValueError, IndexError, KeyError): return
            record["open"] = not record.get("open")
            self.restyle()
        elif url.scheme() in ("image", "file"):
            path = media.path_of(self._media_state, url.path()) if self._media_state else None
            if path is not None: QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))      # your own picture or file (a .txt copy), in the system's viewer
        elif url.scheme() in ("http", "https"):
            QDesktopServices.openUrl(url)        # only when the reader clicks; nothing is ever fetched automatically
        elif url.scheme() == COPY_SCHEME.rstrip(":"):
            self.copy_code(unquote(url.toEncoded().data().decode("ascii", "replace")[len(COPY_SCHEME):]))

    def copy_code(self, code: str):
        """Put a code block on the clipboard and show "Copied" on its link for a moment."""
        QGuiApplication.clipboard().setText(code)
        self._copied = code
        self.restyle()
        QTimer.singleShot(1600, lambda: self._forget_copied(code))

    def _forget_copied(self, code: str):
        if self._copied == code:
            self._copied = ""
            self.restyle()

    @staticmethod
    def thinking_opened(message: dict) -> bool:
        """Whether a message's thinking is showing in full. The reader's own choice wins, at any time; until they have made one
        it is open while the model is still thinking (so they can watch) and folds away once the answer starts."""
        choice = message.get("thinking_open")
        if choice is not None: return bool(choice)
        return message.get("status") == "generating" and not message.get("content")

    @staticmethod
    def _preview_lines(thinking: str, font: QFont, width: int, limit: int = THINK_PREVIEW_LINES) -> list[str]:
        """The last few lines of what the model is writing, as plain text without markdown marks, wrapped to ``width`` as
        the open block would wrap them."""
        option = QTextOption(); option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        out, end = [], len(thinking)
        while end > 0 and len(out) < limit:
            start = thinking.rfind("\n", 0, end) + 1
            # A very long paragraph is wrapped from a point that moves only now and then, so its lines hold still.
            begin = start + max(0, end - start - 4000) // 2000 * 2000
            line = re.sub(r"^\s*(?:#{1,6}\s+|>+\s*|[-*+]\s+|\d+[.)]\s+)", "", thinking[begin:end])
            plain = " ".join(re.sub(r"(?<!\w)[*_]+|[*_]+(?!\w)|[`$]+", "", line).split())
            end = start - 1
            if not plain: continue
            layout = QTextLayout(plain, font); layout.setTextOption(option); layout.beginLayout()
            units, rows = plain.encode("utf-16-le", "surrogatepass"), []          # Qt counts in UTF-16
            while (row := layout.createLine()).isValid():
                row.setLineWidth(width)
                first = row.textStart() * 2
                rows.append(units[first:first + row.textLength() * 2].decode("utf-16-le", "replace").rstrip())
            layout.endLayout()
            out[:0] = rows
        return out[-limit:]

    def _thinking_font(self) -> QFont:
        font = QFont("DejaVu Sans"); font.setPixelSize(12); font.setItalic(True)                  # the thinking text's own style (see gui/markdown.py)
        return font

    def _thinking_html(self, index: int, message: dict) -> str:
        """A message's reasoning. Showing text (open, or a collapsed block that is still thinking) it sits in a rounded, outlined
        box: the box is a one-cell table that only provides the padding, and `paintEvent` draws its outline. A finished block that is
        folded away is just its header line, with room under it."""
        thinking = message.get("thinking", "")
        if not thinking: return ""
        thinking = self._strip(thinking)
        waiting = message.get("status") == "generating" and not message.get("content")
        opened = self.thinking_opened(message)
        seconds = message.get("thinking_seconds")
        title = "Thinking\u2026" if waiting else (f"Thought for {seconds:.0f} s" if seconds and seconds >= 1 else "Thoughts")
        muted = C["text_muted"]
        arrow = "\u25be" if opened else "\u25b8"
        link = f'<a href="think:{index}" style="color:{muted};text-decoration:none">{arrow} {title}</a>'
        if not opened and not waiting:                                                              # finished and folded: only the header, with space before the answer
            return f'<p style="font-size:12px;margin-top:0px;margin-bottom:12px">{link}</p>'
        if opened:
            inner = self._reasoning_html(index, message, thinking)
            head_gap = 6
        else:                                                                                       # still thinking, folded: the last few lines written
            room = max(40, self.viewport().width() - 2 * PAGE_SIDE - 2 * THINK_PAD - 16)
            lines = "<br>".join(html.escape(line) for line in self._preview_lines(thinking, self._thinking_font(), room))
            inner = (f'<p style="margin-top:0px;margin-bottom:0px;color:{muted};font-size:12px;font-style:italic;white-space:pre">{lines}</p>')
            head_gap = 4
        self._think_width = self.viewport().width()
        # The sides' padding is the cell's. The padding above and below is two blank lines (the first carries the mark): Qt's
        # own vertical cell padding is not the same on every side, and the outline is drawn from these two lines, so they set it exactly.
        gap = f'<p style="margin-top:0px;margin-bottom:0px;font-size:{THINK_PAD_FONT}px">'
        return (f'<table width="100%" cellspacing="0" cellpadding="0" style="margin-top:8px;margin-bottom:14px"><tr><td style="padding-left:{THINK_PAD}px;padding-right:{THINK_PAD}px">'
                f'{gap}{THINK_MARK}&nbsp;</p><p style="font-size:12px;margin-top:0px;margin-bottom:{head_gap}px">{link}</p>{inner}{gap}&nbsp;</p></td></tr></table>')

    def _reasoning_html(self, index: int, message: dict, thinking: str) -> str:
        """Open reasoning. Very long reasoning is shown a page at a time: the newest part while it is being written, else from the start."""
        limit = self._think_pages.get(id(message), 1) * THINK_PAGE
        if len(thinking) <= limit: return to_markdown_html(thinking, "thinking")
        link = lambda words: (f'<p style="font-size:12px;margin-top:6px;margin-bottom:6px"><a href="more:{index}" style="color:{C["accent"]};'
                              f'text-decoration:none">{words}</a></p>')
        if message.get("status") == "generating":
            start = len(thinking) - limit
            found = thinking.find("\n", start, start + 2000)
            if found >= 0: start = found + 1
            shown = thinking[start:]
            if thinking[:start].count("```") % 2: shown = "```\n" + shown      # the cut fell inside a code block
            return link("Show earlier reasoning") + to_markdown_html(shown, "thinking")
        end = thinking.rfind("\n\n", limit - 4000, limit)
        if end < 0: end = thinking.rfind("\n", limit - 4000, limit)
        if end < 0: end = limit
        return to_markdown_html(thinking[:end], "thinking") + link(f"{MORE_MARK}Show more reasoning ({100 * end // len(thinking)}% shown)")

    def _tool_html(self, index: int, number: int, record: dict) -> str:
        """One tool call as a quiet line in the reply; a click shows what was asked and what came back."""
        status = record.get("status")
        mark, color = {"ok": ("\u2713", C["success"]), "error": ("\u2715", C["danger"]), "declined": ("\u2715", C["warning"]),
                       "cancelled": ("\u25a0", C["text_muted"])}.get(status, ("\u2026", C["text_muted"]))
        label = self._strip(str(record.get("label") or record.get("name") or "Tool"))
        if status == "pending" and record.get("label"): label = f"Waiting for your approval: {label}"
        opened = bool(record.get("open"))
        line = (f'<p style="font-size:12px;margin-top:4px;margin-bottom:{4 if opened else 8}px"><span style="color:{color}">{mark}</span>&nbsp; '
                f'<a href="tool:{index}:{number}" style="color:{C["text_muted"]};text-decoration:none">{html.escape(label)} {"\u25be" if opened else "\u25b8"}</a></p>')
        if not opened: return line
        def clip(value):
            value = self._strip(str(value or ""))
            return value if len(value) <= 4000 else value[:4000] + "\n\u2026"
        detail = f"{record.get('name', '')} {clip(record.get('arguments'))}\n\n{clip(record.get('result'))}".strip()
        return line + (f'<p style="font-family:DejaVu Sans Mono;font-size:11px;color:{C["text_subtle"]};margin-top:0px;margin-bottom:10px;margin-left:18px;'
                       f'white-space:pre-wrap">{html.escape(detail).replace(chr(10), "<br>")}</p>')

    def _reply_with_tools(self, index: int, message: dict, content: str) -> str:
        """A reply that used tools: its words, with each call shown where it was made."""
        parts, position = [], 0
        for number, record in enumerate(message["tools"]):
            at = max(position, min(len(content), record.get("at", 0)))
            if content[position:at].strip(): parts.append(to_markdown_html(content[position:at]))
            position = at
            parts.append(self._tool_html(index, number, record))
        if content[position:].strip(): parts.append(to_markdown_html(content[position:]))
        elif message.get("status") == "generating" and all(r.get("status") != "pending" for r in message["tools"]):
            parts.append(f'<p style="color:{C["text_muted"]};margin-top:0px;margin-bottom:0px">Generating\u2026</p>')
        return "".join(parts)

    def render(self, messages: list[dict], empty_title="", empty_text=""):
        self._last = (messages, empty_title, empty_text)
        order, players = [], []                                # the replies that get a footer; the replies that get an audio player
        self._think_width = 0                                  # set again below if a thinking box is drawn
        bar = self.verticalScrollBar()
        target = self._restore if self._restore is not None else bar.value()      # where the reader was, before this redraw
        if messages: self._set_window(messages)
        else: self._window_of, self._first, self._end = None, 0, None
        if self._end is not None and self._end >= len(messages): self._end = None
        stop = len(messages) if self._end is None else self._end
        if not messages:
            body = f'<h2 style="color:{C["text"]}">{html.escape(empty_title)}</h2><p style="color:{C["text_muted"]}">{html.escape(empty_text)}</p>' if empty_title or empty_text else ""
        else:
            blocks, muted = [], C["text_muted"]
            if self._first:
                blocks.append(f'<p align="center" style="font-size:12px;margin-top:0px;margin-bottom:18px"><a href="earlier:" style="color:{muted}">'
                              f'Show earlier messages ({self._first})</a></p>')
            for index in range(self._first, stop):
                m = messages[index]
                user = m["role"] == "user"
                role = "You" if user else (m.get("model_name") or "Trance")
                color = C["text_subtle"] if user else C["accent"]
                content = self._strip(m.get("content", ""))
                bubble = user and self._actions                                                # your messages sit in a bubble beside the replies
                pictures = self._images_html(m) + self._files_html(m) if bubble else ""
                if bubble and not content.strip(): text = ""                                   # pictures with no words: no empty bubble
                elif bubble:
                    left, right = self._bubble_margins(content)
                    above, below = self._bubble_spacers()
                    spacer = lambda size: f'<p style="margin-top:0px;margin-bottom:0px;font-size:{size}px">&nbsp;</p>'
                    text = (spacer(above) + f'<p style="color:{C["text"]};line-height:150%;margin-top:0px;margin-bottom:0px;margin-left:{left}px;margin-right:{right}px">'
                            f'{BUBBLE_MARK}{html.escape(content).replace(chr(10), "<br>")}</p>' + spacer(below))
                elif user: text = f'<p style="color:{C["text"]};line-height:150%;margin-top:0px;margin-bottom:0px">{html.escape(content).replace(chr(10), "<br>")}</p>'
                elif m.get("tools"): text = self._reply_with_tools(index, m, content)
                elif content.strip(): text = to_markdown_html(content)
                elif m.get("status") == "generating": text = "" if m.get("thinking") else f'<p style="color:{muted};margin-top:0px;margin-bottom:0px">{"Generating speech" if m.get("speech_mode") == "speak" else "Generating"}\u2026</p>'
                elif m.get("audio") and self._audio is not None: text = ""                     # a spoken reply: the player below is the reply
                else: text = f'<p style="color:{muted};margin-top:0px;margin-bottom:0px">No response text.</p>'
                answering = user and index + 1 < len(messages) and messages[index + 1].get("status") == "generating"      # its reply is still being written
                footer = self._actions and m.get("status") != "generating" and not answering
                # A footer shows the speed itself; a reply without numbers (an error, an older chat) keeps its note as text.
                note = "" if footer and isinstance(m.get("metrics"), dict) and m.get("status") != "failed" else html.escape(m.get("note", ""))
                note_html = f'<p style="color:{muted};font-size:11px;margin-top:2px;margin-bottom:0px">{note}</p>' if note else ""
                footer_html = f'<p style="margin-top:6px;margin-bottom:0px;font-size:20px">{FOOTER_MARK}</p>' if footer else ""
                if footer: order.append(index)
                audio_html = ""
                if not user and self._audio is not None and isinstance(m.get("audio"), dict):
                    audio_html = f'<p style="margin-top:{8 if content.strip() else 0}px;margin-bottom:0px;font-size:{self._player_font_size()}px">{AUDIO_MARK}</p>'
                    players.append(index)
                elif not user and self._audio is not None and m.get("audio_pending") and m.get("status") == "generating":
                    audio_html = f'<p style="color:{muted};margin-top:8px;margin-bottom:0px">Generating audio\u2026</p>'
                elif not user and self._audio is not None and m.get("speech_error"):          # the text was written but could not be spoken: say so where the player would be
                    audio_html = f'<p style="color:{C["warning"]};font-size:12px;margin-top:8px;margin-bottom:0px">Couldn\u2019t turn this reply into speech: {html.escape(str(m["speech_error"]))}</p>'
                blocks.append(("" if bubble else f'<p style="color:{color};font-size:12px;margin-top:0px;margin-bottom:8px"><b>{html.escape(role.upper())}</b></p>')
                              + ("" if user else self._thinking_html(index, m)) + pictures + text + audio_html + note_html + footer_html
                              + f'<p style="margin-top:0px;margin-bottom:0px;font-size:{14 if footer else 26}px">&nbsp;</p>')     # the gap between messages
                if self._actions: blocks[-1] = re.sub(r"(<(?:p|h[1-6]|li|pre)\b[^>]*>)", "\\1" + MESSAGE_MARK, blocks[-1], count=1)
            if self._end is not None:
                blocks.append(f'<p align="center" style="font-size:12px;margin-top:0px;margin-bottom:12px"><a href="later:" style="color:{muted}">'
                              f'Show later messages ({len(messages) - stop})</a></p>')
            body = "".join(blocks)
            if self._copied: body = mark_copied(body, self._copied)
        # Redraw atomically. After setHtml returns, Qt still reports the scroll range of the *previous*, half-laid-out
        # document and only corrects it during the next paint. Pinning the view to that stale range painted one frame
        # at the wrong position and a second one at the right position (a jump that grows with the length of the
        # reply, which is the flicker seen while following a long response). So: hold painting back, finish the layout
        # now, set the true range from the document itself, then position the view and let exactly one frame through.
        #
        # The scroll bar must also stay on screen through the swap. `setHtml` empties the document for a moment, the range
        # drops to nothing, and with the "as needed" policy Qt hides the bar and shows it again (about once per redraw, 25
        # times a second while a reply streams). A scroll bar that is hidden forgets that the mouse is holding it: a drag
        # was cut off at the next redraw, and the release that followed was never seen, so the bar stayed "held" and
        # seemed dead. Holding the policy at "always on" for the swap means it is never hidden while it is in use.
        viewport = self.viewport()
        viewport.setUpdatesEnabled(False)
        pinned = bar.isVisible()
        if pinned: self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self._programmatic = self._rendering = True
        try:
            self.setHtml('<html><body style="font-family:DejaVu Sans;font-size:14px;margin:24px">' + body + '</body></html>')
            self.document().idealWidth()                       # lay the whole document out now instead of lazily
            self._find_places(stop if messages else 0); self._find_footers(order); self._find_bubbles(); self._find_thinks(); self._find_players(players); self._find_mores(); self._find_cards()
            bar.setRange(0, max(0, round(self.document().size().height()) - viewport.height()))
            if self._stick:
                bar.setValue(bar.maximum()); self._restore = None
            else:
                bar.setValue(min(target, bar.maximum()))
                self._restore = target if target > bar.maximum() else None            # layout is not finished yet: finish restoring later
        finally:
            self._programmatic = self._rendering = False
            if pinned: self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)     # it goes away now only if the new text really fits
            viewport.setUpdatesEnabled(True)
        self._queue_reflow()                                   # only if the scroll bar came or went and so changed the width the bubbles were sized for
        self.view_changed.emit()

    def _find_places(self, stop: int):
        self._places = {}
        if not self._actions: return
        document, cursor = self.document(), QTextCursor(self.document())
        for index in range(self._first, stop):
            cursor = document.find(MESSAGE_MARK, cursor)
            if cursor.isNull(): break
            self._places[index] = cursor.selectionStart()


    # ---- the footer under each finished reply ----------------------------------------------------------------------

    def set_generation_blocked(self, reason: str):
        """Regenerate and Generate response need the engine, so they wait (with `reason` as their tip) while it is busy,
        whichever chat is open. Edit, Branch and Delete follow `set_actions_locked` instead."""
        if reason == self._generation_blocked: return
        self._generation_blocked = reason
        self.viewport().update()

    def set_actions_locked(self, locked: bool):
        """While a reply is being written, Edit, Branch and Delete wait (Copy keeps working)."""
        if locked == self._locked: return
        self._locked = locked
        if locked: self._armed = -1
        self.viewport().update()

    # ---- your messages in a bubble -------------------------------------------------------------------------------------

    @staticmethod
    def _bubble_font() -> QFont:
        font = QFont("DejaVu Sans"); font.setPixelSize(14)                               # the page font (see `render`)
        return font

    def _bubble_margins(self, text: str):
        """(left, right) margins that push a message's paragraph to the right edge, as wide as its text needs and no wider.
        The text is laid out here the way the transcript will lay it out (same font, same wrapping), so the widest line it
        reports is the width the paragraph needs, and the bubble has the same space at its right as at its left."""
        self._bubble_width = self.viewport().width()
        room = max(120, self._bubble_width - 2 * PAGE_SIDE)                              # the text column
        limit = max(120, int(room * BUBBLE_SHARE) - 2 * BUBBLE_PAD_X)
        probe = QTextDocument(); probe.setDefaultFont(self._bubble_font()); probe.setDocumentMargin(0)
        option = QTextOption(); option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere); probe.setDefaultTextOption(option)
        probe.setTextWidth(limit); probe.setPlainText(text or " ")
        wanted = math.ceil(probe.idealWidth()) + 1                                       # one pixel so rounding can never wrap a line early
        wide = min(limit, wanted) + 2 * BUBBLE_PAD_X
        return (room - wide) + BUBBLE_PAD_X, BUBBLE_PAD_X                               # added to the page's own 24px side margins

    def _bubble_ink(self):
        """How far the ink of ordinary text reaches above its baseline and below it, and the leading `line-height:150%` adds under each line."""
        metrics = QFontMetricsF(self._bubble_font())
        ink = metrics.tightBoundingRect("Hlg")                                            # a capital and ascender, and a descender
        return -ink.top(), ink.bottom(), metrics

    def _bubble_spacers(self):
        """Font sizes (px) of the blank lines above and below a bubble's text. They only have to reserve the room the
        bubble is painted into (see `_bubble_rects`, which centers it on the ink), so each is sized to just cover it:
        the one below is much smaller because the text line's own leading already sits under the text."""
        up, down, metrics = self._bubble_ink()
        per_px = metrics.height() / 14.0                                                 # a blank line's height for each pixel of its font size
        above = BUBBLE_PAD_V - (metrics.ascent() - up)                                   # room above the text line: the gap, less the empty space over the ink inside it
        below = BUBBLE_PAD_V + down - (metrics.descent() + 0.5 * metrics.height())       # room under it: the gap, less what the line already has under the ink
        return max(1, math.ceil(above / per_px)), max(1, math.ceil(below / per_px))

    def _find_bubbles(self):
        """Remember where each bubble's paragraph landed, as document positions that stay valid until the next render."""
        self._bubbles = []
        document, cursor = self.document(), QTextCursor(self.document())
        while True:
            cursor = document.find(BUBBLE_MARK, cursor)
            if cursor.isNull(): break
            self._bubbles.append(cursor.selectionStart())

    def _bubble_rects(self):
        """The bubbles that are on screen now, in viewport coordinates.

        A bubble is drawn around the ink of its text, the same distance (BUBBLE_PAD_V) above the first line's capitals
        and below the last line's descenders, rather than around the paragraph's boxes: `line-height:150%` puts its extra
        room under every line, so the paragraph's box is lopsided and a bubble hugging it had more space below than above."""
        document, layout = self.document(), self.document().documentLayout()
        offset = QPointF(-self.horizontalScrollBar().value(), -self.verticalScrollBar().value())
        up, down, _metrics = self._bubble_ink()
        for position in self._bubbles:
            block = document.findBlock(position)
            lines = block.layout()
            if lines.lineCount() == 0: continue
            first, last = lines.lineAt(0), lines.lineAt(lines.lineCount() - 1)
            rect = layout.blockBoundingRect(block).translated(offset)
            top = lines.position().y() + offset.y() + first.y() + first.ascent() - up - BUBBLE_PAD_V               # the first baseline, less the ink above it, less the gap
            bottom = lines.position().y() + offset.y() + last.y() + last.ascent() + down + BUBBLE_PAD_V            # the last baseline, plus the ink below it, plus the gap
            if bottom < 0 or top > self.viewport().height(): continue
            left = rect.left() + block.blockFormat().leftMargin() - BUBBLE_PAD_X                 # the text starts after the paragraph's own margin
            yield QRectF(left, top, rect.width() + 2 * BUBBLE_PAD_X, bottom - top)

    # ---- the outlined boxes around thinking ------------------------------------------------------------------------

    def _find_mores(self):
        """Remember where each "Show more reasoning" line landed, so that scrolling to it can load the next part."""
        self._mores = []
        document, cursor = self.document(), QTextCursor(self.document())
        while True:
            cursor = document.find(MORE_MARK, cursor)
            if cursor.isNull(): break
            block = cursor.block()
            anchor = next((f.charFormat().anchorHref() for f in _fragments(block) if f.charFormat().anchorHref().startswith("more:")), "")
            if anchor[5:].isdigit(): self._mores.append((int(anchor[5:]), cursor.selectionStart()))

    def _find_cards(self):
        """Remember where the code blocks and markdown tables are. A code block is known by the Copy link in its top right
        cell; a markdown table by its cell padding (the tables that only lay the page out have none)."""
        self._codes, self._tables = [], []
        pending = [self.document().rootFrame()]
        while pending:
            frame = pending.pop()
            pending.extend(frame.childFrames())
            if not isinstance(frame, QTextTable): continue
            if frame.format().toTableFormat().cellPadding() in TABLE_PAD:
                self._tables.append(frame.cellAt(0, 0).firstPosition())
            elif frame.rows() == 2 and frame.columns() == 2:
                corner = frame.cellAt(0, 1).firstCursorPosition().block()
                if any(f.charFormat().anchorHref().startswith(COPY_SCHEME) for f in _fragments(corner)):
                    self._codes.append(frame.cellAt(0, 0).firstPosition())

    def _table_grids(self):
        """(outline, row edges, column edges) for the tables on screen now, in viewport coordinates."""
        document, layout = self.document(), self.document().documentLayout()
        offset = QPointF(-self.horizontalScrollBar().value(), -self.verticalScrollBar().value())
        height = self.viewport().height()
        for position in self._tables:
            cursor = QTextCursor(document); cursor.setPosition(position)
            table = cursor.currentTable()
            if table is None: continue
            pad = table.format().cellPadding()
            box = lambda row, column, last=False: layout.blockBoundingRect((table.cellAt(row, column).lastCursorPosition() if last
                                                                           else table.cellAt(row, column).firstCursorPosition()).block()).translated(offset)
            top = box(0, 0).top() - pad
            if top > height: continue
            bottom = max(box(table.rows() - 1, c, True).bottom() for c in range(table.columns())) + pad
            if bottom < 0: continue
            rows = [box(r, 0).top() - pad for r in range(1, table.rows())]
            columns = [box(0, c).left() - pad for c in range(1, table.columns())]
            left, right = box(0, 0).left() - pad, box(0, table.columns() - 1).right() + pad
            yield QRectF(left, top, right - left, bottom - top), rows, columns

    def _paint_tables(self, painter: QPainter):
        for rect, rows, columns in self._table_grids():
            card = rect.adjusted(0.5, 0.5, -0.5, -0.5)
            shape = QPainterPath(); shape.addRoundedRect(card, CODE_RADIUS, CODE_RADIUS)
            if rows:                                                                  # the header row stands apart
                head = QPainterPath(); head.addRect(QRectF(card.left(), card.top(), card.width(), rows[0] - card.top()))
                painter.fillPath(shape.intersected(head), QColor(C["table_header"]))
            painter.setPen(QPen(QColor(C["border_strong"]), 1)); painter.setBrush(Qt.BrushStyle.NoBrush)
            for y in rows: painter.drawLine(QPointF(card.left(), round(y) + 0.5), QPointF(card.right(), round(y) + 0.5))
            for x in columns: painter.drawLine(QPointF(round(x) + 0.5, card.top()), QPointF(round(x) + 0.5, card.bottom()))
            painter.drawPath(shape)

    def _code_cards(self):
        """(card, height of its top bar) for the code blocks on screen now, in viewport coordinates."""
        document, layout = self.document(), self.document().documentLayout()
        offset = QPointF(-self.horizontalScrollBar().value(), -self.verticalScrollBar().value())
        height = self.viewport().height()
        for position in self._codes:
            cursor = QTextCursor(document); cursor.setPosition(position)
            table = cursor.currentTable()
            if table is None: continue
            head = layout.blockBoundingRect(cursor.block()).translated(offset)
            first = layout.blockBoundingRect(table.cellAt(1, 0).firstCursorPosition().block()).translated(offset)
            last = layout.blockBoundingRect(table.cellAt(1, 0).lastCursorPosition().block()).translated(offset)
            top, bottom = head.top() - CODE_HEAD_PAD, last.bottom() + CODE_BODY_PAD
            if bottom < 0 or top > height: continue
            yield QRectF(first.left() - 16, top, first.width() + 32, bottom - top), head.bottom() + CODE_HEAD_PAD - top

    def _paint_codes(self, painter: QPainter):
        """A rounded card with one even outline: the top bar in its own tint, the code below it."""
        for rect, bar in self._code_cards():
            card = rect.adjusted(0.5, 0.5, -0.5, -0.5)
            shape = QPainterPath(); shape.addRoundedRect(card, CODE_RADIUS, CODE_RADIUS)
            painter.fillPath(shape, QColor(C["control"]))
            top = QPainterPath(); top.addRect(QRectF(card.left(), card.top(), card.width(), bar))
            painter.fillPath(shape.intersected(top), QColor(C["hover"]))
            painter.setPen(QPen(QColor(C["border_strong"]), 1)); painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(shape)

    def _find_thinks(self):
        """Remember where each thinking box's header landed, as document positions that stay valid until the next render."""
        self._thinks = []
        document, cursor = self.document(), QTextCursor(self.document())
        while True:
            cursor = document.find(THINK_MARK, cursor)
            if cursor.isNull(): break
            self._thinks.append(cursor.selectionStart())

    def _think_rects(self):
        """The thinking boxes that are on screen now, in viewport coordinates.

        Each runs from the blank line above the header to the blank line under the text, and the width of the cell's padding
        beyond the text on each side. (Qt's own rectangle for the table frame starts inside the padding and is no use for drawing.)"""
        document, layout = self.document(), self.document().documentLayout()
        offset = QPointF(-self.horizontalScrollBar().value(), -self.verticalScrollBar().value())
        height = self.viewport().height()
        for position in self._thinks:
            cursor = QTextCursor(document); cursor.setPosition(position)
            table = cursor.currentTable()
            if table is None: continue
            first = layout.blockBoundingRect(cursor.block()).translated(offset)           # the blank line above the header
            last = layout.blockBoundingRect(table.cellAt(cursor).lastCursorPosition().block()).translated(offset)   # and the one under the text
            rect = QRectF(first.left() - THINK_PAD, first.top(), first.width() + 2 * THINK_PAD, last.bottom() - first.top())
            if rect.bottom() < 0 or rect.top() > height: continue
            yield rect

    def _queue_reflow(self):
        """Size the bubbles, and the live line of a collapsed thinking box, again if the viewport is not the width they were sized for."""
        width = self.viewport().width()
        if (self._bubbles and width != self._bubble_width) or (self._think_width and width != self._think_width): self._reflow.start()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # While `render` swaps the document the scroll bar briefly goes away and comes back, which resizes the viewport
        # twice. Reacting to that started another render, whose own swap started another, and so on forever: the
        # transcript redrew itself about sixteen times a second, which is the jitter seen when scrolled to the bottom.
        if not self._rendering: self._queue_reflow()

    # ---- the audio player under a spoken reply ---------------------------------------------------------------------

    def _player_font_size(self) -> int:
        """Font size (px) of the blank line the player is drawn on, so that the line is as tall as the player."""
        per_px = QFontMetricsF(self._bubble_font()).height() / 14.0
        return max(1, math.ceil(PLAYER_HEIGHT / per_px))

    def _find_players(self, order):
        """Remember where each player's line landed, as document positions that stay valid until the next render."""
        self._players = []
        if not order: return
        document, cursor = self.document(), QTextCursor(self.document())
        for index in order:
            cursor = document.find(AUDIO_MARK, cursor)
            if cursor.isNull(): break
            self._players.append((index, cursor.selectionStart()))

    def _audio_info(self, index: int):
        """(file, seconds) of a reply's audio; the file is None when it has been removed from disk."""
        audio = self._message(index).get("audio") or {}
        path = media.path_of(self._media_state, audio.get("file")) if self._media_state else None
        return (str(path) if path else None), float(audio.get("seconds") or 0)

    def _player_layout(self, index: int, line: QRectF):
        """The player's row and its pieces, as (row rectangle, [(name, rectangle, tip, enabled)]). The pieces are the round play
        button, the position bar, the time (not clickable) and the download button."""
        path, _seconds = self._audio_info(index)
        row = QRectF(line.left() - 2, line.center().y() - PLAYER_HEIGHT / 2 + 4, min(PLAYER_WIDTH, max(220.0, line.width() - 4)), PLAYER_HEIGHT - 8)
        mid = row.center().y()
        play = QRectF(row.left() + 6, mid - PLAYER_BUTTON / 2, PLAYER_BUTTON, PLAYER_BUTTON)
        download = QRectF(row.right() - 6 - FOOTER_BUTTON, mid - FOOTER_BUTTON / 2, FOOTER_BUTTON, FOOTER_BUTTON)
        clock_width = QFontMetrics(self._footer_font()).horizontalAdvance("00:00 / 00:00") + 4
        time = QRectF(download.left() - 6 - clock_width, mid - 10, clock_width, 20)
        track = QRectF(play.right() + 12, mid - 3, max(30.0, time.left() - 10 - (play.right() + 12)), 6)
        playing = bool(path) and self._audio is not None and self._audio.playing(path)
        missing = "This audio file is no longer on disk"
        parts = [("play", play, ("Pause" if playing else "Play") if path else missing, bool(path)),
                 ("seek", track.adjusted(-2, -9, 2, 9), "Click or drag to move through the clip" if path else missing, bool(path)),
                 ("time", time, "", False),
                 ("download", download, "Download this audio as a WAV file" if path else missing, bool(path))]
        return row, parts

    def _visible_players(self):
        """(message index, row, parts) for the players that are on screen now, in viewport coordinates."""
        if not self._players: return
        document, layout = self.document(), self.document().documentLayout()
        offset = QPointF(-self.horizontalScrollBar().value(), -self.verticalScrollBar().value())
        height = self.viewport().height()
        for index, position in self._players:
            block = document.findBlock(position)
            line = layout.blockBoundingRect(block).translated(offset)
            line.adjust(block.blockFormat().leftMargin(), 0, 0, 0)
            if line.bottom() < -PLAYER_HEIGHT or line.top() > height + PLAYER_HEIGHT: continue
            row, parts = self._player_layout(index, line)
            yield index, row, parts

    def _player_hit(self, point):
        for index, _row, parts in self._visible_players() or ():
            for name, rect, tip, enabled in parts:
                if name != "time" and rect.contains(QPointF(point)): return index, name, rect, tip, enabled
        return None

    def _scrub_to(self, index: int, x: float):
        """Move a clip to where the pointer is on its position bar."""
        path, seconds = self._audio_info(index)
        for i, _row, parts in self._visible_players() or ():
            if i != index: continue
            track = next(rect for name, rect, _t, _e in parts if name == "seek").adjusted(2, 9, -2, -9)
            fraction = min(1.0, max(0.0, (x - track.left()) / max(1.0, track.width())))
            if path and self._audio is not None:
                length = (self._audio.duration_ms(path) / 1000.0) or seconds
                self._audio.seek(path, int(fraction * length * 1000))
            return

    def _paint_players(self, painter: QPainter):
        for index, row, parts in self._visible_players():
            path, seconds = self._audio_info(index)
            active = bool(path) and self._audio.is_current(path)
            length = ((self._audio.duration_ms(path) / 1000.0) or seconds) if active else seconds
            position = self._audio.position_ms(path) / 1000.0 if active else 0.0
            painter.setPen(QPen(QColor(C["border_strong"]), 1)); painter.setBrush(QColor(C["surface"]))
            painter.drawRoundedRect(row.adjusted(0.5, 0.5, -0.5, -0.5), row.height() / 2, row.height() / 2)
            for name, rect, tip, enabled in parts:
                hovered = self._hover is not None and self._hover[:2] == (index, name) and enabled
                if name == "play":
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor(C["accent"] if enabled else C["border"]))
                    painter.drawEllipse(rect.adjusted(-1, -1, 1, 1) if hovered else rect)
                    ink = QColor(C["on_accent"] if enabled else C["text_disabled"]); painter.setBrush(ink)
                    c = rect.center()
                    if self._audio.playing(path or ""):                                   # two bars
                        painter.drawRoundedRect(QRectF(c.x() - 5, c.y() - 5.5, 3.6, 11), 1, 1); painter.drawRoundedRect(QRectF(c.x() + 1.4, c.y() - 5.5, 3.6, 11), 1, 1)
                    else:                                                                  # a triangle, nudged right so it looks centered
                        triangle = QPainterPath(); triangle.moveTo(c.x() - 3.4, c.y() - 6); triangle.lineTo(c.x() + 6, c.y()); triangle.lineTo(c.x() - 3.4, c.y() + 6); triangle.closeSubpath()
                        painter.drawPath(triangle)
                elif name == "seek":
                    track = rect.adjusted(2, 9, -2, -9)
                    painter.setPen(Qt.PenStyle.NoPen); painter.setBrush(QColor(C["border_strong"]))
                    painter.drawRoundedRect(track, 3, 3)
                    fraction = min(1.0, position / length) if length > 0 else 0.0
                    if fraction > 0:
                        painter.setBrush(QColor(C["accent"]))
                        painter.drawRoundedRect(QRectF(track.left(), track.top(), max(6.0, track.width() * fraction), track.height()), 3, 3)
                    if active or hovered:
                        painter.setBrush(QColor(C["accent"]))
                        painter.drawEllipse(QPointF(track.left() + track.width() * fraction, track.center().y()), 5, 5)
                elif name == "time":
                    painter.setFont(self._footer_font()); painter.setPen(QColor(C["text_muted"]))
                    painter.drawText(rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, f"{media.clock(position)} / {media.clock(length)}")
                elif name == "download":
                    if hovered:
                        painter.setPen(Qt.PenStyle.NoPen); painter.setBrush(QColor(C["pressed"] if self._pressed is not None and self._pressed[:2] == (index, name) else C["hover"]))
                        painter.drawRoundedRect(rect, 6, 6)
                    draw_line_icon(painter, "download", rect.center(), C["text"] if hovered else C["text_muted"] if enabled else C["text_disabled"], size=15)

    def _find_footers(self, order):
        """Remember where each footer line landed, as document positions that stay valid until the next render."""
        self._footers = []                                    # (the pointer's hover and press survive a redraw: replies are redrawn many times a second while one streams)
        if not order: return
        document, cursor = self.document(), QTextCursor(self.document())
        for index in order:
            cursor = document.find(FOOTER_MARK, cursor)
            if cursor.isNull(): break
            self._footers.append((index, cursor.selectionStart()))

    def _message(self, index: int) -> dict:
        messages = getattr(self, "_last", ([],))[0]
        return messages[index] if 0 <= index < len(messages) else {}

    def _speed_text(self, message: dict):
        """The speed (or the token count when there is no speed) and the longer text it reveals on hover."""
        metrics = message.get("metrics")
        if not isinstance(metrics, dict): return "", ""
        tokens, seconds, speed = metrics.get("generated_tokens") or 0, metrics.get("elapsed_seconds") or 0, metrics.get("tokens_per_second")
        detail = f"{tokens:,} tokens \u00b7 {seconds:.1f} s"
        if speed: return f"{speed:,.1f} tok/s", detail
        return (f"{tokens:,} tokens", detail) if tokens else ("", "")

    def _footer_font(self) -> QFont:
        font = QFont(self.font()); font.setPixelSize(12)
        return font

    def _footer_parts(self, index: int, line: QRectF):
        """The pieces of one footer, as (name, rectangle, tip, enabled). A reply's footer starts at the left edge of its
        line: the buttons, a gap, then the speed and why it ended. Your own message's footer is lined up under its bubble,
        against the right edge, and holds just the buttons (and "edited")."""
        message, metrics = self._message(index), QFontMetrics(self._footer_font())
        yours = message.get("role") == "user"
        top = line.center().y() - FOOTER_BUTTON / 2
        has_text = bool(str(message.get("content", "")).strip())
        newest = index == len(getattr(self, "_last", ([],))[0]) - 1                  # only the last message can be answered again
        regenerate = not yours and newest and self._follows_user(index)
        buttons = []
        for name, title in FOOTER_ACTIONS:
            if name == "regenerate" and not regenerate: continue
            enabled = has_text or name in ("branch", "delete", "regenerate") or (name == "edit" and yours and self._has_input(message))
            tip = title
            if name == "copy" and self._reply_copied == index: tip = "Copied"
            elif name == "regenerate": tip = "Regenerate: replace this reply with a new one"
            elif name == "delete" and self._armed == index: tip = "Click again to delete this message" if yours else "Click again to delete this reply"
            elif name == "delete": tip = "Delete this message (the reply stays)" if yours else "Delete this reply (the message it answers stays)"
            elif name == "branch": tip = "Branch: copy the chat up to and including this message into a new chat"
            if name == "regenerate" and self._generation_blocked: enabled, tip = False, f"{title} ({self._generation_blocked})"
            elif self._locked and name != "copy": enabled, tip = False, f"{title} (available when the current reply has finished)"
            buttons.append((name, tip, enabled))
        width = len(buttons) * (FOOTER_BUTTON + 2)
        respond = yours and newest and self._has_input(message)                       # nothing has answered this message of yours
        respond_width = (self._respond_width(metrics) + 6) if respond else 0
        status = reply_status(message)
        if yours:
            shown = metrics.elidedText(status, Qt.TextElideMode.ElideRight, 160) if status else ""
            used = width + respond_width + ((metrics.horizontalAdvance(shown) + 12) if shown else 0)
            x = self.viewport().width() - PAGE_SIDE - used + 2                         # flush with the bubble above
            parts = []
            if shown:
                parts.append(("status", QRectF(x, top, metrics.horizontalAdvance(shown) + 2, FOOTER_BUTTON), status, False)); x += metrics.horizontalAdvance(shown) + 12
            if respond:
                tip = f"Generate a response ({self._generation_blocked})" if self._generation_blocked else "Generate a response to this message"
                parts.append(("respond", QRectF(x, top, respond_width - 6, FOOTER_BUTTON), tip, not self._generation_blocked and not self._locked)); x += respond_width
        else:
            x, parts = line.left() - 6, []
        for name, tip, enabled in buttons:
            parts.append((name, QRectF(x, top, FOOTER_BUTTON, FOOTER_BUTTON), tip, enabled)); x += FOOTER_BUTTON + 2
        if yours: return parts
        text, detail = self._speed_text(message)
        if text:                                                                      # the speed follows the buttons, set apart from them
            x += FOOTER_GAP
            speed_width = metrics.horizontalAdvance(text) + 14
            parts.append(("speed", QRectF(x, top + 3, speed_width, FOOTER_BUTTON - 6), detail, True)); x += speed_width + 6
        if status:
            room = self.viewport().width() - 24 - (x + 8)
            if room > 48:
                shown = metrics.elidedText(status, Qt.TextElideMode.ElideRight, int(room))
                parts.append(("status", QRectF(x + 8, top, metrics.horizontalAdvance(shown) + 2, FOOTER_BUTTON), status, False))
        return parts

    def _follows_user(self, index: int) -> bool:
        """Whether the message before `index` is one of yours: a reply can only be written again to a message it answered."""
        return index >= 1 and self._message(index - 1).get("role") == "user" and self._has_input(self._message(index - 1))

    def _respond_width(self, metrics: QFontMetrics) -> int:
        return RESPOND_PAD + 14 + 6 + metrics.horizontalAdvance(RESPOND_LABEL) + RESPOND_PAD       # padding, icon, gap, words, padding

    def _visible_footers(self):
        """(message index, parts) for the footers that are on screen now, in viewport coordinates."""
        if not self._footers: return
        document, layout = self.document(), self.document().documentLayout()
        offset = QPointF(-self.horizontalScrollBar().value(), -self.verticalScrollBar().value())
        height = self.viewport().height()
        for index, position in self._footers:
            block = document.findBlock(position)
            line = layout.blockBoundingRect(block).translated(offset)
            line.adjust(block.blockFormat().leftMargin(), 0, 0, 0)               # the page's side margin is the block's own, so the text starts after it
            if line.bottom() < -FOOTER_BUTTON or line.top() > height + FOOTER_BUTTON: continue
            yield index, self._footer_parts(index, line)

    def _part_at(self, point):
        for index, parts in self._visible_footers() or ():
            for name, rect, tip, enabled in parts:
                if name != "status" and rect.contains(QPointF(point)): return index, name, rect, tip, enabled
        return self._player_hit(point)

    def paintEvent(self, event):
        if self._bubbles or self._thinks or self._codes or self._tables:               # behind the text, which Qt draws next
            back = QPainter(self.viewport()); back.setRenderHint(QPainter.RenderHint.Antialiasing); back.setClipRegion(event.region())
            if self._bubbles:
                back.setPen(QPen(QColor(C["bubble_border"]), 1)); back.setBrush(QColor(C["bubble"]))
                for rect in self._bubble_rects(): back.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), BUBBLE_RADIUS, BUBBLE_RADIUS)
            if self._thinks:                                                           # an outline only: the reasoning stays quieter than the answer
                back.setPen(QPen(QColor(C["border_strong"]), 1)); back.setBrush(Qt.BrushStyle.NoBrush)
                for rect in self._think_rects(): back.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), THINK_RADIUS, THINK_RADIUS)
            if self._codes: self._paint_codes(back)
            if self._tables: self._paint_tables(back)
            back.end()
        super().paintEvent(event)
        if not self._footers and not self._players: return
        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setClipRegion(event.region())
        if self._players: self._paint_players(painter)
        painter.setFont(self._footer_font())
        for index, parts in self._visible_footers() or ():
            for name, rect, tip, enabled in parts:
                hovered = self._hover is not None and self._hover[:2] == (index, name) and enabled
                if name == "status":
                    painter.setPen(QColor(C["text_muted"])); painter.drawText(rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, tip if rect.width() >= painter.fontMetrics().horizontalAdvance(tip) else painter.fontMetrics().elidedText(tip, Qt.TextElideMode.ElideRight, int(rect.width())))
                    continue
                fill = QColor(C["pressed"] if self._pressed is not None and self._pressed[:2] == (index, name) else C["hover"])
                if hovered and name != "respond":
                    painter.setPen(Qt.PenStyle.NoPen); painter.setBrush(fill); painter.drawRoundedRect(rect, 6, 6)
                if name == "respond":                                                  # a labelled button: it is the one thing to do here
                    color = C["text"] if hovered else C["text_subtle"] if enabled else C["text_disabled"]
                    pill = rect.adjusted(0.5, 3.5, -0.5, -3.5)
                    painter.setPen(QPen(QColor(C["border_hover"] if hovered else C["border_strong"] if enabled else C["border"]), 1))
                    painter.setBrush(fill if hovered else Qt.BrushStyle.NoBrush)
                    painter.drawRoundedRect(pill, pill.height() / 2, pill.height() / 2)
                    draw_line_icon(painter, "regenerate", QPointF(rect.left() + RESPOND_PAD + 7, rect.center().y()), color, size=13)
                    painter.setPen(QColor(color))
                    painter.drawText(QRectF(rect.left() + RESPOND_PAD + 20, rect.top(), rect.width() - RESPOND_PAD - 20, rect.height()),
                                     Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, RESPOND_LABEL)
                    continue
                if name == "speed":
                    painter.setPen(QColor(C["text"] if hovered else C["text_muted"]))
                    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self._speed_text(self._message(index))[0])
                    continue
                kind = "check" if name == "copy" and self._reply_copied == index else "trash" if name == "delete" else name
                if not enabled: color = C["text_disabled"]
                elif name == "delete" and self._armed == index: color = C["danger"]
                elif name == "copy" and self._reply_copied == index: color = C["success"]
                else: color = C["text"] if hovered else C["text_muted"]
                draw_line_icon(painter, kind, rect.center(), color, size=15)
        painter.end()

    def _set_hover(self, hit):
        key = None if hit is None else hit[:2]
        if key == (self._hover[:2] if self._hover else None): return
        self._hover = hit
        self.viewport().update()
        if hit is not None and hit[1] == "speed":              # the speed explains itself at once rather than after the usual tooltip delay
            rect = hit[2].toRect()
            QToolTip.showText(self.viewport().mapToGlobal(rect.bottomLeft()) + QPoint(0, 4), hit[3], self.viewport(), rect)
        elif QToolTip.isVisible():                              # leaving the speed (for nothing, or for a button with a tip of its own)
            QToolTip.hideText()

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        if self._scrub is not None:                                                   # dragging a clip's position bar
            self._scrub_to(self._scrub[0], event.position().x()); return
        hit = self._part_at(event.position().toPoint()) if (self._footers or self._players) else None
        self._set_hover(hit)
        if hit is not None and hit[4] and hit[1] != "speed": self.viewport().setCursor(Qt.CursorShape.PointingHandCursor)

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self._set_hover(None)

    def mousePressEvent(self, event):
        hit = self._part_at(event.position().toPoint()) if (self._footers or self._players) and event.button() == Qt.MouseButton.LeftButton else None
        if hit is not None and hit[1] == "seek" and hit[4]:
            self._scrub = hit; self._scrub_to(hit[0], event.position().x()); event.accept(); return
        if hit is not None:
            self._pressed = hit; self.viewport().update(); event.accept(); return       # a button press is not the start of a text selection
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if self._scrub is not None:
            self._scrub = None; event.accept(); return
        pressed, self._pressed = self._pressed, None
        if pressed is not None:
            self.viewport().update()
            hit = self._part_at(event.position().toPoint())
            if hit is not None and hit[:2] == pressed[:2] and hit[4] and hit[1] != "speed": self._activate(hit[0], hit[1])
            event.accept(); return
        self._click = event.position().toPoint()
        super().mouseReleaseEvent(event)

    def viewportEvent(self, event):
        if event.type() == QEvent.Type.ToolTip and (self._footers or self._players):
            hit = self._part_at(event.pos())
            if hit is not None:
                if hit[1] != "speed":                       # the speed's own text is shown as soon as the pointer arrives
                    QToolTip.showText(event.globalPos(), hit[3], self.viewport(), hit[2].toRect())
                return True
        return super().viewportEvent(event)

    def _activate(self, index: int, name: str):
        if name == "play":
            path, _seconds = self._audio_info(index)
            if path and self._audio is not None: self._audio.toggle(path)
        elif name == "download":
            self.message_action.emit("save_audio", index)
        elif name == "copy":
            QGuiApplication.clipboard().setText(str(self._message(index).get("content", "")))
            self._reply_copied = index; self.viewport().update()
            QTimer.singleShot(1600, lambda: self._forget_reply_copied(index))
        elif name == "delete" and self._armed != index:      # the first click only arms the button; a second one deletes
            self._armed = index; self.viewport().update()
            QTimer.singleShot(3000, lambda: self._disarm(index))
        else:
            self._armed = -1
            self.message_action.emit(name, index)

    def _forget_reply_copied(self, index: int):
        if self._reply_copied == index: self._reply_copied = -1; self.viewport().update()

    def _disarm(self, index: int):
        if self._armed == index: self._armed = -1; self.viewport().update()

    def createMimeDataFromSelection(self):
        data = super().createMimeDataFromSelection()          # the invisible footer marker is not part of what the reader copied
        if data.hasText(): data.setText(self._strip(data.text()))
        if data.hasHtml(): data.setHtml(self._strip(data.html()))
        return data


class LossChart(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(225)
        self.train = []
        self.valid = []

    def clear(self):
        self.train.clear(); self.valid.clear(); self.update()

    def add(self, event):
        for field, series in (("train_loss", self.train), ("valid_loss", self.valid)):
            value = event.get(field)
            if isinstance(value, (int, float)) and math.isfinite(value):
                series.append((event["step"], value))
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(C["surface"]))
        area = QRectF(54, 25, max(1, self.width()-80), max(1, self.height()-64))
        all_points = self.train + self.valid
        p.setPen(QColor(C["text_muted"]))
        if not all_points:
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Loss history will appear when training starts")
            return
        lo = min(v for _, v in all_points); hi = max(v for _, v in all_points)
        pad = max(.1, (hi-lo)*.12); lo = max(0, lo-pad); hi += pad
        max_step = max(1, max(s for s, _ in all_points))
        for i in range(5):
            y = area.top() + area.height()*i/4
            p.setPen(QColor(C["border"])); p.drawLine(int(area.left()), int(y), int(area.right()), int(y))
            p.setPen(QColor(C["text_muted"])); p.drawText(QRectF(0,y-9,46,18), Qt.AlignmentFlag.AlignRight, f"{hi-(hi-lo)*i/4:.2f}")
        p.drawText(QRectF(area.left(),area.bottom()+10,area.width(),22), Qt.AlignmentFlag.AlignRight, f"Step {max_step:,}")
        for series, color in ((self.train,C["accent_2"]),(self.valid,C["accent"])):
            if not series:
                continue
            path = QPainterPath()
            sampled = series[::max(1,len(series)//1500)]
            if sampled[-1] != series[-1]:
                sampled.append(series[-1])
            for i, (step, loss) in enumerate(sampled):
                x = area.left()+step/max_step*area.width(); y = area.bottom()-(loss-lo)/(hi-lo)*area.height()
                if i == 0: path.moveTo(x,y)
                else: path.lineTo(x,y)
            p.setPen(QPen(QColor(color),2)); p.drawPath(path)
            if len(sampled)==1:
                p.drawEllipse(path.currentPosition(),3,3)


def dot_icon(color, size=10):
    """A small filled circle, used as a status marker in lists."""
    pixmap = QPixmap(size, size); pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap); painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen); painter.setBrush(QColor(color)); painter.drawEllipse(1, 1, size - 2, size - 2)
    painter.end()
    return QIcon(pixmap)


def round_popup(popup):
    """Give a popup (a menu or a combo list) real rounded corners.

    The style sheet can round the *drawing*, but the popup window itself is rectangular; making it frameless and
    transparent lets the corners show what is behind them. (Without a compositing window manager the corners
    can look square or dark; nothing breaks.)
    """
    popup.setWindowFlags(popup.windowFlags() | Qt.WindowType.FramelessWindowHint | Qt.WindowType.NoDropShadowWindowHint)
    popup.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)


def style_combo_popup(combo: QComboBox):
    """Polished drop-down list: rounded, padded rows with hover and selection effects (see theme.py)."""
    popup = combo.view().window()
    popup.setObjectName("comboPopup")
    round_popup(popup)


class LinkedSlider(QSlider):
    """A horizontal slider kept in step with a spin box, so a setting can be dragged or typed.

    The slider's positions are mapped to the spin box's values by `to_value` and back by `to_pos`, which lets one class
    serve a plain scaled range (temperature) and a logarithmic one (a context window of 2,048 to 1,000,000 tokens).
    Moving the slider sets the spin box (which announces the change); changing the spin box only moves the handle.
    Like NoWheelComboBox it ignores the mouse wheel, so scrolling the settings panel never changes a value.
    """

    def __init__(self, spin, *, to_pos, to_value, maximum, parent=None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.spin, self._to_pos, self._to_value = spin, to_pos, to_value
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus); self.setRange(0, maximum)
        self.valueChanged.connect(self._moved); spin.valueChanged.connect(self.follow)
        self.follow()

    @classmethod
    def scaled(cls, spin, low, high, scale, parent=None):
        """Positions are the value times `scale`, between `low` and `high` (a spin box can hold more than the slider reaches)."""
        low_pos, high_pos = round(low * scale), round(high * scale)
        def to_pos(value): return min(max(round(value * scale), low_pos), high_pos) - low_pos
        def to_value(pos):
            value = (pos + low_pos) / scale
            return round(value) if isinstance(spin.singleStep(), int) else round(value, 2)
        return cls(spin, to_pos=to_pos, to_value=to_value, maximum=high_pos - low_pos, parent=parent)

    def retarget(self, to_pos, to_value, maximum):
        """Change the mapping (a different model allows a different range) and put the handle where the spin box says."""
        self._to_pos, self._to_value = to_pos, to_value
        self.blockSignals(True); self.setRange(0, max(1, maximum)); self.blockSignals(False)
        self.follow()

    def follow(self, _value=None):
        self.blockSignals(True); self.setValue(self._to_pos(self.spin.value())); self.blockSignals(False)

    def _moved(self, pos):
        value = self._to_value(pos)
        if value != self.spin.value(): self.spin.setValue(value)

    def wheelEvent(self, event):
        event.ignore()


class SettingRow(QWidget):
    """One setting in the generation panel: a label and an input on one line and, optionally, a slider under them.

    Every row is always shown. A setting that does not apply to the loaded model (or while the engine is busy) is
    dimmed and its tooltip says why. Hovering or focusing a row announces its description through `help_changed`;
    leaving it announces "" so the panel can fall back to its default help text.
    """
    help_changed = Signal(str)

    def __init__(self, title, field, help_text, slider=None, parent=None):
        super().__init__(parent)
        self.setObjectName("settingRow")
        self.title, self.field, self.slider, self.help_text, self._reason = title, field, slider, help_text, ""
        self.label = QLabel(title); self.label.setObjectName("parameter")
        box = QVBoxLayout(self); box.setContentsMargins(0, 0, 0, 0); box.setSpacing(4)
        line = QHBoxLayout(); line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(self.label); line.addStretch(); field.setFixedWidth(self.FIELD_WIDTH); line.addWidget(field); box.addLayout(line)
        if slider is not None: box.addWidget(slider)
        for child in (self.label, field, slider):
            if child is not None: child.installEventFilter(self)
        self.set_available(True)

    FIELD_WIDTH = 120

    def set_available(self, enabled: bool, reason: str = ""):
        """Enable or dim the row. `reason` (why it does not apply) is shown in the tooltip and the help text."""
        self._reason = reason
        for part in (self.label, self.field, self.slider):
            if part is not None: part.setEnabled(enabled)
        self.setToolTip(self.help_text + (f"\n\nNot available: {reason}" if reason else ""))

    def full_help(self) -> str:
        return self.help_text + (f" Not available: {self._reason}" if self._reason else "")

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.FocusIn: self.help_changed.emit(self.full_help())
        return False

    def enterEvent(self, event):
        self.help_changed.emit(self.full_help()); super().enterEvent(event)

    def leaveEvent(self, event):
        self.help_changed.emit(""); super().leaveEvent(event)
