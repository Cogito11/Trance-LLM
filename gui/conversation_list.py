"""Sidebar conversation rows, painting and drag and drop."""
from __future__ import annotations

from PySide6.QtCore import QEvent, Qt, QTimer, Signal, QPointF, QRect, QRectF
from PySide6.QtGui import QColor, QCursor, QFont, QPainter, QPen
from PySide6.QtWidgets import QApplication, QStyleOptionViewItem, QListWidget, QStyle, QStyledItemDelegate
from .theme import COLORS as C
from .icons import draw_line_icon


REPLYING_ROLE = Qt.ItemDataRole.UserRole + 1     # on a chat row: a reply is being written into this chat right now
KIND_ROLE = Qt.ItemDataRole.UserRole + 2         # what a sidebar row is: "chat", "folder" or "section"; UserRole holds its id
DEPTH_ROLE = Qt.ItemDataRole.UserRole + 3        # nesting level
OPEN_ROLE = Qt.ItemDataRole.UserRole + 4       # whether a folder is open
EXCERPT_ROLE = Qt.ItemDataRole.UserRole + 5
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
        if index.data(EXCERPT_ROLE): size.setHeight(size.height() + 18)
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
        excerpt = index.data(EXCERPT_ROLE)
        if lead or excerpt:
            shifted = QStyleOptionViewItem(option); shifted.rect = option.rect.adjusted(lead, 0, 0, -18 if excerpt else 0)
            super().paint(painter, shifted, index)
        else: super().paint(painter, option, index)
        marked, buttons = self._marked(option), self._buttons(option, kind)
        painter.save(); painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if excerpt:
            painter.save()
            font = QFont(option.font)
            font.setPixelSize(11)
            painter.setFont(font)
            painter.setPen(QColor(C["text_muted"]))
            area = option.rect.adjusted(lead + 8, option.rect.height() - 19, -buttons - 6, 0)
            painter.drawText(area, Qt.AlignmentFlag.AlignLeft, painter.fontMetrics().elidedText(excerpt, Qt.TextElideMode.ElideRight, area.width()))
            painter.restore()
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
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            if self.currentItem() is item: self.itemClicked.emit(item)
            else: self.setCurrentItem(item)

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
