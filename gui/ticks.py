"""A column of short marks down the side of the chat, one for each message and reply, to jump around a long one."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QPoint, QRectF, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QApplication, QToolTip, QWidget

from .theme import COLORS as C
from .storage import memo_names
from .transcript import Transcript

FEWEST = 4                                  # messages before the marks are worth showing
PITCH, TIGHT = 9, 5                         # from one mark to the next: with room to spare, and the least
WIDTH, YOURS, THEIRS, CURRENT = 18, 10, 6, 14       # the column, and how long a mark is
PREVIEW = 90                                # characters of a message shown beside its mark


class MessageTicks(QWidget):
    """Sits over the right-hand margin of a `Transcript`. Yours are the longer marks; the one being read is accented. Hovering
    a mark shows how the message starts, clicking it jumps there, and the wheel moves through marks that do not all fit."""

    def __init__(self, transcript: Transcript):
        super().__init__(transcript)
        self.transcript = transcript
        self._first = 0                     # the first message marked, when they do not all fit
        self._seen = -1                     # updated when the transcript or scroll position changes
        self._hover = -1
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName("Jump to a message")
        transcript.view_changed.connect(self.refresh)
        bar = transcript.verticalScrollBar()
        bar.valueChanged.connect(lambda _v: self.refresh()); bar.rangeChanged.connect(lambda _l, _h: self.refresh())
        transcript.installEventFilter(self)
        self.hide()

    def eventFilter(self, watched, event):
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Show): self.refresh()
        return False

    # ---- which marks, and where --------------------------------------------------------------------------------------

    def _layout(self) -> tuple[int, int, int]:
        """(how many marks are drawn, the distance between them, how many messages there are)."""
        total = len(self.transcript.messages())
        room = max(TIGHT, self.transcript.viewport().height() - 48)
        if total * PITCH <= room: return total, PITCH, total
        if total * TIGHT <= room: return total, max(TIGHT, room // total), total
        return max(1, room // TIGHT), TIGHT, total

    def refresh(self):
        """Show, size and place the column for what the chat holds now."""
        count, pitch, total = self._layout()
        view = self.transcript.viewport()
        scrolls = self.transcript.verticalScrollBar().maximum() > 0 or self.transcript.partly_drawn()
        if total < FEWEST or not scrolls:
            self.hide(); return
        height = count * pitch
        area = view.geometry()
        self.setGeometry(area.right() - WIDTH - 1, area.top() + (area.height() - height) // 2, WIDTH, height)
        current = self.transcript.current_message()
        if current != self._seen:                       # follow the reading place when it moves, not while the wheel is used
            self._seen = current
            if not self._first <= current < self._first + count: self._first = current - count // 2
        self._first = max(0, min(self._first, total - count))
        self.show(); self.raise_(); self.update()

    def index_at(self, y: float) -> int:
        count, pitch, total = self._layout()
        row = min(count - 1, max(0, int(y // pitch)))
        return min(total - 1, self._first + row)

    def preview(self, index: int) -> str:
        message = self.transcript.messages()[index]
        who = "You" if message.get("role") == "user" else str(message.get("model_name") or "Trance")
        words = " ".join(Transcript._strip(str(message.get("content") or "")).split())
        if not words:
            attached = [str(i.get("name") or "attachment") for i in [*(message.get("images") or []), *(message.get("files") or [])] if isinstance(i, dict)]
            count = len(memo_names(message))
            if count: attached.append("Voice memo" if count == 1 else f"{count} voice memos")
            words = ", ".join(attached) or ("Generating\u2026" if message.get("status") == "generating" else "No text")
        if len(words) > PREVIEW: words = words[:PREVIEW].rstrip() + "\u2026"
        return f"{who}: {words}"

    def paintEvent(self, _event):
        count, pitch, total = self._layout()
        messages, current = self.transcript.messages(), self._seen
        painter = QPainter(self); painter.setRenderHint(QPainter.RenderHint.Antialiasing); painter.setPen(Qt.PenStyle.NoPen)
        for row in range(count):
            index = self._first + row
            if index >= total: break
            yours = messages[index].get("role") == "user"
            length, color = (YOURS, C["text_muted"]) if yours else (THEIRS, C["border_hover"])
            if index == current: length, color = CURRENT, C["accent"]
            if index == self._hover: length, color = WIDTH, C["text"] if index != current else C["accent"]
            paint = QColor(color)
            if (row == 0 and self._first > 0) or (row == count - 1 and self._first + count < total): paint.setAlphaF(0.35)      # more that way
            painter.setBrush(paint)
            painter.drawRoundedRect(QRectF(WIDTH - length, row * pitch + pitch / 2 - 1, length, 2), 1, 1)

    # ---- the pointer ---------------------------------------------------------------------------------------------

    def mouseMoveEvent(self, event):
        index = self.index_at(event.position().y())
        if index == self._hover and QToolTip.isVisible(): return
        self._hover = index; self.update()
        where = self.mapToGlobal(QPoint(-8, int(event.position().y()) - 14))
        text = self.preview(index)
        width = self.fontMetrics().horizontalAdvance(text) + 24
        QToolTip.showText(where - QPoint(min(width, 460), 0), text, self)

    def leaveEvent(self, event):
        self._hover = -1; self.update(); QToolTip.hideText()
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton: return
        self.transcript.jump_to(self.index_at(event.position().y()))

    def wheelEvent(self, event):
        count, _pitch, total = self._layout()
        if count >= total:                                              # every mark is showing: the wheel is for the chat
            QApplication.sendEvent(self.transcript.viewport(), event); return
        steps = -event.angleDelta().y() // 40
        self._first = max(0, min(self._first + steps, total - count))
        self._hover = -1; QToolTip.hideText()
        self.update(); event.accept()
