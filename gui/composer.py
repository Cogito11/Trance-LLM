"""Message input, attachment previews and thumbnails."""
from __future__ import annotations

import math
from pathlib import Path
from PySide6.QtCore import QEvent, Qt, Signal, QPointF, QRectF
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QTextCursor
from PySide6.QtWidgets import QPlainTextEdit, QTextEdit, QToolTip, QWidget
from .theme import COLORS as C
from .icons import draw_line_icon, LineIconButton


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
    file or voice memo, above the box, each with a close button. They wrap onto further rows when the box is narrow.

    Hidden while there is nothing. ``set_items`` takes dicts with ``name`` and either a ``thumb`` QImage, or
    file or memo details. A memo includes its index and waveform. The ``removed`` signal reports the position of the one whose button was pressed.
    """
    removed = Signal(int)
    preview = Signal(int)
    GAP, CLOSE, FILE_WIDTH = 8, 18, 180

    def __init__(self, parent=None):
        super().__init__(parent)
        self._items: list[dict] = []
        self._buttons = {}
        self._playing, self._progress = -1, 0.0
        self._paused = False
        self._preview_enabled = True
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
        for button in self._buttons.values():
            button.hide()
            button.deleteLater()
        self._buttons.clear()
        for item in items:
            if item.get("kind") == "memo":
                n = item["index"]
                button = self._buttons[n] = LineIconButton("play", 30, self, circle=True)
                button.clicked.connect(lambda _, i=n: self.preview.emit(i))
                button.show()
        self._sync_buttons()
        self._items = [{**item, "tile": self._tile(item.get("thumb"))} for item in items]       # cut once here, not on every repaint
        self._hover = -1
        self.setVisible(bool(items)); self._arrange(); self.update()

    def set_preview(self, index, paused=False, progress=0.0, enabled=True):
        changed = (self._playing, self._paused, self._preview_enabled) != (index, paused, enabled)
        self._playing, self._paused, self._preview_enabled = index, paused, enabled
        self._progress = progress
        if changed: self._sync_buttons()
        if changed or index >= 0: self.update()

    def _sync_buttons(self):
        for index, button in self._buttons.items():
            active = index == self._playing
            pause = active and not self._paused
            button.set_kind("pause" if pause else "play")
            action = "Pause" if pause else "Resume" if active else "Play"
            button.setToolTip(f"{action} voice memo {index + 1}")
            button.setAccessibleName(button.toolTip())
            button.setEnabled(self._preview_enabled)

    def _arrange(self):
        x, y, rects = 2, 6, []
        for item in self._items:
            width = self.FILE_WIDTH if item.get("kind") in ("file", "memo") else THUMB
            if rects and x + width + 6 > self.width(): x, y = 2, y + THUMB + self.GAP
            if item.get("kind") == "memo": self._buttons[item["index"]].move(x + 9, y + 13)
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

    def _paint_memo(self, painter, rect, item):
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(C["control"]))
        painter.drawRoundedRect(rect, 9, 9)
        bars = item["waveform"]
        left = rect.left() + 48
        for n, amplitude in enumerate(bars):
            played = item["index"] == self._playing and n < self._progress * len(bars)
            painter.setBrush(QColor(C["accent"] if played else C["text_subtle"]))
            height = 2 + amplitude * 19
            painter.drawRoundedRect(QRectF(left + n * 4, rect.top() + 18 - height / 2, 2.5, height), 1, 1)
        font = QFont(self.font())
        font.setPixelSize(11)
        painter.setFont(font)
        label = QRectF(left, rect.top() + 30, rect.width() - 61, 20)
        painter.setPen(QColor(C["text"]))
        painter.drawText(label, Qt.AlignmentFlag.AlignVCenter, item["name"])
        painter.setPen(QColor(C["text_muted"]))
        painter.drawText(label, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, item["detail"])
        painter.restore()

    def paintEvent(self, event):
        painter = QPainter(self); painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for i, item in enumerate(self._items):
            rect = self._rect(i)
            if item.get("kind") == "file": self._paint_file(painter, rect, item)
            elif item.get("kind") == "memo": self._paint_memo(painter, rect, item)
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


class Composer(QPlainTextEdit):
    submitted = Signal()
    ctrl_enter = False
    files_added = Signal(list)             # what was pasted or dropped into the box to attach: file paths (str) and QImages

    def __init__(self, parent=None, *, auto_size=False):
        super().__init__(parent)
        self._live_start = None
        self._auto_size = auto_size
        self._sizing = False
        if auto_size:
            self.textChanged.connect(self._fit_content)
            self.document().documentLayout().documentSizeChanged.connect(self._fit_content)
            self._fit_content()

    @property
    def live_dictation(self):
        return self._live_start is not None

    def begin_dictation(self):
        cursor = self.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self._live_start = cursor.position()
        self._prefix = "" if cursor.atBlockStart() or cursor.block().text()[-1:].isspace() else " "
        self._live_edited = False
        self.setReadOnly(True)

    def update_dictation(self, text, stable):
        """Replace only this recording's suffix. Qt positions count UTF-16 units."""
        if not self.live_dictation: return
        cursor = self.textCursor()
        cursor.setPosition(self._live_start)
        cursor.movePosition(QTextCursor.MoveOperation.End, QTextCursor.MoveMode.KeepAnchor)
        if self._live_edited: cursor.joinPreviousEditBlock()
        else: cursor.beginEditBlock()
        if text:
            cursor.insertText(self._prefix + text)
            self._live_edited = True
        else:
            cursor.removeSelectedText()
        cursor.endEditBlock()
        self.setTextCursor(cursor)
        selections = []
        if len(stable) < len(text):
            start = self._live_start + len((self._prefix + stable).encode("utf-16-le")) // 2
            cursor.setPosition(start, QTextCursor.MoveMode.KeepAnchor)
            tentative = QTextEdit.ExtraSelection()
            tentative.cursor = cursor
            tentative.format.setForeground(QColor(C["text_muted"]))
            selections.append(tentative)
        self.setExtraSelections(selections)
        self.ensureCursorVisible()

    def end_dictation(self, text=""):
        if not self.live_dictation: return
        self.update_dictation(text, text)
        self._live_start = None
        self.setReadOnly(False)
        if text: self.setFocus()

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
            if self.ctrl_enter and not event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                super().keyPressEvent(event)
                return
            self.submitted.emit()
            event.accept()
        else:
            super().keyPressEvent(event)
