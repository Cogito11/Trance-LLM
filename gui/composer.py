"""Message input, attachment previews and thumbnails."""
from __future__ import annotations

import math
from pathlib import Path
from PySide6.QtCore import QEvent, Qt, Signal, QPointF, QRectF
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QPlainTextEdit, QToolTip, QWidget
from .theme import COLORS as C
from .icons import draw_line_icon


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
