"""Line icons and icon buttons shared by the desktop controls."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QPushButton
from .theme import COLORS as C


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
    elif kind == "up":
        p.moveTo(8, 13); p.lineTo(8, 2.5); p.moveTo(3.5, 7); p.lineTo(8, 2.5); p.lineTo(12.5, 7)
    elif kind == "arrow":                                                                # points right
        p.moveTo(2.5, 8); p.lineTo(13, 8); p.moveTo(8.6, 3.6); p.lineTo(13, 8); p.lineTo(8.6, 12.4)
    elif kind == "open":
        p.moveTo(9, 2); p.lineTo(14, 2); p.lineTo(14, 7)
        p.moveTo(14, 2); p.lineTo(7, 9)
        p.moveTo(6, 3); p.lineTo(3, 3); p.quadTo(2, 3, 2, 4); p.lineTo(2, 13)
        p.quadTo(2, 14, 3, 14); p.lineTo(12, 14); p.quadTo(13, 14, 13, 13); p.lineTo(13, 10)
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
    elif kind == "cube":
        p.moveTo(8, 1); p.lineTo(14, 4.5); p.lineTo(14, 11.5); p.lineTo(8, 15)
        p.lineTo(2, 11.5); p.lineTo(2, 4.5); p.closeSubpath()
        p.moveTo(2, 4.5); p.lineTo(8, 8); p.lineTo(14, 4.5); p.moveTo(8, 8); p.lineTo(8, 15)
    elif kind == "sliders":
        for x, y in ((6, 4), (10, 12)):
            p.moveTo(1.5, y); p.lineTo(x-2, y); p.addEllipse(QPointF(x, y), 2, 2)
            p.moveTo(x+2, y); p.lineTo(14.5, y)
    elif kind == "grid":
        p.addRoundedRect(QRectF(2, 2, 12, 12), 1, 1)
        p.moveTo(2, 6); p.lineTo(14, 6); p.moveTo(2, 10); p.lineTo(14, 10)
        p.moveTo(6, 2); p.lineTo(6, 14)
    elif kind == "chat":
        p.moveTo(2, 2); p.lineTo(14, 2); p.lineTo(14, 11); p.lineTo(7, 11); p.lineTo(2, 14); p.closeSubpath()
        p.moveTo(5, 5); p.lineTo(11, 5); p.moveTo(5, 8); p.lineTo(9, 8)
    elif kind == "bookmark":
        p.moveTo(3.5, 2); p.lineTo(12.5, 2); p.lineTo(12.5, 14); p.lineTo(8, 11); p.lineTo(3.5, 14); p.closeSubpath()
    elif kind == "chart":
        p.moveTo(2, 2); p.lineTo(2, 14); p.lineTo(14, 14)
        p.moveTo(4, 10); p.lineTo(7, 6); p.lineTo(10, 8); p.lineTo(14, 3)
    elif kind == "chip":
        p.addRoundedRect(QRectF(3, 3, 10, 10), 1, 1); p.addRect(QRectF(6, 6, 4, 4))
        for a, b in ((1, 3), (13, 15)):
            for x in (6, 10):
                p.moveTo(x, a); p.lineTo(x, b); p.moveTo(a, x); p.lineTo(b, x)
    elif kind == "settings":
        p.addEllipse(QPointF(8, 8), 5, 5); p.addEllipse(QPointF(8, 8), 2, 2)
        for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1), (.7, .7), (.7, -.7), (-.7, .7), (-.7, -.7)):
            p.moveTo(8+5*x, 8+5*y); p.lineTo(8+7*x, 8+7*y)
    elif kind == "folder":
        p.moveTo(2, 12.5); p.lineTo(2, 3.5); p.lineTo(6.2, 3.5); p.lineTo(7.8, 5.2); p.lineTo(14, 5.2); p.lineTo(14, 12.5); p.closeSubpath()
    elif kind == "new_folder":
        p.moveTo(2, 12.5); p.lineTo(2, 3.5); p.lineTo(6.2, 3.5); p.lineTo(7.8, 5.2); p.lineTo(14, 5.2); p.lineTo(14, 12.5); p.closeSubpath()
        p.moveTo(8, 6.9); p.lineTo(8, 10.9); p.moveTo(6, 8.9); p.lineTo(10, 8.9)
    elif kind == "image":
        p.addRoundedRect(QRectF(1.5, 2, 13, 12), 2, 2)
        p.addEllipse(QPointF(5.5, 5.8), 1.2, 1.2)
        p.moveTo(2, 12); p.lineTo(6, 9); p.lineTo(8, 10.5); p.lineTo(11, 7.5); p.lineTo(14, 10.5)
    elif kind == "file":
        p.moveTo(3, 1.5); p.lineTo(9, 1.5); p.lineTo(13, 5.5); p.lineTo(13, 14.5); p.lineTo(3, 14.5); p.closeSubpath()
        p.moveTo(9, 1.5); p.lineTo(9, 5.5); p.lineTo(13, 5.5)
        p.moveTo(5.5, 9); p.lineTo(10.5, 9); p.moveTo(5.5, 11.5); p.lineTo(9, 11.5)
    elif kind == "pause":
        p.moveTo(5, 3); p.lineTo(5, 13); p.moveTo(11, 3); p.lineTo(11, 13)
    elif kind == "play":
        p.moveTo(4, 2); p.lineTo(13, 8); p.lineTo(4, 14); p.closeSubpath()
    elif kind == "microphone":
        p.addRoundedRect(QRectF(5.6, 1.2, 4.8, 8.3), 2.4, 2.4)
        p.moveTo(3, 7); p.cubicTo(3, 13.5, 13, 13.5, 13, 7)
        p.moveTo(8, 12); p.lineTo(8, 14.8); p.moveTo(5.6, 14.8); p.lineTo(10.4, 14.8)
    elif kind == "stop":
        p.addRoundedRect(QRectF(3, 3, 10, 10), 1, 1)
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


def link_icon(name: str) -> QIcon:
    """Tint the About links' SVG silhouettes to match the current button text."""
    path = Path(__file__).parent / "assets" / f"{name}.svg"
    pixmap = QIcon(str(path)).pixmap(32, 32)
    if pixmap.isNull(): return QIcon()
    painter = QPainter(pixmap)
    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
    painter.fillRect(pixmap.rect(), QColor(C["text"]))
    painter.end()
    pixmap.setDevicePixelRatio(2)
    return QIcon(pixmap)


def sidebar_icon(kind, color=None):
    pixmap = QPixmap(32, 32)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    draw_line_icon(painter, kind, QPointF(16, 16), color or C["text_subtle"], size=32)
    painter.end()
    pixmap.setDevicePixelRatio(2)
    return QIcon(pixmap)


class LineIconButton(QPushButton):
    """A small square button that shows one of the `line_icon` drawings, or a round one with the drawing inside a circle
    (``circle=True``: the plus button that attaches pictures)."""
    def __init__(self, kind: str, size: int = 30, parent=None, *, circle: bool = False):
        super().__init__(parent)
        self._level = 0.
        self.setObjectName("iconButton"); self._kind, self._circle = kind, circle
        self.setFixedSize(size, size); self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_kind(self, kind):
        self._kind = kind
        self.update()

    def set_level(self, level):
        if self._level != level:
            self._level = level
            self.update()

    def _paint_circle(self):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        on, hover = self.isEnabled(), self.underMouse() and self.isEnabled()
        checked = self.isChecked() and on
        painter.setPen(QPen(QColor(C["accent"] if hover or checked else C["border_strong"] if on else C["border"]), 1.2))
        painter.setBrush(QColor(C["hover"]) if hover else Qt.BrushStyle.NoBrush)
        if checked:
            wash = QColor(C["accent"])
            wash.setAlphaF(0.18)
            painter.setBrush(wash)
        painter.drawEllipse(QRectF(self.rect()).adjusted(1, 1, -1, -1))
        color = C["accent"] if hover or checked else C["text"] if on else C["text_disabled"]
        center = QPointF(self.width() / 2, self.height() / 2)
        if self._kind == "stop":
            box = QRectF(center.x() - 7, center.y() - 7, 14, 14)
            path = QPainterPath()
            path.addRoundedRect(box, 2, 2)
            painter.setClipPath(path)
            painter.fillRect(box.adjusted(0, 14 * (1 - self._level), 0, 0), QColor(C["accent"]))
            painter.setClipping(False)
            painter.strokePath(path, QPen(QColor(color), 1.5))
        else:
            speaker = self._kind == "speaker"
            if speaker and on and not (hover or checked): color = C["text_muted"]
            draw_line_icon(painter, self._kind, center, color, size=16 if self.width() >= 32 else 13,
                           width=1.4 if speaker else 1.7)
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
