"""Shared desktop controls. The original widget imports remain available here."""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from PySide6.QtCore import QEvent, QEasingCurve, Qt, Signal, QPoint, QPointF, QRectF, QSize, QVariantAnimation
from PySide6.QtGui import QColor, QDesktopServices, QFontMetrics, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QSlider, QVBoxLayout, QComboBox, QDoubleSpinBox, QSpinBox, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QToolTip, QMenu, QPushButton, QScrollArea, QSizePolicy, QStackedWidget, QWidget
)
from .theme import STYLE, COLORS as C
from .icons import line_icon, draw_line_icon, sidebar_icon, LineIconButton
from .conversation_list import (
    REPLYING_ROLE, KIND_ROLE, DEPTH_ROLE, OPEN_ROLE, INDENT, ChatItemDelegate, ConversationList
)
from .composer import IMAGE_EXTENSIONS, THUMB, rounded_thumbnail, AttachmentStrip, Composer
from .transcript import (
    FOOTER_MARK, FOOTER_BUTTON, FOOTER_ACTIONS, RESPOND_LABEL, RESPOND_PAD, FOOTER_GAP, BUBBLE_MARK,
    THINK_MARK, THINK_PAD, THINK_PAD_FONT, THINK_RADIUS, BUBBLE_PAD_X, BUBBLE_PAD_V, BUBBLE_RADIUS,
    BUBBLE_SHARE, AUDIO_MARK, PLAYER_HEIGHT, PLAYER_WIDTH, PLAYER_BUTTON, IMAGE_HEIGHT, MORE_MARK,
    MESSAGE_MARK, MARKS, WINDOW_CHARS, WINDOW_MESSAGES, THINK_PAGE, THINK_PREVIEW_LINES, CODE_RADIUS,
    PAGE_SIDE, reply_status, find_section, Transcript
)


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
        self._label.setWordWrap(True)
        row.addWidget(self._label, 1)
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


COMPOSER_CONTROL_SIZE = 32


class ContextRing(QLabel):
    """A compact gauge with the full count available by hover and to screen readers."""
    clicked = Signal()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton: self.clicked.emit()
        else: super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return): self.clicked.emit()
        else: super().keyPressEvent(event)

    def __init__(self):
        super().__init__("Context 0% Used")
        self.setFixedSize(COMPOSER_CONTROL_SIZE, COMPOSER_CONTROL_SIZE)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.fraction = 0
        self.caption = "0%"

    def set_usage(self, used, window, tip):
        self.fraction = min(1, used / window) if window else 0
        percent = round(100 * self.fraction)
        self.caption = "<1%" if used and window and not percent else f"{percent}%"
        if used and not window:
            self.caption = "–"
            self.setText(f"Context {used:,} tokens")
        else:
            self.setText(f"Context {self.caption} Used")
        self.setAccessibleName(self.text())
        self.setAccessibleDescription(tip)
        self.setToolTip(tip)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        ring = QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
        painter.setPen(QPen(QColor(C["border_strong"]), 2))
        painter.drawEllipse(ring)
        painter.setPen(QPen(QColor(C["accent"]), 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawArc(ring, 90 * 16, -round(360 * 16 * self.fraction))
        font = painter.font()
        font.setPixelSize(10)
        if len(self.caption) == 4: font.setStretch(82)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor(C["text_muted"]))
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.caption)
        painter.end()


class SendStopButton(QPushButton):
    """Circular Send and Stop control with a stable hit target."""
    ICON = 20
    LABELS = {"send": "Send", "stop": "Stop"}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("primary")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(self.sizeHint())
        self.setProperty("roundSend", True)
        self.setIconSize(QSize(self.ICON, self.ICON))
        self._mode = "send"
        self.set_mode("send")

    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str):
        assert mode in self.LABELS
        self._mode = mode
        self.setIcon(self._icon(mode))
        self.setAccessibleName("Stop response" if mode == "stop" else "Send message")
        self.setToolTip("Stop the reply that is being written" if mode == "stop" else "Send message (Enter)")

    def sizeHint(self) -> QSize:
        return QSize(36, 36)

    def restyle(self):
        """The icon colors come from the palette; redraw them after a theme change."""
        self.setIcon(self._icon(self._mode))

    def _icon(self, mode: str) -> QIcon:
        icon, scale = QIcon(), 2
        for state, color in ((QIcon.Mode.Normal, C["on_accent"]), (QIcon.Mode.Disabled, C["accent_disabled_text"])):
            pixmap = QPixmap((self.ICON) * scale, self.ICON * scale); pixmap.fill(Qt.GlobalColor.transparent); pixmap.setDevicePixelRatio(scale)
            painter = QPainter(pixmap); painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            centre = QPointF(self.ICON / 2, self.ICON / 2)
            if mode == "stop":
                painter.setPen(Qt.PenStyle.NoPen); painter.setBrush(QColor(color))
                painter.drawRoundedRect(QRectF(centre.x() - 4.5, centre.y() - 4.5, 9, 9), 1.8, 1.8)
            else:
                draw_line_icon(painter, "up", centre, color, size=self.ICON, width=1.9)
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
        self.setFixedHeight(COMPOSER_CONTROL_SIZE)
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
        menu.deleteLater()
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
        self._factories = {}
        self.currentChanged.connect(lambda _index: self.updateGeometry())

    def addWidget(self, page: QWidget) -> int:
        scroller = QScrollArea(); scroller.setObjectName("pageScroll"); scroller.setFrameShape(QFrame.Shape.NoFrame)
        scroller.setWidgetResizable(True); scroller.setWidget(page)
        page.setAutoFillBackground(False)           # QScrollArea paints its widget; the page keeps drawing nothing of its own
        return super().addWidget(scroller)

    @staticmethod
    def _page(scroller: QWidget | None) -> QWidget | None:
        return scroller.widget() if isinstance(scroller, QScrollArea) else scroller

    def defer(self, factory):
        index = self.addWidget(QWidget())
        self._factories[index] = factory

    def setCurrentIndex(self, index):
        self.widget(index)
        super().setCurrentIndex(index)

    def widget(self, index: int) -> QWidget | None:
        scroller = super().widget(index)
        factory = self._factories.pop(index, None)
        if factory:
            page = factory()
            scroller.setWidget(page)
            page.setAutoFillBackground(False)
        return self._page(scroller)

    def currentWidget(self) -> QWidget | None:
        return self._page(super().currentWidget())

    def indexOf(self, page: QWidget) -> int:
        return next((n for n in range(self.count()) if n not in self._factories and self.widget(n) is page), -1)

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


class SlidingPane(QWidget):
    """Clip a full-sized panel as the main layout gives space to or takes space from it."""

    def __init__(self, panel, *, left=False):
        super().__init__()
        self.panel = panel
        self.left = left
        self.full_width = panel.maximumWidth()
        self.target = self.full_width
        panel.setParent(self)
        self.animation = QVariantAnimation(self)
        self.animation.valueChanged.connect(self._step)
        self.animation.finished.connect(self._finish)
        self.setMinimumWidth(panel.minimumWidth())
        self.setMaximumWidth(self.full_width)

    def sizeHint(self):
        return QSize(self.full_width, self.panel.sizeHint().height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._position()

    def _position(self):
        x = self.width() - self.full_width if self.left else 0
        self.panel.setGeometry(x, 0, self.full_width, self.height())

    def _step(self, width):
        if self.animation.state() == QVariantAnimation.State.Running:
            self.setMaximumWidth(width)

    def _finish(self):
        self.setMaximumWidth(self.target)
        self.setMinimumWidth(min(self.panel.minimumWidth(), self.target))
        self.setVisible(bool(self.target))
        self._position()

    def reveal(self, shown, width, *, animate):
        target = width if shown else 0
        if animate and target == self.target and width == self.full_width: return
        self.animation.stop()
        start = 0 if self.isHidden() else self.width()
        self.target, self.full_width = target, width
        if not animate or start == target:
            self._finish()
            return
        self.setMinimumWidth(0)
        self.setMaximumWidth(start)
        self._position()
        self.show()
        # Reversing mid-slide starts at the current width and covers only the remaining distance.
        self.animation.setDuration(max(60, round((220 if shown else 180) * abs(target-start) / width)))
        self.animation.setEasingCurve(QEasingCurve.Type.OutCubic if shown else QEasingCurve.Type.InOutCubic)
        self.animation.setStartValue(start)
        self.animation.setEndValue(target)
        self.animation.start()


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


class CardGrid(QWidget):
    """Equal-width cards in as many columns as fit (three at most), reflowing as the window is resized."""
    GAP = 12

    def __init__(self, cards, parent=None):
        super().__init__(parent)
        self.cards, self._columns = list(cards), 0
        self.grid = QGridLayout(self); self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(self.GAP); self.grid.setVerticalSpacing(self.GAP)
        self._flow(3)

    def columns(self) -> int:
        return self._columns

    def minimumSizeHint(self):
        # One card is all it needs: it reflows into fewer columns instead of asking its page for three cards of width.
        hint = super().minimumSizeHint()
        hint.setWidth(self.cards[0].minimumWidth() if self.cards else hint.width())
        return hint

    def _flow(self, columns: int):
        if columns == self._columns: return
        self._columns = columns
        while self.grid.count(): self.grid.takeAt(0)
        for column in range(3): self.grid.setColumnStretch(column, 1 if column < columns else 0)
        for n, card in enumerate(self.cards): self.grid.addWidget(card, n // columns, n % columns)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        card = self.cards[0].minimumWidth() if self.cards else 190
        self._flow(max(1, min(3, (self.width() + self.GAP) // (card + self.GAP))))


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
    """Two groups of buttons that stack when the row is too narrow. Set align_left to keep both groups together.

    The first group stays at the left, the second moves to a line of its own at the right. Left as one row, a page's
    buttons would set how narrow the whole window can get. The row flips to stacked as soon as the two groups no longer
    fit side by side, so the window is free to keep shrinking, and back to one row once there is room for it again.
    """
    HYSTERESIS = 24

    def __init__(self, start, end, parent=None, *, spacing: int = 16, allow_elision=False, align_left=False):
        super().__init__(parent)
        self._allow_elision = allow_elision
        self._align_left = align_left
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
        alignment = Qt.AlignmentFlag.AlignLeft if self._align_left else Qt.AlignmentFlag.AlignRight
        if self._stacked: self.grid.addLayout(self.end, 1, 0, 1, 3, alignment)
        else: self.grid.addLayout(self.end, 0, 1 if self._align_left else 2, alignment)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._reflow()

    def event(self, event):
        result = super().event(event)
        if event.type() == QEvent.Type.LayoutRequest and self._allow_elision:
            # The microphone, voice toggle and thinking levels can change without a resize.
            self._reflow()
        return result

    def _reflow(self):
        needed = sum((group.minimumSize() if self._allow_elision else group.sizeHint()).width()
                     for group in (self.start, self.end)) + 2 * self.grid.horizontalSpacing()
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


class LossChart(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(225)
        self.setMouseTracking(True)
        self.setAccessibleName("Loss chart. Ctrl+wheel to zoom, double click to reset.")
        self.clear()

    def clear(self):
        self.train, self.valid = [], []
        self.checkpoints = []
        self._zoom = None
        self._lo, self._hi, self._step = math.inf, -math.inf, 1
        self.update()

    def checkpoint(self, step):
        self.checkpoints.append(step)
        self.update()

    def _bounds(self):
        return self._zoom or (0, self._step)

    def _step_at(self, x):
        low, high = self._bounds()
        return low + min(1, max(0, (x - 54) / max(1, self.width() - 80))) * (high - low)

    def wheelEvent(self, event):
        if not self.train or not event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            return super().wheelEvent(event)
        low, high = self._bounds()
        center = self._step_at(event.position().x())
        scale = .65 if event.angleDelta().y() > 0 else 1 / .65
        span = min(self._step, max(1, (high - low) * scale))
        start = min(self._step - span, max(0, center - span * (center - low) / (high - low)))
        self._zoom = None if span == self._step else (start, start + span)
        self.update()
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self._zoom = None
        self.update()

    def mouseMoveEvent(self, event):
        target = self._step_at(event.position().x())
        lines = []
        for title, series in (("Train", self.train), ("Validation", self.valid)):
            if not series: continue
            i = bisect_left(series, (target,))
            step, value = min(series[max(0, i-1):i+1], key=lambda pair: abs(pair[0] - target))
            lines.append(f"{title} · step {step:,} · {value:.5f}")
        if lines:
            lines.append("Ctrl+wheel to zoom · Double click to reset")
            QToolTip.showText(event.globalPosition().toPoint(), "\n".join(lines), self)

    def add(self, event):
        for field, series in (("train_loss", self.train), ("valid_loss", self.valid)):
            value = event.get(field)
            if isinstance(value, (int, float)) and math.isfinite(value):
                series.append((event["step"], value))
                self._lo, self._hi = min(self._lo, value), max(self._hi, value)
                self._step = max(self._step, event["step"])
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(C["surface"]))
        area = QRectF(54, 25, max(1, self.width()-80), max(1, self.height()-64))
        p.setPen(QColor(C["text_muted"]))
        if not self.train and not self.valid:
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Loss history will appear when training starts")
            return
        lo, hi = self._lo, self._hi
        pad = max(.1, (hi-lo)*.12); lo = max(0, lo-pad); hi += pad
        min_step, max_step = self._bounds()
        def step_x(step):
            return area.left() + (step - min_step) / (max_step - min_step) * area.width()
        for i in range(5):
            y = area.top() + area.height()*i/4
            p.setPen(QColor(C["border"])); p.drawLine(int(area.left()), int(y), int(area.right()), int(y))
            p.setPen(QColor(C["text_muted"])); p.drawText(QRectF(0,y-9,46,18), Qt.AlignmentFlag.AlignRight, f"{hi-(hi-lo)*i/4:.2f}")
        p.drawText(QRectF(area.left(),area.bottom()+10,area.width(),22), Qt.AlignmentFlag.AlignRight, f"Steps {round(min_step):,} – {round(max_step):,}")
        p.setClipRect(area)
        p.setPen(QPen(QColor(C["text_muted"]), 1, Qt.PenStyle.DashLine))
        for step in self.checkpoints:
            if min_step <= step <= max_step:
                p.drawLine(QPointF(step_x(step), area.top()), QPointF(step_x(step), area.bottom()))
        for series, color in ((self.train,C["accent_2"]),(self.valid,C["accent"])):
            if not series:
                continue
            path = QPainterPath()
            left = max(0, bisect_left(series, (min_step,)) - 1)
            right = min(len(series), bisect_right(series, (max_step, math.inf)) + 1)
            sampled = series[left:right:max(1, (right-left)//1500)]
            if sampled[-1] != series[right-1]:
                sampled.append(series[right-1])
            for i, (step, loss) in enumerate(sampled):
                x = step_x(step); y = area.bottom()-(loss-lo)/(hi-lo)*area.height()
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
