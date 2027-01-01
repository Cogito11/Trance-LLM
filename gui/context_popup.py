"""In-app meter for the current request and a separate next-request budget."""
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton,
                               QScrollArea, QVBoxLayout, QWidget)

from .modal import ModalOverlay
from .theme import COLORS as C


class Breakdown(QWidget):
    colors = ("accent", "important", "info", "success", "warning", "text_muted", "info", "success")

    def __init__(self):
        super().__init__()
        self.counts = []
        self.setFixedHeight(7)
        self.setAccessibleName("Estimated prompt composition")

    def paintEvent(self, event):
        painter = QPainter(self)
        total = sum(self.counts) or 1
        start = used = 0
        for color, count in zip(self.colors, self.counts):
            used += count
            end = round(self.width() * used / total)
            if end > start:
                painter.fillRect(start, 0, max(1, end - start - 1), self.height(), QColor(C[color]))
            start = end


class ContextPopup(ModalOverlay):
    CARD_WIDTH, CARD_HEIGHT = 488, 590

    def __init__(self, parent):
        super().__init__(parent)
        self._meter_color = None
        self.refresh = QTimer(self, interval=180, singleShot=True)
        self.closed.connect(self.refresh.stop)
        box = QVBoxLayout(self.card)
        box.setContentsMargins(23, 16, 23, 18)
        box.setSpacing(10)
        header = QHBoxLayout()
        title = QLabel("Context usage")
        title.setObjectName("modalTitle")
        header.addWidget(title, 1)
        self.close_button = QPushButton("✕")
        self.close_button.setObjectName("iconButton")
        self.close_button.setAccessibleName("Close context usage")
        self.close_button.setFixedSize(32, 32)
        self.close_button.clicked.connect(self.dismiss)
        header.addWidget(self.close_button)
        box.addLayout(header)
        current = QHBoxLayout()
        self.percent, self.last = QLabel(), QLabel()
        self.last.setWordWrap(True)
        current.addWidget(self.percent)
        current.addSpacing(6)
        current.addWidget(self.last, 1)
        box.addLayout(current)
        self.meter = QProgressBar()
        self.meter.setAccessibleName("Current context usage")
        self.meter.setTextVisible(False)
        self.meter.setFixedHeight(12)
        box.addWidget(self.meter)
        self.remaining = QLabel()
        self.remaining.setObjectName("muted")
        self.remaining.setWordWrap(True)
        box.addWidget(self.remaining)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background:transparent; }")
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        scroll.setWidget(body)
        box.addWidget(scroll, 1)
        detail = QVBoxLayout(body)
        detail.setContentsMargins(0, 0, 6, 0)
        detail.setSpacing(10)
        def divider():
            line = QFrame()
            line.setFixedHeight(1)
            line.setStyleSheet(f"background:{C['border_strong']}")
            detail.addWidget(line)
        divider()
        top = QHBoxLayout()
        top.addWidget(QLabel("<b>Next prompt</b>"), 1)
        self.estimate = QLabel()
        top.addWidget(self.estimate)
        detail.addLayout(top)
        self.breakdown = Breakdown()
        detail.addWidget(self.breakdown)
        self.rows = []
        for color in self.breakdown.colors:
            row = QHBoxLayout()
            dot, name, value = QLabel("●"), QLabel(), QLabel()
            dot.setStyleSheet(f"color:{C[color]};font-size:11px")
            row.addWidget(dot)
            row.addWidget(name, 1)
            row.addWidget(value)
            self.rows.append((dot, name, value))
            detail.addLayout(row)
        detail.addSpacing(3)
        divider()
        budget = QHBoxLayout()
        budget.addWidget(QLabel("<b>Response budget</b>"), 1)
        self.reserve = QLabel()
        budget.addWidget(self.reserve)
        detail.addLayout(budget)
        self.available = QLabel()
        self.available.setWordWrap(True)
        detail.addWidget(self.available)
        self.hint = QLabel()
        self.hint.setObjectName("muted")
        self.hint.setWordWrap(True)
        detail.addWidget(self.hint)
        detail.addStretch()
        self.detail = detail
        self.scroll = scroll

    def refresh_current(self, used, estimated, omitted, window):
        fraction = min(1, used / window) if window else 0
        percent = round(100 * fraction)
        color = C["danger" if fraction >= .95 else "warning" if fraction >= .8 else "accent"]
        if color != self._meter_color:
            self._meter_color = color
            self.percent.setStyleSheet(f"font-size:30px;font-weight:bold;color:{color}")
            self.meter.setStyleSheet(f"QProgressBar::chunk {{background:{color};border-radius:6px}}")
        self.percent.setText(("<1%" if used and not percent else f"{percent}%") if window else "—")
        self.last.setText(f"<b>{used:,} tokens</b>" + (f" of {window:,}" if window else "") +
                          ("<br>Estimated" if estimated else "<br>Model reported" if used else "<br>Empty context"))
        self.meter.setVisible(bool(window))
        if window:
            self.meter.setRange(0, window)
            self.meter.setValue(min(used, window))
        note = f"{max(0, window-used):,} tokens remaining" if window else "Context window unknown"
        if omitted: note += f" · {omitted} older exchange{'s' if omitted != 1 else ''} omitted"
        self.remaining.setText(note)

    def show_usage(self, used, estimated, omitted, window, costs, reserve, media):
        self.refresh_current(used, estimated, omitted, window)
        self.breakdown.counts = [count for _, count in costs]
        self.breakdown.update()
        for (dot, label, value), (name, count) in zip(self.rows, costs):
            label.setText(name)
            value.setText(f"~{count:,}")
            for widget in (dot, label, value): widget.setVisible(bool(count))
        self.reserve.setText(f"{reserve:,} tokens" if reserve else "No fixed limit")
        self.window_size, self.budget = window, reserve
        self.hint.setText("Estimates exclude image and audio tokens." if media else
                          "Estimates include replayed tools and documents. The next prompt can differ from the last request.")
        self.set_projection(sum(self.breakdown.counts))
        if not self.isVisible():
            self.open()
            self.scroll.verticalScrollBar().setValue(0)
            self.close_button.setFocus()

    def _card_height(self, width):
        if not hasattr(self, "detail"): return super()._card_height(width)
        detail = self.detail.heightForWidth(width - 54)
        return max(300, min(149 + detail, self.height() - 2 * self.MARGIN))

    def set_projection(self, total, *, tokenized=False):
        self.estimate.setText(f"~{total:,} tokens")
        if tokenized:
            self.hint.setText("Total calculated with the loaded model’s tokenizer. Individual rows are estimates.")
        left = self.window_size - total - self.budget
        if not self.window_size: text = "Load a model to check available space."
        elif left < 0: text = f"~{-left:,} tokens over budget. Earlier messages or the response may be cut short."
        elif self.budget: text = f"~{left:,} tokens left after the response budget"
        else: text = f"~{left:,} tokens available for the response"
        color = "danger" if left < 0 else "warning" if left < .1 * self.window_size else "text_subtle"
        self.available.setStyleSheet(f"color:{C[color if self.window_size else 'text_muted']}")
        self.available.setText(text)
