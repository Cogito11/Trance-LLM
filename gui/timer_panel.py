"""Session-only clocks, notifications and the in-window timer manager."""
from __future__ import annotations

from html import escape

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QListWidget, QPushButton, QVBoxLayout

from . import agent_tools
from .modal import ModalOverlay
from .time_tools import Clocks, Request, duration
from .utilities import ToolError


class TimerPanel(ModalOverlay):
    CARD_HEIGHT = 465
    CARD_WIDTH = 560

    def __init__(self, window):
        super().__init__(window)
        self.host = window
        self.setGeometry(window.rect())
        self.registry = Clocks()
        self.tick = QTimer(self, interval=500)
        self.tick.timeout.connect(self._update)
        self.badge = QPushButton()
        self.badge.setObjectName("linkButton")
        self.badge.setCursor(Qt.CursorShape.PointingHandCursor)
        self.badge.clicked.connect(self.open)
        window.statusBar().addPermanentWidget(self.badge)
        self.badge.hide()
        window.agent_tools.clocks_button.clicked.connect(self.open)
        window.agent_tools.count_changed.connect(self._permissions)
        layout = QVBoxLayout(self.card)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(10)
        title = QLabel("Timers & schedules")
        title.setObjectName("modalTitle")
        layout.addWidget(title)
        note = QLabel("Across all chats. Closing TranceLLM cancels everything here.")
        note.setObjectName("muted")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.list = QListWidget()
        self.list.setObjectName("workspaceList")
        self.list.setAccessibleName("Clocks in all chats")
        self.list.setWordWrap(True)
        self.list.currentRowChanged.connect(self._selection)
        layout.addWidget(self.list, 1)
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.detail)
        row = QHBoxLayout()
        self.adjust = QPushButton()
        self.adjust.clicked.connect(self._adjust)
        self.cancel = QPushButton("Cancel")
        self.cancel.clicked.connect(self._cancel)
        done = QPushButton("Done")
        done.clicked.connect(self.dismiss)
        row.addWidget(self.adjust)
        row.addWidget(self.cancel)
        row.addStretch()
        row.addWidget(done)
        layout.addLayout(row)

    @property
    def items(self):
        return self.registry.items

    def open(self):
        self._rows(list(self.items.values()))
        super().open()
        self.list.setFocus()

    def apply(self, request, chat, model="", tools=()):
        try:
            result = self.registry.apply(request, chat, model, tools)
        except ToolError as error:
            return agent_tools.Outcome("Clock request failed", str(error), "error")
        self._refresh()
        return agent_tools.Outcome(*result)

    def remove_chat(self, chat_id):
        for key, item in list(self.items.items()):
            if item.chat_id == chat_id: del self.items[key]
        self._refresh()

    def shutdown(self):
        self.tick.stop()
        self.items.clear()
        self.badge.hide()
        self.dismiss()

    def _permissions(self):
        for item in self.items.values():
            if item.request.prompt and not item.notice and item.request.tool not in self.host.agent_tools.configured(item.chat_id):
                item.notice = "Follow-up cancelled · tool switched off"
        self._refresh()

    def _update(self):
        w = self.host
        if w._closing: return
        for item in list(self.items.values()):
            if item.stopwatch or item.notice or item.seconds() > 0: continue
            if item.request.prompt:
                if w.operation or w.engine.busy or w._busy or w.training_active or w.speech.dictating or w.speech.recording_memo: continue
                if w.active_model and w.active_model != item.model: continue
                if item.request.tool not in w.agent_tools.configured(item.chat_id):
                    item.notice = "Follow-up cancelled · tool switched off"
                    continue
                chat = w._chat_by_id(item.chat_id)
                if chat is None:
                    item.notice = "Follow-up cancelled · chat unavailable"
                elif not any(m["path"] == item.model for m in w.models):
                    item.notice = "Follow-up cancelled · model unavailable"
                else:
                    # Consume before dispatch. Engine signals may arrive synchronously.
                    del self.items[item.id]
                    w._scheduled_reply(chat, item)
                continue
            item.notice = "Time’s up"
            QApplication.beep()
            QApplication.alert(w)
            w.statusBar().showMessage(f"{item.request.label} · {item.title}", 15000)
        self._refresh()

    def _status(self, item):
        if item.request.prompt and not item.notice and item.seconds() <= 0:
            if self.host.active_model and self.host.active_model != item.model:
                return "Waiting for " + self.host._model_name(item.model)
            return "Waiting for the model to be free"
        return item.status()

    def _refresh(self):
        items = list(self.items.values())
        running = any(not item.notice and (not item.stopwatch or item.started is not None) for item in items)
        if running and not self.tick.isActive(): self.tick.start()
        if not running: self.tick.stop()
        self.badge.setVisible(bool(items))
        self.host._status_visibility()
        if items:
            alerts = sum(bool(item.notice) for item in items)
            text = f"Timers · {len(items)}"
            if alerts: text = f"Timers · {alerts} alert{'s' if alerts != 1 else ''}"
            elif len(items) == 1:
                item = items[0]
                text = item.request.label[:18] + " · " + duration(int(item.seconds()) if item.stopwatch else item.seconds())
            self.badge.setText(text.replace("&", "&&"))
            self.badge.setToolTip("<br>".join(escape(f"{c.request.label} · {self._status(c)}") for c in items))
        if not self.isVisible(): return
        self._rows(items)

    def _rows(self, items):
        selected = self._selected()
        for row, item in enumerate(items):
            if row == self.list.count(): self.list.addItem("")
            entry = self.list.item(row)
            entry.setData(Qt.ItemDataRole.UserRole, item.id)
            title = item.title[:62] + "…" if len(item.title) > 65 else item.title
            entry.setText(f"{item.request.label}   ·   {self._status(item)}\n{title}")
        while self.list.count() > len(items): self.list.takeItem(self.list.count() - 1)
        row = items.index(selected) if selected in items else (0 if items else -1)
        if self.list.currentRow() != row: self.list.setCurrentRow(row)
        self._selection()

    def _selected(self):
        entry = self.list.currentItem()
        return self.items.get(entry.data(Qt.ItemDataRole.UserRole)) if entry else None

    def _selection(self):
        item = self._selected()
        self.cancel.setVisible(bool(item))
        self.adjust.setVisible(bool(item and not item.notice and not item.request.prompt))
        self.detail.setText(item.request.prompt if item else "No timers or schedules in this session.")
        self.detail.setVisible(bool(self.detail.text()))
        if item:
            self.cancel.setText("Dismiss" if item.notice else "Cancel")
            self.adjust.setText(("Resume" if item.started is None else "Pause") if item.stopwatch else "+1 minute")

    def _adjust(self):
        item = self._selected()
        if not item: return
        action = ("resume" if item.started is None else "pause") if item.stopwatch else "adjust"
        self.apply(Request(item.request.tool, action, seconds=60, identifier=item.id), {"id": item.chat_id})

    def _cancel(self):
        item = self._selected()
        if item:
            del self.items[item.id]
            self._refresh()
