"""Session clocks, saved tasks and their in-window controls."""
from __future__ import annotations

from datetime import datetime
from html import escape
import re
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QListWidget, QPushButton, QVBoxLayout

from . import agent_tools, storage, task_store
from .task_editor import TaskEditor
from .modal import ModalOverlay
from .time_tools import Clocks, Request, duration, next_date
from .utilities import ToolError


class Reminder(ModalOverlay):
    """Acknowledge one user reminder at a time, even if several expire during sleep."""
    CARD_WIDTH = 460

    def __init__(self, window):
        super().__init__(window)
        self.setGeometry(window.rect())
        self.current_id = None
        layout = QVBoxLayout(self.card)
        layout.setContentsMargins(24, 22, 24, 22)
        layout.setSpacing(10)
        self.heading, self.message, self.source = QLabel(), QLabel(), QLabel()
        for label, style in ((self.heading, "eyebrow"), (self.message, "modalTitle"), (self.source, "muted")):
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setObjectName(style)
            label.setWordWrap(True)
            layout.addWidget(label)
        layout.addSpacing(10)
        actions = QHBoxLayout()
        self.snooze = QPushButton("Snooze 5 minutes")
        self.done = QPushButton("Dismiss")
        self.done.setObjectName("primary")
        actions.addStretch()
        actions.addWidget(self.snooze)
        actions.addWidget(self.done)
        layout.addLayout(actions)

    def _card_height(self, width):
        return self.card.layout().totalHeightForWidth(width)

    def present(self, item):
        self.current_id = item.id
        kind = "ALARM" if item.request.tool == "set_alarm" else "TIMER FINISHED"
        when = datetime.fromtimestamp(item.deadline).strftime("%b %d, %H:%M")
        self.heading.setText(f"{kind}   ·   {when}")
        # Allow long, unbroken labels to wrap without changing the stored reminder.
        self.message.setText(re.sub(r"(\S{16})(?=\S)", r"\1" + "\u200b", item.request.label))
        self.source.setText("From " + self.source.fontMetrics().elidedText(item.title, Qt.TextElideMode.ElideRight, 365))
        self.source.setVisible(bool(item.title))
        self.open()
        self.setFocus()

    def can_dismiss(self):
        # A stray click while typing in chat must not discard a reminder.
        return False

    def clear(self):
        self.current_id = None
        self._close()


class TimerPanel(ModalOverlay):
    CARD_HEIGHT = 465
    CARD_WIDTH = 560

    def __init__(self, window):
        super().__init__(window)
        self.host = window
        self.setGeometry(window.rect())
        self.registry = Clocks()
        self.editor = TaskEditor(self)
        self.path = window.state_dir / (".tasks.json" if window.state_dir == window.chat_dir else "tasks.json")
        self._saved = []
        self._task_signature = None
        self.running = None
        self.unread = {}
        self.result = QPushButton()
        self.result.setObjectName("linkButton")
        self.result.setCursor(Qt.CursorShape.PointingHandCursor)
        self.result.clicked.connect(self._open_result)
        window.statusBar().addPermanentWidget(self.result)
        self.result.hide()
        self.alert = Reminder(window)
        self.alert.snooze.clicked.connect(self._snooze)
        self.alert.done.clicked.connect(self._dismiss_alert)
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
        note = QLabel("Tasks in saved chats resume after restart. Missed runs are skipped. Timers and alarms end when you close TranceLLM.")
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
        self.edit = QPushButton("Edit")
        self.edit.clicked.connect(lambda: self.editor.edit(self._selected()))
        self.skip = QPushButton("Skip next")
        self.skip.clicked.connect(self._skip)
        row.addWidget(self.edit)
        row.addWidget(self.adjust)
        row.addWidget(self.skip)
        row.addWidget(self.cancel)
        row.addStretch()
        row.addWidget(done)
        layout.addLayout(row)

    @property
    def items(self):
        return self.registry.items

    def completed(self, chat, status):
        w = self.host
        item = self.items.get(self.running)
        self.running = None
        if item:
            item.last_run = f"{status.capitalize()} · {datetime.now():%b %d, %H:%M}"
            self._refresh()
        if status == "cancelled": return
        QApplication.alert(w)
        if w.current_chat is chat and w.pages.currentIndex() == 0:
            w.statusBar().showMessage("Scheduled task finished", 6000)
            return
        self.unread[chat["id"]] = chat["title"]
        self._refresh_result()

    def _refresh_result(self):
        self.result.setVisible(bool(self.unread))
        if self.unread:
            title = next(iter(self.unread.values()))
            short = self.result.fontMetrics().elidedText(title, Qt.TextElideMode.ElideRight, 175)
            self.result.setText("Task finished · Open " + short.replace("&", "&&"))
        self.host._status_visibility()

    def _open_result(self):
        if not self.unread or self.host._navigation_locked(): return
        key = next(iter(self.unread))
        index = next((i for i, c in enumerate(self.host.chats) if c["id"] == key), None)
        if index is not None:
            self.host._select_chat(index)
        elif self.host.current_chat.get("id") == key:
            self.host._show_page(0)
        self.mark_read(key)

    def mark_read(self, key):
        if key in self.unread:
            del self.unread[key]
            self._refresh_result()

    def restore(self):
        try:
            self._saved = task_store.restore(self.path, self.registry, self.host.chats)
        except (ValueError, OSError) as error:
            self.host.statusBar().showMessage(f"Could not restore tasks · {error}")
            return
        panel = self.host.agent_tools
        for item in self.items.values():
            panel.restore_task(item.chat_id)
        self._permissions()

    def _persist(self):
        signature = tuple((item.id, item.request, item.deadline, item.paused, item.notice, item.temporary, item.last_run)
                          for item in self.items.values() if item.request.prompt)
        if signature == self._task_signature: return
        rows = task_store.records(self.items.values())
        try:
            if rows != self._saved: storage.atomic_json(self.path, rows)
            self._task_signature = signature
            self._saved = rows
        except OSError as error:
            self.host.statusBar().showMessage(f"Task changes are only in memory · {error}")

    def sync_messages(self, *, render=True):
        w = self.host
        chat = w.current_chat
        if not chat or w._closing: return
        view = w.transcript
        rows = {}
        for item in sorted(self.items.values(), key=lambda c: c.deadline):
            if not item.request.prompt or item.chat_id != chat["id"] or item.notice: continue
            when = datetime.fromtimestamp(item.deadline).strftime("%a, %b %d, %Y · %H:%M:%S")
            state = "Paused" if item.paused else "Scheduled" if item.seconds() > 0 else self._status(item)
            note = f"{state} · {item.request.frequency()} · {when}"
            key = -item.id - 1  # -1 is the footer's no-selection sentinel
            row = dict(role="user", content=item.request.prompt, note=note)
            old = view.task_messages.get(key)
            rows[key] = old if old == row else row
        if rows == view.task_messages: return
        for key, old in view.task_messages.items():
            if rows.get(key) is not old: w.speech.message_changed(old)
        view.task_messages = rows
        if render:
            view.render(chat["messages"])
            w._show_chat_content()

    def task_action(self, key, action):
        item = self.items.get(key)
        if not item or not item.request.prompt or item.chat_id != self.host.current_chat["id"]: return
        if action == "edit": self.editor.edit(item)
        elif action == "delete":
            del self.items[key]
            self._refresh()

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
        self.mark_read(chat_id)
        for key, item in list(self.items.items()):
            if item.chat_id == chat_id: del self.items[key]
        self._refresh()

    def shutdown(self):
        self.tick.stop()
        self._persist()
        self.items.clear()
        self.unread.clear()
        self.result.hide()
        self.alert.clear()
        self.badge.hide()
        self.dismiss()

    def _permissions(self):
        for item in self.items.values():
            if item.request.prompt and not item.notice and item.request.tool not in self.host.agent_tools.configured(item.chat_id):
                item.notice = "Task cancelled · tool switched off"
        self._refresh()

    def _update(self):
        w = self.host
        if w._closing: return
        for item in list(self.items.values()):
            if item.stopwatch or item.paused or item.notice or item.seconds() > 0: continue
            if item.request.prompt:
                if w.operation or w.engine.busy or w._busy or w.training_active or w.speech.dictating or w.speech.recording_memo: continue
                if w._initial_discovery or self.editor.isVisible() or w.flow.chats.active: continue
                if w.active_model and w.active_model != item.model: continue
                if item.request.tool not in w.agent_tools.configured(item.chat_id):
                    item.notice = "Task cancelled · tool switched off"
                    continue
                chat = w._chat_by_id(item.chat_id)
                if chat is None:
                    item.notice = "Task cancelled · chat unavailable"
                elif not any(m["path"] == item.model for m in w.models):
                    item.notice = "Task cancelled · model unavailable"
                else:
                    # Consume before dispatch. Engine signals may arrive synchronously.
                    if item.request.days:
                        item.deadline = next_date(item.deadline, item.request.days, time.time())
                    else:
                        del self.items[item.id]
                    self._persist()
                    self.sync_messages(render=False)
                    self.running = item.id
                    w._scheduled_reply(chat, item)
                continue
            item.notice = "Alarm" if item.request.tool == "set_alarm" else "Time’s up"
            QApplication.beep()
            QApplication.alert(w)
        self._refresh()

    def _snooze(self):
        item = self.items.get(self.alert.current_id)
        if item:
            item.deadline = time.time() + 300
            item.notice = ""
        self._refresh()

    def _dismiss_alert(self):
        self.items.pop(self.alert.current_id, None)
        self._refresh()

    def _sync_alert(self, items):
        pending = [item for item in items if item.notice and item.request.tool in ("set_timer", "set_alarm")]
        if any(item.id == self.alert.current_id for item in pending):
            return False
        if self.alert.current_id is not None:
            self.alert.clear()
        if not pending:
            return False
        # Keep the clock ticking until any unrelated approval or picker closes.
        overlays = self.host.findChildren(ModalOverlay, options=Qt.FindChildOption.FindDirectChildrenOnly)
        if QApplication.activeModalWidget() or any(o is not self and o.isVisible() for o in overlays):
            return True
        item = min(pending, key=lambda i: i.deadline)
        self.alert.present(item)
        return False

    def _status(self, item):
        if item.request.prompt and not item.paused and not item.notice and item.seconds() <= 0:
            if self.host.active_model and self.host.active_model != item.model:
                return "Waiting for " + self.host._model_name(item.model)
            return "Waiting for the model to be free"
        return item.status()

    def _refresh(self):
        self._persist()
        self.sync_messages()
        items = list(self.items.values())
        waiting = self._sync_alert(items)
        running = waiting or any(not item.paused and not item.notice and (not item.stopwatch or item.started is not None) for item in items)
        if running and not self.tick.isActive(): self.tick.start()
        if not running: self.tick.stop()
        self.badge.setVisible(bool(items))
        self.host._status_visibility()
        if items:
            alerts = sum(bool(item.notice) for item in items)
            text = f"Timers · {len(items)}"
            if alerts: text = f"Timers · {alerts} alert{'s' if alerts != 1 else ''}"
            elif len(items) == 1 and items[0].paused: text = "Task paused"
            elif len(items) == 1:
                item = items[0]
                if item.request.prompt and item.seconds() <= 0:
                    text = self._status(item)[:36]
                else:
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
            kind = item.request.frequency() if item.request.prompt else "Stopwatch" if item.stopwatch else "Reminder"
            label = item.request.label
            if item.request.prompt and label == "Schedule task":
                label = self.list.fontMetrics().elidedText(item.request.prompt, Qt.TextElideMode.ElideRight, 200)
            entry.setText(f"{label}   ·   {self._status(item)}\n{kind}   ·   {title}")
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
        task = bool(item and item.request.prompt and not item.notice)
        self.edit.setVisible(task)
        self.skip.setVisible(task and bool(item.request.days))
        self.adjust.setVisible(bool(item and not item.notice))
        detail = item.request.prompt if item else "No timers or schedules."
        if task:
            detail = self.host._model_name(item.model) + " · " + " ".join(detail.split())
            if len(detail) > 175: detail = detail[:175] + "…"
            if self.running == item.id: detail += "\nRunning now"
            elif item.last_run: detail += "\nLast run · " + item.last_run
        self.detail.setText(detail)
        self.detail.setVisible(bool(self.detail.text()))
        if item:
            self.cancel.setText("Dismiss" if item.notice else "Cancel task" if task else "Cancel")
            if task: self.adjust.setText("Resume" if item.paused else "Pause")
            elif item.stopwatch: self.adjust.setText("Resume" if item.started is None else "Pause")
            else: self.adjust.setText("+1 minute")

    def _skip(self):
        item = self._selected()
        if item and item.request.days:
            item.deadline = next_date(item.deadline, item.request.days, max(time.time(), item.deadline))
            self._refresh()

    def _adjust(self):
        item = self._selected()
        if not item: return
        if item.request.prompt:
            if item.paused and item.seconds() <= 0:
                if not item.request.days:
                    self.editor.edit(item)
                    return
                item.deadline = next_date(item.deadline, item.request.days, time.time())
            item.paused = not item.paused
            self._refresh()
            return
        action = ("resume" if item.started is None else "pause") if item.stopwatch else "adjust"
        self.apply(Request(item.request.tool, action, seconds=60, identifier=item.id), {"id": item.chat_id})

    def _cancel(self):
        item = self._selected()
        if item:
            del self.items[item.id]
            self._refresh()
