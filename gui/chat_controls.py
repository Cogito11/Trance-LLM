"""Chat navigation, keyboard commands and next-turn controls."""
from __future__ import annotations

import json
import re

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QGuiApplication, QKeySequence, QShortcut, QTextCursor
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QProgressBar, QPushButton, QVBoxLayout, QWidget)

from . import agent_tools, documents, shared_context
from .edit_prompt import EditPrompt
from .modal import ModalOverlay
from .storage import completed_context
from .widgets import ShrinkableLabel


class FindBar(QWidget):
    """Search the selected versions, including messages outside the rendered page."""
    def __init__(self, view):
        super().__init__()
        self.view = view
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(3)
        self.query = QLineEdit()
        self.query.setPlaceholderText("Find in chat")
        self.query.setAccessibleName("Find in chat")
        self.query.setMinimumWidth(70)
        self.query.setMaximumWidth(225)
        self.count = QLabel()
        row.addWidget(self.query)
        row.addWidget(self.count)
        for text, tip, action in (("↑", "Previous match", lambda: self.move_match(-1)),
                                  ("↓", "Next match", lambda: self.move_match(1)),
                                  ("×", "Close search", self.close_search)):
            b = QPushButton(text)
            b.setFixedSize(28, 30)
            b.setObjectName("iconButton")
            b.setAccessibleName(tip)
            b.setToolTip(tip)
            b.clicked.connect(action)
            row.addWidget(b)
        self.delay = QTimer(self, singleShot=True, interval=120)
        self.delay.timeout.connect(self.search)
        self.query.textChanged.connect(lambda: self.delay.start())
        self.query.returnPressed.connect(lambda: self.move_match(
            -1 if QGuiApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier else 1))
        self.escape = QShortcut(QKeySequence("Escape"), self, activated=self.close_search)
        self.escape.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.hide()
        self.hits = []

    def open(self):
        self.show()
        self.query.setFocus()
        self.query.selectAll()

    def close_search(self):
        self.hide()
        self.query.clear()
        self.delay.stop()
        self.hits = []
        self.count.clear()
        self.view.setExtraSelections([])

    def search(self):
        self.delay.stop()
        self.view.setExtraSelections([])
        self.hits = []
        self.count.clear()
        if not self.query.text(): return
        pattern = re.compile(re.escape(self.query.text()), re.IGNORECASE)
        for index, msg in enumerate(self.view.messages()):
            count = sum(1 for _ in pattern.finditer(msg.get("content", "")))
            if count: self.hits.append((index, count))
        self.total = sum(n for _, n in self.hits)
        self.position = 0
        self.move_match(0)

    def move_match(self, step):
        if self.delay.isActive():
            self.search()
            return
        if not self.hits:
            self.count.setText("No match" if self.query.text() else "")
            return
        self.position = (self.position + step) % self.total
        self.count.setText(f"{self.position + 1}/{self.total}")
        offset = self.position
        for index, n in self.hits:
            if offset < n: break
            offset -= n
        view = self.view
        view.jump_to(index)
        view.setExtraSelections([])
        if index not in view._places: return
        start = view._places[index]
        end = view._places.get(index + 1, view.document().characterCount())
        cursor = QTextCursor(view.document())
        cursor.setPosition(start)
        # Markdown syntax and collapsed activity may have no visible glyphs.
        for _ in range(offset + 1):
            cursor = view.document().find(self.query.text(), cursor)
            if cursor.isNull() or cursor.selectionStart() >= end: return
        selection = view.ExtraSelection()
        selection.cursor = cursor
        selection.format.setBackground(view.palette().highlight())
        selection.format.setForeground(view.palette().highlightedText())
        view.setExtraSelections([selection])
        scroll = view.verticalScrollBar()
        scroll.setValue(max(0, scroll.value() + view.cursorRect(cursor).top() - view.viewport().height() // 3))


class ContextPopup(ModalOverlay):
    CARD_WIDTH, CARD_HEIGHT = 480, 450

    def __init__(self, parent):
        super().__init__(parent)
        box = QVBoxLayout(self.card)
        box.setContentsMargins(24, 20, 24, 20)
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
        self.last = QLabel()
        self.last.setObjectName("muted")
        self.last.setWordWrap(True)
        box.addWidget(self.last)
        box.addSpacing(6)
        self.estimate = QLabel()
        box.addWidget(self.estimate)
        self.meter = QProgressBar()
        self.meter.setTextVisible(False)
        self.meter.setFixedHeight(8)
        box.addWidget(self.meter)
        self.remaining = QLabel()
        box.addWidget(self.remaining)
        self.rows = []
        for _ in range(5):
            row = QHBoxLayout()
            name, value = QLabel(), QLabel()
            row.addWidget(name, 1)
            row.addWidget(value)
            self.rows.append((name, value))
            box.addLayout(row)
        box.addStretch()
        hint = QLabel("Estimates exclude media, previous documents, tool results and template overhead.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        box.addWidget(hint)

    def show_usage(self, used, estimated, omitted, window, costs):
        last = f"Context in use · {used:,} tokens" + (" (estimated)" if estimated else "")
        if omitted: last += f"\n{omitted} older exchange(s) omitted"
        self.last.setText(last)
        total = sum(n for _, n in costs)
        self.estimate.setText(f"Estimated next prompt · {total:,} tokens")
        self.meter.setVisible(bool(window))
        if window:
            self.meter.setRange(0, window)
            self.meter.setValue(min(total, window))
            label = "remaining" if total <= window else "over budget"
            self.remaining.setText(f"~{abs(window - total):,} tokens {label} of {window:,}")
        else:
            self.remaining.setText("Context window unknown")
        for (label, value), (name, count) in zip(self.rows, costs):
            label.setText(name)
            value.setText(f"~{count:,}")
        self.open()
        self.close_button.setFocus()


class ChatControls:
    def _install_commands(self):
        self._commands = [
            ("Ctrl+N", "New chat", self._new_chat),
            ("Ctrl+Shift+N", "Temporary chat", lambda: self._new_chat(temporary=True)),
            ("Ctrl+F", "Find on this page", self._find_here),
            ("Ctrl+Shift+F", "Search saved chats", self._find_saved),
            ("Ctrl+M", "Select model", self._open_model_picker),
            ("Ctrl+O", "Attach files", self._choose_files),
            ("Ctrl+L", "Focus message box", self.composer.setFocus),
            ("Ctrl+Shift+C", "Copy latest answer", self._copy_latest),
            ("Ctrl+R", "Regenerate latest answer", self._retry_latest),
            ("Ctrl+,", "Settings", lambda: self._show_page(5)),
            ("Ctrl+/", "Keyboard shortcuts", self._show_commands),
        ]
        self._shortcuts = [QShortcut(QKeySequence(key), self, activated=lambda k=key, fn=fn: self._command(k, fn))
                           for key, _, fn in self._commands]

    def _command(self, key, fn):
        if any(m.isVisible() for m in self.findChildren(ModalOverlay)): return
        if key in ("Ctrl+L", "Ctrl+O", "Ctrl+M", "Ctrl+Shift+C", "Ctrl+R"):
            self._show_page(0)
        fn()

    def _show_commands(self):
        items = self._commands + [("Ctrl+B", "Toggle sidebar", None),
                                  ("Ctrl+Shift+B", "Toggle generation panel", None)]
        QMessageBox.information(self, "Keyboard shortcuts", "\n".join(f"{key}    {label}" for key, label, _ in items))

    def _copy_latest(self):
        for message in reversed(self.current_chat["messages"]):
            if message["role"] == "assistant" and message.get("content"):
                QGuiApplication.clipboard().setText(message["content"])
                self.statusBar().showMessage("Copied latest answer", 2000)
                break

    def _retry_latest(self):
        messages = self.current_chat["messages"]
        if messages and messages[-1]["role"] == "assistant": self._generate_reply(len(messages) - 1)

    def _find_here(self):
        page = self.pages.currentIndex()
        if page in (5, 10):
            field = self.pages.currentWidget().search
            field.setFocus()
            field.selectAll()
        else:
            self._show_page(0)
            self.find_bar.open()

    def _find_saved(self):
        self._show_page(0)
        if self._pane_hidden("left"): self._toggle_pane("left")
        self.chat_search.setFocus()
        self.chat_search.selectAll()

    def _refresh_send_hint(self):
        if self.send_button.mode() == "send":
            key = "Ctrl+Enter" if self.composer.ctrl_enter else "Enter"
            self.send_button.setToolTip(f"Send message ({key})")

    def _build_turn_controls(self):
        self.context_popup = ContextPopup(self)
        self.context_popup.setGeometry(self.rect())
        self.queue_editor = EditPrompt(self)
        self.queue_editor.setGeometry(self.rect())
        self.queue_editor.submitted.connect(self._edit_queued)
        self._queues: dict[str, dict[int, str]] = {}
        self._queue_scope = None  # Only the open chat can auto-send. None means paused.
        self._queue_id = 2**31 - 1  # Qt int signal, separate from real indices and negative task IDs.
        self.turn_bar = QWidget()
        row = QHBoxLayout(self.turn_bar)
        row.setContentsMargins(0, 0, 0, 0)
        self.turn_info = ShrinkableLabel("")
        self.turn_info.setObjectName("muted")
        row.addWidget(self.turn_info, 1)
        self.view_reply = QPushButton("View chat")
        self.queue_button = QPushButton("Queue message")
        self.queue_button.setToolTip("Add this text to the queue below the conversation")
        self.view_reply.clicked.connect(self._return_to_reply)
        self.queue_button.clicked.connect(self._queue_message)
        for b in (self.view_reply, self.queue_button):
            b.setProperty("compact", True)
            row.addWidget(b)
        self.turn_bar.hide()
        self.composer.ctrl_enter = self.preferences.get("ctrl_enter") is True
        self.chat_search.setToolTip("Search all saved conversations (Ctrl+Shift+F)")
        self._refresh_send_hint()
        self.composer.textChanged.connect(self._refresh_turn)
        self.context_label.clicked.connect(self._context_details)
        self.turn_timer = QTimer(self, interval=500)
        self.turn_timer.timeout.connect(self._refresh_turn)

    def _return_to_reply(self):
        if self.reply_chat:
            self.current_chat = self.reply_chat
            self._display_chat()

    def _queue_snapshot(self):
        return (self.current_chat["id"], self.active_model, frozenset(self.agent_tools.enabled_keys),
                frozenset(self.tools.enabled_keys), self.agent_tools.approval_mode(self.current_chat["id"]),
                self.current_chat.get("workspace_path"), self.current_chat.get("workspace"))

    def _can_queue(self):
        return (self.operation == "chat" and self._busy and self._viewing_reply()
                and self.composer.toPlainText().strip() and not self.pending_images and not self.pending_files
                and not self.pending_memos and not self.speech.dictating and not self.speech.recording_memo)

    def _sync_queue(self, *, render=True):
        queue = self._queues.get(self.current_chat["id"], {})
        paused = self._queue_scope is None
        rows = {}
        for n, (key, text) in enumerate(queue.items()):
            note = "Queue paused" if paused else "Queued"
            if len(queue) > 1: note += f" · {n + 1} of {len(queue)}"
            rows[key] = dict(content=text, note=note, resume=paused and n == 0)
        if rows == self.transcript.queued_messages: return
        self.transcript.queued_messages = rows
        if render:
            self.transcript.restyle()
            self._show_chat_content()

    def _queue_message(self):
        if not self._can_queue(): return
        queue = self._queues.setdefault(self.current_chat["id"], {})
        if not queue: self._queue_scope = self._queue_snapshot()
        queue[self._queue_id] = self.composer.toPlainText().strip()
        self._queue_id -= 1
        self.composer.clear()
        self.transcript.follow_end()
        self._sync_queue()
        self.composer.setFocus()

    def _edit_queued(self, chat_id, key, text):
        queue = self._queues.get(chat_id, {})
        if key in queue:
            queue[key] = text
            self._sync_queue()

    def _queue_action(self, action, key):
        chat_id = self.current_chat["id"]
        queue = self._queues.get(chat_id, {})
        if key not in queue: return
        if action == "queue_edit":
            self.queue_editor.ask(chat_id, key, queue[key], yours=True)
            self.queue_editor.title.setText("Edit queued message")
        elif action == "queue_cancel":
            del queue[key]
            if not queue:
                del self._queues[chat_id]
                self._queue_scope = None
            self._sync_queue()
            self._refresh_turn()
        elif action == "queue_resume" and key == next(iter(queue)) and self._queue_scope is None:
            self._queue_scope = self._queue_snapshot()
            self._dispatch_queued(chat_id, key)

    def _finish_queue(self, succeeded):
        if self.operation != "chat" or not self._viewing_reply() or self._queue_scope is None: return
        chat_id = self.current_chat["id"]
        queue = self._queues.get(chat_id)
        if not queue: return
        if not succeeded or self.queue_editor.isVisible():
            self._queue_scope = None
            self._sync_queue()
            self._refresh_turn()
            return
        key = next(iter(queue))
        QTimer.singleShot(0, self, lambda: self._dispatch_queued(chat_id, key))

    def _dispatch_queued(self, chat_id, key):
        # Never consume a later draft, follow a chat switch or silently change permissions.
        if self._closing or self.current_chat["id"] != chat_id or self._queue_scope is None: return
        queue = self._queues.get(chat_id)
        if not queue or key != next(iter(queue)): return
        if (self._queue_scope == self._queue_snapshot() and not self.queue_editor.isVisible()
                and not self._busy and not self.engine.busy and not self.training_active and not self.flow.active):
            self._send_chat(queued_id=key)
        if key in queue:
            self._queue_scope = None
            self._sync_queue()
            self._refresh_turn()

    def _refresh_turn(self):
        if not self.current_chat or not hasattr(self, "turn_bar"): return
        running = self.operation == "chat" and self._busy and self.reply_chat is not None
        away = running and not self._viewing_reply()
        if running and not self.turn_timer.isActive(): self.turn_timer.start()
        elif not running: self.turn_timer.stop()
        queue = self._queues.get(self.current_chat["id"])
        if queue and self._queue_scope is not None and self._queue_scope != self._queue_snapshot():
            self._queue_scope = None
            self._sync_queue()
        self.view_reply.setVisible(away)
        can_queue = bool(self._can_queue())
        self.queue_button.setVisible(can_queue)
        text = ""
        if queue:
            text = f"{len(queue)} queued" if self._queue_scope else "Queue paused · Review before resuming"
        if running:
            state = "Waiting for an answer" if self.flow.asking else "Awaiting approval" if self.flow.waiting else "Generating"
            if away: text = f"{state} in “{self._reply_title()}”"
            elif not text and can_queue: text = state
        elif not queue and getattr(self, "_omitted", 0):
            text = f"Last reply omitted {self._omitted} older exchange(s) · Check context"
        self.turn_info.setText(text)
        self.turn_info.setToolTip(text)
        self.turn_bar.setVisible(bool(text))

    def _context_details(self):
        used, estimated, omitted, window = self._current_context_usage()
        def tokens(text): return (len(text) + 3) // 4
        messages = self.current_chat["messages"]
        # Estimate the next turn assuming the live reply finishes with the text so far.
        if messages and messages[-1].get("status") == "generating":
            messages = [*messages[:-1], dict(messages[-1], status="complete")]
        history = sum(tokens(m.get("content", "")) for m in completed_context(messages))
        pending = self._queues.get(self.current_chat["id"]) if self._queue_scope else None
        draft = tokens(next(iter(pending.values())) if pending else self.composer.toPlainText())
        per_file, total = documents.budget(window or 0)
        chars = 0
        if not pending and self.preferences.get("inline_documents", True):
            for f in self.pending_files:
                size = f.get("chars", 0)
                if size <= per_file and chars + size <= total: chars += size
        shared = self._context_preview(self.tools.enabled_keys) if self.tools.enabled_keys else {}
        prefix = shared_context.with_context([{"content": ""}], shared)[0]["content"]
        enabled = self.agent_tools.enabled_keys
        definitions = agent_tools.definitions(enabled, self.abilities["vision"], self.agent_tools.options) if enabled else []
        tools = tokens(json.dumps(definitions, ensure_ascii=False)) if definitions else 0
        costs = [("Conversation text", history), ("Next queued message" if pending else "Draft", draft), ("New document text", (chars + 3) // 4),
                 ("Shared context", tokens(prefix)), ("Tool definitions", tools)]
        self.context_popup.show_usage(used, estimated, omitted, window, costs)
