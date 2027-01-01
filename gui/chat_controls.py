"""Chat navigation, keyboard commands and next-turn controls."""
from __future__ import annotations

from functools import partial
import re

from PySide6.QtCore import Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import QGuiApplication, QKeySequence, QShortcut, QTextCursor
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QPushButton, QSizePolicy, QVBoxLayout, QWidget)

from . import agent_tools, context_usage, shared_context, tool_session
from .context_popup import ContextPopup
from .backends.router import backend_kind
from .edit_prompt import EditPrompt
from .modal import ModalOverlay
from .storage import completed_context, prompt_messages, is_unnamed
from .widgets import ShrinkableLabel


class SuggestionRow(QWidget):
    """A fixed-height viewport that clips the prompt buttons at the composer's top edge."""
    picked = Signal(str)

    def __init__(self, gap):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.gap = gap
        self.prompts = []
        self.offset = self.count = 0
        self._next = None
        self.chips = []
        for _ in range(4):
            chip = QPushButton(self)
            chip.setObjectName("chip")
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.clicked.connect(self._pick)
            self.chips.append(chip)
        self.slide = QVariantAnimation(self)
        self.slide.setDuration(400)
        self.slide.setStartValue(0.)
        self.slide.setEndValue(1.)
        self.slide.valueChanged.connect(self._step)
        self.slide.finished.connect(self._settle)

    def _pick(self):
        self.picked.emit(self.sender().text())

    def reset(self, prompts):
        self._settle()
        self.prompts, self.offset = prompts, 0
        self._fit()

    def _fit(self):
        if not self.prompts: return
        self.count = used = 0
        for i, chip in enumerate(self.chips):
            chip.setText(self.prompts[(self.offset+i) % len(self.prompts)])
            chip.adjustSize()
            width = chip.width() + (8 if i else 0)
            fits = i == self.count and (not i or used + width <= self.width())
            chip.setVisible(fits)
            if fits:
                self.count += 1
                used += width
        self.setFixedHeight(self.chips[0].height() + self.gap)
        x = (self.width() - used) // 2
        for chip in self.chips[:self.count]:
            chip.move(x, 0)
            x += chip.width() + 8

    def advance(self, *, animate):
        if (not self.count or not self.isVisible() or self.underMouse()
                or self.slide.state() == QVariantAnimation.State.Running
                or any(chip.hasFocus() or chip.isDown() for chip in self.chips)):
            return
        self._next = (self.offset + self.count) % len(self.prompts)
        if not animate:
            self._step(1.)
            return
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.slide.start()

    def _step(self, progress):
        # Swap text only when the previous row has slipped completely out of sight.
        split = .42
        if progress < split:
            distance = (progress / split) ** 2
        else:
            if self._next is not None:
                self.offset, self._next = self._next, None
                self._fit()
            distance = ((1 - progress) / (1 - split)) ** 3
        for chip in self.chips[:self.count]:
            chip.move(chip.x(), round(self.height() * distance))

    def _settle(self):
        self.slide.stop()
        self._next = None
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        for chip in self.chips[:self.count]:
            chip.move(chip.x(), 0)

    def hideEvent(self, event):
        self._settle()
        super().hideEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self._settle()
            self._fit()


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
        items = self._commands + [("Enter", "Send message", None),
                                  ("Shift+Enter", "Add a line", None),
                                  ("Ctrl+B", "Toggle sidebar", None),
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

    def _build_turn_controls(self):
        self.context_popup = ContextPopup(self)
        self.context_popup.setGeometry(self.rect())
        self.context_popup.refresh.timeout.connect(self._context_details)
        self.context_popup.closed.connect(lambda: self.jobs.cancel("prompt-count"))
        self.queue_editor = EditPrompt(self)
        self.queue_editor.setGeometry(self.rect())
        self.queue_editor.submitted.connect(self._edit_queued)
        self._queues: dict[str, dict[int, str]] = {}
        self._queue_scope = None  # Only the open chat can auto-send. None means paused.
        self._queue_id = 2**31 - 1  # Qt int signal, separate from real indices and negative task IDs.
        self.turn_bar = QFrame()
        self.turn_bar.setObjectName("turnBar")
        row = QHBoxLayout(self.turn_bar)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        self.turn_dot = QWidget()
        self.turn_dot.setObjectName("turnDot")
        self.turn_dot.setFixedSize(8, 8)
        self.turn_dot.hide()
        row.addWidget(self.turn_dot)
        self.turn_info = ShrinkableLabel("")
        self.turn_info.setTextFormat(Qt.TextFormat.PlainText)
        self.turn_info.setObjectName("muted")
        row.addWidget(self.turn_info, 1)
        self.view_reply = QPushButton("View chat")
        self.view_reply.setObjectName("viewReply")
        self.view_reply.setCursor(Qt.CursorShape.PointingHandCursor)
        self.queue_button = QPushButton("Queue message")
        self.queue_button.setToolTip("Add this text to the queue below the conversation")
        self.view_reply.clicked.connect(self._return_to_reply)
        self.queue_button.clicked.connect(self._queue_message)
        for b in (self.view_reply, self.queue_button):
            b.setProperty("compact", True)
            row.addWidget(b)
        self.turn_bar.hide()
        self.chat_search.setToolTip("Search all saved conversations (Ctrl+Shift+F)")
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
        if self.turn_bar.property("away") != away:
            self.turn_bar.setProperty("away", away)
            self.turn_dot.setVisible(away)
            self.turn_info.setObjectName("turnInfo" if away else "muted")
            margins = (15, 8, 10, 8) if away else (0, 0, 0, 0)
            self.turn_bar.layout().setContentsMargins(*margins)
            self._repolish(self.turn_bar)
            self._repolish(self.turn_info)
        self.view_reply.setVisible(away)
        can_queue = bool(self._can_queue())
        self.queue_button.setVisible(can_queue)
        text = ""
        if queue:
            text = f"{len(queue)} queued" if self._queue_scope else "Queue paused · Review before resuming"
        if running:
            state = "Waiting for an answer" if self.flow.asking else "Awaiting approval" if self.flow.waiting else "Generating"
            if away: text = f"{state} in “{self.reply_chat.get('title') or 'Conversation'}”"
            elif not text and can_queue: text = state
        elif not queue and getattr(self, "_omitted", 0):
            text = f"Last reply omitted {self._omitted} older exchange(s) · Check context"
        self.turn_info.setText(text)
        self.turn_info.setToolTip(text)
        self.turn_bar.setVisible(bool(text))

    def _context_details(self):
        if not self.current_chat: return
        used, estimated, omitted, window = self._current_context_usage()
        messages = self.current_chat["messages"]
        if messages and messages[-1].get("status") == "generating":
            messages = [*messages[:-1], dict(messages[-1], status="complete")]
        pending = self._queues.get(self.current_chat["id"]) if self._queue_scope else None
        draft = next(iter(pending.values())) if pending else self.composer.toPlainText().strip()
        attached = [] if pending else list(self.pending_files)
        history = completed_context(messages)
        media = any(m.get("images") or m.get("memos") for m in history) or (
            not pending and bool(self.pending_images or self.pending_memos))
        inline = self.preferences.get("inline_documents", True)
        docs, new_docs = context_usage.document_costs(history, attached, window, inline)
        model = self.active_model
        settings = self._generation_settings(model, preview=True) if model else {}
        enabled = self.agent_tools.enabled_keys if model and backend_kind(model) == "gguf" and self.abilities["text_out"] else set()
        definitions = agent_tools.definitions(enabled, self.abilities["vision"], self.agent_tools.options) if enabled else []
        shared = self._context_preview(self.tools.enabled_keys) if self.tools.enabled_keys else {}
        prefix = shared_context.with_context([{"content": ""}], shared)[0]["content"]
        if "rename_chat" in enabled and is_unnamed(self.current_chat): prefix = agent_tools.NAMING_NOTE + prefix
        turns = tool_session.expand_history(history, replay=bool(enabled))
        text, tools = context_usage.text_costs(turns)
        tokens = context_usage.tokens
        costs = [("Conversation text", text), ("Tool calls and results", tools),
                 ("Previous documents", docs), ("Tool definitions", tokens(context_usage.serialized(definitions))),
                 ("Shared context", tokens(len(prefix))), ("Chat template", 4 * (len(turns) + 1) + 2),
                 ("Next queued message" if pending else "Draft", tokens(len(draft))), ("New document text", new_docs)]
        popup = self.context_popup
        popup.show_usage(used, estimated, omitted, window, costs, settings.get("max_new_tokens") or 0, media)
        self.jobs.cancel("prompt-count")
        if (model and backend_kind(model) == "gguf" and not self._busy and not media
                and not any(item.get("loading") for item in attached) and self.abilities["text_out"]):
            prompt = prompt_messages(messages, draft, files=attached)
            # Keep disk access and optional tokenizer requests off the event loop.
            count = self.engine.llama.prompt_counter(model)
            if count is None: return
            folder = self._workspace_opener(dict(self.current_chat)) if any(m.get("files") for m in prompt) else None
            work = partial(context_usage.project, count, prompt, prefix, definitions, settings, folder,
                           self.chat_dir, window, inline, "read_file" in enabled)
            def measured(value):
                if value is not None and model == self.active_model and popup.isVisible() and not self._busy:
                    popup.set_projection(value, tokenized=True)
            self.jobs.submit("prompt-count", work, measured)
