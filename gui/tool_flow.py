"""Runs the tool calls of the reply being written, inside the window: between one answer from the model and the next.

The window owns the chats and the engine. This owns what happens when an answer ends in tool calls: run them, stop at
each file write until the person decides, then ask the model to carry on.
"""
from __future__ import annotations

from PySide6.QtCore import QObject

from . import agent_tools, tool_session
from .workspace import Workspace, folder_for


class ToolFlow(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.session: tool_session.ToolSession | None = None
        self._reset()

    def _reset(self):
        self._model = ""
        self._records, self._next, self._waiting = [], 0, None
        self._text_start = self._thinking_start = 0
        self._last_event: dict = {}
        self._break_text = self._break_thinking = False

    @property
    def waiting(self) -> bool:
        """A file write is on screen for the person to decide; the engine is idle meanwhile."""
        return self._waiting is not None

    def start(self, model: str, prompt: list, settings: dict, enabled: set[str]) -> tuple[list, dict]:
        """Begin a reply that may use ``enabled`` tools; returns what to send first."""
        self.end()
        self._model = model
        self.session = tool_session.ToolSession(prompt, settings, agent_tools.definitions(enabled), enabled)
        return self.session.prompt, self.session.request_settings()

    def end(self):
        """Forget the exchange. Anything still waiting is marked as not run."""
        waiting = self._waiting is not None
        for record in self._records:
            if record["status"] == "pending": record.update(status="cancelled", result=tool_session.NOT_RUN, label=record["label"] or record["name"])
        self.session = None
        self._reset()
        if waiting: self.window.approval_prompt.finish()

    def text_break(self, message: dict, key: str) -> str:
        """What goes between the words written before a tool call and those written after it."""
        attribute = "_break_thinking" if key == "thinking" else "_break_text"
        if not getattr(self, attribute): return ""
        setattr(self, attribute, False)
        written = message.get(key, "")
        return "" if not written or written.endswith("\n\n") else "\n\n"

    # ---- one answer from the model is in -------------------------------------------------------------------------------
    def finished(self, event: dict) -> dict | None:
        """Returns the event that ends the reply, or None when tools are being run and the reply carries on."""
        if self.session is None: return event
        message, session = self.window._active_message(), self.session
        session.count(event)
        calls, reason = event.get("tool_calls"), event.get("reason")
        if message is None or not calls or reason == "cancelled" or session.exhausted:
            return self._close(event)
        self._last_event = event
        content, thinking = message.get("content", ""), message.get("thinking", "")
        records = session.begin_round(calls, len(content))
        message.setdefault("tools", []).extend(records)
        if reason == "length":                      # the arguments were cut off part way; running them would do the wrong thing
            for record in records:
                record.update(status="error", label="Tool request cut off by the reply limit", result="Not run: the reply limit cut this request off.")
            return self._close(event)
        self._records, self._next = records, 0
        self._round_text = content[self._text_start:].strip()
        self._round_thinking = thinking[self._thinking_start:].strip()
        self._advance()
        return None

    def _close(self, event: dict) -> dict:
        totals = self.session.totals(event)
        totals.pop("tool_calls", None)
        self.end()
        return totals

    def _workspace(self) -> Workspace:
        return Workspace(self.window.workspace_dir, folder_for(self.window.reply_chat))

    def _allowed(self) -> set[str]:
        """What was on when the reply began, less anything switched off since."""
        return self.session.enabled & self.window.agent_tools.chosen(self.window.reply_chat["id"])

    def _advance(self):
        """Run this round's calls in order; stop at a write to ask. When all have run, ask the model to go on."""
        session = self.session
        while self._next < len(self._records):
            record = self._records[self._next]
            if session.exhausted:
                record.update(status="error", label="Tool limit reached",
                              result="Not run: this reply has used all its tool calls. Answer with what you have.")
                self._next += 1
                continue
            session.calls += 1
            outcome = agent_tools.prepare(record["name"], record["arguments"], self._allowed(), self._workspace)
            record["label"] = outcome.label
            if outcome.status == "approval":
                self._waiting = outcome.change
                chat = self.window.reply_chat
                self.window._render_active()
                self.window.statusBar().showMessage("Waiting for your approval\u2026")
                self.window.approval_prompt.ask(outcome.change, chat_title=chat.get("title") or "Conversation",
                                                folder=folder_for(chat), temporary=bool(chat.get("temporary")))
                return
            record.update(status=outcome.status, result=outcome.result)
            self._next += 1
        self._carry_on()

    def decide(self, choice: str):
        """The person's answer to the write on screen."""
        if self.session is None or self._waiting is None: return
        if choice == "stop":
            self.abort(); return
        change, self._waiting = self._waiting, None
        record = self._records[self._next]
        if choice == "approve" and record["name"] in self._allowed():
            outcome = agent_tools.apply(change, self._workspace())
            record.update(status=outcome.status, result=outcome.result, label=outcome.label)
            self.window.refresh_workspace_label()
        else:
            record.update(status="declined", result=tool_session.DECLINED, label=f"Declined: {change.kind} {change.path}")
        self._next += 1
        self._advance()

    def _carry_on(self):
        message, session = self.window._active_message(), self.session
        session.end_round(self._round_text, self._records, self._round_thinking)
        self._records, self._next = [], 0
        self._text_start, self._thinking_start = len(message.get("content", "")), len(message.get("thinking", ""))
        self._break_text = self._break_thinking = True
        self.window._save_chats()
        self.window._render_active()
        self.window.engine.generate(self._model, session.prompt, session.request_settings())

    def abort(self):
        """Stop while the engine is idle, waiting for the person: end the reply here."""
        if self.session is None: return
        session = self.session
        event = {**self._last_event, "reason": "cancelled", "generated_tokens": session.generated_tokens,
                 "elapsed_seconds": session.elapsed, "tokens_per_second": None,
                 "last_generated_tokens": self._last_event.get("generated_tokens", 0)}
        event.pop("tool_calls", None)
        self.end()
        self.window._finished(event)
