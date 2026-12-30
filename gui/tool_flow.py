"""Runs the tool calls of the reply being written, inside the window: between one answer from the model and the next.

The window owns the chats and the engine. This owns what happens when an answer ends in tool calls: run them, stop at
each workspace change until the person decides (unless they chose to always approve), then ask the model to carry on.
"""
from __future__ import annotations

from dataclasses import replace
from functools import partial
import json

from PySide6.QtCore import QObject

from . import agent_tools, terminal, tool_session
from .activity import WorkLog
from .attachments import MAX_PICTURES, load_picture, picture_url
from .storage import is_unnamed


def _run_tool(name, arguments, enabled, workspace, sees, pictures, options):
    """Worker code. Only detached data crosses the thread boundary."""
    try:
        outcome = agent_tools.prepare(name, arguments, enabled, workspace, sees=sees, options=options)
        picture = None
        if outcome.status == "picture":
            path = outcome.path
            if path not in pictures:
                if len(pictures) >= MAX_PICTURES:
                    raise ValueError(f"At most {MAX_PICTURES} pictures can be viewed in one reply.")
                picture = (path, picture_url(load_picture(str(workspace().picture(path)[0]))))
            outcome = agent_tools.Outcome(outcome.label, tool_session.SHOWN.format(path=path))
        return outcome, picture
    except Exception as error:
        return agent_tools.Outcome(f"Could not run {name}", f"Error: {error}", "error"), None


def _command(request, workspace, cancelled):
    try:
        ok, result = terminal.run(request, workspace(), cancelled)
    except Exception as error:
        ok, result = False, f"Error: {error}"
    title = ("Ran " if ok else "Command failed: ") + agent_tools._short(request.command)
    return agent_tools.Outcome(title, result, "ok" if ok else "error")


def _write(change, workspace):
    try:
        return agent_tools.apply(change, workspace())
    except Exception as error:
        return agent_tools.Outcome(f"Could not {agent_tools.describe(change)}", f"Error: {error}", "error")


class ToolFlow(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.session: tool_session.ToolSession | None = None
        self._reset()

    def _reset(self):
        self._command_running = False
        self._writing = self._stop_requested = self._close_after_write = False
        self._question = None
        self._schedule = None
        self._work = None
        self._model = ""
        self._records, self._next, self._waiting = [], 0, None
        self._text_start = self._thinking_start = 0
        self._last_event: dict = {}
        self._break_text = self._break_thinking = False

    @property
    def waiting(self) -> bool:
        """The engine is idle while waiting for a decision or an answer."""
        return self._waiting is not None or self._question is not None

    @property
    def asking(self):
        return self._question is not None

    @property
    def working(self):
        return self.window.jobs.pending("reply_tool")

    @property
    def active(self):
        return self.working or self.waiting

    def shutdown(self) -> bool:
        """Defer closing while a committed write finishes. Never wait on the GUI thread."""
        if self._writing:
            self._close_after_write = True
            self.abort()
            return False
        self.end()
        return True

    def start(self, model: str, prompt: list, settings: dict, enabled: set[str]) -> tuple[list, dict]:
        """Begin a reply that may use ``enabled`` tools; returns what to send first."""
        self.end()
        self._model = model
        self._work = WorkLog(self.window._active_message())
        chat, panel = self.window.reply_chat, self.window.agent_tools
        self._options = panel.options
        self._sees = bool(self.window.abilities["vision"])
        self.session = tool_session.ToolSession(
            prompt, settings, agent_tools.definitions(enabled, self._sees, self._options), enabled, limit=panel.limit,
            auto_approve=panel.auto_approves(chat["id"]), naming="rename_chat" in enabled and is_unnamed(chat))
        return self.session.messages(), self.session.request_settings()

    def end(self):
        """Forget the exchange. Anything still waiting is marked as not run."""
        self.window.jobs.cancel("reply_tool")
        if self._work is not None: self._work.finish()
        if self._question is not None: self.window.question_prompt.finish()
        waiting = self._waiting is not None
        for record in self._records:
            if record.pop("running", False):
                record.update(status="cancelled", result="Stopped during execution. Changes may already have been made.", label="Command stopped")
            if record["status"] == "pending": record.update(status="cancelled", result=tool_session.NOT_RUN, label=record["label"] or record["name"])
        self.session = None
        self._reset()
        if waiting: self.window.approval_prompt.finish()

    def text_break(self, message: dict, key: str) -> str:
        """What goes between the words written before a tool call and those written after it."""
        if self._work is not None: self._work.text(key)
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
        self._work.calls(records)
        self.window._request_render()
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

    def _allowed(self) -> set[str]:
        """What was on when the reply began, less anything switched off since."""
        panel = self.window.agent_tools
        enabled = self.session.enabled & panel.chosen(self.window.reply_chat["id"])
        if self._options != panel.options: enabled.discard("terminal_command")
        return enabled

    def _advance(self):
        """Run this round's calls in order; stop at a write to ask. When all have run, ask the model to go on."""
        session = self.session
        while self._next < len(self._records):
            record = self._records[self._next]
            free = record["name"] == "rename_chat" and session.free_naming
            if session.exhausted and not free:
                record.update(status="error", label="Tool limit reached",
                              result="Not run: this reply has used all its tool calls. Answer with what you have.")
                self._next += 1
                continue
            name, args = record["name"], record["arguments"]
            allowed = self._allowed()
            opener = self.window._workspace_opener(dict(self.window.reply_chat))
            work = partial(_run_tool, name, args, allowed, opener, self._sees, frozenset(session.pictures), self._options)
            self.window.statusBar().showMessage(f"Running {name.replace('_', ' ')}…")
            self.window.jobs.submit("reply_tool", work, self._prepared)
            return
        self._carry_on()

    def _prepared(self, result):
        outcome, picture = result
        record = self._records[self._next]
        if outcome.status != "error" and record["name"] not in self._allowed():
            outcome = agent_tools.Outcome("Tool turned off", "Not run: the tool was turned off.", "error")
        elif picture:
            self.session.pictures[picture[0]] = picture[1]
        if outcome.status == "name":
            # Chat state and sidebar changes stay on the UI thread.
            title = outcome.chat_title
            outcome = agent_tools.renamed(title, self.window._set_chat_title(self.window.reply_chat, title))
        if record["name"] == "rename_chat" and self.session.free_naming and outcome.status == "ok":
            self.session.named()
        else:
            self.session.calls += 1
        if outcome.status == "clock":
            if outcome.clock.prompt:
                self._schedule = outcome.clock
                question = (f"Send this prompt to {self.window._model_name(self._model)} {self._schedule.when()}? "
                            "The model may reload and use enabled read-only tools. Closing TranceLLM cancels it."
                            f"\n\n{self._schedule.prompt}")
                outcome = agent_tools.Outcome("Requested a follow-up", status="question",
                                              question=agent_tools.Question(question, ()))
            else:
                outcome = self.window.clocks.apply(outcome.clock, self.window.reply_chat)
        if outcome.status == "question":
            record["label"] = outcome.label
            self._work.pause()
            self._question = outcome.question
            self.window.question_prompt.ask(self._question, schedule=self._schedule is not None)
            self.sync_question()
            self.window._update_status()
            self.window.statusBar().showMessage(f"Waiting for your answer in “{self.window._reply_title()}”")
            self.window._render_active()
            return
        if outcome.status != "approval":
            self._complete(outcome)
            return
        if outcome.change.kind != "command" and self._approves_itself():
            self._apply(outcome.change)
            return
        record["label"] = outcome.label
        self._work.pause()
        self._waiting = outcome.change
        chat = self.window.reply_chat
        self.window._render_active()
        self.window.statusBar().showMessage("Waiting for your approval…")
        self.window.approval_prompt.ask(outcome.change, chat_title=chat.get("title") or "Conversation",
                                        folder=self.window._workspace_name(chat)[0], temporary=bool(chat.get("temporary")))

    def _complete(self, outcome):
        self._command_running = False
        self._records[self._next].pop("running", None)
        self._records[self._next].update(status=outcome.status, result=outcome.result, label=outcome.label)
        self._next += 1
        if self._stop_requested:
            self.abort()
        else:
            self._advance()

    def _approves_itself(self) -> bool:
        """"Always approve" was chosen when the reply began and still is: switching back to asking takes effect at once."""
        return self.session.auto_approve and self.window.agent_tools.auto_approves(self.window.reply_chat["id"])

    def _apply(self, change):
        opener = self.window._workspace_opener(dict(self.window.reply_chat))
        if change.kind == "command":
            record = self._records[self._next]
            edited = self.window.approval_prompt.approved_command
            if edited is None:
                self._complete(agent_tools.Outcome("Command cancelled", "No approved command.", "cancelled"))
                return
            if edited != change.command:
                record["proposed_command"] = change.command
                record["arguments"] = json.dumps({"command": edited, "action": change.action, "reason": change.reason}, ensure_ascii=False)
            change = replace(change, command=edited, reviewed=self.window.approval_prompt.reviewed)
            record.update(running=True, label=f"Running {agent_tools._short(edited)}")
            self._command_running = True
            self.window._render_active()
            self.window.statusBar().showMessage("Running approved terminal command…")
            self.window.jobs.submit("reply_tool", partial(_command, change, opener), self._complete, cancellable=True)
            return
        self._writing = True
        self.window.statusBar().showMessage("Saving workspace changes…")
        self.window.jobs.submit("reply_tool", partial(_write, change, opener), partial(self._written, change))

    def _written(self, change, outcome):
        self._writing = False
        if change.kind == "rename" and outcome.status == "ok":
            self.window._follow_attachment(self.window.reply_chat, change.path, change.new_path)
        self.window.refresh_workspace_label()
        close = self._close_after_write
        self._complete(outcome)
        if close: self.window.close()

    def sync_permissions(self):
        if self._command_running and "terminal_command" not in self._allowed():
            self.window.jobs.cancel("reply_tool")
            self._complete(agent_tools.Outcome("Command cancelled", "Terminal permissions or settings changed.", "cancelled"))
            return
        self.sync_question()

    def sync_question(self):
        if self._question is None: return
        if self._records[self._next]["name"] not in self._allowed():
            self._finish_question(agent_tools.Outcome("Request cancelled", "The user disabled this tool.", "declined"))
        else:
            self.window.question_prompt.setVisible(self.window._viewing_reply())

    def answer(self, text):
        if self._question is None or not self.window._viewing_reply(): return
        if self._records[self._next]["name"] not in self._allowed():
            self.sync_question()
            return
        if self._schedule:
            outcome = (self.window.clocks.apply(self._schedule, self.window.reply_chat, self._model, self._allowed())
                       if text == "schedule" else agent_tools.Outcome("Declined follow-up", tool_session.DECLINED, "declined"))
        elif text:
            outcome = agent_tools.Outcome("Answered a question", text)
        else:
            outcome = agent_tools.Outcome("Declined a question", tool_session.DECLINED, "declined")
        self._finish_question(outcome)

    def _finish_question(self, outcome):
        self._work.resume()
        self._question = None
        self._schedule = None
        self.window.question_prompt.finish()
        self.window._update_status()
        self.window.statusBar().clearMessage()
        self._complete(outcome)

    def decide(self, choice: str):
        """The person's answer to the write on screen."""
        if self.session is None or self._waiting is None: return
        if choice == "stop":
            self.abort(); return
        self._work.resume()
        change, self._waiting = self._waiting, None
        record = self._records[self._next]
        if choice == "approve" and record["name"] in self._allowed():
            self._apply(change)
            return
        self._complete(agent_tools.Outcome(f"Declined: {agent_tools.describe(change)}", tool_session.DECLINED, "declined"))

    def _carry_on(self):
        message, session = self.window._active_message(), self.session
        session.end_round(self._round_text, self._records, self._round_thinking)
        self._records, self._next = [], 0
        self._text_start, self._thinking_start = len(message.get("content", "")), len(message.get("thinking", ""))
        self._break_text = self._break_thinking = True
        self.window._save_chats(self.window.reply_chat)
        try:
            self.window.engine.generate(self._model, session.messages(), session.request_settings())
        except (OSError, RuntimeError) as error:
            self.window._failed(str(error))
            return
        self.window._render_active()

    def abort(self):
        """Discard unfinished reads immediately. Finish an approved write before stopping."""
        if self._writing:
            self._stop_requested = True
            self.window.statusBar().showMessage("Stopping after the current file change…")
            return
        if self.session is None: return
        session = self.session
        event = session.totals(self._last_event)
        event.update(reason="cancelled", tokens_per_second=None)
        event.pop("tool_calls", None)
        self.end()
        self.window._finished(event)
