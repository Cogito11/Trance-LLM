"""Runs the tool calls of the reply being written, inside the window: between one answer from the model and the next.

The window owns the chats and the engine. This owns what happens when an answer ends in tool calls: run them, stop at
each workspace change for the selected approval policy, then ask the model to carry on.
"""
from __future__ import annotations

from dataclasses import replace
from functools import partial
import json
from queue import SimpleQueue
from time import monotonic

from PySide6.QtCore import QObject, QTimer

from . import agent_tools, auto_review, terminal, tool_session
from .tool_session import ApprovalMode
from .activity import WorkLog
from .live_tools import LiveCall
from .chat_tools import ChatTools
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


def _command(request, workspace, output, cancelled):
    try:
        ok, result = terminal.run(request, workspace(), cancelled, on_output=output.put)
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
        self.chats = ChatTools(window)
        self.session: tool_session.ToolSession | None = None
        self._preview_timer = QTimer(self, interval=80)
        self._preview_timer.timeout.connect(self._tick)
        self._live = {}  # record identity -> display-only buffer
        self._reset()

    def _reset(self):
        self.chats.pending = None
        self.chats.consultations = 0
        self._proposal_folder = None
        self._rejected_paths = set()
        self._clarifications = []
        self._preview_timer.stop()
        self._live.clear()
        self._drafts = {}
        self._command_output = None
        self._keep_open = []
        self._command_running = False
        self._writing = self._stop_requested = self._close_after_write = False
        self._question = None
        self._schedule = None
        self._schedule_tools = frozenset()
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
        self.chats.active = None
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
        self._advertised = set(enabled)
        self._sees = bool(self.window.abilities["vision"])
        self.session = tool_session.ToolSession(
            prompt, settings, agent_tools.definitions(enabled, self._sees, self._options), enabled, limit=panel.limit,
            approval=panel.approval_mode(chat["id"]), naming="rename_chat" in enabled and is_unnamed(chat))
        return self.session.messages(), self.session.request_settings()

    def tool_delta(self, index, name, fragment):
        """Publish display records only. No ID, tool budget or execution until finished()."""
        if (self.session is None or self.session.exhausted or self.chats.active or self._records
                or not 0 <= index <= tool_session.LIMIT_RANGE[1]): return
        if index not in self._drafts:
            record = dict(name=name, arguments="", label="", status="pending", result="",
                          at=len(self._work.message.get("content", "")))
            draft = self._drafts[index] = LiveCall(record)
            self._live[id(record)] = draft
            self._work.calls([record])
            self._start_preview()
        draft = self._drafts[index]
        if name: draft.record["name"] = name
        draft.append(fragment)
        if self._previews_enabled(): self.window._request_render()

    def draft_chars(self):
        return sum(call.buffer.tell() for call in self._drafts.values())

    def _previews_enabled(self):
        return self.window.preferences.get("live_tool_previews") is not False

    def _start_preview(self):
        self.window.transcript.live_tools = self._live
        self._last_animation = monotonic()
        self._preview_timer.start()
        self.update_previews()

    def update_previews(self):
        self.window.transcript.live_tool_previews = self._previews_enabled()
        if self._live: self.window._request_render()

    def _tick(self):
        # The worker owns only its private queue. Late writes after a stop or a
        # permission change cannot update this chat or a subsequent command.
        changed = self._drain_output()
        if not self._previews_enabled() or not self.window._viewing_reply(): return
        if changed or monotonic() - self._last_animation >= .24:
            self._last_animation = monotonic()
            self.window._request_render()

    def _drain_output(self):
        if self._command_output is None: return False
        live, queue = self._command_output
        changed = False
        while not queue.empty():
            live.append(queue.get_nowait())
            changed = True
        return changed

    def _stop_output(self):
        if self._command_output is None: return ""
        self._drain_output()
        live, _ = self._command_output
        self._command_output = None
        self._preview_timer.stop()
        self._live.pop(id(live.record), None)
        if live.record.get("open"): self._keep_open.append(live.record)
        return live.buffer.getvalue()

    def _settle_drafts(self, records, *, interrupted=False):
        """Match the backend's sorted final calls without trusting the preview parser."""
        self._preview_timer.stop()
        indices = sorted(self._drafts)
        for n, index in enumerate(indices):
            draft = self._drafts[index]
            record = draft.record
            self._live.pop(id(record), None)
            if record.get("open"): self._keep_open.append(record)
            if n < len(records):
                # Retain the same object so expanded and Raw selections survive.
                record.update(records[n])
                records[n] = record
            else:
                record.update(arguments=draft.buffer.getvalue(), status="cancelled" if interrupted else "error",
                              label="Unfinished " + (record["name"] or "tool call"),
                              result="Not run. The tool call was interrupted.", incomplete=True)
        if records and indices != list(self._drafts):
            # First fragments can arrive out of order. Keep the final cards and
            # future conversation history in the same order as execution.
            self._work.message["tools"][-len(indices):] = [self._drafts[i].record for i in indices]
        if len(records) > len(self._drafts):
            self._work.calls(records[len(self._drafts):])
        self._drafts.clear()

    def end(self):
        """Forget the exchange. Anything still waiting is marked as not run."""
        self.window.jobs.cancel("reply_tool")
        output = self._stop_output()
        if self._work is not None:
            self._settle_drafts([], interrupted=True)
            message = self._work.message
            keep = message.get("work_open") is not False and any(r.get("open") for r in self._keep_open)
            self._work.finish()
            if keep: message["work_open"] = True
        if self._question is not None: self.window.question_prompt.finish()
        waiting = self._waiting is not None
        for record in self._records:
            if record.pop("running", False) and record["name"] == "terminal_command" and self._command_running:
                note = "Stopped during execution. Changes may already have been made."
                record.update(status="cancelled", result=note + ("\n" + output if output else ""), label="Command stopped")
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
        self._settle_drafts(records)
        self.window._request_render()
        if reason == "length":                      # the arguments were cut off part way; running them would do the wrong thing
            for record in records:
                record.update(status="error", incomplete=True, label="Tool request cut off by the reply limit", result="Not run: the reply limit cut this request off.")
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
        # A tool-free review can temporarily put a different model in the sidebar.
        selected = panel.chosen if self.window.active_model == self._model else panel.configured
        enabled = self.session.enabled & selected(self.window.reply_chat["id"])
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
            if name in agent_tools.WRITES or name == "terminal_command":
                self._proposal_folder = self.window._workspace_name(self.window.reply_chat)[1]
            opener = self.window._workspace_opener(dict(self.window.reply_chat))
            work = partial(_run_tool, name, args, allowed, opener, self._sees, frozenset(session.pictures), self._options)
            verb = "Checking" if name in agent_tools.WRITES or name == "terminal_command" else "Running"
            record.update(running=True, label=f"{verb} {name.replace('_', ' ')}…")
            self.window._request_render()
            self.window.statusBar().showMessage(record["label"])
            self.window.jobs.submit("reply_tool", work, partial(self._prepared, allowed))
            return
        self._carry_on()

    def _prepared(self, allowed_at_start, result):
        outcome, picture = result
        record = self._records[self._next]
        record.pop("running", None)
        allowed = self._allowed()
        lost_read = ("read_file" in allowed_at_start and "read_file" not in allowed
                     and record["name"] in (*agent_tools.TAKES_TEXT, "search"))
        if outcome.status != "error" and (record["name"] not in allowed or lost_read):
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
        approval_note = ""
        approval = {}
        if outcome.status == "chat":
            try:
                outcome, approval_note = self.chats.prepare(record["name"], outcome.chat_args, self._model)
                if outcome.status == "consult":
                    self._start_chat_request()
                    return
                approval = dict(heading="REVIEW CHAT REQUEST", confirm="Send prompt")
            except agent_tools.ToolError as error:
                outcome = agent_tools.Outcome("Chat request failed", str(error), "error")
        if outcome.status == "clock":
            if outcome.clock.prompt:
                self._schedule = outcome.clock
                self._schedule_tools = agent_tools.TASK_TOOLS & self._allowed()
                names = [title for key, (title, _) in (agent_tools.WORKSPACE | agent_tools.UTILITIES).items()
                         if key in self._schedule_tools]
                access = "Read-only tools · " + ", ".join(names) if names else "No tools"
                task = self._schedule
                lifetime = ("Discarded with this temporary chat." if self.window.reply_chat.get("temporary")
                            else "Saved across restarts. Missed runs are skipped.")
                approval = dict(confirm="Schedule recurring task" if task.days else "Schedule once")
                approval_note = (f"{task.frequency()} · {task.when()} · {self.window._model_name(self._model)} in this chat\n"
                                 f"{access} · No web access\nThe model may reload. {lifetime}")
                outcome = agent_tools.Outcome("Schedule task", status="question",
                                              question=agent_tools.Question(self._schedule.prompt, ()))
            else:
                outcome = self.window.clocks.apply(outcome.clock, self.window.reply_chat)
        if outcome.status == "question":
            record["label"] = outcome.label
            self._work.pause()
            self._question = outcome.question
            self.window.question_prompt.ask(self._question, approval_note=approval_note, **approval)
            self.sync_question()
            self.window._update_status()
            self.window.statusBar().showMessage(f"Waiting for your answer in “{self.window._reply_title()}”")
            self.window._render_active()
            return
        if outcome.status != "approval":
            self._complete(outcome)
            return
        change = outcome.change
        mode = self._approval_mode()
        if mode == ApprovalMode.REVIEW:
            self._review(change)
        elif mode == ApprovalMode.ALWAYS and change.kind != "command":
            self._apply(change)
        else:
            self._ask_approval(change)

    def _approval_mode(self):
        # Tightening applies immediately. Relaxing takes effect on the next turn.
        current = self.window.agent_tools.approval_mode(self.window.reply_chat["id"])
        return min(self.session.approval, current)

    def _review(self, change):
        w = self.window
        record = self._records[self._next]
        # A previous delegation in this round may have left a different model loaded.
        if w.active_model != self._model:
            self._review_decision(change, "ask_user", "The requesting model is no longer loaded.")
            return
        if change.kind != "command" and change.path in self._rejected_paths:
            self._review_decision(change, "ask_user", "A change to this path was already rejected this turn.")
            return
        user = next((m for m in reversed(w.reply_chat["messages"]) if m.get("role") == "user"), {})
        try:
            request = auto_review.request(change, user.get("content"), self._clarifications, w._context_window())
        except ValueError:
            request = None
        if request is None:
            self._review_decision(change, "ask_user", "The request or proposal could not be reviewed in full.")
            return
        label = "Reviewing terminal command…" if change.kind == "command" else f"Reviewing {change.path}…"
        record.update(label=label, running=True)
        w.statusBar().showMessage(label)
        w._render_active()
        self.chats.generate(auto_review.Review(change), self._model, *request)

    def review_done(self, change, answer, event, error):
        if self.session is None: return
        self._review_decision(change, *auto_review.verdict(answer, event, error))

    def _review_decision(self, change, decision, reason):
        record = self._records[self._next]
        record.pop("running", None)
        if record["name"] not in self._allowed() or self._proposal_folder != self.window._workspace_name(self.window.reply_chat)[1]:
            self._complete(agent_tools.Outcome("Review cancelled", "Workspace or permissions changed.", "cancelled"))
            return
        if self._approval_mode() != ApprovalMode.REVIEW or self.window.active_model != self._model:
            decision, reason = "ask_user", "Review settings or the loaded model changed."
        command = change.kind == "command"
        label = auto_review.DECISIONS[decision]
        if command:
            label = {"approve": "Recommends running", "ask_user": "Needs your judgment", "reject": "Recommends declining"}[decision]
        record.update(review_decision=decision, review=f"{label} · {reason}")
        if command or decision == "ask_user":
            self._ask_approval(change)
        elif decision == "reject":
            self._rejected_paths.add(change.path)
            self._complete(agent_tools.Outcome(f"Review rejected: {agent_tools.describe(change)}",
                                              f"Auto Review declined this change. {reason} Do not retry it.", "declined"))
        else:
            record.update(label=f"Applying changes to {change.path}…", running=True)
            self.window._render_active()
            self._apply(change)

    def _ask_approval(self, change):
        record = self._records[self._next]
        record["label"] = agent_tools.describe(change)
        self._work.pause()
        self._waiting = change
        chat = self.window.reply_chat
        self.window._render_active()
        self.window.statusBar().showMessage("Waiting for your approval…")
        self.window.approval_prompt.ask(change, chat_title=chat.get("title") or "Conversation",
                                        folder=self.window._workspace_name(chat)[0], temporary=bool(chat.get("temporary")),
                                        review=record.get("review", ""))

    def _start_chat_request(self):
        proposal = self.chats.pending
        model_name = self.window._model_name(proposal.model)
        action = "Consulting" if proposal.action == "consult_model" else "Waiting for"
        self._records[self._next].update(running=True, label=f"{action} {model_name}")
        self.window._render_active()
        self.chats.start()

    def child_done(self, outcome):
        if self.session is not None:
            self._complete(outcome)

    def _complete(self, outcome):
        output = self._stop_output()
        if output and outcome.status == "error" and outcome.result.startswith("Error:"):
            outcome = replace(outcome, result=outcome.result + "\n" + output)
        self._command_running = False
        self._records[self._next].pop("running", None)
        if outcome.presented:
            self._records[self._next]["presented"] = list(outcome.presented)
        self._records[self._next].update(status=outcome.status, result=outcome.result, label=outcome.label)
        self._next += 1
        if self._stop_requested:
            self.abort()
        else:
            self._advance()

    def _apply(self, change):
        if self._proposal_folder != self.window._workspace_name(self.window.reply_chat)[1]:
            self._complete(agent_tools.Outcome("Request cancelled", "The workspace changed.", "cancelled"))
            return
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
            queue = SimpleQueue()
            live = self._live[id(record)] = LiveCall(record, terminal=True)
            self._command_output = live, queue
            self._start_preview()
            self.window._render_active()
            self.window.statusBar().showMessage("Running approved terminal command…")
            self.window.jobs.submit("reply_tool", partial(_command, change, opener, queue), self._complete, cancellable=True)
            return
        self._writing = True
        self._records[self._next].update(running=True, label=f"Saving {change.path}…")
        self.window._request_render()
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
        if self.chats.pending:
            if text == "approve":
                self._work.resume()
                self._question = None
                self.window.question_prompt.finish()
                self.window._update_status()
                self._start_chat_request()
                return
            outcome = agent_tools.Outcome("Declined prompt", tool_session.DECLINED, "declined")
        elif self._schedule:
            outcome = (self.window.clocks.apply(self._schedule, self.window.reply_chat, self._model,
                                                self._schedule_tools & self._allowed())
                       if text == "approve" else agent_tools.Outcome("Declined task", tool_session.DECLINED, "declined"))
        elif text:
            self._clarifications.append(dict(question=self._question.text, answer=text))
            outcome = agent_tools.Outcome("Answered a question", text)
        else:
            outcome = agent_tools.Outcome("Declined a question", tool_session.DECLINED, "declined")
        self._finish_question(outcome)

    def _finish_question(self, outcome):
        self._work.resume()
        self.chats.pending = None
        self._question = None
        self._schedule = None
        self._schedule_tools = frozenset()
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
        # Descriptions also depend on Read files (paths and surrounding lines).
        allowed = self._allowed()
        if allowed != self._advertised:
            self._advertised = allowed
            session.definitions = agent_tools.definitions(allowed, self._sees, self._options)
        self._records, self._next = [], 0
        self._text_start, self._thinking_start = len(message.get("content", "")), len(message.get("thinking", ""))
        self._break_text = self._break_thinking = True
        self.window._save_chats(self.window.reply_chat)
        try:
            prompt, settings = session.messages(), session.request_settings()
            self.window._begin_context(prompt, settings)
            self.window.engine.generate(self._model, prompt, settings)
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
