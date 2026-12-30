"""Tools in the window: the switches, the approval popup, the back-and-forth with the model, and what happens to the files."""
import json
import os
from pathlib import Path
import sys
import unittest
import threading
from unittest.mock import patch

from PySide6.QtCore import Qt, QUrl
from PySide6.QtTest import QTest
from PySide6.QtGui import QGuiApplication

from gui import agent_tools, tool_session, time_tools

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_model_picker import WindowCase, pump  # noqa: E402

WORKSPACE = ("list_files", "read_file", "create_file", "edit_file")


def call(name, arguments, call_id=""):
    return {"id": call_id, "name": name, "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments)}


class Case(WindowCase):
    def setUp(self):
        super().setUp()
        self.enterContext(patch("gui.terminal.unavailable", return_value=""))
        self.w = self.window()
        self.generate = self.enterContext(patch.object(self.w.engine, "generate"))
        self.load(self.gguf[0])

    def load(self, model):
        self.w.engine.loaded_model = model["path"]
        self.w._active_model_changed()

    def switch(self, *names, w=None):
        window = w or self.w
        for name in names:
            window.agent_tools.switches[name].click()
            if name == "terminal_command" and not window.terminal_consent.isHidden():
                window.terminal_consent.confirm_button.click()

    def send(self, text="go"):
        self.w.composer.setPlainText(text)
        self.w._send_chat()

    def asks(self, *calls, text="", **extra):
        if text: self.w._delta(text)
        self.w._finished(dict(reason="stop", generated_tokens=10, elapsed_seconds=1.0, prompt_tokens=200, context_length=4096,
                              tool_calls=list(calls), **extra))
        self.wait_for_tools()

    def wait_for_tools(self):
        self.assertTrue(pump(self.app, lambda: not self.w.flow.working))

    def answers(self, text="Done."):
        self.wait_for_tools()
        self.w._delta(text)
        self.w._finished(dict(reason="stop", generated_tokens=5, elapsed_seconds=0.5, prompt_tokens=300, context_length=4096))

    @property
    def reply(self):
        return self.w.current_chat["messages"][-1]

    @property
    def folder(self):
        return self.w.workspace_dir / self.w.current_chat["workspace"]

    def sent(self):
        _model, prompt, settings = self.generate.call_args.args
        return prompt, settings


class TimerTests(Case):
    def test_timer_and_alarm_notify_once_and_stop_at_shutdown(self):
        w = self.w
        self.switch("set_timer", "set_alarm", "stopwatch", "manage_timers")
        self.send()
        self.asks(call("set_timer", {"seconds": 300, "label": "Tea"}), call("set_alarm", {"at": "14:30"}),
                  call("stopwatch", {"action": "start"}))
        items = w.clocks.items
        self.assertEqual(len(items), 3)
        self.asks(call("manage_timers", {"action": "list"}))
        self.assertIn("Tea", self.reply["tools"][-1]["result"])
        self.answers()
        self.assertTrue(w.clocks.badge.isVisible())
        w.agent_tools.clocks_button.click()
        self.assertEqual(w.clocks.list.count(), 3)
        old = items[1].deadline
        w.clocks.adjust.click()
        self.assertEqual(items[1].deadline, old + 60)
        items[1].deadline = 0
        with patch("gui.timer_panel.QApplication.beep") as beep:
            w.clocks._update()
            w.clocks._update()
            beep.assert_called_once()
        w.clocks.cancel.click()
        self.assertNotIn(1, items)
        w.clocks.dismiss()
        w.close()
        self.assertFalse(items)
        self.assertFalse(w.clocks.tick.isActive())

    def test_follow_up_requires_consent_and_preserves_another_chats_draft(self):
        w = self.w
        self.switch("schedule_follow_up", "calculate", "create_file")
        self.send()
        source = w.current_chat
        request = call("schedule_follow_up", {"seconds": 60, "prompt": "Review the plan"})
        self.asks(request)
        w.question_prompt.decline.click()
        self.assertFalse(w.clocks.items)
        self.asks(request)
        self.assertTrue(w.question_prompt.custom.isHidden())
        w.question_prompt.submit.click()
        item = next(iter(w.clocks.items.values()))
        item.deadline = 0
        w.clocks._update()
        self.assertTrue(w.clocks.items)
        self.answers()
        w._new_chat()
        w.composer.setPlainText("my draft")
        w.clocks._update()
        self.assertIs(w.reply_chat, source)
        self.assertIsNot(w.current_chat, source)
        self.assertEqual(w.composer.toPlainText(), "my draft")
        prompt, settings = self.sent()
        self.assertIn("Review the plan", prompt[-1]["content"])
        self.assertEqual([t["function"]["name"] for t in settings["tools"]], ["calculate"])
        self.assertFalse(w.clocks.items)
        self.answers()

    def test_disabled_follow_up_does_not_run(self):
        w = self.w
        self.switch("schedule_follow_up")
        self.send()
        self.asks(call("schedule_follow_up", {"seconds": 60, "prompt": "Check back"}))
        w.question_prompt.submit.click()
        self.answers()
        self.switch("schedule_follow_up")
        self.assertFalse(w.clocks.tick.isActive())
        self.assertIn("cancelled", next(iter(w.clocks.items.values())).notice)

    def test_close_cancels_a_queued_follow_up_and_does_not_restore_it(self):
        w = self.w
        self.switch("schedule_follow_up")
        self.send()
        self.asks(call("schedule_follow_up", {"seconds": 120, "prompt": "Follow up later"}))
        w.question_prompt.submit.click()
        self.answers()
        self.assertTrue(w.clocks.tick.isActive())
        w.close()
        self.assertFalse(w.clocks.tick.isActive())
        self.assertFalse(w.clocks.items)
        other = self.window()
        self.assertFalse(other.clocks.items)
        self.assertFalse(other.clocks.tick.isActive())

    def test_times_in_the_transcript(self):
        view = self.w.transcript
        self.assertEqual(view._duration(59.9), " for 1 minute")
        self.assertEqual(view._duration(3610), " for 1 hour 10 seconds")
        view.render([dict(role="assistant", status="complete", thinking="...", thinking_seconds=122, content="Done")])
        self.assertIn("Thought for 2 minutes 2 seconds", view.toPlainText())


class QuestionTests(Case):
    def ask(self):
        self.switch("ask_user")
        self.send()
        self.w.composer.setPlainText("An unrelated draft")
        self.asks(call("ask_user", {"question": "Which topic?", "options": ["Art", "Design"]}))
        self.assertTrue(self.w.flow.waiting)
        self.assertEqual(self.generate.call_count, 1)
        self.assertFalse(self.w.approval_prompt.isVisible())
        return self.w.question_prompt

    def test_explicit_choice_keeps_draft_and_counts_as_one_tool_call(self):
        w = self.w
        w.agent_tools.approval.setCurrentIndex(1)
        card = self.ask()
        self.assertTrue(card.isVisible())
        self.assertFalse(card.submit.isEnabled())
        self.assertIn("recommended", card.choices[0].accessibleName())
        self.assertIn("Waiting for your answer", w.transcript.toPlainText())
        card.choices[1].click()
        self.assertTrue(w.flow.waiting)
        card.submit.click()
        self.assertEqual(self.sent()[0][-1]["content"], "Design")
        self.assertEqual(self.generate.call_count, 2)
        self.assertEqual(w.flow.session.calls, 1)
        self.assertFalse(card.isVisible())
        self.assertEqual(w.composer.toPlainText(), "An unrelated draft")
        self.answers()
        self.assertEqual(self.reply["tools"][0]["status"], "ok")

    def test_custom_answer_belongs_to_asking_chat(self):
        w = self.w
        card = self.ask()
        first = w.current_chat
        card.choices[0].click()
        card.custom.setText("  Architecture  ")
        self.assertFalse(card.choices[0].isChecked())
        w._new_chat()
        self.assertFalse(card.isVisible())
        card.submit.click()
        self.assertTrue(w.flow.waiting)
        w.current_chat = first
        w._display_chat()
        self.assertTrue(card.isVisible())
        QTest.keyClick(card.custom, Qt.Key.Key_Return)
        self.assertEqual(self.sent()[0][-1]["content"], "Architecture")
        self.answers()

    def test_decline_resumes_but_stop_cancels(self):
        card = self.ask()
        card.decline.click()
        self.assertEqual(self.sent()[0][-1]["content"], tool_session.DECLINED)
        self.answers()
        self.send()
        self.asks(call("ask_user", {"question": "Where?", "options": ["Here", "There"]}))
        self.w._stop()
        self.assertEqual(self.reply["tools"][0]["status"], "cancelled")
        self.assertFalse(card.isVisible())
        self.assertFalse(self.w.flow.active)

    def test_hidden_question_never_sends_unsubmitted_answer(self):
        card = self.ask()
        card.custom.setText("secret")
        self.w.tools_page.shown["ask_user"].click()
        self.assertFalse(self.w.flow.waiting)
        self.assertNotIn("secret", str(self.sent()[0]))
        self.assertFalse(card.isVisible())
        self.answers()

    def test_long_choices_wrap_and_scroll_without_hiding_answer_controls(self):
        w = self.w
        w.resize(680, 690)
        self.switch("ask_user")
        self.send()
        choices = [str(i) + " a longer possible choice" * 3 for i in range(4)]
        self.asks(call("ask_user", {"question": "Which do you prefer?", "options": choices}))
        card = w.question_prompt
        QTest.qWait(40)
        self.assertGreater(card.scroll.verticalScrollBar().maximum(), 0)
        self.assertGreater(card.choices[0].height(), 30)
        self.assertTrue(card.submit.isVisibleTo(w))
        self.assertLess(card.submit.mapTo(w, card.submit.rect().bottomRight()).y(), w.height())
        card.choices[-1].click()
        card.submit.click()
        self.assertEqual(self.sent()[0][-1]["content"], choices[-1])
        self.answers()

    def test_bad_choices_do_not_block_a_turn(self):
        self.switch("ask_user")
        self.send()
        self.asks(*(call("ask_user", {"question": "Q", "options": values})
                    for values in ([], ["a", "A"], ["b", {}], ["x"] * 5, ["a", "b" * 91])))
        self.assertTrue(all(t["status"] == "error" for t in self.reply["tools"]))
        self.assertFalse(self.w.flow.waiting)
        self.answers()


class SwitchTests(Case):
    def test_default_switch_keyboard_bulk_actions_and_hidden_rows(self):
        w = self.w
        w.nav[10].click()
        page = w.tools_page
        state = page.defaults["calculate"]
        state.setFocus()
        QTest.keyClick(state, Qt.Key.Key_Space)
        self.assertTrue(state.isChecked())
        self.assertIn("calculate", w.agent_tools.enabled_keys)
        page.shown["ask_user"].click()
        page._all(agent_tools.UTILITIES, True)
        self.assertFalse(page.defaults["ask_user"].isEnabled())
        self.assertEqual(w.agent_tools.enabled_keys, set(agent_tools.UTILITIES) - {"ask_user"})
        page._all(agent_tools.UTILITIES, False)
        self.assertFalse(w.agent_tools.enabled_keys)

    def test_command_requires_opt_in_for_sidebar_default_and_group(self):
        w = self.w
        switch = w.agent_tools.switches["terminal_command"]
        consent = w.terminal_consent
        switch.click()
        self.assertFalse(consent.isHidden())
        self.assertFalse(switch.isChecked())
        consent.cancel_button.click()
        self.assertFalse(switch.isChecked())
        switch.click()
        consent.confirm_button.click()
        self.assertTrue(switch.isChecked())
        switch.click()
        self.assertTrue(consent.isHidden())
        page = w.tools_page
        page.defaults["terminal_command"].click()
        self.assertFalse(page.defaults["terminal_command"].isChecked())
        consent.dismiss()
        self.assertNotIn("terminal_command", w.preferences.get("default_tools", []))
        page._all(agent_tools.WORKSPACE, True)
        self.assertNotIn("terminal_command", w.preferences.get("default_tools", []))
        self.assertTrue(page.defaults["read_file"].isChecked())
        consent.confirm_button.click()
        self.assertIn("terminal_command", w.preferences["default_tools"])
        w._new_chat()
        self.assertIn("terminal_command", w.agent_tools.enabled_keys)
        page.shown["terminal_command"].click()
        self.assertNotIn("terminal_command", w.agent_tools.enabled_keys)

    def test_legacy_isolated_or_unspecified_default_requires_confirmation_again(self):
        self.w.close()
        for old in ({}, {"terminal_mode": "isolated"}):
            w = self.window(preferences=dict(old, default_tools=["terminal_command", "calculate"]))
            self.assertEqual(w.agent_tools.enabled_keys, {"calculate"})
            self.assertFalse(w.tools_page.defaults["terminal_command"].isChecked())
            w.close()
        w = self.window(preferences=dict(terminal_mode="standard", default_tools=["terminal_command"]))
        self.assertTrue(w.tools_page.defaults["terminal_command"].isChecked())
        w.close()
        self.assertTrue(self.window().tools_page.defaults["terminal_command"].isChecked())

    def test_tool_defaults_safeguards_and_session_overrides(self):
        w = self.w
        page, panel = w.tools_page, w.agent_tools
        self.assertTrue(all(s.isChecked() for s in page.protections.values()))
        page.protections["network"].click()
        self.assertNotIn("network", panel.options.protections)
        page.timeout.setValue(42)
        page.output.setValue(25000)
        page.approval.setCurrentIndex(1)
        self.assertEqual(panel.approval.currentIndex(), 1)
        panel.approval.setCurrentIndex(0)
        page.limit_spin.setValue(25)
        self.assertEqual(panel.limit, 25)
        panel.limit_spin.setValue(26)
        self.assertEqual(page.limit_spin.value(), 26)
        self.assertFalse(panel.auto_approves(w.current_chat["id"]))
        w._new_chat()
        self.assertTrue(panel.auto_approves(w.current_chat["id"]))
        panel.reset_approval(w.current_chat["id"])
        self.assertFalse(panel.auto_approves(w.current_chat["id"]))
        w.close()
        again = self.window()
        controls = again.tools_page
        self.assertFalse(controls.protections["network"].isChecked())
        controls.restore_protections.click()
        self.assertTrue(all(s.isChecked() for s in controls.protections.values()))
        self.assertEqual((controls.timeout.value(), controls.output.value()), (42, 25000))
        self.assertEqual((controls.limit_spin.value(), controls.approval.currentIndex()), (26, 1))
        self.assertTrue(again.agent_tools.auto_approves(again.current_chat["id"]))

    def test_visibility_and_defaults_persist_but_individual_overrides_do_not(self):
        w = self.w
        w.nav[10].click()
        page = w.tools_page
        for key in ("rename_chat", "ask_user", "datetime"): page.defaults[key].click()
        self.assertEqual(w.agent_tools.enabled_keys, {"rename_chat", "ask_user"})
        self.assertEqual(w.tools.enabled_keys, {"datetime"})
        self.switch("rename_chat")
        page.shown["ask_user"].click()
        self.assertFalse(page.defaults["ask_user"].isEnabled())
        self.assertTrue(w.agent_tools.switches["ask_user"].isHidden())
        self.assertFalse(w.agent_tools.enabled_keys)
        w._new_chat()
        self.assertEqual(w.agent_tools.enabled_keys, {"rename_chat"})
        w.close()
        again = self.window()
        self.assertEqual(again.agent_tools.enabled_keys, {"rename_chat"})
        self.assertEqual(again.tools.enabled_keys, {"datetime"})
        self.assertTrue(again.agent_tools.switches["ask_user"].isHidden())

    def test_group_actions_skip_hidden_switches_and_preserve_approval(self):
        w = self.w
        for key in ("hardware", "read_file", "calculate"): w.tools_page.shown[key].click()
        w.tools.actions.all.click()
        self.assertEqual(w.tools.enabled_keys, set(w.tools.switches) - {"hardware"})
        for actions in w.agent_tools.actions.values(): actions.all.click()
        self.assertNotIn("terminal_command", w.agent_tools.enabled_keys)
        w.terminal_consent.confirm_button.click()
        self.assertEqual(w.agent_tools.enabled_keys, set(w.agent_tools.switches) - {"read_file", "calculate"})
        self.assertFalse(w.agent_tools.auto_approves(w.current_chat["id"]))
        w.agent_tools.actions["tool_utilities"].none.click()
        self.assertTrue(time_tools.TOOLS.keys() <= w.agent_tools.enabled_keys)
        w.agent_tools.actions["tool_time"].none.click()
        self.assertEqual(w.agent_tools.enabled_keys, set(agent_tools.WORKSPACE) - {"read_file"})
        w.tools.actions.none.click()
        self.assertFalse(w.tools.enabled_keys)

    def test_every_tool_starts_off_and_each_is_its_own_switch(self):
        w = self.w
        w.panel_tabs[1].click()
        self.assertEqual(set(w.agent_tools.switches), set(agent_tools.WORKSPACE) | set(agent_tools.UTILITIES) | set(time_tools.TOOLS))
        self.assertEqual(len(w.agent_tools.switches), 24)
        self.assertFalse(any(s.isChecked() for s in w.agent_tools.switches.values()))
        self.send()
        self.assertNotIn("tools", self.sent()[1])
        self.answers()
        for name in w.agent_tools.switches:
            self.switch(name)
            self.assertEqual(w.agent_tools.enabled_keys, {name})
            self.send()
            self.assertEqual([t["function"]["name"] for t in self.sent()[1]["tools"]], [name])
            self.answers()
            self.switch(name)
        self.assertEqual(w.panel_tabs[1].text(), "Tools")
        self.switch("calculate", "read_file")
        w.tools.switches["usage"].click()
        self.assertEqual(w.panel_tabs[1].text(), "Tools · 3")

    def test_switches_belong_to_their_chat_and_are_not_saved(self):
        w = self.w
        self.switch("read_file")
        self.send(); self.answers()
        first = w.current_chat
        w._new_chat()
        self.assertFalse(w.agent_tools.enabled_keys)
        self.assertEqual(w.panel_tabs[1].text(), "Tools")
        self.switch("calculate")
        self.send("other"); self.answers()
        w.current_chat = first; w._display_chat()
        self.assertEqual(w.agent_tools.enabled_keys, {"read_file"})
        w.close()
        again = self.window()
        again.current_chat = next(c for c in again.chats if c["id"] == first["id"]); again._display_chat()
        self.assertFalse(again.agent_tools.enabled_keys)

    def test_trance_models_are_never_offered_tools(self):
        w = self.w
        self.switch("calculate")
        self.load(self.trance[0])
        self.assertFalse(w.agent_tools.switches["calculate"].isEnabled())
        self.send()
        self.assertNotIn("tools", self.sent()[1])
        self.load(self.gguf[0])
        self.assertTrue(w.agent_tools.switches["calculate"].isEnabled())

    def test_a_tool_call_from_a_reply_with_no_tools_on_runs_nothing(self):
        self.send()
        self.asks(call("create_file", {"path": "x.txt", "content": "x"}), text="ok")
        self.assertNotIn("tools", self.reply)
        self.assertFalse(self.w.approval_prompt.isVisible())
        self.assertFalse(self.w.workspace_dir.exists())


class FlowTests(Case):
    def setUp(self):
        super().setUp()
        self.switch(*WORKSPACE, "calculate")
        self.w.resize(1250, 800)

    def create(self, path="notes.md", content="# Notes\n", **extra):
        self.send()
        self.asks(call("create_file", {"path": path, "content": content}, "c1"), **extra)

    @patch("gui.terminal.unavailable", return_value="")
    @patch("gui.terminal.run", return_value=(True, "Exit code 0\n42"))
    def test_command_requires_approval_for_each_call_even_on_auto_approve(self, run, available):
        w = self.w
        self.switch("terminal_command")
        w.agent_tools.approval.setCurrentIndex(1)
        self.send()
        command = call("terminal_command", {"action": "Show the result", "reason": "Check the output", "command": "echo 42"})
        self.asks(command, command)
        prompt = w.approval_prompt
        self.assertEqual(prompt.preview.toPlainText(), "echo 42")
        self.assertTrue(w.flow.waiting)
        run.assert_not_called()
        prompt.approve_button.click()
        self.wait_for_tools()
        self.assertTrue(w.flow.waiting)
        prompt.decline_button.click()
        self.answers()
        run.assert_called_once()
        one, two = self.reply["tools"]
        self.assertIn("42", one["result"])
        self.assertEqual(two["status"], "declined")

    @patch("gui.terminal.unavailable", return_value="")
    @patch("gui.terminal.run")
    def test_turning_off_command_before_deciding_blocks_execution(self, run, available):
        self.switch("terminal_command")
        self.send()
        self.asks(call("terminal_command", {"action": "Show the result", "reason": "Check the output", "command": "echo 1"}))
        self.switch("terminal_command")
        self.w.approval_prompt.approve_button.click()
        self.answers()
        run.assert_not_called()

    def test_turning_off_running_command_cancels_worker_and_drops_late_output(self):
        entered, stopped = threading.Event(), threading.Event()
        def slow(request, workspace, cancelled):
            entered.set()
            if cancelled.wait(3): stopped.set()
            return True, "late output"
        self.switch("terminal_command")
        with patch("gui.terminal.run", side_effect=slow):
            self.send()
            self.asks(call("terminal_command", {"action": "Show the result", "reason": "Check the output", "command": "sleep 2"}))
            self.w.approval_prompt.approve_button.click()
            self.assertTrue(entered.wait(1))
            self.switch("terminal_command")
            self.assertTrue(stopped.wait(1))
            self.answers()
        self.assertEqual(self.reply["tools"][0]["status"], "cancelled")
        self.assertNotIn("late output", str(self.reply))

    def test_edited_command_is_validated_used_and_recorded(self):
        w = self.w
        self.switch("terminal_command")
        self.send()
        with patch("gui.terminal.run", return_value=(True, "Exit code 0\nok")) as run:
            self.asks(call("terminal_command", {"command": "echo draft", "action": "Show the draft", "reason": "Check output"}))
            prompt = w.approval_prompt
            self.assertFalse(prompt.preview.isReadOnly())
            self.assertIn("Check output", prompt.summary.text())
            self.assertIn("outside", prompt.note.text())
            prompt.preview.setPlainText("sudo echo unsafe")
            prompt.approve_button.click()
            self.assertFalse(prompt.invalid.isHidden())
            run.assert_not_called()
            prompt.preview.setPlainText("echo approved")
            prompt.approve_button.click()
            self.wait_for_tools()
            self.assertEqual(run.call_args.args[0].command, "echo approved")
            record = self.reply["tools"][0]
            self.assertEqual(json.loads(record["arguments"])["command"], "echo approved")
            self.assertEqual(record["proposed_command"], "echo draft")
            self.answers()

    def test_live_warnings_and_script_preview_remain_local(self):
        w = self.w
        w.tools_page.protections["network"].click()
        self.switch("terminal_command")
        self.send()
        self.asks(call("terminal_command", {"command": "python report.py", "action": "Read report data",
                                            "reason": "Count the rows"}))
        prompt = w.approval_prompt
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "report.py").write_text("print('local-only')")
        self.assertFalse(prompt.view_button.isHidden())
        prompt.view_button.click()
        self.assertTrue(pump(self.app, lambda: not w.jobs.pending("terminal-preview")))
        self.assertIn("local-only", prompt.script.toPlainText())
        self.assertFalse(prompt.approve_button.isEnabled())
        prompt.view_button.click()
        self.assertTrue(prompt.reviewed)
        prompt.preview.setPlainText("curl example.org")
        self.assertIn("network", prompt.invalid.text())
        self.assertTrue(prompt.view_button.isHidden())
        self.assertFalse(prompt.reviewed)
        prompt.decline_button.click()
        self.answers()
        self.assertNotIn("local-only", str(self.reply))

    def test_command_without_explanation_is_not_offered_for_execution(self):
        self.switch("terminal_command")
        self.send()
        self.asks(call("terminal_command", {"command": "pwd"}))
        self.assertEqual(self.reply["tools"][0]["status"], "error")
        self.assertTrue(self.w.approval_prompt.isHidden())
        self.answers()

    def test_document_approval_shows_source_and_writes_binary(self):
        self.switch("create_document")
        self.send()
        self.asks(call("create_document", {"path": "agenda.docx", "content": "# Agenda"}))
        prompt = self.w.approval_prompt
        self.assertEqual(prompt.preview.toPlainText(), "# Agenda")
        self.assertFalse((self.folder / "agenda.docx").exists())
        prompt.approve_button.click()
        self.answers()
        self.assertTrue((self.folder / "agenda.docx").read_bytes().startswith(b"PK"))

    def test_slow_read_leaves_ui_responsive_and_stop_discards_late_results(self):
        gate, entered, finished = threading.Event(), threading.Event(), threading.Event()
        threads = []
        def slow(*args, **kwargs):
            threads.append(threading.get_ident())
            entered.set()
            gate.wait(5)
            finished.set()
            return agent_tools.Outcome("Read", "result")
        w = self.w
        self.send()
        with patch.object(agent_tools, "prepare", slow):
            try:
                w._finished(dict(reason="stop", tool_calls=[call("read_file", {"path": "a.txt"})]))
                self.assertTrue(entered.wait(2))
                self.assertNotEqual(threads, [threading.get_ident()])
                self.assertTrue(w.flow.working)
                self.assertFalse(w._load_model(self.gguf[1]["path"]))
                w._stop()
                self.assertFalse(w._busy)
                self.assertEqual(self.reply["tools"][0]["status"], "cancelled")
                self.send("new question")
            finally:
                gate.set()
        self.assertTrue(finished.wait(2))
        QTest.qWait(30)
        self.assertEqual(self.generate.call_count, 2)
        self.answers()

    def test_stop_during_approved_write_finishes_that_write_only(self):
        w = self.w
        self.send()
        self.asks(call("create_file", {"path": "one.txt", "content": "Hello"}),
                  call("create_file", {"path": "two.txt", "content": "No"}))
        gate, entered = threading.Event(), threading.Event()
        apply = agent_tools.apply
        def slow(*args):
            entered.set()
            gate.wait(5)
            return apply(*args)
        with patch.object(agent_tools, "apply", slow):
            try:
                w.approval_prompt.approve_button.click()
                self.assertTrue(entered.wait(2))
                w._stop()
                self.assertTrue(w._busy)
            finally:
                gate.set()
            self.wait_for_tools()
        self.assertFalse(w._busy)
        self.assertEqual((self.folder / "one.txt").read_text(), "Hello")
        self.assertFalse((self.folder / "two.txt").exists())
        self.assertEqual([record["status"] for record in self.reply["tools"]], ["ok", "cancelled"])
        self.assertEqual(self.generate.call_count, 1)

    def test_close_during_approved_write_defers_until_the_change_is_recorded(self):
        w = self.w
        self.create()
        gate = threading.Event()
        apply = agent_tools.apply
        def slow(*args):
            gate.wait(5)
            return apply(*args)
        with patch.object(agent_tools, "apply", slow):
            try:
                w.approval_prompt.approve_button.click()
                self.assertFalse(w.close())
                self.assertTrue(w.isVisible())
            finally:
                gate.set()
            self.assertTrue(pump(self.app, lambda: not w.isVisible()))
        self.assertEqual(self.generate.call_count, 1)
        self.assertEqual(self.reply["tools"][0]["status"], "ok")
        self.assertEqual(self.reply["status"], "cancelled")

    def test_a_new_file_waits_for_approval_then_the_model_is_told(self):
        w = self.w
        self.create(text="I will make it.")
        prompt = w.approval_prompt
        self.assertTrue(prompt.isVisible())
        self.assertEqual(prompt.preview.toPlainText(), "# Notes\n")
        self.assertIn("notes.md", prompt.summary.text())
        self.assertFalse((self.folder / "notes.md").exists())
        self.assertEqual(self.generate.call_count, 1)
        self.assertTrue(w._busy)
        self.assertEqual(self.reply["status"], "generating")
        prompt.approve_button.click(); self.wait_for_tools()
        self.assertFalse(prompt.isVisible())
        self.assertEqual((self.folder / "notes.md").read_text(), "# Notes\n")
        sent, settings = self.sent()
        self.assertEqual([m["role"] for m in sent[-3:]], ["user", "assistant", "tool"])
        call_id = self.reply["tools"][0]["id"]
        self.assertRegex(call_id, r"^[0-9a-f]{9}$")                        # ours, whatever the server called it
        self.assertEqual(sent[-2]["tool_calls"][0]["id"], call_id)
        self.assertEqual(sent[-1]["tool_call_id"], call_id)
        self.assertEqual(sent[-2]["content"], "I will make it.")
        self.assertEqual(settings["tool_choice"], "auto")
        self.answers()
        self.assertEqual(self.reply["content"], "I will make it.\n\nDone.")
        self.assertEqual(self.reply["status"], "complete")
        self.assertEqual(self.reply["metrics"]["generated_tokens"], 15)
        self.assertEqual(self.reply["metrics"]["last_generated_tokens"], 5)
        self.assertEqual(w._context_usage()[0], 305)
        self.assertFalse(w._busy)
        self.assertEqual(self.reply["tools"][0]["status"], "ok")

    def test_an_edit_shows_the_difference_and_declining_changes_nothing(self):
        w = self.w
        self.create(content="alpha\nbeta\n"); w.approval_prompt.approve_button.click(); self.answers()
        self.send("edit it")
        self.asks(call("edit_file", {"path": "notes.md", "old_text": "beta", "new_text": "gamma"}, "e1"))
        shown = w.approval_prompt.preview.toPlainText()
        self.assertIn("-beta", shown); self.assertIn("+gamma", shown)
        QTest.keyClick(w.approval_prompt.preview, Qt.Key.Key_Escape)
        self.assertFalse(w.approval_prompt.isVisible())
        self.assertEqual((self.folder / "notes.md").read_text(), "alpha\nbeta\n")
        self.assertEqual(self.sent()[0][-1]["content"], tool_session.DECLINED)
        self.answers()
        self.assertEqual(self.reply["tools"][0]["status"], "declined")

    def test_keys_meant_for_the_message_box_do_not_approve(self):
        w = self.w
        self.create()
        for key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            QTest.keyClick(w.focusWidget(), key)
        QTest.mouseClick(w.approval_prompt, Qt.MouseButton.LeftButton, pos=w.approval_prompt.rect().topLeft())
        self.assertTrue(w.approval_prompt.isVisible())
        self.assertFalse((self.folder / "notes.md").exists())

    def test_stop_ends_the_reply_without_writing(self):
        for press in (lambda: self.w.approval_prompt.stop_button.click(), lambda: self.w._stop()):
            self.create(path="s.txt")
            calls = self.generate.call_count
            press()
            self.assertFalse(self.w.approval_prompt.isVisible())
            self.assertFalse(self.w._busy)
            self.assertIsNone(self.w.operation)
            self.assertEqual(self.reply["status"], "cancelled")
            self.assertEqual(self.reply["tools"][0]["status"], "cancelled")
            self.assertEqual(self.generate.call_count, calls)
            self.assertFalse((self.folder / "s.txt").exists())

    def test_a_tool_switched_off_while_a_reply_runs_no_longer_works(self):
        w = self.w
        self.create(path="a.txt")
        self.switch("create_file")
        w.approval_prompt.approve_button.click(); self.wait_for_tools()
        self.assertFalse((self.folder / "a.txt").exists())
        self.asks(call("calculate", {"expression": "1+1"}))
        self.switch("calculate")
        self.asks(call("calculate", {"expression": "2+2"}))
        self.assertIn("not turned on", self.sent()[0][-1]["content"])
        self.switch("edit_file", "create_file")
        self.asks(call("create_file", {"path": "b.txt", "content": "x"}))
        self.assertTrue(w.approval_prompt.isVisible(), "switching back on restores what the reply started with")
        w.approval_prompt.stop_button.click()

    def test_a_tool_switched_on_mid_reply_waits_for_the_next_message(self):
        self.send()
        self.switch("random_number")
        self.asks(call("random_number", {"minimum": 1, "maximum": 2}))
        self.assertIn("not turned on", self.sent()[0][-1]["content"])

    def test_a_reply_gets_a_limited_number_of_calls(self):
        self.send()
        limit = self.w.agent_tools.limit
        self.assertEqual(limit, 20)
        self.asks(*[call("calculate", {"expression": f"{n}+1"}) for n in range(limit + 3)])
        records = self.reply["tools"]
        self.assertEqual([r["status"] for r in records], ["ok"] * limit + ["error"] * 3)
        self.assertEqual(self.sent()[1]["tool_choice"], "none")
        calls = self.generate.call_count
        self.asks(call("calculate", {"expression": "1"}))            # a server that ignores "none" still ends here
        self.assertEqual(self.generate.call_count, calls)
        self.assertEqual(self.reply["status"], "complete")
        self.assertFalse(self.w._busy)

    def test_a_cut_off_call_is_not_run(self):
        self.send()
        self.w._finished(dict(reason="length", generated_tokens=1, elapsed_seconds=0.1,
                              tool_calls=[call("create_file", {"path": "half", "content": "x"})]))
        self.assertEqual(self.reply["tools"][0]["status"], "error")
        self.assertFalse(self.w.approval_prompt.isVisible())
        self.assertFalse(self.w._busy)

    def test_a_failure_part_way_leaves_the_window_ready(self):
        self.send()
        self.asks(call("calculate", {"expression": "6*7"}))
        self.w._failed("the server went away")
        self.assertEqual(self.reply["status"], "failed")
        self.assertIsNone(self.w.flow.session)
        self.send("again"); self.answers("fine")
        self.assertEqual(self.reply["content"], "fine")

    def test_nothing_else_starts_while_a_file_waits(self):
        w = self.w
        self.create()
        calls = self.generate.call_count
        self.assertFalse(w._load_model(self.gguf[1]["path"]))
        w._start_compare()
        w.composer.setPlainText("more"); w._send_chat()
        self.assertEqual(self.generate.call_count, calls)
        self.assertTrue(w.approval_prompt.isVisible())
        w._delete_chat(w.current_chat["id"])
        self.assertIn(w.current_chat, w.chats)
        w.approval_prompt.stop_button.click()

    def test_closing_the_app_with_a_file_waiting_writes_nothing(self):
        w = self.w
        self.create()
        folder = self.folder
        with patch.object(w, "_close_anyway"):
            w._close_confirmed = True
            w.close()
        self.assertFalse((folder / "notes.md").exists())
        again = self.window()
        record = again.chats[0]["messages"][-1]["tools"][0]
        self.assertEqual(record["status"], "cancelled")

    def test_the_conversation_shows_each_call_and_opens_it(self):
        w = self.w
        self.send()
        self.asks(call("calculate", {"expression": "<b>+1"}), text="Let me work it out.")
        self.asks(call("calculate", {"expression": "6*7"}))
        self.answers("It is 42.")
        w.transcript.render(w.current_chat["messages"])
        shown = w.transcript.toPlainText()
        self.assertIn("Worked for", shown)
        self.assertIn("2 tool calls", shown)
        self.assertIn("1 failed", shown)
        self.assertIn("It is 42.", shown)
        self.assertNotIn("6*7", shown)
        w.transcript.anchorClicked.emit(QUrl("work:1"))
        self.assertNotIn("Let me work it out.", w.transcript.toPlainText())
        w.transcript.anchorClicked.emit(QUrl("step:1:0"))
        shown = w.transcript.toPlainText()
        for text in ("Let me work it out.", "It is 42.", "6*7"):
            self.assertIn(text, shown)
        self.assertNotIn('"expression"', shown)
        w.transcript.anchorClicked.emit(QUrl("tool:1:1"))
        shown = w.transcript.toPlainText()
        self.assertIn("Parameters · calculate", shown)
        self.assertIn('"expression": "6*7"', shown)
        self.assertIn("Result", shown)
        self.assertEqual(shown.count("Copy"), 2)
        self.assertEqual(len(w.transcript._thinks), 2)  # intermediate text and call, no outer outline
        w.transcript.anchorClicked.emit(QUrl("tool:9:9"))                 # a stale link does nothing

    def test_only_the_active_folded_thought_previews_its_last_three_lines(self):
        w = self.w
        view = w.transcript
        self.send()
        w._thinking_delta("Previous thought")
        self.asks(call("calculate", {"expression": "1+1"}))
        w._thinking_delta("First line")
        view.render(w.current_chat["messages"], streaming=True)
        self.assertIn("First line", view.toPlainText())
        self.assertNotIn("Previous thought", view.toPlainText())
        w._thinking_delta("\nSecond line\nThird line\nFourth line")
        view.render(w.current_chat["messages"], streaming=True)
        self.assertEqual(len(view._thinks), 1)
        self.assertNotIn("First line", view.toPlainText())
        for line in ("Second line", "Third line", "Fourth line"):
            self.assertIn(line, view.toPlainText())
        view.anchorClicked.emit(QUrl("step:1:2"))
        self.assertIn("First line", view.toPlainText())
        view.anchorClicked.emit(QUrl("step:1:2"))
        self.assertNotIn("First line", view.toPlainText())
        self.assertIn("Fourth line", view.toPlainText())
        view.anchorClicked.emit(QUrl("work:1"))
        self.assertNotIn("Fourth line", view.toPlainText())
        view.anchorClicked.emit(QUrl("work:1"))
        self.assertIn("Fourth line", view.toPlainText())
        w._delta("Answer")
        view.render(w.current_chat["messages"], streaming=True)
        self.assertNotIn("Fourth line", view.toPlainText())
        self.assertFalse(view._thinks)
        self.answers("!")

    def test_interleaved_thinking_output_and_tools_reopen_in_order(self):
        w = self.w
        with patch("gui.activity.monotonic", return_value=0.) as clock:
            self.send()
            clock.return_value = 1
            w._thinking_delta("First thought")
            clock.return_value = 4
            self.asks(call("calculate", {"expression": "1+1"}))
            self.assertIn("Working", w.transcript.toPlainText())
            clock.return_value = 5
            w._thinking_delta("Second thought")
            clock.return_value = 7
            self.asks(call("calculate", {"expression": "2+3"}), text="An intermediate answer")
            clock.return_value = 8
            w._delta("Final answer")
            clock.return_value = 24
            self.answers("!")
        self.assertEqual(self.reply["work_seconds"], 8)
        self.assertEqual(self.reply["thinking_seconds"], 5)
        w.close()
        again = self.window()
        view = again.transcript
        self.assertIn("Worked for 8 seconds", view.toPlainText())
        self.assertIn("Final answer!", view.toPlainText())
        self.assertNotIn("First thought", view.toPlainText())
        for link in ("work:1", "step:1:0", "step:1:2", "step:1:3"):
            view.anchorClicked.emit(QUrl(link))
        text = view.toPlainText()
        order = [text.index(piece) for piece in ("First thought", "1+1", "Second thought", "An intermediate answer", "2+3", "Final answer!")]
        self.assertEqual(order, sorted(order))
        view.anchorClicked.emit(QUrl("step:1:2"))
        self.assertNotIn("Second thought", view.toPlainText())
        self.assertIn("First thought", view.toPlainText())
        view.anchorClicked.emit(QUrl("work:1"))
        self.assertNotIn("First thought", view.toPlainText())
        self.assertIn("Final answer!", view.toPlainText())

    def test_expanded_activity_uses_independent_outlines_and_exact_copy_actions(self):
        view = self.w.transcript
        args = '{"input":"<tag> & 100%","value":[1,true]}'
        result = "start\n" + "a" * 4500 + "end\n"
        record = dict(name="test", label="Ran test", arguments=args, result=result, status="ok", at=6)
        view.render([dict(role="assistant", status="complete", tools=[record], thinking="Check", content="Notes.Final")])
        def click(link): view.anchorClicked.emit(QUrl(link))
        click("work:0")
        self.assertFalse(view._thinks)
        for expected, link in enumerate(("step:0:0", "step:0:1", "tool:0:0"), 1):
            click(link)
            self.assertEqual(len(view._thinks), expected)
        self.assertIn("Preview shortened", view.toPlainText())
        self.assertIn("<tag> & 100%", view.toPlainText())
        self.assertNotIn("aend", view.toPlainText())
        for field, value in (("arguments", args), ("result", result)):
            click("toolcopy:0:0:" + field)
            self.assertEqual(QGuiApplication.clipboard().text(), value)
            self.assertEqual(view.toPlainText().count("Copied"), 1)
        view._forget_tool_copy()
        self.assertEqual(view.toPlainText().count("⧉ Copy"), 2)
        click("tool:0:0")
        self.assertEqual(len(view._thinks), 2)
        self.assertNotIn("Parameters", view.toPlainText())
        click("toolcopy:0:0:arguments")
        self.assertEqual(QGuiApplication.clipboard().text(), result)
        click("work:0")
        self.assertFalse(view._thinks)
        self.assertIn("Final", view.toPlainText())

    def test_open_pending_tool_result_refreshes_when_the_call_finishes(self):
        view = self.w.transcript
        self.create()
        view.anchorClicked.emit(QUrl("tool:1:0"))
        self.assertIn("Waiting for result", view.toPlainText())
        self.assertEqual(view.toPlainText().count("Copy"), 1)
        self.w.approval_prompt.decline_button.click()
        self.wait_for_tools()
        self.assertNotIn("Waiting for result", view.toPlainText())
        self.assertEqual(view.toPlainText().count("Copy"), 2)
        self.assertEqual(len(view._thinks), 1)
        self.answers()
        self.assertFalse(view._thinks)

    def test_work_time_skips_question_and_file_decisions(self):
        self.switch("ask_user")
        with patch("gui.activity.monotonic", return_value=10.) as clock:
            self.send()
            clock.return_value = 12
            self.asks(call("ask_user", {"question": "Which?", "options": ["One", "Two"]}),
                      call("create_file", {"path": "n.txt", "content": "notes"}))
            clock.return_value = 60
            self.w.question_prompt.decline.click()
            self.wait_for_tools()
            clock.return_value = 240
            self.w.approval_prompt.decline_button.click()
            self.wait_for_tools()
            clock.return_value = 243
            self.answers()
        self.assertEqual(self.reply["work_seconds"], 5)
        self.assertEqual([s["index"] for s in self.reply["activity"][:2]], [0, 1])

    def test_thinking_without_calls_keeps_the_original_disclosure(self):
        self.send()
        self.w._thinking_delta("Standalone thought")
        self.answers()
        self.assertNotIn("activity", self.reply)
        self.assertNotIn("Worked", self.w.transcript.toPlainText())
        self.w.transcript.anchorClicked.emit(QUrl("think:1"))
        self.assertIn("Standalone thought", self.w.transcript.toPlainText())

    def test_legacy_chats_keep_one_thinking_block_and_the_final_answer(self):
        view = self.w.transcript
        view.render([dict(role="assistant", status="complete", thinking="Old reasoning", content="Before. After.",
                          tools=[dict(name="calculate", at=7, status="ok")])])
        self.assertIn("After.", view.toPlainText())
        self.assertNotIn("Before.", view.toPlainText())
        for link in ("work:0", "step:0:0", "step:0:1"):
            view.anchorClicked.emit(QUrl(link))
        self.assertIn("Before.", view.toPlainText())
        self.assertIn("Old reasoning", view.toPlainText())

    def test_edited_tool_answer_remains_visible_and_keeps_prior_thoughts(self):
        self.send()
        self.w._thinking_delta("Earlier thought")
        self.asks(call("calculate", {"expression": "6*7"}), text="Earlier update")
        self.answers()
        self.w._apply_edit(self.w.current_chat["id"], 1, "Edited")
        self.assertIn("Edited", self.w.transcript.toPlainText())
        for link in ("work:1", "step:1:0"):
            self.w.transcript.anchorClicked.emit(QUrl(link))
        self.assertIn("Earlier thought", self.w.transcript.toPlainText())
        self.assertNotIn("Earlier update", self.w.transcript.toPlainText())

    def test_the_next_message_replays_the_tool_use_only_while_tools_are_on(self):
        self.send()
        self.asks(call("calculate", {"expression": "6*7"}, "k1"))
        self.answers("42.")
        self.send("and again")
        self.assertEqual([m["role"] for m in self.sent()[0]], ["user", "assistant", "tool", "assistant", "user"])
        self.answers()
        self.switch("calculate", *WORKSPACE)
        self.send("plain")
        self.assertNotIn("tool", [m["role"] for m in self.sent()[0]])
        self.assertFalse(any("tool_calls" in m or "tools" in m for m in self.sent()[0]))

    def test_a_copy_of_a_chat_gets_its_own_files_and_deleting_keeps_them(self):
        w = self.w
        self.create(); w.approval_prompt.approve_button.click(); self.answers()
        original, folder = w.current_chat, self.folder
        w._duplicate_chat(original["id"])
        copy = w.chats[0]
        copied = w.workspace_dir / copy["workspace"]
        self.assertNotEqual(copied, folder)
        self.assertEqual((copied / "notes.md").read_text(), "# Notes\n")
        w._branch_chat(1)
        branched = w.workspace_dir / w.current_chat["workspace"]
        self.assertNotIn(branched, (folder, copied))
        self.assertEqual((branched / "notes.md").read_text(), "# Notes\n")
        (branched / "notes.md").write_text("changed")
        self.assertEqual((folder / "notes.md").read_text(), "# Notes\n")
        w.current_chat = original; w._display_chat()
        w._delete_chat(original["id"])
        self.assertTrue(w.chat_delete_prompt.isVisible()); self.assertIn(original, w.chats)        # it asks first
        w.chat_delete_prompt.keep_button.click()
        self.assertNotIn(original, w.chats)
        self.assertEqual((folder / "notes.md").read_text(), "# Notes\n")

    def test_a_temporary_chat_still_asks_and_says_the_file_stays(self):
        w = self.w
        w._new_chat(temporary=True)
        self.switch("create_file")
        self.create()
        self.assertIn("files stay on disk", w.approval_prompt.note.text())
        w.approval_prompt.approve_button.click(); self.answers()
        self.assertTrue((self.folder / "notes.md").exists())


class ApprovalChoiceTests(Case):
    def setUp(self):
        super().setUp()
        self.switch(*WORKSPACE, "create_folder", "rename_file", "search_files")

    def pick(self, always):
        self.w.agent_tools.approval.setCurrentIndex(int(always))

    def test_asking_is_the_default_and_covers_folders_and_renames(self):
        w = self.w
        self.assertEqual(w.agent_tools.approval.currentText(), "Always ask for approval")
        self.send()
        self.asks(call("create_folder", {"path": "site/images"}))
        self.assertTrue(w.approval_prompt.isVisible())
        self.assertIn("site/images", w.approval_prompt.summary.text())
        self.assertFalse((self.folder / "site").exists())
        w.approval_prompt.approve_button.click(); self.wait_for_tools()
        self.assertTrue((self.folder / "site" / "images").is_dir())
        (self.folder / "a.txt").write_text("hi")
        self.asks(call("rename_file", {"path": "a.txt", "new_path": "site/b.txt"}))
        self.assertIn("To:   site/b.txt", w.approval_prompt.preview.toPlainText())
        w.approval_prompt.decline_button.click(); self.wait_for_tools()
        self.assertTrue((self.folder / "a.txt").exists())
        self.assertEqual(self.reply["tools"][-1]["label"], "Declined: rename a.txt to site/b.txt")
        self.asks(call("rename_file", {"path": "a.txt", "new_path": "site/b.txt"}))
        w.approval_prompt.approve_button.click(); self.wait_for_tools()
        self.assertEqual((self.folder / "site" / "b.txt").read_text(), "hi")
        self.asks(call("search_files", {"query": "HI"}))
        self.assertIn("site/b.txt:1: hi", self.sent()[0][-1]["content"])
        self.answers()

    def test_always_approve_writes_without_a_popup(self):
        w = self.w
        self.pick(True)
        self.assertIn("without asking", w.agent_tools.approval_note.text())
        self.send()
        self.asks(call("create_file", {"path": "a.txt", "content": "one"}), call("edit_file", {"path": "a.txt", "old_text": "one", "new_text": "two"}),
                  call("rename_file", {"path": "a.txt", "new_path": "b.txt"}))
        self.assertFalse(w.approval_prompt.isVisible())
        self.assertEqual((self.folder / "b.txt").read_text(), "two")
        self.assertEqual([r["status"] for r in self.reply["tools"]], ["ok"] * 3)
        self.assertEqual(self.generate.call_count, 2)
        self.answers()

    def test_the_choice_belongs_to_its_chat_and_is_forgotten_on_restart(self):
        w = self.w
        self.pick(True)
        self.send(); self.answers()
        first = w.current_chat
        w._new_chat()
        self.assertEqual(w.agent_tools.approval.currentIndex(), 0)
        w.current_chat = first; w._display_chat()
        self.assertEqual(w.agent_tools.approval.currentIndex(), 1)
        w.close()
        again = self.window()
        again.current_chat = next(c for c in again.chats if c["id"] == first["id"]); again._display_chat()
        self.assertEqual(again.agent_tools.approval.currentIndex(), 0)

    def test_going_back_to_asking_applies_at_once_but_trusting_waits_for_the_next_message(self):
        w = self.w
        self.pick(True)
        self.send()
        self.pick(False)
        self.asks(call("create_file", {"path": "a.txt", "content": "x"}))
        self.assertTrue(w.approval_prompt.isVisible())
        w.approval_prompt.stop_button.click()
        self.send("again")
        self.pick(True)
        self.asks(call("create_file", {"path": "b.txt", "content": "x"}))
        self.assertTrue(w.approval_prompt.isVisible())
        w.approval_prompt.stop_button.click()


class LimitTests(Case):
    def test_the_slider_sets_the_limit_and_it_is_remembered(self):
        w = self.w
        self.switch("calculate")
        self.assertEqual((w.agent_tools.limit_spin.minimum(), w.agent_tools.limit_spin.maximum(), w.agent_tools.limit), (1, 64, 20))
        w.agent_tools.limit_slider.setValue(0)
        self.assertEqual(w.agent_tools.limit, 1)
        w.agent_tools.limit_slider.setValue(w.agent_tools.limit_slider.maximum())
        self.assertEqual(w.agent_tools.limit, 64)
        self.send()
        self.asks(*[call("calculate", {"expression": str(n)}) for n in range(66)])
        self.assertEqual([r["status"] for r in self.reply["tools"]], ["ok"] * 64 + ["error"] * 2)
        self.assertEqual(self.sent()[1]["tool_choice"], "none")
        self.answers()
        w.agent_tools.limit_spin.setValue(3)
        w.close()
        self.assertEqual(self.window().agent_tools.limit, 3)


class NamingTests(Case):
    def setUp(self):
        super().setUp()
        self.switch("rename_chat", "create_file")

    def rename(self, title):
        return call("rename_chat", {"title": title})

    def test_an_unnamed_chat_is_asked_for_a_name_and_the_folder_follows(self):
        w = self.w
        w.agent_tools.approval.setCurrentIndex(1)
        self.send("help me plan a trip to Kyoto")
        folder = self.folder
        self.asks(call("create_file", {"path": "plan.md", "content": "x"}))
        self.assertTrue((folder / "plan.md").exists())
        first = self.generate.call_args_list[0].args[1][-1]["content"]
        self.assertTrue(first.startswith("[Instruction from the app]") and first.endswith("help me plan a trip to Kyoto"))
        self.asks(self.rename('"Kyoto trip plan"'))
        chat = w.current_chat
        self.assertEqual(chat["title"], "Kyoto trip plan")
        self.assertEqual(chat["workspace"], "kyoto-trip-plan-" + chat["id"][:8])
        self.assertEqual((self.folder / "plan.md").read_text(), "x")
        self.assertFalse(folder.exists())
        self.assertIn(chat["workspace"], w.agent_tools.folder_name())
        self.assertEqual(w.chat_list.item(0).text(), "Kyoto trip plan")
        self.assertEqual(self.sent()[0][0]["content"], "help me plan a trip to Kyoto", "the note goes once the chat is named")
        self.assertEqual(self.reply["content"], "")
        self.assertEqual(chat["messages"][0]["content"], "help me plan a trip to Kyoto", "the note is never saved")
        self.answers()
        self.send("thanks")
        self.assertEqual(self.sent()[0][-1]["content"], "thanks")

    def test_no_instruction_for_a_chat_someone_named_or_with_the_tool_off(self):
        w = self.w
        self.send("one"); self.answers()
        w._apply_rename(w.current_chat["id"], "My own name")
        self.send("two")
        self.assertEqual(self.sent()[0][-1]["content"], "two")
        self.asks(self.rename("Because I asked"))
        self.assertEqual(w.current_chat["title"], "Because I asked")
        self.answers()
        w._new_chat()
        self.send("three")
        self.assertEqual(self.sent()[0][-1]["content"], "three", "switches are per chat, so this new one has none on")

    def test_naming_does_not_use_up_the_limit(self):
        w = self.w
        w.agent_tools.limit_spin.setValue(1)
        self.send("make a file")
        self.asks(self.rename("A file"))
        self.assertEqual(self.sent()[1]["tool_choice"], "auto")
        self.asks(call("create_file", {"path": "a.txt", "content": "x"}))
        w.approval_prompt.approve_button.click(); self.wait_for_tools()
        self.assertTrue((self.folder / "a.txt").exists())
        self.assertEqual(self.sent()[1]["tool_choice"], "none")
        self.asks(self.rename("Another"))
        self.assertEqual(w.current_chat["title"], "A file")

    def test_renaming_by_hand_moves_the_folder_and_keeps_the_id(self):
        w = self.w
        w.agent_tools.approval.setCurrentIndex(1)
        self.send("first words"); self.asks(call("create_file", {"path": "a.txt", "content": "x"})); self.answers()
        chat = w.current_chat
        w._apply_rename(chat["id"], "Renamed: by hand?")
        self.assertEqual(chat["workspace"], "renamed-by-hand-" + chat["id"][:8])
        self.assertEqual((self.folder / "a.txt").read_text(), "x")
        (w.workspace_dir / ("taken-" + chat["id"][:8])).mkdir()
        w._apply_rename(chat["id"], "Taken")
        self.assertEqual((chat["title"], chat["workspace"]), ("Taken", "renamed-by-hand-" + chat["id"][:8]))
        self.assertIn("kept its old name", w.statusBar().currentMessage())
        with patch.object(w, "_save_chats", return_value=False):
            w._apply_rename(chat["id"], "Unsaved")
        self.assertEqual((chat["title"], chat["workspace"]), ("Taken", "renamed-by-hand-" + chat["id"][:8]))
        self.assertTrue((self.folder / "a.txt").exists())

    def test_a_temporary_chat_can_be_named_and_keeps_the_name_when_saved(self):
        w = self.w
        w._new_chat(temporary=True)
        self.switch("rename_chat")
        self.send("hello there"); self.asks(self.rename("Greetings")); self.answers()
        w._save_temporary_chat()
        self.assertEqual(w.chats[0]["title"], "Greetings")


class ServerTests(WindowCase):
    """The whole way through: a server that streams tool calls in pieces, the real backend and the real window."""
    use_fakes = True

    def test_a_reply_uses_tools_and_finishes(self):
        log = Path(self.temp.name) / "requests.jsonl"
        script = [{"text": "Working.", "calls": [("calculate", {"expression": "17*23"}), ("create_file", {"path": "out/answer.txt", "content": "391\n" * 40})]},
                  {"text": "Saved it."}]
        with patch.dict(os.environ, {"FAKE_TOOL_SCRIPT": json.dumps(script), "FAKE_REQUEST_LOG": str(log)}):
            w = self.window()
            w._load_model(self.gguf[0]["path"])
            self.idle(w)
            for name in ("calculate", "create_file"): w.agent_tools.switches[name].click()
            w.composer.setPlainText("go"); w._send_chat()
            self.assertTrue(pump(self.app, lambda: w.approval_prompt.isVisible(), 20))
            w.approval_prompt.approve_button.click()
            self.idle(w)
        reply = w.current_chat["messages"][-1]
        self.assertEqual(reply["content"], "Working.\n\nSaved it.")
        self.assertEqual([r["status"] for r in reply["tools"]], ["ok", "ok"])
        self.assertIn("391", reply["tools"][0]["result"])
        self.assertEqual((w.workspace_dir / w.current_chat["workspace"] / "out" / "answer.txt").read_text(), "391\n" * 40)
        first, second = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual(first["tool_choice"], "auto")
        self.assertEqual({t["function"]["name"] for t in first["tools"]}, {"calculate", "create_file"})
        self.assertEqual([m["role"] for m in second["messages"][-5:]], ["user", "assistant", "tool", "assistant", "tool"])
        self.assertEqual(second["messages"][-4]["content"], "Working.")

    def test_a_server_error_part_way_fails_the_reply(self):
        script = [{"calls": [("calculate", '{"expression"')], "error": "Failed to parse tool call arguments"}]
        with patch.dict(os.environ, {"FAKE_TOOL_SCRIPT": json.dumps(script)}):
            w = self.window()
            w._load_model(self.gguf[0]["path"])
            self.idle(w)
            w.agent_tools.switches["calculate"].click()
            w.composer.setPlainText("go"); w._send_chat()
            self.idle(w)
        reply = w.current_chat["messages"][-1]
        self.assertEqual(reply["status"], "failed")
        self.assertIn("Failed to parse", reply["note"])


if __name__ == "__main__":
    unittest.main()
