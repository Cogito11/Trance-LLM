"""Tools in the window: the switches, the approval popup, the back-and-forth with the model, and what happens to the files."""
import json
import os
from pathlib import Path
import sys
import unittest
import threading
from unittest.mock import patch

from PySide6.QtCore import QPoint, Qt, QUrl
from PySide6.QtWidgets import QMenu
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


class ToolProfileTests(WindowCase):
    def profile_menu(self, panel, *path):
        shown = []
        def choose(menu, *_):
            for label in path:
                action = next(a for a in menu.actions() if a.text() == label and a.isEnabled())
                menu = action.menu()
                if menu is None: return action
            shown.extend(a.text() for a in menu.actions() if not a.isSeparator())
        with patch("gui.tool_panel.QMenu", type("Menu", (QMenu,), {"exec": choose})):
            panel.profile_button.click()
        return shown

    def test_only_defaults_at_start_and_cannot_be_replaced(self):
        panel = self.window().agent_tools
        panel.set_model_support("")
        self.assertEqual(panel.profile_button.label(), "Use Defaults")
        self.assertEqual(self.profile_menu(panel), ["Use Defaults", "Save current selection…"])
        panel.configure(set(), set(panel.switches))
        self.assertTrue(panel.profile_button.isVisibleTo(panel))
        self.profile_menu(panel, "Save current selection…")
        prompt = panel.window().profile_prompt
        self.assertTrue(prompt.isVisible())
        self.assertFalse(prompt.isWindow())
        self.assertIsNone(self.app.activeModalWidget())
        prompt.input.setText(" use DEFAULTS ")
        self.assertTrue(prompt.error.isVisible())
        self.assertFalse(prompt.submit.isEnabled())
        QTest.keyClick(prompt.input, Qt.Key.Key_Escape)
        self.assertTrue(prompt.isHidden())
        self.assertFalse(panel.profiles)

    def test_saving_defaults_takes_a_snapshot_without_overriding_the_chat(self):
        panel = self.window(preferences={"default_tools": ["calculate"]}).agent_tools
        panel.set_model_support("")
        self.profile_menu(panel, "Save current selection…")
        prompt = panel.window().profile_prompt
        prompt.input.setText("Original")
        QTest.keyClick(prompt.input, Qt.Key.Key_Return)
        panel.configure({"read_file"}, set())
        self.assertEqual(panel.enabled_keys, {"read_file"})
        self.profile_menu(panel, "Original")
        self.assertEqual(panel.enabled_keys, {"calculate"})
        self.profile_menu(panel, "Use Defaults")
        self.assertEqual(panel.enabled_keys, {"read_file"})

    def test_menu_applies_only_visible_tools_to_this_chat(self):
        profiles = {"Coding": ["read_file", "edit_file"], "No tools": []}
        w = self.window(preferences={"default_tools": ["calculate"], "hidden_tools": ["edit_file"], "tool_profiles": profiles})
        panel = w.agent_tools
        panel.select_chat("A")
        panel.set_model_support("")
        panel.approval.setCurrentIndex(1)
        self.profile_menu(panel, "Coding")
        self.assertEqual(panel.enabled_keys, {"read_file"})
        self.assertEqual(panel.approval.currentIndex(), 1)
        self.assertEqual(panel.configured("B"), {"calculate"})
        self.profile_menu(panel, "No tools")
        self.assertFalse(panel.enabled_keys)
        self.assertEqual(panel.profile_button.label(), "No tools")
        self.profile_menu(panel, "Use Defaults")
        self.assertEqual(panel.enabled_keys, {"calculate"})
        panel.set_model_support("Unsupported model")
        self.assertFalse(panel.profile_button.isEnabled())
        panel.apply_profile("Coding")
        self.assertEqual(panel.configured("A"), {"calculate"})

    def test_save_overwrite_rename_and_delete_persist(self):
        w = self.window()
        panel = w.agent_tools
        panel.set_model_support("")
        panel.switches["create_document"].click()
        prompt = w.profile_prompt
        self.profile_menu(panel, "Save current selection…")
        prompt.input.setText(" Writing ")
        prompt.submit.click()
        self.assertEqual(panel.profiles, {"Writing": ["create_document"]})
        panel.clear()
        self.profile_menu(panel, "Save current selection…")
        prompt.input.setText("writing")
        QTest.keyClick(prompt.input, Qt.Key.Key_Return)
        self.assertTrue(prompt.confirm.isVisible())
        self.assertEqual(prompt.confirm.text(), "Overwrite")
        prompt.cancel.click()
        self.assertEqual(panel.profiles, {"Writing": ["create_document"]})
        self.profile_menu(panel, "Overwrite profile", "Writing")
        prompt.confirm.click()
        self.assertEqual(panel.profiles, {"Writing": []})
        self.profile_menu(panel, "Rename profile", "Writing")
        self.assertEqual(prompt.input.selectedText(), "Writing")
        prompt.input.setText("Quiet")
        prompt.submit.click()
        self.assertEqual(panel.profile_button.label(), "Quiet")
        w.close()
        panel = self.window().agent_tools
        panel.set_model_support("")
        self.assertEqual(panel.profiles, {"Quiet": []})
        panel.switches["calculate"].click()
        self.profile_menu(panel, "Quiet")
        self.assertFalse(panel.enabled_keys)
        prompt = panel.window().profile_prompt
        self.profile_menu(panel, "Delete profile", "Quiet")
        self.assertTrue(prompt.confirm.isVisible())
        self.assertEqual(prompt.confirm.text(), "Delete")
        self.app.processEvents()
        QTest.keyClick(prompt.cancel, Qt.Key.Key_Tab)
        self.assertTrue(prompt.confirm.hasFocus())
        QTest.keyClick(prompt.confirm, Qt.Key.Key_Tab)
        self.assertTrue(prompt.cancel.hasFocus())
        QTest.mouseClick(prompt, Qt.MouseButton.LeftButton, pos=QPoint(5, 5))
        self.assertTrue(prompt.isHidden())
        self.assertIn("Quiet", panel.profiles)
        self.profile_menu(panel, "Delete profile", "Quiet")
        prompt.confirm.click()
        self.assertFalse(json.loads((self.state / "settings.json").read_text())["tool_profiles"])
        self.assertFalse(panel.enabled_keys)
        self.assertEqual(self.profile_menu(panel), ["Use Defaults", "Save current selection…"])

    def test_identical_selections_retain_the_chosen_name_in_each_chat(self):
        panel = self.window(preferences={"tool_profiles": {"A": ["calculate"], "B": ["calculate"]}}).agent_tools
        panel.set_model_support("")
        panel.select_chat("one")
        panel.apply_profile("A")
        panel.select_chat("two")
        panel.apply_profile("B")
        self.assertEqual(panel.profile_button.label(), "B")
        prompt = panel.window().profile_prompt
        self.profile_menu(panel, "Rename profile", "B")
        prompt.input.setText("a")
        self.assertTrue(prompt.error.isVisible())
        self.assertFalse(prompt.submit.isEnabled())
        prompt.cancel.click()
        panel.select_chat("one")
        self.assertEqual(panel.profile_button.label(), "A")
        self.profile_menu(panel, "Delete profile", "A")
        prompt.confirm.click()
        self.assertEqual(panel.enabled_keys, {"calculate"})

    def test_custom_profile_never_grants_terminal_without_confirmation(self):
        from gui.tool_panel import ToolSwitches
        panel = ToolSwitches()
        panel.select_chat("A")
        panel.set_profiles({"Commands": ["terminal_command", "calculate", "unknown", None], "Use defaults": [], "bad": 3})
        self.assertEqual(list(panel.profiles), ["Commands"])
        pending = []
        panel.confirm_terminal.connect(lambda _, accept: pending.append(accept))
        panel.apply_profile("Commands")
        self.assertEqual(panel.enabled_keys, {"calculate"})
        panel.select_chat("B")
        pending.pop()()
        self.assertFalse(panel.enabled_keys)
        panel.apply_profile("Commands")
        pending.pop()()
        self.assertEqual(panel.enabled_keys, {"calculate", "terminal_command"})
        panel.deleteLater()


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
        self.assertTrue(w.clocks.alert.isVisible())
        self.assertEqual(w.clocks.alert.message.text(), "Tea")
        w.clocks.alert.done.click()
        self.assertNotIn(1, items)
        self.assertTrue(w.clocks.alert.isHidden())
        w.clocks.dismiss()
        w.close()
        self.assertFalse(items)
        self.assertFalse(w.clocks.tick.isActive())

    def test_simultaneous_reminders_snooze_and_dismiss_without_sending_a_turn(self):
        w = self.w
        self.switch("set_timer", "set_alarm")
        self.send()
        self.asks(call("set_timer", {"seconds": 60, "label": "Tea"}),
                  call("set_alarm", {"at": "tomorrow 08:00", "label": "Morning walk"}))
        self.answers()
        calls = self.generate.call_count
        w._new_chat()
        w.composer.setPlainText("draft")
        clocks = w.clocks
        alert = clocks.alert
        with patch("gui.timer_panel.QApplication.beep") as beep, patch("gui.time_tools.time.time", return_value=2000):
            clocks.items[1].deadline = 1999
            clocks.items[2].deadline = 1998
            clocks._update()
            self.assertTrue(alert.isVisible())
            self.assertIn("ALARM", alert.heading.text())
            self.assertEqual(alert.message.text(), "Morning walk")
            self.assertFalse(clocks.tick.isActive())
            alert.snooze.click()
            self.assertEqual(clocks.items[2].deadline, 2300)
            self.assertTrue(clocks.tick.isActive())
            self.assertEqual(alert.message.text(), "Tea")
            alert.done.click()
            self.assertTrue(alert.isHidden())
            clocks.items[2].deadline = 2000
            clocks._update()
            self.assertEqual(alert.current_id, 2)
            self.assertEqual(beep.call_count, 3)
            clocks.remove_chat(clocks.items[2].chat_id)
            self.assertTrue(alert.isHidden())
        self.assertFalse(clocks.items)
        self.assertEqual(self.generate.call_count, calls)
        self.assertEqual(w.composer.toPlainText(), "draft")

    def test_reminder_waits_for_an_open_dialog_then_stays_until_acknowledged(self):
        from gui.modal import ModalOverlay
        w = self.w
        dialog = ModalOverlay(w)
        dialog.open()
        clocks = w.clocks
        clocks.apply(time_tools.request("set_timer", {"seconds": 60}), w.current_chat)
        clocks.items[1].deadline = 0
        with patch("gui.timer_panel.QApplication.beep") as beep:
            clocks._update()
            self.assertTrue(clocks.alert.isHidden())
            self.assertTrue(clocks.tick.isActive())
            dialog.dismiss()
            clocks._update()
            clocks.alert.dismiss()
            self.assertTrue(clocks.alert.isVisible())
            self.assertFalse(clocks.tick.isActive())
            beep.assert_called_once()
        w.close()
        self.assertTrue(clocks.alert.isHidden())

    def test_task_requires_consent_and_preserves_another_chats_draft(self):
        w = self.w
        self.switch("schedule_task", "calculate", "create_file")
        self.send()
        source = w.current_chat
        request = call("schedule_task", {"seconds": 60, "prompt": "Review the plan"})
        self.asks(request)
        w.question_prompt.decline.click()
        self.assertFalse(w.clocks.items)
        self.asks(request)
        self.assertTrue(w.question_prompt.custom.isHidden())
        summary = w.question_prompt.accessibleName()
        for text in ("Review the plan", "1 minute after approval", "Calculator", "No web access"):
            self.assertIn(text, summary)
        self.assertNotIn("Create files", summary)
        w.question_prompt.submit.click()
        item = next(iter(w.clocks.items.values()))
        self.assertEqual(item.tools, {"calculate"})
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
        self.assertTrue(w.clocks.result.isVisible())
        w.clocks.result.click()
        self.assertIs(w.current_chat, source)
        self.assertFalse(w.clocks.unread)

    def test_disabled_task_does_not_run(self):
        w = self.w
        self.switch("schedule_task")
        self.send()
        self.asks(call("schedule_task", {"seconds": 60, "prompt": "Check back"}))
        w.question_prompt.submit.click()
        self.answers()
        self.switch("schedule_task")
        self.assertFalse(w.clocks.tick.isActive())
        self.assertIn("cancelled", next(iter(w.clocks.items.values())).notice)

    def test_close_saves_future_tasks_and_stops_the_session_clock(self):
        w = self.w
        self.switch("schedule_task")
        self.send()
        self.asks(call("schedule_task", {"seconds": 120, "prompt": "Follow up later"}))
        w.question_prompt.submit.click()
        self.answers()
        self.assertTrue(w.clocks.tick.isActive())
        w.close()
        self.assertFalse(w.clocks.tick.isActive())
        self.assertFalse(w.clocks.items)
        other = self.window()
        self.assertEqual(len(other.clocks.items), 1)
        self.assertTrue(other.clocks.tick.isActive())
        self.assertIn("Follow up later", other.transcript.toPlainText())
        self.assertIn("schedule_task", other.agent_tools.enabled_keys)

    def test_times_in_the_transcript(self):
        view = self.w.transcript
        self.assertEqual(view._duration(59.9), " for 1 minute")
        self.assertEqual(view._duration(3610), " for 1 hour 10 seconds")
        view.render([dict(role="assistant", status="complete", thinking="...", thinking_seconds=122, content="Done")])
        self.assertIn("Thought for 2 minutes 2 seconds", view.toPlainText())


class ChatToolTests(Case):
    def test_list_models_disambiguates_names_and_omits_speech_and_file_paths(self):
        w = self.w
        current, other = self.gguf
        w.models = [current, dict(other, title=current["title"], size_label="4B"),
                    dict(other, title="Whisper", architecture="whisper"),
                    dict(other, title="Qwen3-TTS"), *self.trance]
        self.switch("list_models", "consult_model", "create_chat", "send_message")
        self.send()
        self.assertNotIn(current["title"], json.dumps(self.sent()[1]["tools"]))
        self.asks(call("list_models", {}))
        result = self.sent()[0][-1]["content"]
        self.assertNotIn(self.temp.name, result)
        rows = json.loads(result)["models"]
        self.assertEqual(len(rows), 4)
        self.assertEqual(len({r["model_id"] for r in rows}), 4)
        self.assertTrue(rows[0]["loaded"])
        self.assertFalse(rows[1]["loaded"])
        self.assertEqual(rows[1]["parameters"], "4B")
        self.assertEqual(rows[0]["max_context"], 4096)
        self.assertGreater(rows[0]["estimated_memory_mib"], 0)
        self.assertIn("text", rows[0]["capabilities"])
        self.asks(call("consult_model", {"model":current["title"], "prompt":"Review"}))
        self.assertEqual(self.reply["tools"][-1]["status"], "error")
        w.models.reverse()
        self.asks(call("consult_model", {"model":rows[1]["model_id"], "prompt":"Review", "role":"Editor"}))
        self.assertIn("Editor", w.question_prompt.accessibleName())
        w.question_prompt.submit.click()
        self.assertEqual(self.generate.call_args.args[0], other["path"])
        self.answers("Check grammar")
        self.answers()

    def test_list_models_paginates_and_rejects_invalid_offsets(self):
        w = self.w
        self.switch("list_models")
        w.models = [dict(self.gguf[0], path=f"/test/{i}.gguf", title=f"Model {i}") for i in range(13)]
        self.send()
        self.asks(call("list_models", {}))
        page = json.loads(self.sent()[0][-1]["content"])
        self.assertEqual(len(page["models"]), 10)
        self.assertEqual(page["next_offset"], 10)
        self.asks(call("list_models", {"offset":page["next_offset"]}))
        page = json.loads(self.sent()[0][-1]["content"])
        self.assertEqual([m["name"] for m in page["models"]], ["Model 10", "Model 11", "Model 12"])
        self.assertIsNone(page["next_offset"])
        self.asks(call("list_models", {"offset":-1}))
        self.assertEqual(self.reply["tools"][-1]["status"], "error")
        self.answers()

    def test_stop_during_consultation_ends_caller_and_discards_partial_review(self):
        w = self.w
        self.switch("consult_model")
        self.send()
        self.asks(call("consult_model", {"prompt":"Check this"}))
        w._delta("Unfinished review")
        with patch.object(w.engine, "cancel") as cancel:
            w._stop()
            cancel.assert_called_once()
        w._finished({"reason":"cancelled"})
        self.assertEqual(self.reply["status"], "cancelled")
        self.assertNotIn("Unfinished review", str(self.reply))
        self.assertNotIn("Command stopped", str(self.reply))
        self.assertIsNone(w.flow.chats.active)
        self.assertFalse(w._busy)

    def test_current_model_is_automatic_isolated_and_limited_per_turn(self):
        w = self.w
        w.models = [self.gguf[0]]
        self.switch("consult_model")
        self.send("Original context")
        for i in range(3):
            self.asks(call("consult_model", {"role":"Editor", "prompt":"Check grammar"}))
            self.assertFalse(w.question_prompt.isVisible())
            self.assertEqual(self.generate.call_args.args[0], self.gguf[0]["path"])
            prompt, settings = self.sent()
            self.assertEqual(prompt, [{"role":"user", "content":"Role: Editor\n\nCheck grammar"}])
            self.assertNotIn("tools", settings)
            self.assertEqual(w.flow.session.calls, i + 1)
            self.answers("Review result")
            self.assertEqual(self.sent()[0][-1]["content"], "Review result")
        self.asks(call("consult_model", {"prompt":"Fourth"}))
        self.assertIn("limit reached", self.sent()[0][-1]["content"])
        self.assertEqual(len(w.chats), 1)
        self.answers()
        self.send("Next turn")
        self.asks(call("consult_model", {"prompt":"New review"}))
        self.assertIsNotNone(w.flow.chats.active)
        self.answers("Feedback")
        self.answers()

    def test_consultation_counts_towards_general_limit_and_cannot_run_nested_calls(self):
        w = self.w
        self.switch("consult_model", "calculate")
        w.agent_tools.limit_spin.setValue(1)
        self.send()
        self.asks(call("consult_model", {"prompt":"Check"}))
        self.asks(call("calculate", {"expression":"3+5"}), text="Review")
        self.assertEqual(len(self.reply["tools"]), 1)
        self.assertEqual(self.sent()[1]["tool_choice"], "none")
        self.assertEqual(self.sent()[0][-1]["content"], "Review")
        self.answers()


    def test_delegate_and_restore_caller_without_leaking_work_or_draft(self):
        w = self.w
        self.switch("consult_model")
        self.send("Review")
        source = w.current_chat
        self.asks(call("consult_model", {"prompt":"Check this claim", "model":"Llama Tiny"}))
        self.assertIn("Llama Tiny", w.question_prompt.accessibleName())
        w.question_prompt.submit.click()
        model, prompt, settings = self.generate.call_args.args
        self.assertEqual(model, self.gguf[1]["path"])
        self.assertEqual(prompt, [{"role":"user","content":"Check this claim"}])
        self.assertNotIn("tools", settings)
        w._new_chat()
        w.composer.setPlainText("keep me")
        self.load(self.gguf[1])
        w._thinking_delta("Internal review")
        self.answers("Independent verdict")
        model, prompt, settings = self.generate.call_args.args
        self.assertEqual(model, self.gguf[0]["path"])
        self.assertEqual(prompt[-1]["content"], "Independent verdict")
        self.assertNotIn("Internal review", str(source["messages"]))
        self.assertEqual(len(w.chats), 1)
        self.load(self.gguf[0])
        self.answers("Final")
        self.assertEqual(source["messages"][-1]["content"], "Final")
        self.assertEqual(w.composer.toPlainText(), "keep me")

    def test_create_list_send_and_read(self):
        w = self.w
        self.switch("list_chats", "create_chat", "send_message", "get_response")
        self.send()
        self.asks(call("create_chat", {"prompt":"Start a list", "title":"Groceries", "return_response":False,
                                        "model":"Llama Tiny"}))
        w.question_prompt.submit.click()
        self.answers("Eggs")
        self.assertEqual(self.generate.call_args.args[0], self.gguf[0]["path"])
        self.assertNotIn("Eggs", self.sent()[0][-1]["content"])
        chat = w.chats[0]
        key = chat["id"]
        self.assertEqual(chat["messages"][-1]["content"], "Eggs")
        request = chat["messages"][-1]["request_id"]
        self.asks(call("list_chats", {}))
        self.assertIn(key, self.sent()[0][-1]["content"])
        self.assertNotIn("Eggs", self.sent()[0][-1]["content"])
        self.asks(call("send_message", {"chat_id":key, "prompt":"Add milk"}))
        w.question_prompt.submit.click()
        self.assertEqual([m["content"] for m in self.sent()[0]], ["Start a list","Eggs","Add milk"])
        self.answers("Eggs and milk")
        self.assertIn("Eggs and milk", self.sent()[0][-1]["content"])
        self.asks(call("get_response", {"chat_id":key, "request_id":request}))
        self.assertEqual(self.sent()[0][-1]["content"], "Eggs")
        self.answers()

    def test_chat_response_can_continue_past_the_output_limit(self):
        w = self.w
        self.switch("create_chat", "get_response")
        self.send()
        self.asks(call("create_chat", {"prompt":"Write a long answer", "return_response":False}))
        w.question_prompt.submit.click()
        self.answers("x" * agent_tools.RESULT_CHARS + "tail")
        key = w.chats[0]["id"]
        self.asks(call("get_response", {"chat_id":key}))
        self.assertIn(f"offset={agent_tools.RESULT_CHARS}", self.sent()[0][-1]["content"])
        self.asks(call("get_response", {"chat_id":key, "offset":agent_tools.RESULT_CHARS}))
        self.assertEqual(self.sent()[0][-1]["content"], "tail")
        self.answers()

    def test_decline_and_failed_child_do_not_create_chats(self):
        w = self.w
        self.switch("create_chat")
        self.send()
        self.asks(call("create_chat", {"prompt":"Private"}))
        w.question_prompt.decline.click()
        self.assertEqual(len(w.chats), 1)
        self.asks(call("create_chat", {"prompt":"Try again"}))
        w.question_prompt.submit.click()
        w._failed("Load failed")
        self.assertEqual(self.reply["tools"][-1]["status"], "error")
        self.assertEqual(len(w.chats), 1)
        self.answers()


class TaskTests(Case):
    def test_virtual_message_controls_and_recurrence(self):
        w = self.w
        self.switch("schedule_task")
        self.send()
        self.asks(call("schedule_task", {"at":"tomorrow 08:00", "repeat":"daily", "prompt":"First prompt"}))
        self.assertIn("Daily", w.question_prompt.accessibleName())
        w.question_prompt.submit.click()
        self.answers()
        view, panel = w.transcript, w.clocks
        self.assertEqual(len(w.current_chat["messages"]), 2)
        self.assertIn("First prompt", view.toPlainText())
        self.assertEqual(view._footers[-1][0], -2)
        view._activate(-2, "copy")
        self.assertEqual(self.app.clipboard().text(), "First prompt")
        view._activate(-2, "edit")
        self.assertTrue(panel.editor.isVisible())
        panel.editor.prompt.setPlainText("Revised task")
        panel.editor.save.click()
        self.assertIn("Revised task", view.toPlainText())
        panel.open()
        panel.adjust.click()
        self.assertTrue(panel.items[1].paused)
        panel.adjust.click()
        first = panel.items[1].deadline
        panel.skip.click()
        self.assertGreater(panel.items[1].deadline, first)
        panel.dismiss()
        panel.items[1].deadline = 1000
        panel._update()
        self.assertIn("Revised task", self.sent()[0][-1]["content"])
        self.assertGreater(panel.items[1].seconds(), 0)
        self.answers()
        self.assertIn("Complete", panel.items[1].last_run)
        view._activate(-2, "delete")
        view._activate(-2, "delete")
        self.assertFalse(panel.items)
        self.assertFalse(view.task_messages)
        self.assertEqual(len(w.current_chat["messages"]), 4)

    def test_missed_runs_skipped_on_restart(self):
        from datetime import datetime, timedelta
        w = self.w
        self.switch("schedule_task")
        self.send()
        self.asks(call("schedule_task", {"at":"tomorrow 08:00", "repeat":"custom", "days":["Mon","Fri"], "prompt":"Check in"}),
                  call("schedule_task", {"seconds":60, "prompt":"One time"}))
        w.question_prompt.submit.click()
        self.wait_for_tools()
        w.question_prompt.submit.click()
        self.answers()
        w.close()
        now = datetime.now()+timedelta(days=14)
        with patch("gui.time_tools.time.time", return_value=now.timestamp()):
            other = self.window()
            self.assertEqual(len(other.clocks.items), 1)
            item = next(iter(other.clocks.items.values()))
            self.assertEqual(item.request.prompt, "Check in")
            self.assertGreater(item.seconds(), 0)
            when = datetime.fromtimestamp(item.deadline)
            self.assertIn(when.weekday(), (0,4))
            self.assertEqual(when.hour, 8)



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
        w.agent_tools.approval.setCurrentIndex(2)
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
        page.approval.setCurrentIndex(2)
        self.assertEqual(panel.approval.currentIndex(), 2)
        panel.approval.setCurrentIndex(0)
        page.limit_spin.setValue(25)
        self.assertEqual(panel.limit, 25)
        panel.limit_spin.setValue(26)
        self.assertEqual(page.limit_spin.value(), 26)
        self.assertFalse(panel.approval_mode(w.current_chat["id"]))
        w._new_chat()
        self.assertEqual(panel.approval_mode(w.current_chat["id"]), tool_session.ApprovalMode.ALWAYS)
        panel.reset_approval(w.current_chat["id"])
        self.assertFalse(panel.approval_mode(w.current_chat["id"]))
        w.close()
        again = self.window()
        controls = again.tools_page
        self.assertFalse(controls.protections["network"].isChecked())
        controls.restore_protections.click()
        self.assertTrue(all(s.isChecked() for s in controls.protections.values()))
        self.assertEqual((controls.timeout.value(), controls.output.value()), (42, 25000))
        self.assertEqual((controls.limit_spin.value(), controls.approval.currentIndex()), (26, 2))
        self.assertEqual(again.agent_tools.approval_mode(again.current_chat["id"]), tool_session.ApprovalMode.ALWAYS)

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
        self.assertFalse(w.agent_tools.approval_mode(w.current_chat["id"]))
        w.agent_tools.actions["tool_utilities"].none.click()
        self.assertTrue(time_tools.TOOLS.keys() <= w.agent_tools.enabled_keys)
        w.agent_tools.actions["tool_time"].none.click()
        w.agent_tools.actions["tool_chats"].none.click()
        self.assertEqual(w.agent_tools.enabled_keys, set(agent_tools.WORKSPACE) - {"read_file"})
        w.tools.actions.none.click()
        self.assertFalse(w.tools.enabled_keys)

    def test_universal_controls_precede_all_sections_and_fit_the_sidebar(self):
        w = self.w
        w.panel_tabs[1].click()
        self.app.processEvents()
        scroll = w.panel_stack.currentWidget()
        self.assertEqual(scroll.horizontalScrollBar().maximum(), 0)
        top = w.agent_tools
        controls = [top.limit_row, top.folder_button, top.approval_label, top.approval, top.approval_note]
        for above, below in zip(controls, controls[1:]):
            self.assertLess(above.geometry().bottom(), below.y())
        for section in [w.tools.section, *top.sections.values()]:
            self.assertGreater(section.mapTo(top, section.rect().topLeft()).y(), top.approval_note.geometry().bottom())
            self.assertLess(section.mapTo(top, section.rect().topRight()).x(), scroll.viewport().width())

    def test_approval_stays_above_collapsed_workspace_and_respects_hidden_tools(self):
        panel = self.w.agent_tools
        self.w.panel_tabs[1].click()
        panel.sections["tool_workspace"].set_expanded(False)
        for hidden in (set(), set(agent_tools.WORKSPACE), set()):
            panel.configure(set(), hidden)
            for widget in (panel.approval_label, panel.approval, panel.approval_note):
                self.assertEqual(widget.isVisibleTo(panel), not hidden)
        self.assertTrue(panel.folder_button.isVisibleTo(panel))

    def test_every_tool_starts_off_and_each_is_its_own_switch(self):
        w = self.w
        w.panel_tabs[1].click()
        self.assertEqual(set(w.agent_tools.switches), set(agent_tools.WORKSPACE) | set(agent_tools.UTILITIES) | set(time_tools.TOOLS) | set(agent_tools.CHATS))
        self.assertEqual(len(w.agent_tools.switches), 30)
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
        w.agent_tools.approval.setCurrentIndex(2)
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
        def slow(request, workspace, cancelled, *, on_output=None):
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

    def test_one_diff_and_one_write_for_an_edit_batch(self):
        self.send()
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / "test.txt"
        path.write_text("first\nuntouched\nlast")
        self.asks(call("edit_file", {"path":"test.txt", "edits":[
            {"old_text":"first", "new_text":"one"}, {"old_text":"last", "new_text":"two"}]}))
        prompt = self.w.approval_prompt
        self.assertIn("2 edits", prompt.title.text())
        diff = prompt.preview.toPlainText()
        self.assertIn("+one", diff)
        self.assertIn("+two", diff)
        self.assertEqual(path.read_text(), "first\nuntouched\nlast")
        prompt.approve_button.click()
        self.wait_for_tools()
        self.assertEqual(path.read_text(), "one\nuntouched\ntwo")
        self.assertEqual(self.w.flow.session.calls, 1)
        self.assertFalse(prompt.isVisible())
        self.answers()

    def test_definitions_track_revoked_access_between_calls(self):
        self.switch("count_text", "search")
        self.send()
        self.switch("read_file")
        self.asks(call("calculate", {"expression":"1+1"}))
        definitions = {d["function"]["name"]: d["function"] for d in self.sent()[1]["tools"]}
        self.assertNotIn("read_file", definitions)
        self.assertNotIn("path", definitions["count_text"]["parameters"]["properties"])
        self.switch("read_file")
        self.asks(call("search", {"text":"one two three", "query":"two"}))
        self.assertIn("read_file", [d["function"]["name"] for d in self.sent()[1]["tools"]])
        self.answers()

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
        self.assertNotIn("tool call", shown)
        self.assertNotIn("1 failed", shown)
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
        self.assertIn("Formatted", shown)
        self.assertIn("42", shown)
        self.assertNotIn('"expression"', shown)
        w.transcript.anchorClicked.emit(QUrl("toolview:1:1:raw"))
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


class AutoReviewTests(Case):
    def setUp(self):
        super().setUp()
        self.switch("create_file", "edit_file", "rename_file", "create_folder")
        self.w.agent_tools.approval.setCurrentIndex(1)
        self.create = call("create_file", {"path": "notes.md", "content": "hello"})

    def decide(self, decision="approve", reason="Fits the request."):
        self.answers(json.dumps(dict(decision=decision, reason=reason)))
        self.wait_for_tools()

    def test_modes_saved_default_and_old_boolean(self):
        w = self.w
        mode = tool_session.ApprovalMode
        self.assertEqual(mode.load({"auto_approve_files": True}), mode.ALWAYS)
        self.assertEqual(mode.load({"workspace_approval": "unknown", "auto_approve_files": True}), mode.ASK)
        self.assertEqual(w.agent_tools.approval.currentText(), "Auto Review")
        w.tools_page.approval.setCurrentIndex(1)
        w.agent_tools.approval.setCurrentIndex(0)
        w.close()
        again = self.window()
        self.assertEqual(again.agent_tools.approval.currentText(), "Auto Review")
        self.assertEqual(again.tools_page.approval.currentIndex(), 1)

    def test_approved_change_is_isolated_and_free_even_at_the_turn_limit(self):
        w = self.w
        w.agent_tools.limit_spin.setValue(1)
        self.send("Write hello in notes.md")
        self.asks(self.create, text="My private draft")
        self.assertFalse((self.folder / "notes.md").exists())
        prompt, settings = self.sent()
        self.assertEqual(len(prompt), 1)
        self.assertIn("Write hello in notes.md", prompt[0]["content"])
        self.assertNotIn("private draft", prompt[0]["content"])
        self.assertNotIn("tools", settings)
        self.assertFalse(settings["thinking"])
        self.assertEqual(self.generate.call_args.args[0], w.active_model)
        w._thinking_delta("private review reasoning")
        self.decide()
        self.assertEqual((self.folder / "notes.md").read_text(), "hello")
        self.assertEqual(w.flow.chats.consultations, 0)
        self.assertEqual(w.flow.session.calls, 1)
        self.assertEqual(self.sent()[1]["tool_choice"], "none")
        self.assertNotIn("Fits the request", str(self.sent()[0]))
        self.assertNotIn("private review reasoning", str(self.reply))
        record = self.reply["tools"][0]
        record["open"] = True
        detail = w.transcript._tool_html(1, 0, record)
        self.assertIn("Auto-approved", detail)
        self.assertIn("Auto Review", detail)
        self.assertIn("Fits the request", detail)
        self.answers()

    def test_rejected_change_is_blocked_and_retry_escalates(self):
        self.send("Make a folder only")
        self.asks(self.create, self.create)
        self.decide("reject", "Unrequested file.")
        self.assertFalse((self.folder / "notes.md").exists())
        self.assertEqual(self.reply["tools"][0]["status"], "declined")
        self.assertIn("already rejected", self.w.approval_prompt.summary.text())
        self.assertEqual(self.generate.call_count, 2)
        self.w.approval_prompt.decline_button.click()
        self.assertIn("Unrequested file", str(self.sent()[0]))
        self.answers()

    def test_ask_user_shows_original_change_and_can_be_approved(self):
        self.send()
        self.asks(self.create)
        self.decide("ask_user", "Is this the correct folder?")
        panel = self.w.approval_prompt
        self.assertTrue(panel.isVisible())
        self.assertIn("correct folder?", panel.summary.text())
        self.assertEqual(panel.preview.toPlainText(), "hello")
        panel.approve_button.click()
        self.answers()
        self.assertEqual((self.folder / "notes.md").read_text(), "hello")

    def test_incomplete_reviews_do_not_write(self):
        self.send()
        for text, event in [
            ('{"decision":"approve"}', {}),
            ('{"decision":"reject","decision":"approve","reason":"fine"}', {}),
            ('{"decision":"approve","reason":"ok"}', {"reason":"length"}),
            ('{"decision":"approve","reason":"ok"}', {"tool_calls":[self.create]}),
            ("approval", {}),
            ("", {"error": True}),
        ]:
            self.asks(self.create)
            self.w._delta(text)
            if event.get("error"): self.w._failed("no context")
            else: self.w._finished({"reason":"stop", **event})
            self.assertTrue(self.w.approval_prompt.isVisible())
            self.w.approval_prompt.decline_button.click()
        self.answers()
        self.assertFalse((self.folder / "notes.md").exists())

    def test_large_request_never_truncated_into_an_approval(self):
        self.send()
        self.asks(call("create_file", {"path":"big.txt", "content":"x"*60000}))
        self.assertEqual(self.generate.call_count, 1)
        self.assertIn("in full", self.w.approval_prompt.summary.text())
        self.w.approval_prompt.stop_button.click()

    def test_review_includes_user_clarification_and_validates_commands_before_review(self):
        self.switch("ask_user", "terminal_command")
        self.send("Save a note in my preferred format")
        self.asks(call("ask_user", {"question":"Which format?", "options":["Markdown", "Text"]}))
        self.w.flow.answer("Markdown")
        self.asks(call("terminal_command", {"command":"echo hello", "action":"Print text"}),
                  call("terminal_command", {"command":"echo a && echo b", "action":"Print text", "reason":"Check"}),
                  self.create)
        self.assertEqual([r["status"] for r in self.reply["tools"][1:3]], ["error", "error"])
        self.assertIn("Markdown", self.sent()[0][0]["content"])
        self.decide()
        self.answers()

    def test_stop_wins_over_late_approval(self):
        self.send()
        self.asks(self.create)
        with patch.object(self.w.engine, "cancel") as stop:
            self.w._stop()
            stop.assert_called_once()
        self.decide()
        self.assertEqual(self.reply["status"], "cancelled")
        self.assertFalse((self.folder / "notes.md").exists())

    def test_tightening_approval_and_disabling_tool_during_review(self):
        self.send()
        self.asks(self.create)
        self.w.agent_tools.approval.setCurrentIndex(0)
        self.decide()
        self.assertTrue(self.w.approval_prompt.isVisible())
        self.w.approval_prompt.stop_button.click()
        self.w.agent_tools.approval.setCurrentIndex(1)
        self.send()
        self.asks(self.create)
        self.switch("create_file")
        self.decide()
        self.assertFalse((self.folder / "notes.md").exists())
        self.assertEqual(self.reply["tools"][0]["status"], "cancelled")
        self.answers()

    def test_auto_review_gets_every_edit_and_only_one_decision(self):
        self.send("Replace both words")
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / "test.txt"
        path.write_text("first last")
        edits = [{"old_text":"first", "new_text":"one"}, {"old_text":"last", "new_text":"two"}]
        self.asks(call("edit_file", dict(path="test.txt", edits=edits)))
        payload = json.loads(self.sent()[0][0]["content"].splitlines()[-1])
        self.assertEqual(payload["proposal"]["edits"], edits)
        self.decide()
        self.assertEqual(path.read_text(), "one two")
        self.assertEqual(self.generate.call_count, 3)
        self.assertEqual(self.w.flow.session.calls, 1)
        self.answers()

    def test_edit_and_rename_revalidate_the_file_after_review(self):
        self.send()
        self.folder.mkdir(parents=True, exist_ok=True)
        file = self.folder / "notes.md"
        file.write_text("earlier")
        self.asks(call("edit_file", {"path":"notes.md", "old_text":"earlier", "new_text":"now"}),
                  call("rename_file", {"path":"notes.md", "new_path":"later.md"}))
        self.assertIn("earlier", str(self.sent()[0]))
        file.write_text("another edit")
        self.decide()
        self.assertIn("later.md", str(self.sent()[0]))
        file.write_text("edited again!")
        self.decide()
        self.assertEqual(file.read_text(), "edited again!")
        self.assertEqual([r["status"] for r in self.reply["tools"]], ["error", "error"])
        self.answers()

    @patch("gui.terminal.run", return_value=(True, "ok"))
    def test_command_reviews_are_advisory_and_only_apply_to_original(self, run):
        self.switch("terminal_command")
        self.send("Print 42")
        args = dict(command="echo 42", action="Print a number", reason="Check the output")
        for decision in ("approve", "ask_user", "reject"):
            self.asks(call("terminal_command", args))
            for value in args.values(): self.assertIn(value, self.sent()[0][0]["content"])
            self.decide(decision, "A <test>.")
            run.assert_not_called()
            panel = self.w.approval_prompt
            self.assertTrue(panel.isVisible())
            self.assertIn("A &lt;test&gt;.", panel.summary.text())
            if decision != "approve": panel.decline_button.click()
            else:
                panel.preview.setPlainText("echo 43")
                self.assertIn("has not been reviewed", panel.summary.text())
                self.assertNotIn("A &lt;test&gt;", panel.summary.text())
                panel.decline_button.click()
        self.asks(call("terminal_command", args))
        self.decide()
        self.w.approval_prompt.approve_button.click()
        self.answers()
        run.assert_called_once()


class ApprovalChoiceTests(Case):
    def setUp(self):
        super().setUp()
        self.switch(*WORKSPACE, "create_folder", "rename_file", "search")

    def pick(self, always):
        self.w.agent_tools.approval.setCurrentIndex(2 if always else 0)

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
        self.asks(call("search", {"query": "HI"}))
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
        self.assertEqual(w.agent_tools.approval.currentIndex(), 2)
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
        w.agent_tools.approval.setCurrentIndex(2)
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
        w.agent_tools.approval.setCurrentIndex(2)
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

    def test_search_and_multi_edit_through_local_server(self):
        log = Path(self.temp.name) / "requests.jsonl"
        script = [{"calls":[("create_file", {"path":"guide.md", "content":"first entry\nlast entry"})]},
                  {"calls":[("search", {"path":"guide.md", "query":"entry"})]},
                  {"calls":[("edit_file", {"path":"guide.md", "edits":[{"old_text":"first", "new_text":"one"},
                                                                       {"old_text":"last", "new_text":"two"}]})]},
                  {"calls":[("read_file", {"path":"guide.md", "start_line":2, "end_line":2})]},
                  {"text":"Done."}]
        with patch.dict(os.environ, {"FAKE_TOOL_SCRIPT": json.dumps(script), "FAKE_REQUEST_LOG": str(log)}):
            w = self.window()
            w._load_model(self.gguf[0]["path"])
            self.idle(w)
            for tool in ("create_file", "edit_file", "search", "read_file"):
                w.agent_tools.switches[tool].click()
            w.agent_tools.approval.setCurrentIndex(2)
            w.composer.setPlainText("Update both entries")
            w._send_chat()
            self.idle(w)
        requests = list(map(json.loads, log.read_text().splitlines()))
        self.assertIn("2 matches", requests[2]["messages"][-1]["content"])
        self.assertEqual(requests[-1]["messages"][-1]["content"], "two entry")
        self.assertEqual((w.workspace_dir / w.current_chat["workspace"] / "guide.md").read_text(), "one entry\ntwo entry")

    def test_auto_review_uses_same_server_without_consult_tool(self):
        log = Path(self.temp.name) / "requests.jsonl"
        script = [{"calls": [("create_file", {"path":"notes.md", "content":"hello"})]},
                  {"text":json.dumps({"decision":"approve", "reason":"As requested."})}, {"text":"Saved."}]
        with patch.dict(os.environ, {"FAKE_TOOL_SCRIPT": json.dumps(script), "FAKE_REQUEST_LOG": str(log)}):
            w = self.window()
            w._load_model(self.gguf[0]["path"])
            self.idle(w)
            pid = w.engine.llama.process.processId()
            w.agent_tools.switches["create_file"].click()
            w.agent_tools.approval.setCurrentIndex(1)
            w.composer.setPlainText("Write hello to notes.md")
            w._send_chat()
            self.idle(w)
        self.assertEqual(w.engine.llama.process.processId(), pid)
        self.assertEqual(w.current_chat["messages"][-1]["content"], "Saved.")
        self.assertEqual((w.workspace_dir / w.current_chat["workspace"] / "notes.md").read_text(), "hello")
        first, review, resumed = map(json.loads, log.read_text().splitlines())
        self.assertNotIn("tools", review)
        self.assertIn("schema", review["response_format"])
        self.assertNotIn("response_format", resumed)
        self.assertEqual(resumed["messages"][0], first["messages"][0])

    def test_consult_current_reuses_loaded_server_and_resumes_original_prompt(self):
        log = Path(self.temp.name) / "requests.jsonl"
        script = [{"calls": [("consult_model", {"prompt":"Check this draft"})]},
                  {"text":"Reviewed"}, {"text":"Final response"}]
        with patch.dict(os.environ, {"FAKE_TOOL_SCRIPT": json.dumps(script), "FAKE_REQUEST_LOG": str(log)}):
            w = self.window()
            w._load_model(self.gguf[0]["path"])
            self.idle(w)
            pid = w.engine.llama.process.processId()
            w.agent_tools.switches["consult_model"].click()
            w.composer.setPlainText("Original question")
            w._send_chat()
            self.idle(w)
        self.assertEqual(w.engine.llama.process.processId(), pid)
        self.assertEqual(w.current_chat["messages"][-1]["content"], "Final response")
        first, review, resumed = map(json.loads, log.read_text().splitlines())
        self.assertNotIn("tools", review)
        self.assertEqual(review["messages"], [{"role":"user", "content":"Check this draft"}])
        self.assertEqual(resumed["messages"][0], first["messages"][0])
        self.assertEqual(resumed["messages"][-1]["content"], "Reviewed")

    def test_an_independent_review_switches_servers_then_returns_to_caller(self):
        log = Path(self.temp.name) / "requests.jsonl"
        script = [{"calls": [("consult_model", {"prompt":"Check the draft", "model":"Llama Tiny"})]}]
        with patch.dict(os.environ, {"FAKE_TOOL_SCRIPT": json.dumps(script), "FAKE_REQUEST_LOG": str(log)}):
            w = self.window()
            w._load_model(self.gguf[0]["path"])
            self.idle(w)
            w.agent_tools.switches["consult_model"].click()
            w.composer.setPlainText("go")
            w._send_chat()
            self.assertTrue(pump(self.app, lambda: w.question_prompt.isVisible(), 20))
            os.environ["FAKE_TOOL_SCRIPT"] = json.dumps([{"text":"Reviewed"}])
            def switch_back(info):
                if info["model"] == self.gguf[1]["path"]:
                    os.environ["FAKE_TOOL_SCRIPT"] = json.dumps([{"text":"My answer"}])
            w.engine.loaded.connect(switch_back)
            w.question_prompt.submit.click()
            self.idle(w)
        self.assertEqual(w.active_model, self.gguf[0]["path"])
        self.assertEqual(w.current_chat["messages"][-1]["content"], "My answer")
        first, review, resumed = map(json.loads, log.read_text().splitlines())
        self.assertNotIn("tools", review)
        self.assertEqual(review["messages"][-1]["content"], "Check the draft")
        self.assertEqual(resumed["messages"][-1]["content"], "Reviewed")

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
