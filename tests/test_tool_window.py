"""Tools in the window: the switches, the approval popup, the back-and-forth with the model, and what happens to the files."""
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from PySide6.QtCore import Qt, QUrl
from PySide6.QtTest import QTest

from gui import agent_tools, tool_session

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_model_picker import WindowCase, pump  # noqa: E402

WORKSPACE = ("list_files", "read_file", "create_file", "edit_file")


def call(name, arguments, call_id=""):
    return {"id": call_id, "name": name, "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments)}


class Case(WindowCase):
    def setUp(self):
        super().setUp()
        self.w = self.window()
        self.generate = self.enterContext(patch.object(self.w.engine, "generate"))
        self.load(self.gguf[0])

    def load(self, model):
        self.w.engine.loaded_model = model["path"]
        self.w._active_model_changed()

    def switch(self, *names, w=None):
        for name in names: (w or self.w).agent_tools.switches[name].click()

    def send(self, text="go"):
        self.w.composer.setPlainText(text)
        self.w._send_chat()

    def asks(self, *calls, text="", **extra):
        if text: self.w._delta(text)
        self.w._finished(dict(reason="stop", generated_tokens=10, elapsed_seconds=1.0, prompt_tokens=200, context_length=4096,
                              tool_calls=list(calls), **extra))

    def answers(self, text="Done."):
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


class SwitchTests(Case):
    def test_every_tool_starts_off_and_each_is_its_own_switch(self):
        w = self.w
        w.panel_tabs[1].click()
        self.assertEqual(set(w.agent_tools.switches), set(agent_tools.WORKSPACE) | set(agent_tools.UTILITIES))
        self.assertEqual(len(w.agent_tools.switches), 12)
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
        prompt.approve_button.click()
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
        w.approval_prompt.approve_button.click()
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
        limit = tool_session.MAX_CALLS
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
        for text in ("Let me work it out.", "It is 42.", "6*7"):
            self.assertIn(text, shown)
        self.assertNotIn('"expression"', shown)
        w.transcript.anchorClicked.emit(QUrl("tool:1:1"))
        self.assertIn('calculate {"expression": "6*7"}', w.transcript.toPlainText())
        w.transcript.anchorClicked.emit(QUrl("tool:9:9"))                 # a stale link does nothing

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
        self.assertNotIn(original, w.chats)
        self.assertEqual((folder / "notes.md").read_text(), "# Notes\n")

    def test_a_temporary_chat_still_asks_and_says_the_file_stays(self):
        w = self.w
        w._new_chat(temporary=True)
        self.switch("create_file")
        self.create()
        self.assertIn("file stays on disk", w.approval_prompt.note.text())
        w.approval_prompt.approve_button.click(); self.answers()
        self.assertTrue((self.folder / "notes.md").exists())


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
