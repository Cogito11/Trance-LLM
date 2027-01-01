"""Offline checks of partial tool arguments and streaming command output."""
from contextlib import contextmanager
import json
from threading import Event
import unittest
from unittest.mock import patch

from PySide6.QtCore import QUrl
from PySide6.QtGui import QGuiApplication

from gui import terminal
from gui.live_tools import PartialArguments, TAIL
from test_tool_window import Case, call, pump


class FragmentTests(unittest.TestCase):
    def test_json_boundaries_and_incremental_fields(self):
        args = {"path": "x.py", "edits": [{"old_text": 'old "title"', "new_text": "one\n二 🌷"},
                                         {"old_text": "abc", "new_text": "new\\text"}]}
        text = json.dumps(args)
        for size in (1, 3, 11, len(text)):
            preview = PartialArguments()
            for start in range(0, len(text), size):
                preview.feed(text[start:start+size])
            self.assertEqual(preview.read(), args)
        preview = PartialArguments()
        preview.feed('{"question":"Pick?", "options":["yes", "ma')
        self.assertEqual(preview.read()["options"], ["yes", "ma"])
        preview.feed('ybe"], "number":1')
        self.assertEqual(preview.read()["number"], "1")
        preview.feed("25}")
        self.assertEqual(preview.read()["number"], "125")

    def test_big_value_is_bounded_and_malformed_fragments_do_not_throw(self):
        preview = PartialArguments()
        preview.feed('{"content":"' + "a" * 150_000 + 'end","path":"a.md"}')
        self.assertEqual(len(preview.read()["content"]), TAIL)
        self.assertEqual(preview.read()["path"], "a.md")
        self.assertTrue(preview.read()["content"].endswith("end"))
        for text in ('{"x":"\\q', '[[[', '}', '{"x":' + "[" * 20):
            preview = PartialArguments()
            preview.feed(text)
            self.assertEqual(preview.read(), {})

    def test_terminal_decoder_streams_once_and_respects_the_output_limit(self):
        @contextmanager
        def process():
            parts = iter([b"hello \xe2", b"\x98\x83", b"!", b""])
            yield lambda: next(parts), lambda: 0, "utf-8"
        chunks = []
        ok, result = terminal._collect(process(), terminal.Options(), Event(), chunks.append)
        self.assertTrue(ok)
        self.assertEqual(chunks, ["hello ", "☃", "!"])
        self.assertEqual(result, "Exit code 0\n" + "".join(chunks))
        chunks.clear()
        ok, result = terminal._collect(process(), terminal.Options(output=7), Event(), chunks.append)
        self.assertFalse(ok)
        self.assertEqual("".join(chunks), "hello ☃")
        self.assertIn("limit", result)


class LiveToolTests(Case):
    def stream(self, name, text, index=0):
        self.w.engine.llama.tool_delta.emit(index, name, text)
        self.w._render_active()
        return self.w.transcript.toPlainText()

    def click(self, uri):
        self.w.transcript.anchorClicked.emit(QUrl(uri))

    def test_stream_then_approval_reuses_the_same_card_and_copy_value(self):
        self.switch("create_file")
        self.send()
        w = self.w
        w._thinking_delta("choose file")
        raw = json.dumps(dict(path="answer.py", content="first\nsecond\nthird\nprint(42)"))
        text = self.stream("create_file", raw[:-3])
        self.assertIn("Writing file", text)
        self.assertNotIn("first", text)
        self.assertIn("third", text)
        self.assertFalse(w.flow.waiting)
        self.assertFalse(w.flow.working)
        self.click("tool:1:0")
        self.assertIn("first", w.transcript.toPlainText())
        self.click("toolview:1:0:raw")
        self.assertIn("Parameters", w.transcript.toPlainText())
        self.click("toolcopy:1:0:arguments")
        self.assertEqual(QGuiApplication.clipboard().text(), raw[:-3])
        self.stream("create_file", raw[-3:])
        self.assertFalse(w.flow.waiting)
        self.assertEqual(w.flow.session.calls, 0)
        self.assertFalse((self.folder / "answer.py").exists())
        self.asks(call("create_file", raw))
        self.assertTrue(w.flow.waiting)
        self.assertIn("Waiting for your approval", w.transcript.toPlainText())
        self.assertIn("Parameters", w.transcript.toPlainText())
        w.approval_prompt.approve_button.click()
        self.answers()
        self.assertEqual(len(self.reply["tools"]), 1)
        self.assertEqual(self.reply["tools"][0]["arguments"], raw)
        self.assertEqual([s["kind"] for s in self.reply["activity"]], ["thinking", "tool", "content"])
        self.assertEqual((self.folder / "answer.py").read_text(), json.loads(raw)["content"])
        self.assertTrue(self.reply["work_open"])
        self.assertFalse(w.transcript.live_tools)

    def test_real_stream_worker_to_transcript_with_simulated_http(self):
        self.switch("calculate")
        self.send()
        w = self.w
        backend = w.engine.llama
        release = Event()
        def line(delta, finish=None):
            choice = {"delta": delta, "finish_reason": finish}
            return b"data: " + json.dumps({"choices": [choice]}).encode()
        def response():
            yield line({"tool_calls": [{"function": {"name": "calculate", "arguments": '{"expression":"21*'}}]})
            release.wait(3)
            yield line({"tool_calls": [{"function": {"arguments": '2"}'}}]}, "tool_calls")
            yield b"data: [DONE]"
        with patch("gui.backends.openai_stream.http.client.HTTPConnection") as connection:
            http = connection.return_value.getresponse.return_value
            http.status = 200
            http.readline.side_effect = response()
            backend._pending = dict(model=w.active_model, messages=[], settings={})
            backend._request()
            try:
                self.assertTrue(pump(self.app, lambda: "21*" in w.transcript.toPlainText()))
                self.assertFalse(w.flow.working)
                self.assertEqual(w.flow.session.calls, 0)
            finally:
                release.set()
                self.assertTrue(pump(self.app, lambda: backend._stream is None))
        self.wait_for_tools()
        self.assertEqual(len(self.reply["tools"]), 1)
        self.assertEqual(self.reply["tools"][0]["result"], "21*2 = 42")
        self.answers()
        self.assertNotIn("work_open", self.reply)

    def test_stop_beats_queued_backend_completion(self):
        self.switch("create_file")
        self.send()
        raw = json.dumps(dict(path="draft.md", content="never"))
        self.stream("create_file", raw)
        backend = self.w.engine.llama
        backend._pending = dict(model=self.w.active_model, settings={})
        backend._cancelled = True
        backend._stream_done(dict(reason="stop", tool_calls=[call("create_file", raw)]))
        self.assertFalse(self.w.flow.working or self.w.flow.waiting)
        self.assertEqual(self.reply["status"], "cancelled")
        self.assertTrue(self.reply["tools"][0]["incomplete"])
        self.assertFalse((self.folder / "draft.md").exists())

    def test_truncated_call_never_executes_even_if_json_is_complete(self):
        self.switch("create_file")
        self.send()
        args = dict(path="short.txt", content="hello")
        self.stream("create_file", json.dumps(args))
        self.w._finished(dict(reason="length", tool_calls=[call("create_file", args)]))
        self.assertFalse(self.w.flow.waiting)
        self.assertFalse((self.folder / "short.txt").exists())
        self.assertEqual(self.reply["tools"][0]["status"], "error")
        self.assertTrue(self.reply["tools"][0]["incomplete"])

    def test_stop_during_draft_keeps_text_without_running_it(self):
        self.switch("create_file")
        self.send()
        raw = '{"path":"draft.md","content":"hello'
        self.stream("create_file", raw)
        self.click("tool:1:0")
        self.w._finished({"reason":"cancelled"})
        record = self.reply["tools"][0]
        self.assertEqual(record["arguments"], raw)
        self.assertTrue(record["incomplete"])
        self.assertEqual(record["status"], "cancelled")
        self.assertIn("Incomplete request", self.w.transcript.toPlainText())
        self.assertIn("hello", self.w.transcript.toPlainText())
        self.assertFalse((self.folder / "draft.md").exists())
        self.assertFalse(self.w.flow._preview_timer.isActive())

    def test_parallel_drafts_stay_visible_with_legacy_opt_out(self):
        w = self.w
        w.preferences["live_tool_previews"] = False
        self.switch("calculate", "convert_units")
        self.send()
        self.stream("calculate", '{"expression":"9', 1)
        self.stream("convert_units", '{"value":20, "from_unit":"km",', 0)
        self.assertIn("Writing calculation", w.transcript.toPlainText())
        self.assertIn("Preparing unit conversion", w.transcript.toPlainText())
        w._show_page(10)
        self.assertFalse(hasattr(w.tools_page, "live_previews"))
        w._show_page(0)
        text = self.stream("calculate", '*5"}', 1)
        self.assertIn("9*5", text)
        self.assertIn("9*5", self.stream("convert_units", '"to_unit":"m"}', 0))
        self.asks(call("convert_units", dict(value=20, from_unit="km", to_unit="m")),
                  call("calculate", dict(expression="9*5")))
        results = {r["name"]: r["result"] for r in self.reply["tools"]}
        self.assertIn("45", results["calculate"])
        self.assertIn("20000", results["convert_units"])
        self.assertEqual([r["name"] for r in self.reply["tools"]], ["convert_units", "calculate"])
        self.answers()

    def test_command_is_live_only_after_approval_and_stops_cleanly(self):
        w = self.w
        self.switch("terminal_command")
        started, release = Event(), Event()
        def run(request, workspace, cancelled, *, on_output):
            started.set()
            on_output("step 1\n")
            release.wait(4)
            on_output("late")
            return True, "Exit code 0\nstep 1\nlate"
        self.addCleanup(release.set)
        with patch("gui.terminal.run", side_effect=run):
            self.send()
            args = dict(action="Print progress", reason="Check progress", command="echo step")
            self.stream("terminal_command", json.dumps(args))
            self.asks(call("terminal_command", args))
            self.assertFalse(started.is_set())
            w.approval_prompt.approve_button.click()
            self.assertTrue(pump(self.app, lambda: "step 1" in w.transcript.toPlainText()))
            self.click("tool:1:0")
            self.assertIn("Live output", w.transcript.toPlainText())
            self.click("toolcopy:1:0:result")
            self.assertEqual(QGuiApplication.clipboard().text(), "step 1\n")
            w._stop()
            release.set()
            self.app.processEvents()
            record = self.reply["tools"][0]
            self.assertEqual(record["status"], "cancelled")
            self.assertIn("step 1", record["result"])
            self.assertNotIn("late", record["result"])
            self.assertFalse(w.transcript.live_tools)
