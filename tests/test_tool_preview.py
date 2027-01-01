"""Tool call previews use recorded values, with independent per-call view controls."""
import json
import unittest

from PySide6.QtCore import QEvent, QPoint, Qt, QUrl
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from gui import tool_preview
from gui.transcript import Transcript


def call(name, args, result="", status="ok", **extra):
    return dict(name=name, arguments=json.dumps(args), result=result, open=True, status=status, at=0, **extra)


class ToolPreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.view = Transcript(actions=True)
        self.view.resize(690, 800)
        self.view.show()

    def tearDown(self):
        self.view.close()
        self.view.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def render(self, *calls):
        messages = [dict(role="assistant", content="Done", tools=list(calls), work_open=True, status="complete")]
        self.view.render(messages)
        self.app.processEvents()
        return self.view.toPlainText()

    def click(self, text):
        cursor = self.view.document().find(text)
        self.assertFalse(cursor.isNull())
        point = self.view.cursorRect(cursor).center() - QPoint(8, 0)
        self.assertTrue(self.view.anchorAt(point))
        QTest.mouseClick(self.view.viewport(), Qt.MouseButton.LeftButton, pos=point)
        self.app.processEvents()

    def test_toggle_by_mouse_is_local_and_does_not_change_the_record(self):
        first = call("ask_user", dict(question="Pick one?", options=["One", "Two"]), "Two")
        before = first.copy()
        second = call("calculate", dict(expression="6*7"), "6*7 = 42")
        text = self.render(first, second)
        self.assertIn("Your answer", text)
        self.assertIn("✓ Two", text)
        self.click("Raw")
        self.assertIn("Parameters · ask_user", self.view.toPlainText())
        self.assertNotIn("Parameters · calculate", self.view.toPlainText())
        self.view.restyle()
        self.assertIn("Parameters · ask_user", self.view.toPlainText())
        self.click("Formatted")
        self.assertIn("Your answer", self.view.toPlainText())
        self.assertEqual(before, first)

    def test_replacing_a_reply_releases_its_raw_tool_record(self):
        messages = [dict(role="assistant", content="Done", status="complete", work_open=True,
                         tools=[call("calculate", dict(expression="6*7"), "42")])]
        self.view.render(messages)
        self.click("Raw")
        self.assertTrue(self.view._raw_tools)
        messages[0] = dict(role="assistant", content="New reply", status="complete")
        self.view.render(messages)
        self.assertFalse(self.view._raw_tools)

    def test_multiple_replacements_and_legacy_deletion(self):
        edits = [dict(old_text="keep\nold", new_text="keep\nnew"), dict(old_text="<abc>", new_text="")]
        text = self.render(call("edit_file", dict(path="a.py", edits=edits), "Edited a.py (5 bytes)."))
        self.assertIn("Applied change 2 of 2", text)
        self.assertIn("-  old", text)
        self.assertIn("+  new", text)
        self.assertIn("-  <abc>", text)
        self.assertEqual(text.count("keep"), 1)
        text = self.render(call("edit_file", dict(path="a.py", **edits[1]), "Not run", "declined"))
        self.assertIn("Requested change", text)
        self.assertNotIn("Applied change", text)
        self.assertIn("Declined", text)

    def test_copy_actions_preserve_exact_fields_even_when_clipped(self):
        record = call("terminal_command", dict(command="echo hello", action="Show text", reason="Test"),
                      "Exit code 0\n" + "hello " * 900, proposed_command="echo original", review="Review & check")
        text = self.render(record)
        self.assertIn("echo original", text)
        self.assertIn("Edited command", text)
        self.assertIn("Auto Review · Original command", text)
        self.assertIn("Preview shortened", text)
        for label, field in (("input", "arguments"), ("result", "result"), ("review", "review")):
            self.click("Copy " + label)
            self.assertEqual(self.app.clipboard().text(), record[field])
            self.view._forget_tool_copy()

    def test_stale_links_and_broken_arguments(self):
        record = call("create_file", {}, status="pending")
        record["arguments"] = '{"path":'
        self.assertIn("Could not format", self.render(record))
        self.click("Raw")
        self.assertIn("Waiting for result", self.view.toPlainText())
        record.update(status="error", result="Bad request")
        self.view.restyle()
        self.assertIn("Bad request", self.view.toPlainText())
        self.view.anchorClicked.emit(QUrl("tool:0:0"))
        for link in ("toolview:0:0:formatted", "toolview:-1:0:raw", "toolview:0:1:raw", "toolview:0:0:x"):
            self.view.anchorClicked.emit(QUrl(link))
        self.view.anchorClicked.emit(QUrl("tool:0:0"))
        self.assertIn("Parameters", self.view.toPlainText())

    def test_no_live_markup_from_arguments_or_results(self):
        payload = '<a href="toolview:0:0:raw">link</a><img src="file:///unused">'
        for record in (call("ask_user", dict(question=payload, options=["x", "y"]), payload),
                       call("search", dict(query="link"), "1 match\n" + payload),
                       call("edit_file", dict(path="p", old_text="x", new_text=payload), payload),
                       call("other_tool", {"text": payload}, payload)):
            preview = tool_preview.formatted(record)
            self.assertNotIn("<a ", preview)
            self.assertNotIn("<img", preview)
            self.assertIn("&lt;img", preview)

    def test_large_diff_and_narrow_view(self):
        record = call("edit_file", dict(path="release.txt", old_text="a" * 15000, new_text="b" * 15000),
                      "Saved", review="A review")
        self.view.resize(355, 560)
        text = self.render(record)
        self.assertIn("Before", text)
        self.assertIn("After", text)
        self.assertIn("Preview shortened", text)
        self.assertNotIn("a" * 5000, text)
        self.assertEqual(self.view.horizontalScrollBar().maximum(), 0)

    def test_summary_types(self):
        examples = [
            ("list_files", {}, "notes.txt (120 bytes)", "120 bytes"),
            ("list_chats", {}, '{"chats":[{"title":"One","current":true}]}', "Current chat"),
            ("list_models", {}, '{"models":[{"name":"A","loaded":true}]}', "Loaded"),
            ("schedule_task", dict(prompt="Prepare report", at="09:00"), "#1 Task · 02:00 remaining", "Scheduled prompt"),
            ("set_timer", dict(seconds=300), "#3 Tea · 05:00 remaining", "05:00"),
            ("create_document", dict(path="a.pdf", content="# Heading\n- First"), "Created", "• First"),
            ("consult_model", dict(prompt="Hello"), "Hi", "Response"),
            ("rename_file", dict(path="old", new_path="new"), "Renamed", "From"),
            ("count_text", dict(text="One"), "Words: 1", "Words"),
        ]
        for name, args, result, expected in examples:
            with self.subTest(tool=name):
                self.assertIn(expected, self.render(call(name, args, result)))
