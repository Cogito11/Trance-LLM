"""The marks beside the chat that jump to a message, including in a chat too long to be drawn whole."""
import sys
import unittest
from pathlib import Path

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_message_footer import FooterCase, exchange, saved_chat  # noqa: E402

from gui.ticks import FEWEST  # noqa: E402
from gui.widgets import MESSAGE_MARK  # noqa: E402


class TickTests(FooterCase):
    def open_chat(self, exchanges, words=30):
        chat = saved_chat(exchanges=0)
        for n in range(exchanges):
            chat["messages"] += exchange(f"question number {n}", "\n\n".join(f"Reply {n}, paragraph {p}. " + "words " * words for p in range(4)))
        w = self.window([chat]); w._select_chat(0, force=True); self.settle()
        return w, w.transcript, w.ticks

    def top_text(self, t):
        return t.cursorForPosition(QPoint(40, 30)).block().text()

    def click(self, t, ticks, index):
        count, pitch, _total = ticks._layout()
        if not ticks._first <= index < ticks._first + count: ticks._first = max(0, index - count // 2)
        QTest.mouseClick(ticks, Qt.MouseButton.LeftButton, pos=QPoint(ticks.width() // 2, (index - ticks._first) * pitch + pitch // 2))
        self.settle()

    def test_there_is_a_mark_for_each_message_and_a_click_jumps_to_it(self):
        w, t, ticks = self.open_chat(6)
        self.assertTrue(ticks.isVisibleTo(w)); self.assertEqual(ticks._layout()[0], 12)
        self.click(t, ticks, 4)
        self.assertEqual(t.current_message(), 4)
        self.assertLess(t.cursorRect(self.cursor_at(t, t._places[4])).top(), 80)
        self.click(t, ticks, 11); self.assertFalse(t.verticalScrollBar().value() == 0)

    def cursor_at(self, t, position):
        cursor = t.textCursor(); cursor.setPosition(position); return cursor

    def test_an_early_message_of_a_very_long_chat_is_drawn_when_jumped_to(self):
        w, t, ticks = self.open_chat(150)
        self.assertGreater(t._first, 100, "only the newest part is drawn at first")
        self.click(t, ticks, 20)
        self.assertIn(20, t._places); self.assertIsNotNone(t._end); self.assertLess(t._end, 100, "and not everything after it")
        self.assertIn("Show later messages", t.toPlainText())
        self.assertEqual(t.current_message(), 20)
        t.show_later(); self.settle(); self.assertGreater(max(t._places), 40)
        self.click(t, ticks, 299)
        self.assertIsNone(t._end); self.assertEqual(max(t._places), 299)

    def test_sending_after_jumping_back_shows_the_newest_again(self):
        w, t, ticks = self.open_chat(150)
        self.click(t, ticks, 10); self.assertIsNotNone(t._end)
        w.current_chat["messages"] += exchange("a new one", "a new reply")
        t.follow_end(); t.render(w.current_chat["messages"]); self.settle()
        self.assertIsNone(t._end); self.assertIn("a new reply", t.toPlainText())

    def test_a_short_chat_has_no_marks_and_the_hint_says_whose_message_it_is(self):
        w, _t, ticks = self.open_chat(1, words=2)
        self.assertFalse(ticks.isVisibleTo(w)); self.assertGreater(FEWEST, 2)
        w, _t, ticks = self.open_chat(6)
        self.assertEqual(ticks.preview(2), "You: question number 1")
        self.assertTrue(ticks.preview(3).startswith("Test model: Reply 1"))

    def test_the_marks_of_messages_stay_off_the_clipboard(self):
        _w, t, _ticks = self.open_chat(3)
        t.selectAll()
        self.assertNotIn(MESSAGE_MARK, t.createMimeDataFromSelection().text())


if __name__ == "__main__":
    unittest.main()
