"""Behavioral checks for incremental rendering and background search. No wall-clock performance thresholds."""
import os
from pathlib import Path
import sys
from threading import Event, get_ident
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_message_footer import FooterCase, saved_chat

from gui.transcript import Transcript


class SearchTests(FooterCase):
    def setUp(self):
        super().setUp()
        chats = [saved_chat("First"), saved_chat("Second")]
        chats[1]["messages"][0]["content"] = "Straße"
        self.w = self.window(chats)
        self.results = []
        self.w.search_index.matches.connect(self.results.append)

    def await_results(self):
        for _ in range(200):
            if self.results:
                return self.results[-1]
            QTest.qWait(10)
        self.fail("Search did not deliver results")

    def test_worker_searches_unopened_bodies_reuses_text_and_updates_after_edit(self):
        w = self.w
        other = w.chats[1]
        reads = []
        read = w.chat_store.read_chat

        def record_read(*args):
            reads.append(get_ident())
            return read(*args)

        with patch.object(w.chat_store, "read_chat", side_effect=record_read):
            w.chat_search.setText("STRASSE")
            self.assertEqual(self.await_results(), {other["id"]})
            self.assertFalse(w.chat_list.item(1).isHidden())
            self.results.clear()
            w.chat_search.setText("strass")
            self.assertEqual(self.await_results(), {other["id"]})
        self.assertNotIn("messages", other)
        self.assertEqual(len(reads), 1)
        self.assertNotEqual(reads[0], get_ident())
        w._apply_edit(other["id"], 0, "updated")
        self.assertTrue(w.chat_list.item(1).isHidden())

    def test_stale_result_cannot_displace_newer_query(self):
        w = self.w
        started, release = Event(), Event()
        original = w.chat_store.read_chat

        def pause(*args):
            started.set()
            release.wait(3)
            return original(*args)

        with patch.object(w.chat_store, "read_chat", side_effect=pause):
            w.chat_search.setText("strasse")
            try:
                self.assertTrue(started.wait(2))
                w.chat_search.setText("first")
            finally:
                release.set()
            self.assertEqual(self.await_results(), {w.chats[0]["id"]})
        self.assertEqual(len(self.results), 1)
        w.chat_search.clear()
        self.assertFalse(w.chat_list.item(1).isHidden())


class StreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_live_reply_matches_full_layout_without_resetting_document(self):
        live, full = Transcript(actions=True), Transcript(actions=True)
        messages = saved_chat()["messages"]
        reply = dict(role="assistant", content="", status="generating")
        messages.extend([dict(role="user", content="Hello"), reply])
        for view in (live, full):
            self.addCleanup(view.close)
            view.resize(650, 450)
            view.show()
            view.render(messages)
        self.app.processEvents()
        for view in (live, full):
            view.render(messages)
        with patch.object(live, "setHtml", wraps=live.setHtml) as reset:
            for content in ("answer", "**bold**", "### Heading\n\nbody", "```py\nprint(42)\n```",
                            "- first\n- second", "final"):
                reply["content"] = content
                if content == "final":
                    reply.update(thinking="reasoning", tools=[dict(name="tool", status="ok", at=2)])
                live.render(messages, streaming=True)
                full.render(messages)
                self.assertEqual(live.toHtml(), full.toHtml())
                self.assertEqual(live.document().size(), full.document().size())
                self.assertEqual(live._places, full._places)
                self.assertEqual(live._footers, full._footers)
            reset.assert_not_called()
            reply.update(status="complete")
            live.render(messages, streaming=True)
            reset.assert_called_once()
            full.render(messages)
            self.assertEqual(live.toHtml(), full.toHtml())
