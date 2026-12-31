"""History caching and recovery in disposable homes."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from gui import chat_order, media
from gui.chat_history import ChatHistory
from gui.chat_store import ChatStore
from gui.storage import atomic_json, new_chat, read_json


class HistoryTests(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.root = Path(home.name)
        self.store = ChatStore(self.root)
        self.chats = [dict(new_chat(), title=title, messages=[dict(role="user", content="body " + title)])
                      for title in ("A", "B", "C", "D")]
        for chat in self.chats:
            self.store.save(chat, self.chats, [])

    def test_warm_launch_does_not_parse_bodies_and_headers_cannot_overwrite_files(self):
        with patch.object(ChatStore, "read_chat", side_effect=AssertionError("unexpected read")):
            history = ChatHistory(self.root)
        self.assertNotIn("body A", (self.root / ".sidebar.json").read_text())
        chat = history.chats[0]
        self.assertNotIn("messages", chat)
        with self.assertRaises(ValueError):
            history.store.save(chat, history.chats, [])
        self.assertIs(history.open(chat), chat)
        self.assertEqual(chat, self.chats[0])

    def test_changed_and_missing_cache_records_are_rebuilt(self):
        changed = self.chats[1]
        changed["title"] = "new title"
        atomic_json(self.root / "B.json", changed)
        index = read_json(self.root / ".sidebar.json")
        index["catalog"]["C.json"]["header"] = {"messages": []}
        atomic_json(self.root / ".sidebar.json", index)
        history = ChatHistory(self.root)
        self.assertEqual([c["title"] for c in history.chats], ["A", "new title", "C", "D"])
        history.flush()
        with patch.object(ChatStore, "read_chat", side_effect=AssertionError("unexpected read")):
            self.assertEqual(ChatHistory(self.root).chats, history.chats)

    def test_moving_unopened_chat_updates_index_without_reading_messages(self):
        history = ChatHistory(self.root)
        folder = chat_order.new_folder("Work")
        history.folders.append(folder)
        chat_order.place(history.chats[2], folder["id"])
        history.store.organise(history.chats, history.folders)
        with patch.object(ChatStore, "read_chat", side_effect=AssertionError("unexpected read")):
            reopened = ChatHistory(self.root)
        self.assertEqual(reopened.open(reopened.chats[2]), dict(self.chats[2], sidebar_folder=folder["id"]))

    def test_eviction_keeps_active_and_failed_writes_and_retries_on_flush(self):
        history = ChatHistory(self.root, capacity=2)
        a, b, c, d = history.chats
        history.open(a)
        history.open(b)["messages"][0]["content"] = "new"
        with patch.object(history.store, "save", side_effect=OSError("disk full")), self.assertRaises(OSError):
            history.save(b)
        history.open(c, (a,))
        history.open(d, (a,))
        self.assertNotIn("messages", c)
        self.assertIn("messages", a)
        self.assertEqual(b["messages"][0]["content"], "new")
        history.flush((a,))
        self.assertEqual(read_json(self.root / "B.json"), b)
        self.assertEqual(history.open(c), self.chats[2])

    def test_reasoning_and_tool_visibility_survive_eviction(self):
        chat = self.chats[0]
        chat["messages"].append(dict(role="assistant", thinking="steps", tools=[dict(name="clock")]))
        self.store.save(chat, self.chats, [])
        history = ChatHistory(self.root, capacity=1)
        first, second = history.chats[:2]
        reply = history.open(first)["messages"][-1]
        reply["thinking_open"] = True
        reply["work_open"] = True
        reply["activity"] = [dict(kind="thinking", start=0, open=True), dict(kind="tool", index=0)]
        reply["tools"][0]["open"] = True
        history.open(second)
        self.assertNotIn("messages", first)
        restored = history.open(first)["messages"][-1]
        self.assertTrue(restored["thinking_open"])
        self.assertTrue(restored["work_open"])
        self.assertTrue(restored["activity"][0]["open"])
        self.assertTrue(restored["tools"][0]["open"])

    def test_interrupted_tool_recovered_even_in_unopened_chat(self):
        chat = self.chats[-1]
        chat["messages"].append(dict(role="assistant", status="generating", tools=[dict(status="pending")]))
        self.store.save(chat, self.chats, [])
        self.store.save_order(self.chats, [])
        history = ChatHistory(self.root)
        history.flush()
        reply = read_json(self.root / "D.json")["messages"][-1]
        self.assertEqual(reply["status"], "cancelled")
        self.assertEqual(reply["tools"][0]["status"], "cancelled")

    def test_unopened_media_is_retained_and_released_on_delete(self):
        names = [media.store(self.root, b"data", ext) for ext in ("jpg", "txt", "wav")]
        chat = self.chats[-1]
        chat["messages"][0].update(images=[dict(file=names[0])], files=[dict(file=names[1])], audio=dict(file=names[2]))
        self.store.save(chat, self.chats, [])
        self.store.save_order(self.chats, [])
        history = ChatHistory(self.root)
        self.assertEqual(set(history.unopened_media()), set(names))
        history.delete(history.chats.pop()["id"])
        self.assertFalse(list(history.unopened_media()))

    def test_incomplete_index_cannot_authorize_media_deletion(self):
        name = media.store(self.root, b"attached", "txt")
        orphan = media.store(self.root, b"unused", "txt")
        self.chats[0]["messages"][0]["files"] = [dict(file=name)]
        self.store.save(self.chats[0], self.chats, [])
        self.store.save_order(self.chats, [])
        index = read_json(self.root / ".sidebar.json")
        index["catalog"]["A.json"]["files"] = []
        atomic_json(self.root / ".sidebar.json", index)
        h = ChatHistory(self.root)
        self.assertEqual(media.collect_garbage(self.root, h.chats, keep=set(h.unopened_media()), verify=h.saved_media), 1)
        self.assertIsNotNone(media.path_of(self.root, name))
        self.assertIsNone(media.path_of(self.root, orphan))
        self.assertNotIn("messages", h.chats[0])

    def test_replaced_file_never_opens_under_another_id(self):
        history = ChatHistory(self.root)
        atomic_json(self.root / "A.json", self.chats[1])
        with self.assertRaises(ValueError):
            history.open(history.chats[0])
        self.assertNotIn("messages", history.chats[0])

    def test_one_conflicted_chat_does_not_block_other_unsaved_chats(self):
        history = ChatHistory(self.root)
        first, second = [history.open(c) for c in history.chats[:2]]
        with patch.object(history.store, "save", side_effect=OSError("disk full")):
            for chat in (first, second):
                chat["messages"][0]["content"] = "unsaved"
                with self.assertRaises(OSError):
                    history.save(chat)
        atomic_json(self.root / "A.json", self.chats[2])
        with self.assertRaisesRegex(OSError, "changed outside"):
            history.flush()
        self.assertEqual(read_json(self.root / "B.json")["messages"][0]["content"], "unsaved")
