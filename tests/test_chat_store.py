"""Physical chat layout, compatibility and rollback. Uses only temporary homes."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from gui import chat_order
from gui.chat_store import ChatStore
from gui.storage import atomic_json, new_chat, read_json


def conversation(title, **fields):
    return {**new_chat(), "title": title, "messages": [dict(role="user", content="hello")], **fields}


class StoreTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "Chats"
        self.store = ChatStore(self.root)

    def test_legacy_history_becomes_real_files_once(self):
        first = conversation("Trip", pinned=True, sidebar_folder="work")
        second = conversation("Trip", sidebar_folder="work")
        history = [first, new_chat(), second, conversation("chats"), conversation("orphan", sidebar_folder="gone")]
        atomic_json(self.root / "chats.json", history)
        atomic_json(self.root / "folders.json", [dict(id="work", name="Work", open=False)])
        chats, folders = self.store.load()
        self.assertFalse((self.root / "chats.json").exists())
        self.assertEqual(read_json(self.root / "chats.json.bak"), history)
        self.assertEqual(len(chats), 4)
        self.assertFalse(folders[0]["open"])
        self.assertNotIn("pinned", chats[0])
        self.assertNotIn("sidebar_folder", read_json(self.root / "Work/Trip.json"))
        self.assertEqual(read_json(self.root / "Work/Trip (2).json")["id"], second["id"])
        self.assertNotIn("sidebar_folder", chats[-1])
        self.assertEqual(ChatStore(self.root).load(), (chats, folders))
        self.store.delete(first["id"], chats[1:], folders)
        self.assertEqual(ChatStore(self.root).load()[0], chats[1:])

    def test_failed_conversion_keeps_the_old_history_and_retries(self):
        old = [conversation("Alpha"), conversation("Bravo")]
        atomic_json(self.root / "chats.json", old)
        atomic_json(self.root / "folders.json", [dict(id="f", name="F")])
        with patch.object(self.store, "save_order", side_effect=OSError("disk full")):
            self.store.load()
        self.assertTrue(self.store.problems)
        self.assertEqual(read_json(self.root / "chats.json"), old)
        self.assertFalse((self.root / "Alpha.json").exists())
        self.assertFalse((self.root / "F").exists())
        self.assertEqual(ChatStore(self.root).load()[0], old)

    def test_edit_only_writes_the_affected_file(self):
        chats = [conversation("A"), conversation("B")]
        for chat in chats:
            self.store.save(chat, chats, [])
        chats[0]["messages"][0]["content"] = "edited"
        with patch("gui.chat_store.atomic_json", wraps=atomic_json) as write:
            self.store.save(chats[0], chats, [])
            write.assert_called_once_with(self.root / "A.json", chats[0])
        self.assertEqual(ChatStore(self.root).load()[0], chats)

    def test_external_replacement_survives_stale_save_rename_and_delete(self):
        chat = conversation("Open")
        self.store.save(chat, [chat], [])
        path = self.store.paths[chat["id"]]
        replacement = conversation("Edited elsewhere")
        atomic_json(path, replacement)
        for title in ("Open", "Renamed"):
            chat["title"] = title
            with self.assertRaisesRegex(OSError, "changed outside"):
                self.store.save(chat, [chat], [])
        with self.assertRaisesRegex(OSError, "changed outside"):
            self.store.delete(chat["id"], [], [])
        self.assertEqual(read_json(path), replacement)
        self.assertFalse((self.root / "Renamed.json").exists())

    def test_invalid_message_collections_are_isolated_on_startup(self):
        atomic_json(self.root / "Good.json", conversation("Good"))
        for key, value in (("images", 1), ("files", True), ("activity", {}), ("tools", [None])):
            chat = conversation(key)
            chat["messages"][0].update(status="generating", **{key: value})
            atomic_json(self.root / f"{key}.json", chat)
        for lazy in (True, False):
            chats, _ = self.store.load(lazy=lazy)
            self.assertEqual([c["title"] for c in chats], ["Good"])
            self.assertEqual(len(self.store.problems), 4)

    def test_same_titles_reserved_names_and_renaming(self):
        chats = [conversation(name) for name in ("../notes", "CON", "Title", "Title", ".", "folders", "a:b", "🦉" * 100)]
        for chat in chats:
            self.store.save(chat, chats, [])
        for path in self.store.paths.values():
            self.assertEqual(path.parent, self.root)
            self.assertTrue(path.is_file())
        self.assertEqual(len(set(self.store.paths.values())), len(chats))
        chats[2]["title"] = "Renamed"
        self.store.save(chats[2], chats, [])
        self.assertFalse((self.root / "Title.json").exists())
        self.assertTrue((self.root / "Renamed.json").is_file())
        self.assertEqual(ChatStore(self.root).load()[0], chats)

    def test_rebuild_from_disk_without_index_and_skip_corrupt_file(self):
        atomic_json(self.root / "media/bad.json", conversation("Ignore"))
        atomic_json(self.root / "comparisons/other.json", conversation("Ignore"))
        atomic_json(self.root / "Outer/Inner/Test.json", conversation("Test"))
        (self.root / "broken.json").write_text("{")
        chats, folders = self.store.load()
        self.assertEqual(len(chats), 1)
        self.assertEqual([f["name"] for f in folders], ["Outer", "Inner"])
        self.assertEqual(chats[0]["sidebar_folder"], folders[1]["id"])
        self.assertEqual(folders[1]["parent"], folders[0]["id"])
        self.assertTrue(self.store.problems)
        self.assertEqual((self.root / "broken.json").read_text(), "{")

    def test_directory_rename_and_external_move_keep_chat_identity(self):
        outer = chat_order.new_folder("Outer")
        inner = chat_order.new_folder("Inner", outer["id"])
        folders = [outer, inner]
        self.store.organise([], folders)
        chat = conversation("Test", sidebar_folder=inner["id"])
        self.store.save(chat, [chat], folders)
        outer["name"] = "New"
        self.store.organise([chat], folders)
        path = self.root / "New/Inner/Test.json"
        self.assertEqual(self.store.paths[chat["id"]], path)
        path.rename(self.root / "Test.json")
        self.assertNotIn("sidebar_folder", ChatStore(self.root).load()[0][0])

    def test_failed_folder_change_restores_files(self):
        folder = chat_order.new_folder("Family")
        chat = conversation("Test")
        self.store.save(chat, [chat], [])
        self.store.organise([chat], [folder])
        chat["sidebar_folder"] = folder["id"]
        with patch.object(self.store, "save_order", side_effect=OSError("disk full")), self.assertRaises(OSError):
            self.store.organise([chat], [folder])
        self.assertTrue((self.root / "Test.json").is_file())
        self.assertFalse((self.root / "Family/Test.json").exists())
        self.assertNotIn("sidebar_folder", ChatStore(self.root).load()[0][0])

    def test_folder_deletion_never_deletes_unknown_files(self):
        folder = chat_order.new_folder("Family")
        self.store.organise([], [folder])
        extra = self.root / "Family/photo.txt"
        extra.write_text("Keep me")
        with self.assertRaises(OSError):
            self.store.organise([], [])
        self.assertEqual(extra.read_text(), "Keep me")

    def test_unsafe_or_duplicate_folders_are_refused(self):
        for name in ("../Outside", "a/b", "a\\b", "NUL", "media", "comparisons", ".hidden", "bad:folder"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.store.organise([], [chat_order.new_folder(name)])
        with self.assertRaises(ValueError):
            self.store.organise([], [chat_order.new_folder("Same"), chat_order.new_folder("same")])

    def test_links_are_never_followed(self):
        folder = chat_order.new_folder("Family")
        self.store.organise([], [folder])
        path = self.root / "Family"
        path.rmdir()
        try:
            path.symlink_to(self.root.parent, target_is_directory=True)
        except OSError:
            self.skipTest("Cannot create directory links")
        chat = conversation("Escape", sidebar_folder=folder["id"])
        with self.assertRaises(ValueError):
            self.store.save(chat, [chat], [folder])
        self.assertFalse((self.root.parent / "Escape.json").exists())
        self.assertEqual(ChatStore(self.root).load(), ([], []))
