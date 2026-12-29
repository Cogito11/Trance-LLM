"""Chat files, nested sidebar folders and dragging them around."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_message_footer import FooterCase, saved_chat  # noqa: E402

from gui import chat_order  # noqa: E402
from gui.chat_store import ChatStore  # noqa: E402
from gui.widgets import KIND_ROLE, REPLYING_ROLE  # noqa: E402


class OrderTests(unittest.TestCase):
    def setUp(self):
        self.chats = [{"id": name} for name in "abcd"]
        self.folders = [{"id": "f", "name": "F", "open": True}, {"id": "g", "name": "G", "open": False}]

    def shown(self, **options):
        return [(r[0], r[1]["id"] if r[0] != "section" else r[1]) for r in chat_order.rows(self.chats, self.folders, **options)]

    def test_without_folders_the_list_is_only_the_chats(self):
        self.assertEqual(chat_order.rows(self.chats, []), [("chat", c, 0) for c in self.chats])

    def test_collapsed_parent_hides_its_subtree(self):
        self.folders[0]["parent"] = "g"
        self.chats[0]["sidebar_folder"] = "f"
        self.assertEqual(self.shown()[0:2], [("folder", "g"), ("section", "chats")])
        self.assertEqual(self.shown(expand_all=True)[:3], [("folder", "g"), ("folder", "f"), ("chat", "a")])

    def test_a_chat_dropped_beside_another_joins_its_part(self):
        self.chats[3]["sidebar_folder"] = "f"
        chat_order.move_chat(self.chats, "a", "f", beside="d", after=True)
        self.assertEqual([c["id"] for c in self.chats], list("bcda")); self.assertEqual(self.chats[3]["sidebar_folder"], "f")
        chat_order.move_chat(self.chats, "a", beside="b")
        self.assertEqual([c["id"] for c in self.chats], list("abcd")); self.assertNotIn("sidebar_folder", self.chats[0])

    def test_a_chat_dropped_on_a_heading_goes_to_the_top_or_end_of_that_part(self):
        for c in self.chats[1:3]: c["sidebar_folder"] = "f"
        chat_order.move_chat(self.chats, "d", "f")
        self.assertEqual([c["id"] for c in self.chats], list("adbc"))
        chat_order.move_chat(self.chats, "a", "f", after=True)
        self.assertEqual([c["id"] for c in self.chats], list("dbca"))

    def test_folder_cannot_be_moved_into_its_own_descendant(self):
        chat_order.move_folder(self.folders, "g", "f", False)
        self.assertEqual([f["id"] for f in self.folders], ["g", "f"])
        chat_order.move_folder(self.folders, "g", "f", None)
        with self.assertRaises(ValueError):
            chat_order.move_folder(self.folders, "f", "g", None)


class SidebarTests(FooterCase):
    def setUp(self):
        super().setUp()
        chats = []
        for n, title in enumerate(("Alpha", "Bravo", "Charlie", "Delta")):
            chat = saved_chat(); chat["id"] = title.lower(); chat["title"] = title
            chats.append(chat)
        self.w = self.window(chats); self.settle()
        self.lst = self.w.chat_list

    def labels(self):
        return [self.lst.item(row).text() for row in range(self.lst.count()) if not self.lst.item(row).isHidden()]

    def item(self, label):
        return next(self.lst.item(r) for r in range(self.lst.count()) if self.lst.item(r).text() == label)

    def centre(self, label, dy=0):
        rect = self.lst.visualItemRect(self.item(label))
        return QPoint(rect.left() + 40, rect.center().y() + dy)

    def click(self, point):
        QTest.mouseClick(self.lst.viewport(), Qt.MouseButton.LeftButton, pos=point); self.settle()

    def drag(self, label, onto):
        view, start = self.lst.viewport(), self.centre(label)
        QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=start)
        for point in (start + QPoint(0, 30), onto):
            QApplication.sendEvent(view, QMouseEvent(QEvent.Type.MouseMove, QPointF(point), QPointF(view.mapToGlobal(point)),
                                                     Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
        QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=onto); self.settle()

    def folder(self, name, *chats):
        self.w._ask_new_folder(); self.w.rename_prompt.input.setText(name); self.w.rename_prompt._submit()
        folder = next(f for f in self.w.folders if f["name"] == name)
        for chat in reversed(chats): self.w._chat_dropped(chat, "folder", folder["id"], False)
        self.settle()
        return folder["id"]

    def saved(self):
        return [c["id"] for c in ChatStore(self.state).load()[0]]

    def test_folder_button_beside_search_and_search_icon_present(self):
        button, search = self.w.new_folder_button, self.w.chat_search
        self.assertGreater(button.x(), search.geometry().right())
        self.assertAlmostEqual(button.geometry().center().y(), search.geometry().center().y(), delta=1)
        self.assertEqual(button.accessibleName(), "New folder")
        with patch.object(self.w, "_ask_new_folder") as create:
            button.click()
            create.assert_called_once_with()
        self.assertFalse(self.w.search_icon.icon().isNull())

    def test_clicking_a_row_still_opens_it_after_rows_have_moved(self):
        self.folder("Work", "delta")
        self.click(self.centre("Delta")); self.assertEqual(self.w.current_chat["id"], "delta")
        self.click(self.centre("Bravo")); self.assertEqual(self.w.current_chat["id"], "bravo")

    def test_a_folder_is_made_filled_collapsed_and_remembered(self):
        folder = self.folder("Work", "bravo", "delta")
        self.assertEqual(self.labels(), ["Work", "Bravo", "Delta", "CHATS", "Alpha", "Charlie"])
        self.click(self.centre("Work")); self.assertEqual(self.labels(), ["Work", "CHATS", "Alpha", "Charlie"])
        again = self.window(); self.settle()
        self.assertEqual([(f["name"], f["open"]) for f in again.folders], [("Work", False)])
        self.assertEqual(next(c for c in again.chats if c["id"] == "bravo")["sidebar_folder"], folder)

    def test_a_search_looks_inside_closed_folders(self):
        self.folder("Work", "bravo"); self.click(self.centre("Work"))
        self.w.chat_search.setText("brav"); self.settle()
        self.assertEqual(self.labels(), ["Work", "Bravo"])
        self.w.chat_search.setText("zzz"); self.settle(); self.assertFalse(self.lst.isVisibleTo(self.w))
        self.w.chat_search.clear(); self.settle(); self.assertEqual(self.labels(), ["Work", "CHATS", "Alpha", "Charlie", "Delta"])

    def test_dragging_reorders_and_files_chats_without_opening_them(self):
        self.drag("Delta", self.centre("Bravo", -8))
        self.assertEqual(self.labels(), ["Alpha", "Delta", "Bravo", "Charlie"]); self.assertEqual(self.saved(), ["alpha", "delta", "bravo", "charlie"])
        self.assertEqual(self.w.current_chat["id"], "alpha")
        self.folder("Work")
        self.drag("Charlie", self.centre("Work"))
        self.assertEqual(self.labels(), ["Work", "Charlie", "CHATS", "Alpha", "Delta", "Bravo"])
        self.drag("Charlie", self.centre("Delta", 8))
        self.assertEqual(self.labels(), ["Work", "CHATS", "Alpha", "Delta", "Charlie", "Bravo"])
        self.assertEqual(self.w.current_chat["id"], "alpha")

    def test_nested_drag_and_search(self):
        self.folder("One")
        self.folder("Two", "delta")
        self.drag("Two", self.centre("One"))
        self.assertEqual(self.w.chat_store.paths["delta"], self.state / "One/Two/Delta.json")
        self.click(self.centre("One"))
        self.w.chat_search.setText("delta")
        self.assertEqual(self.labels(), ["One", "Two", "Delta"])
        self.w.chat_search.clear()
        self.click(self.centre("One"))
        self.drag("Two", self.centre("CHATS"))
        self.assertEqual(self.w.chat_store.paths["delta"], self.state / "Two/Delta.json")
        self.assertTrue(self.w.chat_store.paths["delta"].is_file())

    def test_folders_are_dragged_among_themselves(self):
        self.folder("One"); self.folder("Two")
        self.drag("Two", self.centre("One", -8))
        self.assertEqual([f["name"] for f in self.w.folders], ["Two", "One"])

    def test_escape_abandons_a_drag(self):
        view, start = self.lst.viewport(), self.centre("Delta")
        QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=start)
        point = self.centre("Alpha", -8)
        QApplication.sendEvent(view, QMouseEvent(QEvent.Type.MouseMove, QPointF(point), QPointF(view.mapToGlobal(point)),
                                                 Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
        QTest.keyClick(self.lst, Qt.Key.Key_Escape)
        QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=point); self.settle()
        self.assertEqual(self.labels(), ["Alpha", "Bravo", "Charlie", "Delta"]); self.assertEqual(self.w.current_chat["id"], "alpha")

    def test_the_menus_move_rename_and_delete(self):
        def pick(*path):
            class Menu(QMenu):
                def exec(menu, *_args):
                    actions = menu.actions()
                    for label in path[:-1]: actions = next(a for a in actions if a.text() == label).menu().actions()
                    return next(a for a in actions if a.text() == path[-1])
            return patch("gui.app.QMenu", Menu)
        folder = self.folder("Work")
        with pick("New subfolder"): self.w._show_folder_menu(folder, QPoint(0, 0))
        self.w.rename_prompt.input.setText("R&D"); self.w.rename_prompt._submit(); self.settle()
        self.drag("Bravo", self.centre("R&D"))
        self.assertTrue((self.state / "Work/R&D/Bravo.json").is_file())
        with pick("Show in folder"), patch("PySide6.QtGui.QDesktopServices.openUrl", return_value=True) as opened:
            self.w._show_chat_menu("bravo", QPoint(0, 0))
            self.assertEqual(Path(opened.call_args.args[0].toLocalFile()), self.state / "Work/R&D")
        with pick("Rename folder"): self.w._show_folder_menu(folder, QPoint(0, 0))
        self.assertEqual(self.w.rename_prompt.title.text(), "Rename folder")
        self.w.rename_prompt.input.setText("Lab"); self.w.rename_prompt._submit(); self.settle()
        self.assertEqual(self.labels()[0], "Lab")
        with pick("Delete folder"): self.w._show_folder_menu(folder, QPoint(0, 0))
        self.settle()
        self.assertTrue((self.state / "R&D/Bravo.json").is_file()); self.assertEqual(len(self.w.chats), 4)
        self.w._rename_chat("alpha"); self.assertEqual(self.w.rename_prompt.title.text(), "Rename chat"); self.w.rename_prompt.dismiss()

    def test_a_closed_folder_shows_the_reply_being_written_inside_it(self):
        folder = self.folder("Work", "bravo"); self.click(self.centre("Work"))
        chat = next(c for c in self.w.chats if c["id"] == "bravo")
        self.w.operation, self.w.reply_chat, self.w._busy = "chat", chat, True
        self.w._refresh_chats()
        self.assertTrue(self.item("Work").data(REPLYING_ROLE))
        self.w._toggle_folder(folder); self.assertFalse(self.item("Work").data(REPLYING_ROLE)); self.assertTrue(self.item("Bravo").data(REPLYING_ROLE))
        self.w.operation = self.w.reply_chat = None; self.w._busy = False

    def test_deleting_a_chat_opens_the_one_listed_beside_it(self):
        self.folder("Work", "delta"); self.click(self.centre("Delta"))
        self.w._delete_chat("delta"); self.settle()
        self.assertEqual(self.w.current_chat["id"], "alpha")

    def test_nothing_changes_if_it_cannot_be_saved(self):
        with patch("gui.chat_store.atomic_json", side_effect=OSError("disk full")): self.w._name_folder("newfolder:", "Work")
        self.settle()
        self.assertEqual(self.labels(), ["Alpha", "Bravo", "Charlie", "Delta"]); self.assertFalse((self.state / "Work").exists())

    def test_moving_a_streaming_chat_keeps_saving_in_its_new_location(self):
        w = self.w
        w.engine.loaded_model = "/unused-model.bin"
        w._active_model_changed()
        w.composer.setPlainText("One more")
        w._send_chat()
        parent = self.folder("Outer")
        child = self.folder("Inner", "alpha")
        w._folder_dropped(child, parent, None)
        w._toggle_folder(parent)
        self.assertTrue(self.item("Outer").data(REPLYING_ROLE))
        w._select_chat(1)
        w._delta("Final words")
        w._finished({"reason": "stop", "generated_tokens": 2})
        self.assertFalse((self.state / "Alpha.json").exists())
        store = ChatStore(self.state)
        chats, _ = store.load()
        self.assertEqual(store.paths["alpha"], self.state / "Outer/Inner/Alpha.json")
        self.assertEqual(next(c for c in chats if c["id"] == "alpha")["messages"][-1]["content"], "Final words")

    def test_switching_saved_chats_reuses_rows_and_skips_media_collection(self):
        item = self.item("Alpha")
        with patch.object(self.w, "_collect_media") as collect:
            self.w._select_chat(1)
            self.w._select_chat(0)
            self.assertIs(self.item("Alpha"), item)
            collect.assert_not_called()

    def test_rows_that_are_not_chats_open_nothing(self):
        self.folder("Work", "bravo")
        rows = [self.lst.item(r).data(KIND_ROLE) for r in range(self.lst.count())]
        self.assertEqual(rows, ["folder", "chat", "section", "chat", "chat", "chat"])
        self.click(self.centre("CHATS")); self.assertEqual(self.w.current_chat["id"], "alpha")


if __name__ == "__main__":
    unittest.main()
