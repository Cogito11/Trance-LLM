"""Choosing a chat's workspace, folders elsewhere on the computer, and what happens to them when chats are deleted."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_tool_window import Case, call  # noqa: E402

from gui import storage, workspace_queries  # noqa: E402
from gui.workspace import (Workspace, WorkspaceError, create_workspace, delete_workspace, export_workspaces, folder_for,  # noqa: E402
                           folder_problem, list_workspaces)


class FolderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve(); self.base = self.root / "Workspace"

    def test_a_picked_folder_is_remembered_and_tampered_history_is_not(self):
        chat = {"id": "0123456789abcdef", "title": "t", "workspace": "shared notes", "workspace_chosen": True}
        self.assertEqual(folder_for(chat), "shared notes")
        for bad in ("..", ".", "a/b", "a\\b", "", "x\x00", "con"):
            chat = {"id": "0123456789abcdef", "title": "t", "workspace": bad, "workspace_chosen": True}
            self.assertEqual(folder_for(chat), "t-01234567", repr(bad))
            self.assertNotIn("workspace_chosen", chat)

    def test_new_folders_get_safe_unused_names(self):
        self.assertEqual(create_workspace(self.base, "My Project!"), "my-project")
        self.assertEqual(create_workspace(self.base, "My Project!"), "my-project-2")
        self.assertEqual(create_workspace(self.base, "../.."), "workspace")

    def test_listing_exporting_and_deleting(self):
        create_workspace(self.base, "a"); (self.base / "a" / "one.txt").write_text("1")
        (self.base / "a" / "sub").mkdir(); (self.base / "a" / "sub" / "two.txt").write_text("22")
        outside = self.root / "outside"; outside.mkdir(); (outside / "keep.txt").write_text("keep")
        try: (self.base / "a" / "link").symlink_to(outside, target_is_directory=True)
        except OSError: pass
        rows = list_workspaces(self.base)
        self.assertEqual([(r["name"], r["files"], r["bytes"]) for r in rows], [("a", 2, 3)])
        target = self.root / "out.zip"
        self.assertEqual(export_workspaces(self.base, ["a", ".."], target), 2)
        with zipfile.ZipFile(target) as archive: self.assertEqual(sorted(archive.namelist()), ["a/one.txt", "a/sub/two.txt"])
        delete_workspace(self.base, "a")
        self.assertFalse((self.base / "a").exists()); self.assertEqual((outside / "keep.txt").read_text(), "keep")
        with self.assertRaises(WorkspaceError): delete_workspace(self.base, "..")

    def test_export_inside_workspace_skips_itself_and_leaves_unrelated_partial_files_alone(self):
        folder = self.base / "example"
        folder.mkdir(parents=True)
        target = folder / "out.zip"
        target.write_bytes(b"previous export")
        partial = folder / "out.zip.part"
        partial.write_bytes(b"do not replace")
        self.assertEqual(export_workspaces(self.base, ["example"], target), 1)
        self.assertEqual(partial.read_bytes(), b"do not replace")
        with zipfile.ZipFile(target) as archive:
            self.assertEqual(archive.namelist(), ["example/out.zip.part"])

    def test_broad_hidden_system_and_app_folders_are_refused(self):
        fine = self.root / "project"; fine.mkdir(); hidden = self.root / ".secrets"; hidden.mkdir()
        app = self.root / "app"; (app / "Settings").mkdir(parents=True)
        self.assertEqual(folder_problem(fine, [app]), "")
        refused = [self.root.anchor, Path.home(), Path.home().parent, hidden, app, app / "Settings", self.root, self.root / "missing", "relative"]
        refused += ["\\\\?\\C:\\Windows", "\\\\server\\share"]
        if os.name != "nt": refused += ["/etc", "/usr/lib", "/var", "/var/log", "/run"]
        for path in refused: self.assertTrue(folder_problem(path, [app]), str(path))

    def test_a_second_spelling_of_a_name_is_refused(self):
        folder = self.root / "project"; folder.mkdir()
        (folder / ".env").write_text("KEY=1"); (folder / "notes~1.txt").write_text("real"); (folder / "caf\u00e9.txt").write_text("real")
        ws = Workspace.at(folder)
        self.assertEqual(ws.read("notes~1.txt"), "real"); self.assertEqual(ws.read("caf\u00e9.txt"), "real")
        # What Windows (short names) and macOS (ignored characters) would do: the path exists but no entry has that name.
        with patch("gui.workspace.os.path.lexists", return_value=True):
            for alias in ("ENV~1", "ATTACH~1/a.csv", "\u200c.env", "attach\u200cments/a.csv"):
                with self.assertRaises(WorkspaceError, msg=repr(alias)): ws.read(alias)
                with self.assertRaises(WorkspaceError, msg=repr(alias)): ws.plan_create(alias, "x")

    def test_an_outside_folder_keeps_hidden_files_out_of_reach(self):
        folder = self.root / "project"; (folder / ".git").mkdir(parents=True); (folder / "node_modules").mkdir()
        (folder / ".env").write_text("KEY=1"); (folder / ".git" / "config").write_text("c"); (folder / "node_modules" / "x.js").write_text("x")
        (folder / "main.py").write_text("print(1)\n")
        ws = Workspace.at(folder)
        self.assertEqual(ws.list_files()[0], [("main.py", 9)])
        self.assertIn("No matches", workspace_queries.search(lambda: ws, {"query":"KEY"}, True))
        for path in (".env", ".git/config", "sub/.hidden"):
            with self.assertRaises(WorkspaceError): ws.read(path)
            with self.assertRaises(WorkspaceError): ws.plan_create(path, "x")
        ws.apply(ws.plan_edit("main.py", "1", "2")); self.assertEqual((folder / "main.py").read_text(), "print(2)\n")
        (folder / "main.py").unlink(); (folder / "node_modules" / "x.js").unlink()
        import shutil; shutil.rmtree(folder)
        with self.assertRaises(WorkspaceError): ws.plan_create("new.txt", "x")            # a deleted folder is not made again
        self.assertFalse(folder.exists())


class PickerTests(Case):
    def setUp(self):
        super().setUp()
        self.outside = tempfile.TemporaryDirectory(); self.addCleanup(self.outside.cleanup)
        self.project = Path(self.outside.name).resolve() / "project"; self.project.mkdir()

    def make(self, path="notes.md", content="# Notes\n"):
        self.switch("create_file")
        self.send(); self.asks(call("create_file", {"path": path, "content": content}))
        self.w.approval_prompt.approve_button.click(); self.answers()
        self.switch("create_file")

    def rows(self):
        return [self.w.workspace_prompt.list.item(i).text() for i in range(self.w.workspace_prompt.list.count())]

    def pick(self, name):
        from PySide6.QtCore import Qt
        listing = self.w.workspace_prompt.list
        for i in range(listing.count()):
            if listing.item(i).data(Qt.ItemDataRole.UserRole) == name: listing.setCurrentRow(i)
        self.w.workspace_prompt.use_button.click()

    def test_a_new_chat_can_carry_on_in_a_deleted_chats_folder(self):
        w = self.w
        self.make(); first = w.current_chat["workspace"]
        w._delete_chat(w.current_chat["id"]); w.chat_delete_prompt.keep_button.click()
        w._new_chat()
        w.agent_tools.folder_button.click()
        self.assertTrue(w.workspace_prompt.isVisible())
        self.assertTrue(any(first in row and "no chat uses it" in row for row in self.rows()), self.rows())
        self.pick(first)
        self.assertEqual((w.current_chat["workspace"], w.current_chat["workspace_chosen"]), (first, True))
        self.assertIn(first, w.agent_tools.folder_name())
        self.switch("read_file"); self.send("read"); self.asks(call("read_file", {"path": "notes.md"}))
        self.assertEqual(w.current_chat["messages"][-1]["tools"][0]["result"], "# Notes\n")
        self.answers()
        w._apply_rename(w.current_chat["id"], "Another name")
        self.assertEqual(w.current_chat["workspace"], first)                      # a picked folder keeps its name
        self.assertTrue((w.workspace_dir / first / "notes.md").is_file())

    def test_a_shared_folder_is_not_renamed_or_deleted_under_the_other_chat(self):
        w = self.w
        self.make(); original = w.current_chat; folder = original["workspace"]
        w._new_chat(); self.send("hi"); self.answers()
        w._set_workspace(w.current_chat, name=folder); second = w.current_chat
        w._apply_rename(original["id"], "Renamed original")
        self.assertEqual(original["workspace"], folder)
        w._delete_chat(original["id"])
        self.assertFalse(w.chat_delete_prompt.isVisible()); self.assertNotIn(original, w.chats)
        w.current_chat = second; w._display_chat()
        w._delete_chat(second["id"])
        self.assertTrue(w.chat_delete_prompt.isVisible())                        # now it is the last one using it
        w.chat_delete_prompt.delete_button.click()
        self.assertFalse((w.workspace_dir / folder).exists())

    def test_cancelling_the_delete_keeps_the_chat_and_an_empty_chat_is_not_asked_about(self):
        w = self.w
        self.make(); chat = w.current_chat
        w._delete_chat(chat["id"]); w.chat_delete_prompt.cancel_button.click()
        self.assertIn(chat, w.chats)
        w._new_chat(); self.send("hi"); self.answers(); other = w.current_chat
        w._delete_chat(other["id"])
        self.assertFalse(w.chat_delete_prompt.isVisible()); self.assertNotIn(other, w.chats)

    def test_a_folder_elsewhere_is_used_and_never_renamed_or_deleted(self):
        w = self.w
        self.make(); chat = w.current_chat
        w.agent_tools.approval.setCurrentIndex(2)
        with patch("gui.app.QFileDialog.getExistingDirectory", return_value=str(self.project)):
            w.agent_tools.folder_button.click(); w.workspace_prompt.folder_button.click()
        self.assertEqual(chat["workspace_path"], str(self.project))
        self.assertEqual(w.agent_tools.approval.currentIndex(), 0)                 # a new folder asks again
        self.switch("create_file"); self.send("write")
        self.asks(call("create_file", {"path": "out.txt", "content": "hi"}))
        self.assertIn(str(self.project), w.approval_prompt.note.text())
        w.approval_prompt.approve_button.click(); self.answers()
        self.assertEqual((self.project / "out.txt").read_text(), "hi")
        w._apply_rename(chat["id"], "New title")
        self.assertTrue(self.project.is_dir()); self.assertNotIn("workspace", chat)
        w._duplicate_chat(chat["id"]); self.assertEqual(w.chats[0]["workspace_path"], str(self.project))
        w._delete_chat(chat["id"])
        self.assertFalse(w.chat_delete_prompt.isVisible()); self.assertTrue((self.project / "out.txt").is_file())

    def test_the_apps_own_folder_cannot_be_chosen_or_slipped_in_through_history(self):
        w = self.w; chat = w.current_chat
        w.state_dir.mkdir(parents=True, exist_ok=True)
        w._use_external_folder(chat, str(w.state_dir))
        self.assertNotIn("workspace_path", chat); self.assertIn("app", w.statusBar().currentMessage())
        chat["workspace_path"] = str(w.state_dir)
        self.switch("list_files"); self.send("list"); self.asks(call("list_files", {}))
        record = chat["messages"][-1]["tools"][0]
        self.assertEqual(record["status"], "error"); self.answers()

    def test_going_back_to_the_chats_own_folder(self):
        w = self.w
        self.make(); chat = w.current_chat; own = chat["workspace"]
        w._set_workspace(chat, path=str(self.project))
        w.agent_tools.folder_button.click(); self.pick(own)
        self.assertEqual(chat["workspace"], own)
        self.assertNotIn("workspace_path", chat); self.assertNotIn("workspace_chosen", chat)

    def test_the_folder_cannot_change_under_a_reply(self):
        w = self.w; self.send("go")
        w._set_busy(True); w.operation = "chat"
        with patch.object(w, "_busy", True):
            w.agent_tools.folder_button.click()
        self.assertFalse(w.workspace_prompt.isVisible()); self.answers()

    def test_settings_lists_exports_and_deletes_folders(self):
        w = self.w
        self.make(); name = w.current_chat["workspace"]
        w._show_page(w.pages.indexOf(w.settings_page))
        self.assertIn("1 folder", w.settings_page.workspaces_card.summary.text())
        w.settings_page.workspaces_card.manage_button.click()
        prompt = w.workspace_prompt
        self.assertTrue(prompt.isVisible()); self.assertTrue(any(name in row and "used by" in row for row in self.rows()))
        prompt.list.setCurrentRow(0)
        target = Path(self.outside.name) / "export"
        with patch("gui.app.QFileDialog.getSaveFileName", return_value=(str(target), "")): prompt.export_button.click()
        with zipfile.ZipFile(f"{target}.zip") as archive: self.assertEqual(archive.namelist(), [f"{name}/notes.md"])
        prompt.delete_button.click()
        self.assertTrue((w.workspace_dir / name).exists()); self.assertIn("still used", prompt.note.text())
        prompt.delete_button.click()
        self.assertFalse((w.workspace_dir / name).exists())
        self.assertEqual(self.rows(), [])


if __name__ == "__main__":
    unittest.main()
