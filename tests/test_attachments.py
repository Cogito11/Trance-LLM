"""Attached text files: reading them, the workspace copy, what the model is sent, and viewing pictures again."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QMimeData, QUrl
from PySide6.QtGui import QImage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_multimodal_window import WindowCase  # noqa: E402
from test_tool_window import call, pump  # noqa: E402

from gui import agent_tools, attachments, documents, media, storage  # noqa: E402
from gui.workspace import Workspace, WorkspaceError, safe_name  # noqa: E402


class DocumentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def load(self, name, data: bytes):
        path = self.root / name; path.write_bytes(data)
        return documents.load_document(str(path))

    def test_text_in_the_usual_encodings_is_read_and_kept_as_utf8(self):
        for name, data, text in (("a.txt", "café\n".encode(), "café\n"), ("b.csv", "a,b\r\n1,2\r\n".encode("utf-16"), "a,b\r\n1,2\r\n"),
                                 ("c.log", "naïve".encode("cp1252"), "naïve"), ("Makefile", b"all:\n\techo\n", "all:\n\techo\n")):
            loaded = self.load(name, data)
            self.assertEqual((loaded["data"].decode("utf-8-sig"), loaded["chars"], loaded["name"]), (text, len(text), name))

    def test_binary_files_and_invalid_pdfs_are_refused_in_words(self):
        for name, data, word in (("a.zip", b"PK\x03\x04\x00\x00", "not a text file"), ("a.pdf", b"%PDF-1.7\nhello", "PDF"),
                                 ("a.bin", bytes(range(1, 32)) * 20, "not a text file")):
            with self.assertRaises(ValueError) as caught: self.load(name, data)
            self.assertIn(word, str(caught.exception))
        with patch.object(documents, "MAX_DOCUMENT_BYTES", 10), self.assertRaises(ValueError) as caught: self.load("big.txt", b"x" * 11)
        self.assertIn("larger than", str(caught.exception))

    def prompt(self, *sizes):
        return [{"role": "user", "content": f"question {i}", "files": [{"file": f"{i}", "name": f"{i}.txt", "chars": n, "path": f"attachments/{i}.txt"}]}
                for i, n in enumerate(sizes)]

    def expand(self, prompt, inline=True, window=8192, can_read=True, there=True):
        return documents.expand(prompt, lambda e: "x" * e["chars"], inline=inline, window=window, can_read=can_read, present=lambda _p: there)

    def test_small_files_go_in_the_prompt_and_large_ones_are_only_named(self):
        per_file, _total = documents.budget(8192)
        out, unseen = self.expand(self.prompt(10, per_file + 1))
        self.assertIn("xxxxxxxxxx", out[0]["content"]); self.assertIn("saved in the workspace as attachments/0.txt", out[0]["content"])
        self.assertTrue(out[0]["content"].endswith("question 0"))
        self.assertNotIn("xxxxxxxxxx", out[1]["content"]); self.assertIn("read_file", out[1]["content"])
        self.assertEqual(unseen, []); self.assertNotIn("files", out[0])

    def test_the_newest_files_get_the_room(self):
        per_file, total = documents.budget(8192)
        out, _ = self.expand(self.prompt(per_file, per_file, per_file))
        included = ["x" * 100 in turn["content"] for turn in out]
        self.assertEqual(included, [False, False, True] if 2 * per_file > total else [False, True, True])

    def test_the_setting_and_the_tools_change_what_the_model_is_told(self):
        out, unseen = self.expand(self.prompt(10), inline=False)
        self.assertNotIn("xxxxxxxxxx", out[0]["content"]); self.assertIn("read_file", out[0]["content"]); self.assertEqual(unseen, [])
        out, unseen = self.expand(self.prompt(10), inline=False, can_read=False)
        self.assertIn("Read files", out[0]["content"]); self.assertEqual(unseen, ["0.txt"])
        out, unseen = self.expand(self.prompt(10), inline=False, there=False)
        self.assertIn("no copy in the workspace", out[0]["content"]); self.assertNotIn("attachments/", out[0]["content"])

    def test_a_fence_in_the_file_cannot_close_the_fence_around_it(self):
        out, _ = documents.expand([{"role": "user", "content": "", "files": [{"file": "a", "name": "n.md", "chars": 9}]}],
                                  lambda _e: "```\nhi\n```", inline=True, window=8192, can_read=False, present=lambda _p: False)
        self.assertIn("````markdown\n```\nhi\n```\n````", out[0]["content"])

    def test_files_stay_with_their_message_in_history(self):
        entry = {"file": "ab.txt", "name": "a.txt", "chars": 3}
        messages = [{"role": "user", "content": "", "files": [entry]}, {"role": "assistant", "content": "ok", "status": "complete"}]
        prompt = storage.prompt_messages(messages, "next")
        self.assertEqual([f["name"] for f in prompt[0]["files"]], ["a.txt"]); self.assertNotIn("files", prompt[-1])
        self.assertEqual(media.message_files(messages[0]), {"ab.txt"})


class AttachmentWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.ws = Workspace(Path(self.temp.name), "chat-0000")

    def test_names_are_made_safe_and_never_overwrite(self):
        self.assertEqual(self.ws.add_attachment("data.csv", b"1"), "attachments/data.csv")
        self.assertEqual(self.ws.add_attachment("data.csv", b"1"), "attachments/data.csv")          # the same file again
        self.assertEqual(self.ws.add_attachment("data.csv", b"2"), "attachments/data-2.csv")
        self.assertEqual(safe_name("../../.env"), "env"); self.assertEqual(safe_name("CON.txt"), "CON_.txt")
        self.assertEqual(safe_name('a<b>:"c".md'), "a_b___c_.md"); self.assertLess(len(safe_name("é" * 300 + ".txt").encode()), 120)

    def test_the_model_can_work_on_attachments_like_any_file(self):
        self.ws.add_attachment("a.txt", b"hello")
        self.ws.apply(self.ws.plan_edit("attachments/a.txt", "hello", "bye"))
        self.ws.apply(self.ws.plan_create("attachments/b.txt", "x"))
        self.ws.apply(self.ws.plan_folder("attachments/sub"))
        self.ws.apply(self.ws.plan_rename("attachments/a.txt", "attachments/sub/a.txt"))
        self.ws.apply(self.ws.plan_rename("attachments/b.txt", "b.txt"))
        self.ws.apply(self.ws.plan_create("notes.txt", "n")); self.ws.apply(self.ws.plan_rename("notes.txt", "attachments/notes.txt"))
        self.assertEqual(self.ws.read("attachments/sub/a.txt"), "bye")
        self.assertEqual(self.ws.add_attachment("a.txt", b"hello"), "attachments/a.txt")          # attaching it again brings the original back

    def test_nothing_can_take_the_name_of_the_attachments_folder(self):
        self.ws.apply(self.ws.plan_create("x.txt", "x"))
        for attempt in (lambda: self.ws.plan_create("attachments", "x"), lambda: self.ws.plan_create("./Attachments", "x"),
                        lambda: self.ws.plan_rename("x.txt", "attachments")):
            with self.assertRaises(WorkspaceError): attempt()

    def test_a_linked_attachments_folder_is_refused(self):
        outside = Path(self.temp.name) / "outside"; outside.mkdir()
        self.ws.root.mkdir(parents=True)
        try: (self.ws.root / "attachments").symlink_to(outside, target_is_directory=True)
        except OSError: self.skipTest("links are not available")
        with self.assertRaises(WorkspaceError): self.ws.add_attachment("a.txt", b"x")
        self.assertEqual(list(outside.iterdir()), [])


class AttachmentWindowTests(WindowCase):
    def text(self, name="notes.txt", content="The launch code is heron.\n"):
        path = self.pics / name; path.write_text(content, encoding="utf-8"); return str(path)

    def switch(self, *names):
        for name in names: self.w.agent_tools.switches[name].click()

    def folder(self):
        return self.w.workspace_dir / self.w.current_chat["workspace"]

    def test_a_text_file_goes_with_any_model_into_the_workspace_and_the_prompt(self):
        w = self.w; self.load("plain")
        w._attach([self.text()])
        self.assertEqual([f["name"] for f in w.pending_files], ["notes.txt"]); self.assertTrue(w.attachment_strip.isVisibleTo(w))
        messages = self.send("what is the code?")
        self.assertEqual(w.pending_files, []); self.assertFalse(w.attachment_strip.isVisibleTo(w))
        self.assertEqual(messages[0]["files"][0]["path"], "attachments/notes.txt")
        self.assertEqual((self.folder() / "attachments" / "notes.txt").read_text(encoding="utf-8"), "The launch code is heron.\n")
        sent = self.sent[-1][1][-1]["content"]
        self.assertIn("heron", sent); self.assertTrue(sent.endswith("what is the code?"))
        self.send("and again?")
        self.assertIn("heron", self.sent[-1][1][0]["content"])                      # it stays part of the history
        self.assertIn("notes.txt", w.transcript.toPlainText())

    def test_office_attachment_keeps_original_and_cached_text_across_turns(self):
        from gui.document_writer import create
        w = self.w
        self.load("plain")
        path = self.pics / "agenda.docx"
        data = create(path.name, "# Agenda\nCoffee at four")
        path.write_bytes(data)
        w._attach([str(path)])
        self.assertTrue(w.pending_files[0]["loading"])
        w._send_chat()
        self.assertFalse(self.sent)
        self.assertTrue(pump(self.app, lambda: not w.pending_files[0].get("loading")))
        item = w.pending_files[0]
        w._collect_media()
        self.assertEqual(media.path_of(w.chat_dir, item["file"]).read_bytes(), data)
        self.assertIn("Coffee at four", w._read_document(item))
        messages = self.send("When?")
        self.assertEqual((self.folder() / "attachments" / "agenda.docx").read_bytes(), data)
        self.assertIn("Coffee at four", self.sent[-1][1][-1]["content"])
        self.assertEqual(media.message_files(messages[0]), {item["file"], item["text_file"]})
        w._collect_media()
        self.send("again")
        self.assertIn("Coffee at four", self.sent[-1][1][0]["content"])

    def test_background_document_follows_its_draft_and_can_be_removed(self):
        from gui.document_writer import create
        w = self.w
        self.load("plain")
        path = self.pics / "agenda.docx"
        path.write_bytes(create(path.name, "# Agenda"))
        self.send("first")
        original = w.current_chat
        w._attach([str(path)])
        w._new_chat()
        self.assertTrue(pump(self.app, lambda: not w._draft_files[original["id"]][0].get("loading")))
        self.assertFalse(w.pending_files)
        w._collect_media()
        w.current_chat = original
        w._display_chat()
        self.assertEqual(w._read_document(w.pending_files[0]), "Agenda")
        w._attach([str(path)])
        w._remove_attachment(1)
        self.assertEqual(len(w.pending_files), 1)

    def test_with_the_setting_off_the_file_is_only_named(self):
        w = self.w; self.load("plain")
        w.settings_page.attachments_card.inline.click()
        self.assertFalse(w.preferences["inline_documents"])
        w._attach([self.text()]); self.send("hello")
        sent = self.sent[-1][1][-1]["content"]
        self.assertNotIn("heron", sent); self.assertIn("attachments/notes.txt", sent)
        self.assertIn("did not see notes.txt", w.statusBar().currentMessage())

    def test_a_file_alone_can_be_sent_and_names_the_chat(self):
        w = self.w; self.load("plain")
        w._attach([self.text()]); messages = self.send("")
        self.assertEqual((messages[0]["content"], w.current_chat["title"]), ("", "File chat"))

    def test_pictures_are_copied_to_the_workspace_too(self):
        w = self.w; self.load("vl")
        w._attach([self.pic("cat.png")]); messages = self.send("look")
        self.assertEqual(messages[0]["images"][0]["path"], "attachments/cat.png")
        self.assertTrue((self.folder() / "attachments" / "cat.png").is_file())

    def test_a_renamed_attachment_is_still_pointed_at(self):
        w = self.w; self.load("plain"); self.switch("read_file", "rename_file")
        w.settings_page.attachments_card.inline.click()
        w._attach([self.text()]); self.send("look")
        w.agent_tools.approval.setCurrentIndex(1)
        with patch.object(w.engine, "generate"):
            w.composer.setPlainText("rename it"); w._send_chat()
            w._finished(dict(reason="stop", generated_tokens=1, elapsed_seconds=1.0, prompt_tokens=10, context_length=4096,
                             tool_calls=[call("rename_file", {"path": "attachments/notes.txt", "new_path": "attachments/kept.txt"})]))
            self.assertTrue(pump(self.app, lambda: not w.flow.working))
        self.assertEqual(w.current_chat["messages"][0]["files"][0]["path"], "attachments/kept.txt")
        self.assertTrue((self.folder() / "attachments" / "kept.txt").is_file())

    def test_a_temporary_chat_leaves_no_files_until_it_is_saved(self):
        w = self.w; self.load("plain")
        w._new_chat(temporary=True)
        w._attach([self.text()]); self.send("hi")
        self.assertIn("heron", self.sent[-1][1][-1]["content"])
        self.assertFalse(any(w.workspace_dir.glob("*/attachments/*")))
        w._save_temporary_chat()
        self.assertTrue((self.folder() / "attachments" / "notes.txt").is_file())

    def test_drop_and_paste_take_text_files_and_refuse_binary_ones(self):
        w = self.w; self.load("plain")
        binary = self.pics / "a.zip"; binary.write_bytes(b"PK\0\0")
        mime = QMimeData(); mime.setUrls([QUrl.fromLocalFile(self.text("code.py", "print(1)\n")), QUrl.fromLocalFile(str(binary))])
        w.composer.insertFromMimeData(mime)
        self.assertEqual([f["name"] for f in w.pending_files], ["code.py"])
        self.assertIn("not a text file", w.statusBar().currentMessage())
        w._remove_attachment(0); self.assertEqual(w.pending_files, []); self.assertEqual(self.media_files(), [])

    def test_waiting_files_stay_with_their_chat(self):
        w = self.w; self.load("plain")
        w._attach([self.text()]); first = w.current_chat
        w._new_chat(); self.assertEqual(w.pending_files, [])
        w.current_chat = first; w._display_chat(); self.assertEqual(len(w.pending_files), 1)

    def test_a_model_can_look_at_a_workspace_picture_again(self):
        w = self.w; self.load("vl"); self.switch("read_file")
        w._attach([self.pic("cat.png")]); self.send("look")
        with patch.object(w.engine, "generate") as generate:
            w.composer.setPlainText("look again"); w._send_chat()
            _model, prompt, settings = generate.call_args.args
            reader = next(t for t in settings["tools"] if t["function"]["name"] == "read_file")
            self.assertIn("picture", reader["function"]["description"])
            before = sum(p["type"] == "image_url" for p in prompt[-1]["content"] if isinstance(prompt[-1]["content"], list))
            w._finished(dict(reason="stop", generated_tokens=1, elapsed_seconds=1.0, prompt_tokens=10, context_length=4096,
                             tool_calls=[call("read_file", {"path": "attachments/cat.png"})]))
            self.assertTrue(pump(self.app, lambda: not w.flow.working))
            _model, prompt, _settings = generate.call_args.args
            record = w.current_chat["messages"][-1]["tools"][0]
            self.assertEqual((record["status"], record["label"]), ("ok", "Viewed attachments/cat.png"))
            question = [turn for turn in prompt if turn["role"] == "user"][-1]
            self.assertEqual(sum(p["type"] == "image_url" for p in question["content"]), before + 1)
            self.assertEqual(prompt[-1]["role"], "tool"); self.assertNotIn("base64", json.dumps(w.current_chat["messages"]))
            w._delta("A cat."); w._finished(dict(reason="stop", generated_tokens=1, elapsed_seconds=1.0, prompt_tokens=10, context_length=4096))

    def test_a_drawing_that_points_at_another_file_is_never_decoded(self):
        secret = Path(self.pic("secret.png"))
        ws = Workspace(Path(self.temp.name), "chat-0000"); ws.root.mkdir(parents=True)
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1600" height="1600">' \
              f'<image xlink:href="{secret.as_posix()}" width="1600" height="1600"/></svg>'
        for name in ("a.png", "b.webp", "c.gif", "d.bmp", "e.jpg"):
            (ws.root / name).write_text(svg, encoding="utf-8")
            with self.assertRaises(ValueError): attachments.load_picture(str(ws.picture(name)[0]))

    def test_the_usual_picture_formats_still_load_whatever_they_are_called(self):
        source = QImage(self.pic("x.png"))
        for kind, name in (("PNG", "a.png"), ("JPG", "b.png"), ("BMP", "c.bmp"), ("WEBP", "d.webp")):
            path = self.pics / name
            if not source.save(str(path), kind): continue                        # this Qt cannot write it
            loaded = attachments.load_picture(str(path))
            self.assertEqual(loaded["extension"], "jpg" if kind == "JPG" else loaded["extension"]); self.assertGreater(loaded["width"], 0)

    def test_a_model_that_cannot_see_is_told_so(self):
        ws = Workspace(Path(self.temp.name), "chat-0000"); ws.add_attachment("cat.png", Path(self.pic()).read_bytes())
        outcome = agent_tools.prepare("read_file", '{"path": "attachments/cat.png"}', {"read_file"}, lambda: ws)
        self.assertEqual(outcome.status, "error"); self.assertIn("cannot see", outcome.result)


if __name__ == "__main__":
    unittest.main()
