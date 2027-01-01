"""Offline checks for context, load progress, file cards and streaming layout."""
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from PySide6.QtCore import QEvent, QPoint, Qt, QUrl
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMenu, QMessageBox

from gui import agent_tools
from gui.backends.llama_server import _HealthWaiter, _count_prompt, loading_progress
from gui.models_pages import ModelRow
from gui.presented_files import checked_file, save_files
from gui.transcript import Transcript
from gui.workspace import Workspace, WorkspaceError
from test_model_picker import AppCase
from test_tool_window import Case, call, pump


class LoadingTests(unittest.TestCase):
    def test_stages_and_bad_events(self):
        event = dict(event="status_change", data=dict(progress=dict(
            stages=["text_model", "mmproj_model"], current="mmproj_model", value=.5)))
        self.assertEqual(loading_progress(event), (75, "Loading projector (2/2)"))
        for value in [None, True, 1.2, -1, "0", float("nan")]:
            event["data"]["progress"]["value"] = value
            self.assertIsNone(loading_progress(event))
        self.assertIsNone(loading_progress(dict(event="download_progress", data={})))

    @patch("gui.backends.llama_server.http.client.HTTPConnection")
    def test_optional_progress_stream(self, connection):
        stream = connection.return_value.getresponse.return_value
        stream.status = 200
        stream.getheader.return_value = "text/event-stream"
        def line(value):
            payload = dict(stages=["text_model"], current="text_model", value=value)
            return b"data: " + json.dumps(dict(event="status_change", data=dict(progress=payload))).encode()
        stream.readline.side_effect = [b": keep-alive", line(.25), line(1.)]
        waiter = _HealthWaiter(42, 10, token="local")
        values = []
        waiter.progress.connect(lambda n, stage: values.append(n))
        self.assertTrue(waiter._progress(time.monotonic()+3))
        self.assertEqual(values, [25, 100])
        stream.status = 404
        self.assertFalse(waiter._progress(time.monotonic()+3))
        self.assertEqual(connection.return_value.close.call_count, 2)

    @patch("gui.backends.llama_server._get_json", return_value=None)
    @patch("gui.backends.llama_server.http.client.HTTPConnection")
    def test_loading_still_waits_for_health_after_weight_progress(self, connection, get_json):
        starting, events, ready = MagicMock(), MagicMock(), MagicMock()
        starting.status, events.status, ready.status = 503, 200, 200
        events.getheader.return_value = "text/event-stream"
        events.readline.return_value = (b'data: {"event":"status_change","data":{"progress":'
                                        b'{"stages":["text_model"],"current":"text_model","value":1}}}')
        connection.return_value.getresponse.side_effect = [starting, events, ready]
        waiter = _HealthWaiter(42, 5)
        seen = []
        waiter.progress.connect(lambda percent, stage: seen.append(percent))
        waiter.ready.connect(lambda caps: seen.append("ready"))
        waiter.run()
        self.assertEqual(seen, [100, "ready"])
        self.assertEqual([entry.args[1] for entry in connection.return_value.request.call_args_list],
                         ["/health", "/models/sse", "/health"])

    @patch("gui.backends.llama_server.http.client.HTTPConnection")
    def test_tokenizer_fallback(self, connection):
        stream = connection.return_value.getresponse.return_value
        stream.status = 200
        stream.read.side_effect = [b'{"prompt":"hello"}', b'{"tokens":[9,22,34]}']
        self.assertEqual(_count_prompt(42, "key", "x", [], {}), 3)
        stream.status = 404
        self.assertIsNone(_count_prompt(42, "key", "x", [], {}))


class PresentationTests(unittest.TestCase):
    def setUp(self):
        base = self.enterContext(tempfile.TemporaryDirectory())
        self.ws = Workspace(Path(base), "chat")
        self.ws.root.mkdir()
        self.file = self.ws.root / "a.txt"
        self.file.write_text("private content")
        self.out = Path(base) / "copies"
        self.out.mkdir()

    def present(self, paths, enabled=True):
        return agent_tools.prepare("present_files", json.dumps(dict(files=paths)),
                                   {"present_files"} if enabled else set(), lambda: self.ws)

    def test_only_valid_files_and_no_contents(self):
        result = self.present(["a.txt", "./a.txt"])
        self.assertEqual(result.status, "ok")
        self.assertNotIn("private content", result.result)
        self.assertEqual(len(result.presented), 1)
        self.assertEqual(self.present(["a.txt"], False).status, "error")
        (self.ws.root / "link").symlink_to(self.file)
        for paths in [[], "a.txt", ["a.txt", "missing"], ["link"], ["../a.txt"], [None], ["a.txt"] * 21]:
            self.assertEqual(self.present(paths).status, "error", paths)

    def test_copies_and_changed_file(self):
        entries = self.present(["a.txt"]).presented
        (self.out / "a.txt").write_text("keep")
        save_files(lambda: self.ws, entries, self.out, True)
        self.assertEqual((self.out / "a.txt").read_text(), "keep")
        self.assertEqual((self.out / "a (2).txt").read_text(), "private content")
        save_files(lambda: self.ws, entries, self.out / "copy", False)
        self.assertEqual((self.out / "copy").read_text(), "private content")
        self.file.write_text("changed")
        with self.assertRaises(WorkspaceError): checked_file(self.ws, entries[0])
        self.file.unlink()
        with self.assertRaises(WorkspaceError): checked_file(self.ws, entries[0])


class FileCardTests(AppCase):
    def cards(self, *paths):
        v = Transcript(actions=True)
        self.addCleanup(v.close)
        v.resize(750, 550)
        v.show()
        files = [dict(path=p, size=42, modified=1, device=2, inode=3) for p in paths]
        step = dict(name="present_files", arguments="", status="ok", presented=files)
        v.render([dict(role="assistant", status="complete", content="Ready", tools=[step])])
        self.app.processEvents()
        return v

    def test_group_header_and_full_button_targets(self):
        v = self.cards("report.pdf", "figures.xlsx")
        hits = []
        v.presented_action.connect(lambda *args: hits.append(args))
        cards = list(v._visible_files())
        header, = [parts[0][1] for _, rect, _, parts in cards if rect is None]
        for text in ("Save as", "Show in folder", "Copy path"):
            self.assertNotIn(text, v.toPlainText())
        for target, rect, color, parts in cards:
            if rect is not None:
                self.assertLess(header.bottom(), rect.top())
                self.assertAlmostEqual(header.right(), rect.right(), delta=2)
                self.assertEqual(color, ("danger", "success")[target[1]])
                self.assertEqual([part[0] for part in parts], ["open", "menu"])
                self.assertLess(parts[0][1].right(), parts[1][1].left())
            for action, area, _, _ in parts:
                point = QPoint(round(area.left()+5), round(area.center().y()))
                QTest.mouseMove(v.viewport(), point)
                if action != "menu":
                    QTest.mouseClick(v.viewport(), Qt.MouseButton.LeftButton, pos=point)
                    self.assertEqual(hits[-1], (*target, action))
                    continue
                for i, choice in enumerate(("save", "folder", "copy")):
                    QTest.mouseClick(v.viewport(), Qt.MouseButton.LeftButton, pos=point)
                    menu = self.app.activePopupWidget()
                    self.assertIsNotNone(menu)
                    items = menu.actions()
                    self.assertEqual([item.text() for item in items], ["Save as…", "Show in folder", "Copy path"])
                    self.assertTrue(all(item.isIconVisibleInMenu() and not item.icon().isNull() for item in items))
                    QTest.mouseClick(menu, Qt.MouseButton.LeftButton, pos=menu.actionGeometry(items[i]).center())
                    self.assertEqual(hits[-1], (*target, choice))
        self.assertCountEqual(hits, [(0, 0, "all")] + [(0, i, action) for i in (0, 1)
                              for action in ("open", "save", "folder", "copy")])

    def test_narrow_single_card_after_resize_and_scroll(self):
        name = "long-and-detailed-final-report & summary.txt"
        v = self.cards("reports/generated/" + name)
        v.resize(275, 210)
        self.assertTrue(pump(self.app, lambda: not v._needs_reflow(), timeout=2))
        v.verticalScrollBar().setValue(v.verticalScrollBar().maximum())
        self.assertEqual(v.horizontalScrollBar().maximum(), 0)
        self.assertIn(name, v.toPlainText())
        self.assertNotIn("Save all", v.toPlainText())
        (_, rect, _, parts), = v._visible_files()
        for action, area, tip, _ in parts:
            self.assertTrue(rect.contains(area))
            self.assertEqual(v._part_at(area.center().toPoint())[1:4], (action, area, tip))
        hits = []
        v.presented_action.connect(lambda *args: hits.append(args))
        v.anchorClicked.emit(QUrl("presented:0:0:menu"))
        menu = self.app.activePopupWidget()
        self.assertIsNotNone(menu)
        QTest.keyClick(menu, Qt.Key.Key_Escape)
        self.assertFalse(hits)
        QTest.mouseClick(v.viewport(), Qt.MouseButton.LeftButton, pos=parts[1][1].center().toPoint())
        menu = self.app.activePopupWidget()
        self.assertIsNotNone(menu)
        menu.setActiveAction(menu.actions()[2])
        QTest.keyClick(menu, Qt.Key.Key_Return)
        self.assertEqual(hits, [(0, 0, "copy")])
        v.render([dict(role="assistant", status="complete", content="Done")])
        self.assertFalse(list(v._visible_files()))


class ChatTests(Case):
    def test_loading_ui_and_stale_updates(self):
        w = self.w
        w.operation, w._loading_model = "load", w.active_model
        w._update_loading_feedback()
        self.assertEqual(w.load_meter.maximum(), 0)
        w.engine.llama.load_progress.emit(47, "Loading weights")
        self.assertEqual(w.load_meter.value(), 47)
        self.assertIn("47%", w.statusBar().currentMessage())
        w.engine.llama.load_progress.emit(32, "Loading weights")
        self.assertEqual(w.load_meter.value(), 47)
        w.operation, w._loading_model = None, ""
        w._update_loading_feedback()
        w.engine.llama.load_progress.emit(90, "Loading weights")
        self.assertTrue(w.load_meter.isHidden())
        self.assertEqual(w.load_meter.maximum(), 0)

    def test_native_progress(self):
        engine = self.w.engine.trance
        engine._id = 42
        seen = []
        engine.load_progress.connect(lambda n, text: seen.append(n))
        lines = b''.join(json.dumps(dict(id=i, event="load_progress", percent=p)).encode()+b'\n'
                         for i, p in [(33, 19), (42, 32), (42, 200), (42, True)])
        with patch.object(engine.process, "readAllStandardOutput", return_value=lines):
            engine._read()
        self.assertEqual(seen, [32])

    def test_unterminated_engine_output_cannot_grow_forever(self):
        engine = self.w.engine.trance
        with patch("gui.engine.MAX_EVENT_BYTES", 64), patch.object(engine, "_fail") as fail, \
             patch.object(engine.process, "kill") as kill, \
             patch.object(engine.process, "readAllStandardOutput", side_effect=[b"x" * 64, b"y"]):
            engine._read()
            fail.assert_not_called()
            engine._read()
            fail.assert_called_once()
            kill.assert_called_once()
            self.assertFalse(engine._buffer)

    def test_current_meter_live_and_history_invalidation(self):
        w = self.w
        self.send("long question " * 200)
        self.answers()
        self.send("Thanks")
        w._prompt_progress(100, 1200, 0)
        w._context_details()
        self.assertEqual(w.context_popup.meter.value(), 1200)
        w._token_progress(50)
        self.assertEqual(w.context_popup.meter.value(), 1250)
        w.context_popup.dismiss()
        self.answers()
        self.assertEqual(w._context_usage()[:2], (305, False))
        w._delete_message(0)
        self.assertTrue(w._context_usage()[1])
        self.assertLess(w._context_usage()[0], 20)
        self.send("next")
        w._finished(dict(reason="cancelled", generated_tokens=100, prompt_tokens=235, context_length=4096))
        self.assertLess(w._context_usage()[0], 20)

    def test_edit_and_model_change(self):
        w = self.w
        self.send()
        self.answers()
        self.assertFalse(w._context_usage()[1])
        self.load(dict(path="/tmp/another.gguf"))
        self.assertTrue(w._context_usage()[1])
        self.load(self.gguf[0])
        w._apply_edit(w.current_chat["id"], 0, "updated question")
        self.assertTrue(w._context_usage()[1])

    def test_replayed_tools_and_previous_documents(self):
        w = self.w
        self.switch("read_file")
        self.send()
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "notes.txt").write_text("abc " * 1000)
        self.asks(call("read_file", dict(path="notes.txt")))
        self.answers()
        w.current_chat["messages"][0]["files"] = [dict(name="a.txt", file="a.txt", chars=500)]
        w._context_details()
        popup = w.context_popup
        shown = {label.text():value.text() for dot,label,value in popup.rows if label.isVisible()}
        self.assertIn("Tool calls and results", shown)
        self.assertIn("Previous documents", shown)
        self.assertEqual(popup.meter.value(), 305)
        self.assertNotEqual(sum(popup.breakdown.counts), popup.meter.value())
        popup.dismiss()

    def test_projected_text_uses_tokenizer_and_includes_tool_history(self):
        self.switch("calculate")
        self.send("what is nine times five?")
        self.asks(call("calculate", dict(expression="9*5")))
        self.answers()
        w = self.w
        w.composer.setPlainText("and six?")
        captured = []
        def measure(prompt, settings):
            captured.append((prompt, settings))
            return 987
        with patch.object(w.engine.llama, "prompt_counter", return_value=measure):
            w._context_details()
            self.assertTrue(pump(self.app, lambda: not w.jobs.pending("prompt-count")))
        self.assertIn("987", w.context_popup.estimate.text())
        self.assertEqual(w.context_popup.meter.value(), 305)
        w.context_popup.dismiss()
        w._send_chat()
        self.assertEqual(self.sent()[0], captured[0][0])
        self.assertEqual(self.sent()[1]["tools"], captured[0][1]["tools"])
        w._finished(dict(reason="cancelled"))

    def test_cards_survive_folding_and_reload(self):
        w = self.w
        self.switch("present_files")
        self.send()
        self.folder.mkdir(parents=True, exist_ok=True)
        file = self.folder / "results & notes.txt"
        file.write_text("summary")
        self.asks(call("present_files", dict(files=[file.name])))
        self.answers()
        self.assertNotIn("summary", self.reply["tools"][0]["result"])
        v = w.transcript
        self.assertIn("Open", v.toPlainText())
        self.assertIn("⋯", v.toPlainText())
        self.assertIn(file.name, v.toPlainText())
        v.anchorClicked.emit(QUrl("presented:1:0:copy"))
        self.assertEqual(QGuiApplication.clipboard().text(), str(file))
        chat = w.current_chat
        saved = w.chat_store.read_chat(chat["id"], w.chat_store.paths[chat["id"]])
        v.render(saved["messages"])
        self.assertIn(file.name, v.toPlainText())
        with patch("gui.workspace_management.QDesktopServices.openUrl", return_value=True) as show:
            v.anchorClicked.emit(QUrl("presented:1:0:open"))
            show.assert_called_once_with(QUrl.fromLocalFile(str(file)))
            file.unlink()
            v.anchorClicked.emit(QUrl("presented:1:0:open"))
            self.assertEqual(show.call_count, 1)
            self.assertIn("no longer available", w.statusBar().currentMessage())

    def test_source_and_unknown_extensions_use_desktop_associations(self):
        self.switch("present_files")
        self.send()
        self.folder.mkdir(parents=True, exist_ok=True)
        names = ["main & utils.rs", "design.unknown"]
        for name in names: (self.folder / name).write_bytes(b"\x00" * 1050000)
        self.asks(call("present_files", dict(files=names)))
        self.answers()
        with patch("gui.workspace_management.QDesktopServices.openUrl", side_effect=[True, False]) as show:
            for i, name in enumerate(names):
                self.w.transcript.anchorClicked.emit(QUrl(f"presented:1:{i}:open"))
                show.assert_called_with(QUrl.fromLocalFile(str(self.folder / name)))
        self.assertIn("default application", self.w.statusBar().currentMessage())

    def test_launcher_requires_confirmation_and_rechecks_the_file(self):
        self.switch("present_files")
        self.send()
        self.folder.mkdir(parents=True, exist_ok=True)
        launcher = self.folder / "app.desktop"
        launcher.write_text("test")
        self.asks(call("present_files", dict(files=[launcher.name])))
        self.answers()
        with patch("gui.workspace_management.QDesktopServices.openUrl") as show, \
             patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel) as ask:
            self.w._presented_action(1, 0, "open")
            show.assert_not_called()
            ask.return_value = QMessageBox.StandardButton.Yes
            self.w._presented_action(1, 0, "open")
            show.assert_called_once_with(QUrl.fromLocalFile(str(launcher)))
            def change_file(*args):
                launcher.write_text("changed during confirmation")
                return QMessageBox.StandardButton.Yes
            ask.side_effect = change_file
            self.w._presented_action(1, 0, "open")
            self.assertEqual(show.call_count, 1)
            self.assertIn("changed", self.w.statusBar().currentMessage())

    def test_temporary_menus_are_released(self):
        class Dismissed(QMenu):
            def exec(self, *_): return None

        w = self.w
        row = ModelRow(dict(title="Tiny", format="GGUF", size=42, summary=[], source="local", path="demo.gguf"), False, w)
        w.think_button.set_levels(("low", "high"), "low")
        w.reference_button.setEnabled(True)
        with patch("gui.widgets.QMenu", Dismissed), patch("gui.models_pages.QMenu", Dismissed), \
             patch("gui.chat_media.QMenu", Dismissed), patch.object(w, "_speech_settings", return_value={}):
            for _ in range(5):
                w.think_button._clicked()
                row._open_menu()
                w._reference_menu()
            self.assertEqual(len(w.findChildren(Dismissed)), 15)
            self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            self.assertFalse(w.findChildren(Dismissed))

    def test_tool_indentation_does_not_shift_scroll(self):
        w = self.w
        self.switch("create_file")
        self.send("A long message here " * 400)
        v = w.transcript
        raw = json.dumps(dict(path="a.py", content=("def hello():\n    print(1)\n    # " + "ab " * 60 + "\n") * 2))
        positions = []
        for i in range(0, len(raw), 5):
            w.engine.llama.tool_delta.emit(0, "create_file", raw[i:i+5])
            w._render_active()
            positions.append(v.verticalScrollBar().value())
        self.assertGreater(min(positions), 0)
        self.assertEqual(len(set(positions)), 1)
        w._finished(dict(reason="cancelled"))
