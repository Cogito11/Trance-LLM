"""Check work scheduling and cache invalidation without relying on machine speed."""
import json
import os
from pathlib import Path
import sys
import tempfile
from threading import Event, get_ident
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_model_picker import WindowCase

from PySide6.QtTest import QTest

from gui import training
from gui.capabilities import find_projector
from gui.models_pages import ModelRow


class DesktopWorkTests(WindowCase):
    def until(self, condition):
        for _ in range(200):
            if condition(): return
            QTest.qWait(10)
        self.fail("Expected work to finish")

    def test_chat_does_not_construct_secondary_pages_or_rebuild_hidden_picker(self):
        w = self.window()
        self.assertEqual(set(w.pages._factories), set(range(1, w.pages.count())))
        with patch.object(w.model_picker, "set_models") as rebuild:
            w._set_busy(True)
            w._set_busy(False)
            rebuild.assert_not_called()
        w._show_page(4)
        page = w.documentation
        w._show_page(0)
        w._show_page(4)
        self.assertIs(w.pages.currentWidget(), page)
        self.assertEqual(set(w.pages._factories), set(range(1, w.pages.count())) - {4})

    def test_blocked_discovery_cannot_replace_a_newer_result(self):
        w = self.window()
        started, release, finished = Event(), Event(), Event()
        threads = []

        def slow(*args):
            threads.append(get_ident())
            started.set()
            release.wait(5)
            finished.set()
            return self.gguf

        try:
            with patch("gui.app.discover_gguf", slow):
                w.refresh_models()
            self.assertTrue(started.wait(2))
            self.assertNotEqual(threads, [get_ident()])
            self.assertFalse(finished.is_set())
            w.models = []
            with patch("gui.app.discover_gguf", return_value=[]):
                w.refresh_models()
            self.until(lambda: not w.jobs.pending("models"))
        finally:
            release.set()
        self.assertTrue(finished.wait(2))
        w.jobs._pool.submit(lambda: None).result(timeout=2)
        self.app.processEvents()
        self.assertEqual({m["path"] for m in w.models}, {m["path"] for m in self.trance})

    def test_library_reuses_rows_and_handles_refresh_during_batched_creation(self):
        w = self.window()
        self.until(lambda: not w.jobs.pending("models") and not w.jobs.pending("templates"))
        page = w.my_models_page
        row = page.findChildren(ModelRow)[0]
        row.details_button.click()
        w._refresh_library()
        self.assertIs(page._by_path[row.rec["path"]], row)
        self.assertTrue(row.details_button.isChecked())
        records = [dict(row.rec, path=f"/model-{i}") for i in range(80)]
        page.set_models(records, "")
        self.assertLess(len(page._by_path), len(records))
        page.set_models(records[40:], "/model-50")
        self.until(lambda: not page._batch.isActive())
        self.assertEqual(set(page._by_path), {r["path"] for r in records[40:]})
        self.assertTrue(page._by_path["/model-50"].loaded)

    def test_restored_history_waits_for_train_then_replays_all_points(self):
        folder = Path(self.temp.name)
        (folder / "status.json").write_text('{"status":"complete"}')
        events = [dict(event="progress", train_loss=i / 10, step=i, end_step=2500) for i in range(1, 2501)]
        (folder / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        with patch("gui.app.latest_run", return_value=folder):
            w = self.window()
        self.assertNotIn("chart", vars(w))
        self.assertEqual(w.tail.offset, 0)
        w._show_page(2)
        self.until(lambda: len(w.chart.train) == len(events))
        self.assertEqual(w.progress.value(), 1000)
        self.assertEqual((w.chart._lo, w.chart._hi, w.chart._step), (0.1, 250, 2500))
        w.chart.clear()
        w.chart.add(dict(step=2, train_loss=5, valid_loss=3))
        self.assertEqual((w.chart._lo, w.chart._hi, w.chart._step), (3, 5, 2))


class ScanTests(unittest.TestCase):
    def test_projector_siblings_are_enumerated_once_per_scan(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            directories = {}
            with patch.object(Path, "iterdir", autospec=True, return_value=[]) as scan:
                for name in ("a", "b", "c"):
                    find_projector(root / f"{name}.gguf", directories=directories)
                scan.assert_called_once_with(root)
                find_projector(root / "b.gguf", directories={})
                self.assertEqual(scan.call_count, 2)

    def test_event_tail_preserves_partial_unicode_and_incomplete_lines(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "events.jsonl"
            path.write_bytes('{"message":"✳"}\n{"event":"log"'.encode())
            reader = training.EventTail(path.parent)
            events = reader.read(2)
            while reader.more: events.extend(reader.read(2))
            self.assertEqual(events, [{"message": "✳"}])
            with path.open("ab") as output: output.write(b'}\n')
            self.assertEqual(reader.read(), [{"event": "log"}])
            self.assertEqual(reader.read(), [])

    def test_windows_process_checks_never_signal_the_worker(self):
        with patch.object(sys, "platform", "win32"), patch.object(training, "_windows_alive", return_value=True) as alive, patch.object(os, "kill") as kill:
            self.assertTrue(training.run_alive({"status": "running", "runner_pid": 1001}))
            alive.assert_called_once_with(1001)
            kill.assert_not_called()
