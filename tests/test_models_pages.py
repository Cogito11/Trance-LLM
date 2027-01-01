"""The My models / Find models pages, the library records behind them, and the version shown in Settings."""
from __future__ import annotations

import os
import struct
import tempfile
import time
import unittest
from unittest.mock import patch
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QMenu

from gui import APP_DEVELOPER, APP_DEVELOPER_HANDLE, APP_NAME, APP_REPO_URL, APP_VERSION, hardware, huggingface as hub, library
from gui.gguf import read_gguf_info
from gui.find_models import ENTRY, FindModelsPage, _DownloadWorker, recommend
from gui.models_pages import MyModelsPage
from gui.settings import SettingsPage
from gui.storage import atomic_json, read_json
from tests.fake_hub import FakeHub
from tests.test_gguf import chat_model, gguf_bytes, kv_str, kv_u32, write

app = QApplication.instance() or QApplication([])


class Spy(list):
    """Records each emission of a signal as a list of its arguments (QSignalSpy cannot be indexed in PySide)."""
    def __init__(self, signal): super().__init__(); signal.connect(lambda *args: self.append(list(args)))
    def count(self): return len(self)


def dispose(widget):
    """Close and delete a widget now, so none is left alive when the interpreter shuts down (that crashes PySide at exit)."""
    widget.close(); widget.deleteLater(); QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def wait_for(condition, timeout=8000):
    for _ in range(timeout // 25):
        if condition(): return True
        QTest.qWait(25)
    return condition()


def model_bytes(name="Tiny", pad=300_000):
    return gguf_bytes(*chat_model(name, "llama", 2048, 15, "1B")) + b"\0" * pad


class LibraryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name); self.addCleanup(self.tmp.cleanup)
        self.models = self.root / "models"; self.models.mkdir()

    def rec(self, info, **kw):
        return library.record(info, project_models=self.models, download_folder=kw.pop("download_folder", self.models), saved=kw.pop("saved", []), **kw)

    def test_a_gguf_record_carries_size_format_location_and_details(self):
        path = write(self.models / "q.gguf", *chat_model("Qwen Tiny", "qwen3", 32768, 15, "0.6B"), kv_str("general.license", "apache-2.0"),
                     kv_u32("qwen3.embedding_length", 1024), kv_u32("qwen3.attention.head_count", 16))
        rec = self.rec(read_gguf_info(path))
        self.assertEqual((rec["kind"], rec["title"], rec["format"], rec["size"]), ("gguf", "Qwen Tiny", "GGUF Q4_K_M", path.stat().st_size))
        self.assertEqual(rec["location"], str(path)); self.assertEqual(rec["folder"], str(self.models)); self.assertEqual(rec["source"], "Project models folder")
        facts = dict(rec["facts"])
        self.assertEqual((facts["Layers"], facts["Embedding width"], facts["Attention heads"], facts["License"], facts["Context length"]),
                         ("4", "1,024", "16", "apache-2.0", "32,768 tokens"))

    def test_split_models_report_the_size_of_all_parts(self):
        parts = [write(self.models / f"big-Q4_K_M-0000{i}-of-00003.gguf", *chat_model("Big")) for i in (1, 2, 3)]
        for p in parts: p.write_bytes(p.read_bytes() + b"\0" * 1000)
        rec = self.rec(read_gguf_info(parts[0]))
        self.assertEqual(rec["size"], sum(p.stat().st_size for p in parts)); self.assertEqual(dict(rec["facts"])["Files"], "3 parts")

    def test_the_hugging_face_cache_shows_the_friendly_path_not_the_blob(self):
        blob = self.root / "hub/models--o--r/blobs/abc123"; write(blob, *chat_model("Cached"))
        link = self.root / "hub/models--o--r/snapshots/rev/model-Q4_K_M.gguf"; link.parent.mkdir(parents=True); link.symlink_to(blob)
        from gui.gguf import discover_gguf
        info = discover_gguf([self.root / "hub"])[0]
        self.assertEqual(self.rec(info)["location"], str(link))

    def test_a_trance_record_explains_what_the_file_contains(self):
        vocab, ctx, width, layers, heads, ff = 300, 16, 8, 2, 2, 16
        params = 2*vocab*width + ctx*width + 2*width + vocab + layers*(4*width*width + 2*width*ff + 9*width + ff)
        path = self.models / "trance_tiny.bin"
        path.write_bytes(struct.pack("<8sII6iQI4x", b"TAIGPT1\0", 2, 1, vocab, ctx, width, layers, heads, ff, 7, 0) + bytes(params * 4))
        Path(str(path) + ".tok").write_bytes(b"tok")
        from gui.storage import model_info
        rec = self.rec(model_info(path))
        facts = dict(rec["facts"])
        self.assertEqual((rec["kind"], rec["format"], facts["Format"], facts["Training step"], facts["Tokenizer file"]), ("trance", "Trance", "Trance native (.bin)", "7", "trance_tiny.bin.tok"))
        self.assertIn("Inference model", facts["Contents"]); self.assertEqual(rec["size"], path.stat().st_size + 3)

    def test_sources_are_named_the_way_a_person_would(self):
        elsewhere = self.root / "other" / "x.gguf"; write(elsewhere, *chat_model())
        info = read_gguf_info(elsewhere)
        self.assertEqual(self.rec(info)["source"], "Other folder")
        self.assertEqual(self.rec(info, saved=[info["path"]])["source"], "Added manually")
        self.assertEqual(self.rec(info, download_folder=self.root / "other")["source"], "Downloaded in Trance LLM")

    def test_sizes_read_naturally(self):
        self.assertEqual([library.format_size(n) for n in (500, 2_500, 3_400_000, 5_030_000_000)], ["500 B", "2 KB", "3.4 MB", "5.0 GB"])
        self.assertEqual([library.format_count(n) for n in (5_100_000, 8_030_000_000)], ["5.1M", "8.0B"])


class MyModelsPageTests(unittest.TestCase):
    def records(self):
        return [{"kind": "gguf", "path": "/m/a.gguf", "title": "Alpha", "format": "GGUF Q4_K_M", "size": 4_000_000_000, "location": "/m/a.gguf", "folder": "/m",
                 "source": "LM Studio", "summary": ["8B"], "facts": [("Architecture", "llama"), ("Layers", "32")]},
                {"kind": "trance", "path": "/m/t.bin", "title": "Trance 1", "format": "Trance", "size": 20_000_000, "location": "/m/t.bin", "folder": "/m",
                 "source": "Project models folder", "summary": ["5.1M parameters"], "facts": [("Format", "Trance native (.bin)")]}]

    def test_it_lists_models_by_kind_and_marks_the_loaded_one(self):
        page = MyModelsPage(); self.addCleanup(dispose, page); page.set_models(self.records(), "/m/a.gguf")
        self.assertEqual(page.summary_badge.text(), "2 models  \u00b7  4.0 GB on disk"); self.assertFalse(page.intro.isVisibleTo(page))
        rows = page.findChildren(__import__("gui.models_pages", fromlist=["ModelRow"]).ModelRow)
        by_title = {r.rec["title"]: r for r in rows}
        self.assertTrue(by_title["Alpha"].loaded_badge.isVisibleTo(page) or not by_title["Alpha"].loaded_badge.isHidden())
        self.assertFalse(by_title["Alpha"].load_button.isEnabled()); self.assertTrue(by_title["Trance 1"].load_button.isEnabled())
        spy = Spy(page.load_requested); by_title["Trance 1"].load_button.click()
        self.assertEqual(spy[0], ["/m/t.bin"])

    def test_details_are_hidden_until_asked_for(self):
        page = MyModelsPage(); self.addCleanup(dispose, page)
        records = self.records()
        records[0]["facts"].extend((f"Field {i}", "Longer value " * 8) for i in range(12))
        page.set_models(records, ""); page.resize(680, 460); page.show()
        row = page._by_path["/m/a.gguf"]
        app.processEvents()
        collapsed = row.height()
        self.assertFalse(row.details.isVisible())
        row.details_button.click()
        self.assertTrue(wait_for(lambda: row.height() > collapsed + 220))
        self.assertTrue(row.details.isVisible())
        self.assertGreaterEqual(row.details.height(), row.details.layout().heightForWidth(row.details.width()))
        row.details_button.click()
        self.assertTrue(wait_for(lambda: row.height() == collapsed))
        self.assertFalse(row.details.isVisible())

    def test_closing_immediately_after_expanding_cancels_the_scroll(self):
        page = MyModelsPage()
        page.set_models(self.records(), "")
        row = page._by_path["/m/a.gguf"]
        with patch.object(row, "_reveal_details") as scroll:
            row.details_button.click()
            dispose(page)
            app.processEvents()
            scroll.assert_not_called()

    def test_an_empty_library_says_where_to_get_models(self):
        page = MyModelsPage(); self.addCleanup(dispose, page); page.set_models([], "")
        self.assertIn("Find models", page.intro.text()); self.assertTrue(page.intro.isVisibleTo(page)); self.assertFalse(page.summary_badge.isVisibleTo(page))

    def test_the_total_is_a_badge_at_the_right_end_of_the_title_row(self):
        page = MyModelsPage(); self.addCleanup(dispose, page); page.set_models(self.records(), ""); page.resize(1000, 700); page.show(); QApplication.processEvents()
        title = next(l for l in page.findChildren(QLabel) if l.text() == "My models"); badge = page.summary_badge
        corner = lambda w, point: w.mapTo(page, point)
        self.assertTrue(badge.isVisible()); self.assertEqual(badge.objectName(), "badge")
        self.assertLess(corner(title, title.rect().topRight()).x(), corner(badge, badge.rect().topLeft()).x())
        self.assertAlmostEqual(corner(badge, badge.rect().center()).y(), corner(title, title.rect().center()).y(), delta=4)
        self.assertGreater(corner(badge, badge.rect().topRight()).x(), page.width() - 60, "at the right edge, where Settings puts its version badge")
        page.set_models([], ""); self.assertFalse(badge.isVisible(), "nothing to total")


class FindModelsPageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)
        self.repo = "acme/Tiny-GGUF"
        self.hub = FakeHub({self.repo: {"downloads": 9000, "likes": 3, "files": {"Tiny-Q4_K_M.gguf": model_bytes("Tiny"), "Tiny-Q8_0.gguf": model_bytes("Tiny", 600_000)}},
                            "acme/Second-GGUF": {"downloads": 10, "files": {"Second-Q4_0.gguf": model_bytes("Second")}},
                            "acme/gated-GGUF": {"downloads": 1, "files": {}}}).start()
        self.page = FindModelsPage(self.root, base=self.hub.base); self.page.show()
        self.addCleanup(self.tmp.cleanup); self.addCleanup(self.hub.stop); self.addCleanup(lambda: dispose(self.page)); self.addCleanup(self.page.shutdown)

    def search(self, text="tiny"):
        self.page.query.setText(text); self.page.run_search(); self.assertTrue(wait_for(lambda: self.page.results.count()))

    def select(self, row=0):
        self.page.variants = []; self.page.results.setCurrentRow(row); self.assertTrue(wait_for(lambda: self.page.variants))

    def test_nothing_touches_the_network_until_the_person_asks(self):
        QTest.qWait(300)
        self.assertEqual(self.hub.log, [])                                         # opening the page makes no request
        self.assertEqual(self.page.results.count(), 0); self.assertIn(str(self.root), self.page.folder_label.text())

    def test_search_lists_results_and_selecting_one_lists_its_files(self):
        self.search()
        self.assertEqual(self.page.results.count(), 1); self.assertIn(self.repo, self.page.results.item(0).text())
        self.assertIn("9K", self.page.results.item(0).text())
        self.select(0)
        self.assertEqual([v.label for v in self.page.variants], ["Q4_K_M", "Q8_0"])                # smallest first
        self.assertEqual(len(self.page.rows), 2)

    def test_download_then_load_end_to_end(self):
        self.search(); self.select(0)
        done, load = Spy(self.page.downloaded), Spy(self.page.load_requested)
        self.page.rows["Tiny-Q4_K_M.gguf"].button.click()                                            # Download
        self.assertTrue(wait_for(lambda: done.count() == 1))
        target = self.root / "acme/Tiny-GGUF/Tiny-Q4_K_M.gguf"
        self.assertEqual(done[0][0], [str(target.resolve())])
        self.assertEqual(read_gguf_info(target)["title"], "Tiny")                                  # a real, readable model arrived
        self.assertEqual(self.page.rows["Tiny-Q4_K_M.gguf"].button.text(), "Load")
        self.page.rows["Tiny-Q4_K_M.gguf"].button.click()
        self.assertEqual(load[0], [str(target.resolve())])

    def test_a_speech_model_arrives_with_its_projector_and_the_app_finds_it(self):
        from gui import capabilities
        self.hub.stop(); self.hub = FakeHub({"acme/Voice-GGUF": {"downloads": 50, "files": {"Voice-Q4_K_M.gguf": model_bytes("Voice"), "mmproj-Voice-F16.gguf": b"P" * 20_000, "mmproj-Voice-Q8_0.gguf": b"Q" * 9_000}}}).start()
        dispose(self.page); self.page = FindModelsPage(self.root, base=self.hub.base); self.page.show()
        self.search("voice"); self.select(0)
        row = self.page.rows["Voice-Q4_K_M.gguf"]
        self.assertIn("with projector", row.detail.text()); self.assertIn("mmproj-Voice-F16.gguf", row.toolTip())   # a speech model gets the full-precision codec
        self.assertNotIn("mmproj-Voice-Q8_0.gguf", row.toolTip()); self.assertEqual(len(self.page.variants), 1)                      # projectors are not rows of their own
        done = Spy(self.page.downloaded); row.button.click()
        self.assertTrue(wait_for(lambda: done.count() == 1))
        model = self.root / "acme/Voice-GGUF/Voice-Q4_K_M.gguf"
        self.assertEqual(sorted(p.name for p in model.parent.iterdir()), ["Voice-Q4_K_M.gguf", "mmproj-Voice-F16.gguf"])
        self.assertEqual(capabilities.find_projector(model).name, "mmproj-Voice-F16.gguf")                                            # where the chat looks for it
        self.assertEqual(done[0][0], [str(model.resolve()), str((model.parent / "mmproj-Voice-F16.gguf").resolve())])

    def test_only_one_download_runs_at_a_time(self):
        self.search(); self.select(0)
        self.hub.cut_after.clear()
        self.page.rows["Tiny-Q8_0.gguf"].button.click()
        self.assertTrue(self.page.worker is not None)
        self.assertFalse(self.page.rows["Tiny-Q4_K_M.gguf"].button.isEnabled())                       # the other one waits
        self.assertEqual(self.page.rows["Tiny-Q8_0.gguf"].button.text(), "Cancel")
        self.assertTrue(wait_for(lambda: self.page.worker is None))

    def test_a_failed_download_says_why_and_offers_resume(self):
        self.search(); self.select(0)
        self.hub.cut_after["Tiny-Q8_0.gguf"] = 100_000
        self.page.rows["Tiny-Q8_0.gguf"].button.click()
        self.assertTrue(wait_for(lambda: self.page.worker is None and self.page.message.isVisible()))
        self.assertIn("Resume", self.page.message.text() + self.page.rows["Tiny-Q8_0.gguf"].button.text())
        self.assertTrue(self.page.rows["Tiny-Q8_0.gguf"].button.text().startswith("Resume"))
        again = Spy(self.page.downloaded); self.page.rows["Tiny-Q8_0.gguf"].button.click()
        self.assertTrue(wait_for(lambda: again.count() == 1))                                       # and it does finish

    def test_a_gated_model_explains_itself_instead_of_hanging(self):
        self.search("gated"); self.select_failure()

    def select_failure(self):
        self.page.results.setCurrentRow(0)
        self.assertTrue(wait_for(lambda: "gated" in self.page.message.text()))
        self.assertEqual(self.page.variants, [])

    # -- narrowing, comparing and choosing ------------------------------------------------------------------------
    def searches(self):
        return [path for path, _ in self.hub.log if path == "/api/models"]

    def settle(self):
        self.assertTrue(wait_for(lambda: self.page.search_button.isEnabled()))

    def ids(self):
        return [self.page.results.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.page.results.count())]

    def test_filters_wait_for_a_first_search_then_apply_at_once(self):
        self.page.publisher.setCurrentIndex(1); self.page.hide_gated.setChecked(True); QTest.qWait(300)
        self.assertEqual(self.hub.log, [])                                         # choosing a filter is not asking for anything
        self.page.reset_button.click(); QTest.qWait(100); self.assertEqual(self.hub.log, [])
        self.page.run_search(popular=True); self.settle()
        self.assertEqual(self.page.results.count(), 3)
        self.page.hide_gated.setChecked(True); self.settle()
        self.assertEqual(len(self.searches()), 2); self.assertTrue(self.page.reset_button.isVisible())

    def test_standalone_whisper_warns_in_search_and_is_excluded_from_dictation(self):
        self.hub.repos["acme/whisper-small-gguf"] = {
            "pipeline": hub.STT, "files": {"whisper-small-Q4_K_M.gguf": model_bytes("Whisper")}}
        self.search("whisper")
        self.select()
        self.assertIn("different runtime", self.page.notice.text())
        self.assertTrue(self.page.best.isHidden())
        self.page.task_filter.setCurrentIndex(self.page.task_filter.findData(hub.STT))
        self.settle()
        self.assertEqual(self.ids(), [])
        self.assertFalse(hub.matches_task(hub.Repo("acme/Dictation", architecture="whisper", pipeline=hub.STT), hub.STT))
        self.assertTrue(hub.matches_task(hub.Repo("acme/Chat-Whisper", architecture="llama", pipeline=hub.STT), hub.STT))

    def test_speech_filters_apply_to_search_exact_links_and_reset(self):
        self.hub.repos.update({"acme/Ears-GGUF": {"pipeline": hub.STT, "files": {}},
                               "acme/Voice-GGUF": {"pipeline": hub.TTS, "files": {}},
                               "acme/LFM3-Omni-GGUF": {"pipeline": "any-to-any", "files": {}}})
        combo = self.page.task_filter
        combo.setCurrentIndex(combo.findData(hub.STT))
        self.assertFalse(self.hub.log)
        self.page.run_search(popular=True); self.settle()
        self.assertEqual(self.ids(), ["acme/Ears-GGUF"])
        self.assertEqual(self.hub.queries[-1]["pipeline_tag"], [hub.STT])
        combo.setCurrentIndex(combo.findData(hub.TTS)); self.settle()
        self.assertEqual(self.ids(), ["acme/Voice-GGUF"])
        self.assertEqual(self.hub.queries[-1]["filter"], ["gguf"])
        self.page.query.setText("lfm3"); self.page.run_search(); self.settle()
        self.assertEqual(self.ids(), ["acme/LFM3-Omni-GGUF"])
        self.page.query.setText("acme/Ears-GGUF"); self.page.run_search(); self.settle()
        self.assertEqual(self.ids(), [])
        self.page.reset_button.click(); self.settle()
        self.assertEqual(combo.currentData(), "")
        self.assertEqual(self.ids(), ["acme/Ears-GGUF"])

    def test_searching_does_not_open_a_model_by_itself(self):
        self.page.family_buttons[0].click(); self.settle()
        self.page.run_search(popular=True); self.settle(); QTest.qWait(300)
        self.assertEqual(self.page.results.currentRow(), -1)
        self.assertEqual({path for path, _ in self.hub.log}, {"/api/models"})

    def test_a_pasted_link_opens_that_model(self):
        self.page.query.setText(f"https://huggingface.co/{self.repo}/tree/main"); self.page.run_search()
        self.assertTrue(wait_for(lambda: self.page.variants))
        self.assertEqual((self.ids(), self.page.repo_id), ([self.repo], self.repo))
        self.assertIn("Exact match", self.page.status.text())

    def test_an_unknown_full_name_falls_back_to_searching(self):
        self.page.query.setText("acme/Sec"); self.page.run_search()
        self.assertTrue(wait_for(lambda: self.page.results.count()))
        self.assertEqual(self.ids(), ["acme/Second-GGUF"])

    def test_no_matches_offers_a_way_out(self):
        self.page.query.setText("zzzz"); self.page.run_search(); self.settle()
        self.assertTrue(self.page.clear_button.isVisible()); self.assertEqual(self.page.body.currentIndex(), 0)
        self.page.clear_button.click(); self.assertTrue(wait_for(lambda: self.page.results.count() == 3))
        self.assertEqual(self.page.query.text(), "")

    def test_a_failed_search_can_be_retried(self):
        good, self.page.base = self.page.base, "http://127.0.0.1:9"
        self.page.query.setText("tiny"); self.page.run_search(); self.settle()
        self.assertTrue(self.page.retry_button.isVisible() and self.page.message.isVisible())
        self.page.base = good; self.page.query.setText("tiny"); self.page.run_search()
        self.assertTrue(wait_for(lambda: self.page.results.count() == 1))
        self.assertFalse(self.page.message.isVisible())

    def test_a_slow_earlier_search_cannot_replace_a_newer_one(self):
        real = hub.search_page
        def slow_for_tiny(**kw):
            if kw["query"] == "tiny": time.sleep(0.8)
            return real(**kw)
        with patch.object(hub, "search_page", slow_for_tiny):
            self.page.query.setText("tiny"); self.page.run_search()
            self.page.query.setText("second"); self.page.run_search()
            self.assertTrue(wait_for(lambda: self.page.results.count()))
            self.assertTrue(wait_for(lambda: not self.page.threads))                # both replies have arrived
            QTest.qWait(100)
        self.assertEqual(self.ids(), ["acme/Second-GGUF"])

    def test_the_suggested_file_is_shown_first_and_downloads_like_its_row(self):
        with patch.object(hardware, "memory", return_value=(12 << 30, 32 << 30)):
            self.page.resize(1000, 700)
            self.search(); self.select(0)
            self.assertTrue(self.page.best.isVisible()); self.assertEqual(self.page.best_name.text(), "Q4_K_M")
            done = Spy(self.page.downloaded); self.page.best_button.click()
            self.assertEqual(self.page.best_button.text(), "Cancel"); self.assertTrue(self.page.download_bar.isVisible())
            self.assertTrue(wait_for(lambda: done.count() == 1))
            self.assertEqual(self.page.best_button.text(), "Load")

    def test_a_file_format_in_the_search_picks_that_file(self):
        self.search("tiny q8"); self.select(0)
        self.assertEqual((self.page.best_name.text(), self.page.best_eyebrow.text()), ("Q8_0", "THE FILE YOU SEARCHED FOR"))
        self.search("tiny q2"); self.select(0)
        self.assertIn("no Q2 file", self.page.repo_note.text())

    def test_the_download_stays_in_view_and_can_be_loaded_from_the_bar(self):
        self.search(); self.select(0)
        done, load = Spy(self.page.downloaded), Spy(self.page.load_requested)
        self.page.rows["Tiny-Q4_K_M.gguf"].button.click()
        self.page.query.setText("second"); self.page.run_search()                  # look at something else meanwhile
        self.assertTrue(wait_for(lambda: done.count() == 1)); self.settle()
        self.assertTrue(self.page.download_bar.isVisible()); self.assertIn("Downloaded", self.page.bar_title.text())
        self.page.bar_button.click()
        self.assertEqual(load[0], [str((self.root / "acme/Tiny-GGUF/Tiny-Q4_K_M.gguf").resolve())])
        self.search("tiny")
        self.assertTrue(self.page.results.item(0).data(ENTRY)[1])                  # and the list says it is here

    def test_a_failed_download_can_be_resumed_from_the_bar(self):
        self.search(); self.select(0)
        self.hub.cut_after["Tiny-Q8_0.gguf"] = 100_000
        self.page.rows["Tiny-Q8_0.gguf"].button.click()
        self.assertTrue(wait_for(lambda: self.page.worker is None and self.page.message.isVisible()))
        self.assertEqual(self.page.bar_button.text(), "Resume")
        self.page.query.setText("second"); self.page.run_search(); self.settle()
        done = Spy(self.page.downloaded); self.page.bar_button.click()
        self.assertTrue(wait_for(lambda: done.count() == 1))

    def test_progress_survives_files_over_two_gigabytes(self):
        def big(repo_id, variant, root, progress, cancelled, base=None):
            progress(1_000_000, 4_800_000_000); return [root / "x.gguf"]
        worker = _DownloadWorker("a/b", None, self.root, "", self.page)
        got = Spy(worker.progress)
        with patch.object(hub, "download", big):
            worker.start(); self.assertTrue(wait_for(lambda: got.count())); worker.wait()
        self.assertEqual(got[0], [1_000_000, 4_800_000_000])

    def test_an_empty_first_batch_can_be_searched_further(self):
        empty = hub.Page([], f"{self.hub.base}/api/models?filter=gguf")
        self.page._searched_for = "x"; self.page._search_args = dict(query="", base=self.hub.base)
        self.page._searched(empty, False, append=False); self.page._next_url = empty.next_url
        self.assertTrue(self.page.further_button.isVisible())
        self.page._say("old error", error=True); self.page.further_button.click()
        self.assertFalse(self.page.message.isVisible())
        self.assertTrue(wait_for(lambda: self.page.results.count() == 3))

    def test_a_split_model_is_downloaded_only_when_every_part_is_here(self):
        folder = self.root / "acme/Big-GGUF"; folder.mkdir(parents=True)
        (folder / "big-00001-of-00002.gguf").write_bytes(b"x")
        self.assertFalse(self.page._has_files("acme/Big-GGUF"))
        (folder / "big-00002-of-00002.gguf").write_bytes(b"x")
        self.assertTrue(self.page._has_files("acme/Big-GGUF"))

    def test_helper_files_alone_do_not_count_as_a_downloaded_model(self):
        folder = self.root / "acme/Help-GGUF"; (folder / "MTP").mkdir(parents=True)
        (folder / "MTP" / "mtp-help-Q4_0.gguf").write_bytes(b"x"); (folder / "mmproj-help.gguf").write_bytes(b"x")
        self.assertFalse(self.page._has_files("acme/Help-GGUF"))
        (folder / "help-Q4_K_M.gguf").write_bytes(b"x")
        self.assertTrue(self.page._has_files("acme/Help-GGUF"))

    def test_a_slow_gpu_answer_does_not_hold_up_the_page(self):
        import threading, time
        release = threading.Event()
        def slow_gpu():
            release.wait(10); return 8 << 30
        with patch.object(hardware, "_result", None), patch.object(hardware, "_thread", None), \
                patch.object(hardware, "_gpu_memory", slow_gpu), patch.object(hardware, "_ram", return_value=16 << 30):
            page = FindModelsPage(self.root, base=self.hub.base); self.addCleanup(dispose, page)
            started = time.monotonic(); page.show(); QApplication.processEvents()
            self.assertLess(time.monotonic() - started, 1.0)                           # it did not wait for the GPU
            self.assertIn("Checking", page.memory_label.text()); self.assertEqual(hardware.memory(), (0, 0))
            self.assertGreaterEqual(page.size_filter.findData("fits"), 0)
            release.set(); end = time.monotonic() + 5
            while "Checking" in page.memory_label.text() and time.monotonic() < end: QTest.qWait(50)
            self.assertEqual(page.memory_label.text(), "8 GB GPU  \u00b7  16 GB RAM")
            self.assertEqual(hardware.memory(), (8 << 30, 16 << 30))

    def test_the_title_row_holds_the_memory_badge_and_the_two_old_lines_are_gone(self):
        from PySide6.QtWidgets import QLabel
        from gui.find_models import NARROW
        with patch.object(hardware, "_result", (8 << 30, 16 << 30)), patch.object(hardware, "_thread", None):
            page = FindModelsPage(self.root, base=self.hub.base); self.addCleanup(dispose, page)
            page.resize(1000, 720); page.show(); QApplication.processEvents(); QTest.qWait(50)
            title = next(l for l in page.findChildren(QLabel) if l.text() == "Find models")
            badge = page.memory_label
            self.assertEqual((badge.objectName(), badge.text()), ("badge", "8 GB GPU  \u00b7  16 GB RAM"))
            self.assertTrue(badge.isVisible())
            self.assertLess(title.geometry().right(), badge.geometry().left(), "at the right end of the title row")
            self.assertAlmostEqual(badge.geometry().center().y(), title.geometry().center().y(), delta=4)
            self.assertEqual(page.width() - badge.geometry().right() - 1, 30, "flush with the page margin, where Settings puts its version badge")
            texts = " ".join(l.text() for l in page.findChildren(QLabel))
            self.assertNotIn("GGUF models from Hugging Face", texts); self.assertNotIn("This computer", texts)
            page.run_search(popular=True); self.assertTrue(wait_for(lambda: page.results.count()))
            self.assertEqual(page.status.text(), ""); self.assertFalse(page.status.isVisible(), "no line, and no gap")
            self.assertNotIn("most downloaded first", " ".join(l.text() for l in page.findChildren(QLabel)))
            page.resize(NARROW - 40, 720); QApplication.processEvents(); self.assertFalse(badge.isVisible(), "the title keeps the room in a narrow window")
            page.resize(1000, 720); QApplication.processEvents(); self.assertTrue(badge.isVisible())

    def test_a_search_by_words_shows_no_count_line_either(self):
        self.page.query.setText("sec"); self.page.run_search(); self.settle()
        self.assertTrue(self.page.results.count()); self.assertEqual(self.page.status.text(), ""); self.assertFalse(self.page.status.isVisibleTo(self.page))
        self.page.query.setText("zzzznothing"); self.page.run_search(); self.settle()
        self.assertIn("No GGUF models matched", self.page.status.text(), "a search that finds nothing still says so")

    def test_the_page_drops_the_fits_filter_once_it_learns_the_memory_is_unknown(self):
        with patch.object(hardware, "_result", None), patch.object(hardware, "_thread", None), \
                patch.object(hardware, "_gpu_memory", return_value=0), patch.object(hardware, "_vulkan_memory", return_value=-1), \
                patch.object(hardware, "_ram", return_value=0):
            page = FindModelsPage(self.root, base=self.hub.base); self.addCleanup(dispose, page)
            page.show(); end = __import__("time").monotonic() + 5
            while "Checking" in page.memory_label.text() and __import__("time").monotonic() < end: QTest.qWait(50)
            self.assertEqual(page.size_filter.findData("fits"), -1); self.assertEqual(page.memory_label.text(), "")

    def test_files_sharing_a_format_are_told_apart_by_name(self):
        self.hub.repos["acme/Two-GGUF"] = {"files": {"a-Q4_K_M.gguf": b"x" * 10, "b-Q4_K_M.gguf": b"x" * 20}}
        self.search("two"); self.select(0)
        self.assertEqual([self.page.rows[k].detail.text() for k in self.page.rows], ["a-Q4_K_M.gguf", "b-Q4_K_M.gguf"])

    def test_a_format_in_the_search_finds_the_unsloth_spelling(self):
        self.hub.repos["acme/Dyn-GGUF"] = {"files": {"d-UD-Q4_K_XL.gguf": b"x" * 10}}
        self.search("dyn q4_k_xl"); self.select(0)
        self.assertEqual(self.page.best_name.text(), "UD-Q4_K_XL"); self.assertNotIn("no Q4", self.page.repo_note.text())

    def test_a_narrow_page_shows_the_list_then_the_model(self):
        self.page.resize(480, 700); self.search()
        self.assertTrue(self.page.list_panel.isVisible()); self.assertFalse(self.page.detail_panel.isVisible())
        self.select(0); self.page._open_details()
        self.assertFalse(self.page.list_panel.isVisible()); self.assertTrue(self.page.back_button.isVisible())
        self.page.back_button.click(); self.assertTrue(self.page.list_panel.isVisible())
        self.page.resize(1000, 700); QTest.qWait(50)
        self.assertTrue(self.page.list_panel.isVisible() and self.page.detail_panel.isVisible())
        self.assertLessEqual(self.page.minimumSizeHint().width(), 420)


    def test_an_unreachable_server_is_reported_and_the_search_button_comes_back(self):
        self.page.base = "http://127.0.0.1:9"; self.page.query.setText("x"); self.page.run_search()
        self.assertTrue(wait_for(lambda: self.page.search_button.isEnabled() and "reach" in self.page.message.text()))

    def test_changing_the_folder_updates_where_downloads_go(self):
        other = self.root / "elsewhere"; other.mkdir()
        self.page.set_download_folder(other)
        self.assertIn(str(other), self.page.folder_label.text())
        self.search(); self.select(0)
        done = Spy(self.page.downloaded); self.page.rows["Tiny-Q4_K_M.gguf"].button.click()
        self.assertTrue(wait_for(lambda: done.count() == 1)); self.assertTrue((other / "acme/Tiny-GGUF/Tiny-Q4_K_M.gguf").is_file())


class SettingsVersionTests(unittest.TestCase):
    def test_settings_shows_the_version_in_the_title_row(self):
        page = SettingsPage(); self.addCleanup(dispose, page); page.show()
        self.assertEqual(page.version_badge.text(), f"Version {APP_VERSION}")
        self.assertLess(page.version_badge.mapTo(page, page.version_badge.rect().topLeft()).y(), 60)      # in the title row, not further down

    def test_about_comes_first_and_there_is_no_theme_blurb(self):
        from PySide6.QtWidgets import QLabel
        page = SettingsPage(); self.addCleanup(dispose, page); page.show()
        top = lambda widget: widget.mapTo(page, widget.rect().topLeft()).y()
        eyebrows = {label.text(): top(label) for label in page.findChildren(QLabel) if label.objectName() == "eyebrow"}
        self.assertLess(eyebrows["ABOUT"], eyebrows["APPEARANCE"]); self.assertLess(eyebrows["APPEARANCE"], eyebrows["MODELS"])
        self.assertLess(top(page.about_card), eyebrows["APPEARANCE"])
        self.assertFalse([label.text() for label in page.findChildren(QLabel) if label.text().startswith("Choose a theme")])

    def test_the_about_block_lists_the_app_its_build_and_its_author(self):
        from gui.version import install_format, system_description
        page = SettingsPage(); self.addCleanup(dispose, page); page.show()
        card = page.about_card
        self.assertEqual(card.name_label.text(), APP_NAME)
        self.assertEqual({key: label.text() for key, label in card.values.items()},
                         {"Version": APP_VERSION, "Format": install_format(), "System": system_description(),
                          "Developed by": f"{APP_DEVELOPER} ({APP_DEVELOPER_HANDLE})"})
        self.assertEqual(card.values["Developed by"].text(), "Cole Bishop (@cogito11)")
        self.assertRegex(card.values["System"].text(), r"^\w+ \S+$")                                        # an OS and a CPU, for example "Linux x86_64"
        self.assertEqual(card.github_button.toolTip(), APP_REPO_URL)
        order = [card.name_label, *card.values.values(), card.github_button]                               # name at the top, the link at the bottom
        ys = [w.mapTo(page, w.rect().topLeft()).y() for w in order]
        self.assertEqual(ys, sorted(ys))

    def test_the_github_button_opens_the_project_page_only_when_clicked(self):
        page = SettingsPage(); self.addCleanup(dispose, page); page.show()
        with patch("gui.settings.QDesktopServices.openUrl") as opened:
            opened.assert_not_called()
            page.about_card.github_button.click()
        self.assertEqual(opened.call_args.args[0].toString(), APP_REPO_URL)

    def test_website_and_update_controls_are_in_about(self):
        page = SettingsPage(); self.addCleanup(dispose, page); page.resize(820, 740); page.show()
        card = page.about_card
        self.assertIs(page.update_card, card.update_card)
        check = card.update_card.check_button
        point = lambda w: w.mapTo(card, w.rect().topLeft())
        author = card.values["Developed by"]
        self.assertGreater(point(check).y(), point(author).y())
        self.assertEqual(point(check).x(), point(author).x())
        self.assertLess(point(check).y(), point(card.github_button).y())
        self.assertEqual(point(card.github_button).y(), point(card.website_button).y())
        self.assertLess(point(card.github_button).x(), point(card.website_button).x())
        self.assertEqual(point(card.website_button).y(), point(card.bishop_button).y())
        self.assertLess(point(card.website_button).x(), point(card.bishop_button).x())
        for button in (card.github_button, card.website_button, card.bishop_button):
            self.assertFalse(button.icon().pixmap(16, 16).isNull())
        with patch("gui.settings.QDesktopServices.openUrl") as opened:
            card.website_button.click()
            self.assertEqual(opened.call_args.args[0].toString(), "https://cogito11.github.io/Trance-LLM/")
            card.bishop_button.click()
            self.assertEqual(opened.call_args.args[0].toString(), "https://cogito11.github.io/Personal-Portfolio/")
        for term in ("updates", "install", "website"):
            page.search.setText(term)
            self.assertTrue(card.isVisible())
            self.assertTrue(check.isVisible())

    def test_install_kind_is_detected(self):
        from gui import version
        old = os.environ.pop("APPIMAGE", None)
        try:
            self.assertEqual(version.install_kind(), version.SOURCE); self.assertFalse(version.can_update_in_place())
            image = Path(tempfile.mkdtemp()) / "TranceLLM.AppImage"; image.write_bytes(b"x")
            os.environ["APPIMAGE"] = str(image)
            self.assertEqual(version.install_kind(), version.APPIMAGE); self.assertTrue(version.can_update_in_place())
            self.assertIn("AppImage", version.install_description()); self.assertEqual(version.install_format(), "AppImage")
        finally:
            os.environ.pop("APPIMAGE", None)
            if old: os.environ["APPIMAGE"] = old


class MainWindowIntegrationTests(unittest.TestCase):
    def test_the_new_pages_are_in_the_more_section_and_a_download_shows_up_in_my_models(self):
        from gui import app as appmod
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name) / "downloads"; folder.mkdir()
        fake = FakeHub({"acme/Tiny-GGUF": {"downloads": 1, "files": {"Tiny-Q4_K_M.gguf": model_bytes("Integration Tiny")}}}).start(); self.addCleanup(fake.stop)
        window = appmod.MainWindow(state_dir=Path(tmp.name) / "state"); window.show(); self.addCleanup(lambda: dispose(window))
        self.assertEqual([window.nav[i].text() for i in (5, 7, 8, 6, 4)], ["Settings", "My models", "Find models", "Runtimes", "Documentation"])
        window._show_page(8)
        self.assertEqual(window.section_stack.currentIndex(), 2); self.assertTrue(window.nav[8].isChecked())
        self.assertFalse(window.settings.isVisible())                                          # the generation panel belongs to chat
        window.find_models_page.base = fake.base; window.find_models_page.set_download_folder(folder); window._set_download_folder(str(folder))
        page = window.find_models_page
        page.query.setText("tiny"); page.run_search(); self.assertTrue(wait_for(lambda: page.results.count()))
        page.results.setCurrentRow(0); self.assertTrue(wait_for(lambda: page.variants))
        page.rows["Tiny-Q4_K_M.gguf"].button.click()
        self.assertTrue(wait_for(lambda: any(m["title"] == "Integration Tiny" for m in window.models)))      # discovered after the download
        window._show_page(7)
        titles = [r.rec["title"] for r in window.my_models_page.findChildren(__import__("gui.models_pages", fromlist=["ModelRow"]).ModelRow)]
        self.assertIn("Integration Tiny", titles)
        self.assertEqual(window.preferences["download_dir"], str(folder))
        self.assertIn(str((folder / "acme/Tiny-GGUF/Tiny-Q4_K_M.gguf").resolve()), window.preferences["gguf_paths"])   # outside the scanned folders, so it is remembered


class DownloadsPageTests(unittest.TestCase):
    """The Downloads page: its records, what it does to old ones at startup, and the close-while-downloading prompt."""

    def setUp(self):
        from gui.downloads import DownloadsPage
        self.page = DownloadsPage(); self.addCleanup(lambda: dispose(self.page))

    @staticmethod
    def record(state="downloading", name="Tiny-GGUF", **extra):
        return {"id": f"acme/{name}:Q4", "kind": "model", "title": name, "detail": "Q4_K_M", "repo_id": f"acme/{name}", "root": "/tmp/models",
                "state": state, "files": [{"path": "Tiny-Q4.gguf", "size": 1000, "sha256": ""}], "done": 400, "total": 1000, "message": "", "paths": [], **extra}

    def test_it_starts_empty_with_a_way_to_find_models(self):
        self.assertTrue(self.page.empty.isVisibleTo(self.page)); self.assertFalse(self.page.clear_button.isVisibleTo(self.page))
        found = Spy(self.page.find_requested); self.page.find_button.click(); self.assertEqual(found.count(), 1)

    def test_a_running_download_shows_progress_and_cancel_and_moves_the_bar_in_place(self):
        saved, cancelled = Spy(self.page.changed), Spy(self.page.cancel_requested)
        self.page.upsert(self.record()); self.assertEqual(saved.count(), 1)
        row = self.page._rows["acme/Tiny-GGUF:Q4"]
        self.assertEqual((row.badge.text(), row.primary.text()), ("Downloading", "Cancel")); self.assertEqual(row.progress.value(), 400)
        self.page.progress("acme/Tiny-GGUF:Q4", 800, 1000, 2e6)
        self.assertEqual(row.progress.value(), 800); self.assertIn("2.0 MB/s", row.status.text())
        self.assertEqual(saved.count(), 1, "progress ticks are not saved")
        row.primary.click(); self.assertEqual(cancelled[0], ["acme/Tiny-GGUF:Q4"])

    def test_records_come_back_after_a_restart_and_a_cut_off_download_becomes_resumable(self):
        saved = [self.record("downloading"), self.record("failed", "Other", message="Network error"), self.record("done", "Gone", paths=["/nonexistent/x.gguf"]),
                 {"id": "junk"}, "nonsense", self.record("paused", "NoFiles", files=[])]
        self.page.set_records(saved)
        states = {r["title"]: r for r in self.page.records()}
        self.assertEqual(set(states), {"Tiny-GGUF", "Other"}, "a finished model whose file is gone, a record with nothing to resume and junk are dropped")
        self.assertEqual(states["Tiny-GGUF"]["state"], "paused"); self.assertIn("Interrupted", states["Tiny-GGUF"]["message"])
        resume = Spy(self.page.resume_requested); self.page._rows["acme/Tiny-GGUF:Q4"].primary.click()
        self.assertEqual(resume[0][0]["repo_id"], "acme/Tiny-GGUF")
        self.assertIn("Network error", self.page._rows["acme/Other:Q4"].status.text())

    def test_a_finished_model_can_be_loaded_and_the_list_can_be_cleaned(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "Tiny.gguf"; model.write_bytes(b"x")
            self.page.upsert(self.record("done", paths=[str(model)])); self.page.upsert(self.record("paused", "Other"))
            load = Spy(self.page.load_requested); row = self.page._rows["acme/Tiny-GGUF:Q4"]
            self.assertEqual(row.primary.text(), "Load now"); row.primary.click(); self.assertEqual(load[0], [str(model)])
            self.assertTrue(self.page.clear_button.isVisibleTo(self.page)); self.page.clear_button.click()
            self.assertEqual([r["title"] for r in self.page.records()], ["Other"], "only finished ones are cleared")
            self.page.remove("acme/Other:Q4"); self.assertEqual(self.page.records(), []); self.assertTrue(model.exists(), "the files are not touched")

    def test_a_running_download_cannot_be_removed_from_the_list(self):
        self.page.upsert(self.record()); self.page.remove("acme/Tiny-GGUF:Q4"); self.assertEqual(len(self.page.records()), 1)

    def test_closing_marks_running_downloads_so_the_next_launch_can_resume_them(self):
        self.page.upsert(self.record()); self.page.upsert({"id": "runtime:cuda", "kind": "runtime", "title": "llama.cpp runtime", "detail": "CUDA",
                                                         "state": "downloading", "done": 5, "total": 10, "message": ""})
        self.page.pause_active("Stopped when the app closed.")
        by_kind = {r["kind"]: r for r in self.page.records()}
        self.assertEqual(by_kind["model"]["state"], "paused"); self.assertEqual(by_kind["runtime"]["state"], "failed")
        self.assertEqual(self.page.active(), [])

    def test_only_the_newest_records_are_kept(self):
        from gui.downloads import KEPT
        for n in range(KEPT + 5): self.page.upsert(self.record("paused", f"M{n}"))
        self.assertEqual(len(self.page.records()), KEPT); self.assertEqual(self.page.records()[0]["title"], f"M{KEPT + 4}")


class DownloadsIntegrationTests(unittest.TestCase):
    def setUp(self):
        from gui import app as appmod
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.state = Path(self.tmp.name) / "state"; self.folder = Path(self.tmp.name) / "downloads"; self.folder.mkdir()
        self.fake = FakeHub({"acme/Tiny-GGUF": {"downloads": 1, "files": {"Tiny-Q4_K_M.gguf": model_bytes("Integration Tiny")}}}).start(); self.addCleanup(self.fake.stop)
        self.appmod = appmod
        for p in (patch("gui.app.latest_run", return_value=None), patch("gui.app.discover_gguf", return_value=[])):
            p.start(); self.addCleanup(p.stop)

    def window(self):
        window = self.appmod.MainWindow(state_dir=self.state); window.timer.stop(); window.show(); self.addCleanup(lambda: dispose(window))
        page = window.find_models_page; page.base = self.fake.base; page.set_download_folder(self.folder); window._set_download_folder(str(self.folder))
        return window

    def select(self, window):
        page = window.find_models_page
        page.query.setText("tiny"); page.run_search(); self.assertTrue(wait_for(lambda: page.results.count()))
        page.results.setCurrentRow(0); self.assertTrue(wait_for(lambda: page.variants))
        return page

    def test_the_page_is_in_the_more_section_and_lists_a_download_from_start_to_finish(self):
        w = self.window()
        self.assertEqual([w.nav[i].text() for i in (5, 7, 8, 9, 6, 4)], ["Settings", "My models", "Find models", "Downloads", "Runtimes", "Documentation"])
        w._show_page(9); self.assertEqual(w.section_stack.currentIndex(), 2); self.assertTrue(w.nav[9].isChecked())
        page = self.select(w); page.rows["Tiny-Q4_K_M.gguf"].button.click()
        self.assertTrue(wait_for(lambda: page.worker is None))
        records = w.downloads_page.records(); self.assertEqual(len(records), 1)
        self.assertEqual((records[0]["state"], records[0]["title"], records[0]["detail"], records[0]["repo_id"]), ("done", "Tiny", "Q4_K_M", "acme/Tiny-GGUF"))
        self.assertTrue(records[0]["paths"][0].endswith("Tiny-Q4_K_M.gguf"))
        self.assertEqual(read_json(self.state / "settings.json")["downloads"][0]["state"], "done", "kept in the settings file")
        w.close(); again = self.window()
        self.assertEqual([r["state"] for r in again.downloads_page.records()], ["done"], "and still there after a restart")

    def test_a_failed_download_is_resumed_from_the_downloads_page(self):
        w = self.window(); page = self.select(w); self.fake.cut_after["Tiny-Q4_K_M.gguf"] = 100_000
        page.rows["Tiny-Q4_K_M.gguf"].button.click(); self.assertTrue(wait_for(lambda: page.worker is None))
        record = w.downloads_page.records()[0]; self.assertEqual(record["state"], "failed"); self.assertGreater(record["done"], 0)
        done = Spy(page.downloaded); w.downloads_page._rows[record["id"]].primary.click()          # Resume
        self.assertTrue(wait_for(lambda: done.count() == 1)); self.assertEqual(w.downloads_page.records()[0]["state"], "done")

    def test_a_download_cut_off_by_closing_is_offered_again_after_a_restart_and_resumes_without_the_network_lookup(self):
        w = self.window(); self.select(w); self.fake.cut_after["Tiny-Q4_K_M.gguf"] = 100_000
        w.find_models_page.rows["Tiny-Q4_K_M.gguf"].button.click(); self.assertTrue(wait_for(lambda: w.find_models_page.worker is None))
        w.close(); saved = read_json(self.state / "settings.json"); saved["downloads"][0]["state"] = "downloading"      # as if the app had been killed mid-download
        atomic_json(self.state / "settings.json", saved)
        again = self.window(); record = again.downloads_page.records()[0]
        self.assertEqual(record["state"], "paused"); self.assertIn("Interrupted", record["message"])
        self.fake.log.clear(); done = Spy(again.find_models_page.downloaded)
        again.downloads_page._rows[record["id"]].primary.click()
        self.assertTrue(wait_for(lambda: done.count() == 1))
        self.assertTrue((self.folder / "acme/Tiny-GGUF/Tiny-Q4_K_M.gguf").exists())
        self.assertFalse(any("api/models" in str(entry) for entry in self.fake.log), "the saved file list was enough")

    def test_closing_while_downloading_asks_first_and_keep_downloading_keeps_the_window(self):
        w = self.window(); w.downloads_page.upsert(DownloadsPageTests.record())
        with patch.object(w.find_models_page, "downloading", return_value=True):
            w.close(); QTest.qWait(30)
            self.assertTrue(w.isVisible(), "the close was held back"); self.assertTrue(w.close_prompt.isVisible())
            self.assertIn("Tiny-GGUF", w.close_prompt.names.text()); self.assertIn("Resume", w.close_prompt.note.text())
            self.assertTrue(w.close_prompt.keep_button.autoDefault()); self.assertFalse(w.close_prompt.close_button.autoDefault(), "Enter never stops them")
            QTest.mouseClick(w.close_prompt.keep_button, Qt.MouseButton.LeftButton); QTest.qWait(30)
            self.assertTrue(w.isVisible()); self.assertFalse(w.close_prompt.isVisible()); self.assertEqual(w.downloads_page.active()[0]["title"], "Tiny-GGUF")
            w.close(); QTest.keyClick(w.close_prompt.keep_button, Qt.Key.Key_Return); QTest.qWait(30)                  # Enter on the default button
            self.assertTrue(w.isVisible()); self.assertFalse(w.close_prompt.isVisible())

    def test_escape_also_keeps_downloading(self):
        w = self.window(); w.downloads_page.upsert(DownloadsPageTests.record())
        with patch.object(w.find_models_page, "downloading", return_value=True):
            w.close(); QTest.keyClick(w.close_prompt, Qt.Key.Key_Escape); QTest.qWait(30)
            self.assertTrue(w.isVisible()); self.assertFalse(w.close_prompt.isVisible())

    def test_stop_and_close_closes_and_leaves_the_download_resumable(self):
        w = self.window(); w.downloads_page.upsert(DownloadsPageTests.record())
        with patch.object(w.find_models_page, "downloading", return_value=True):
            w.close(); QTest.mouseClick(w.close_prompt.close_button, Qt.MouseButton.LeftButton); QTest.qWait(30)
        self.assertFalse(w.isVisible())
        saved = read_json(self.state / "settings.json")["downloads"][0]
        self.assertEqual(saved["state"], "paused"); self.assertIn("Resume", saved["message"])

    def test_closing_with_nothing_downloading_does_not_ask(self):
        w = self.window(); w.close(); self.assertFalse(w.isVisible()); self.assertFalse(w.close_prompt.isVisible())

    def test_a_runtime_download_is_listed_and_settled_when_it_ends(self):
        from unittest.mock import PropertyMock
        w = self.window(); runtimes = type(w.runtimes)
        flavor = w.runtimes.flavors[0]
        with patch.object(runtimes, "installing", new_callable=PropertyMock, return_value=True), \
             patch.object(runtimes, "installing_flavor", new_callable=PropertyMock, return_value=flavor.id):
            w._runtimes_changed_for_downloads(); w.runtimes.progress.emit(50, 100, "x")
            record = w.downloads_page.records()[0]; self.assertEqual((record["kind"], record["state"]), ("runtime", "downloading"))
            self.assertEqual(w.downloads_page._rows[record["id"]].progress.value(), 500)
            self.assertEqual(len(w.downloads_page.active()), 1)
        w._runtimes_changed_for_downloads()                                         # the install ended and nothing was installed: it failed or was cancelled
        self.assertEqual(w.downloads_page.records()[0]["state"], "failed"); w._runtime_failed("Hash mismatch")
        self.assertEqual(w.downloads_page.records()[0]["message"], "Hash mismatch")
        self.assertEqual(w.downloads_page.records()[0]["kind"], "runtime")
        with patch.object(runtimes, "installing", new_callable=PropertyMock, return_value=True), \
             patch.object(runtimes, "installing_flavor", new_callable=PropertyMock, return_value=flavor.id):
            w._runtimes_changed_for_downloads()                                     # a second install, which succeeds
        w.runtimes.last_install_key = f"managed:b9-{flavor.id}"; w._runtimes_changed_for_downloads()
        self.assertEqual(w.downloads_page.records()[0]["state"], "done")


class RecommendationTests(unittest.TestCase):
    GIB = 1 << 30

    def variants(self, *sizes):
        return [hub.Variant(label, [hub.RepoFile(f"m-{label}.gguf", int(gib * self.GIB))]) for label, gib in sizes]

    def pick(self, variants, gpu, ram):
        got, why = recommend(variants, gpu * self.GIB, ram * self.GIB)
        return (got.label if got else None), why

    def test_it_prefers_q4_k_m_when_it_fits_the_gpu(self):
        files = self.variants(("Q2_K", 3), ("Q4_K_M", 5), ("Q8_0", 8))
        self.assertEqual(self.pick(files, 12, 32)[0], "Q4_K_M")

    def test_it_steps_down_to_stay_on_the_gpu(self):
        files = self.variants(("Q2_K", 3), ("Q3_K_M", 4), ("Q4_K_M", 6), ("Q8_0", 9))
        self.assertEqual(self.pick(files, 6, 32)[0], "Q3_K_M")

    def test_it_falls_back_to_ram_and_says_it_is_slower(self):
        label, why = self.pick(self.variants(("Q2_K", 11), ("Q4_K_M", 18)), 8, 32)
        self.assertEqual(label, "Q4_K_M"); self.assertIn("slower", why)
        self.assertEqual(self.pick(self.variants(("Q4_K_M", 5)), 0, 16)[0], "Q4_K_M")

    def test_it_only_mentions_ram_for_a_file_that_would_use_it(self):
        label, why = self.pick(self.variants(("alpha", 3), ("beta", 5)), 12, 32)               # no format in the names
        self.assertEqual(label, "beta"); self.assertNotIn("RAM", why)
        label, why = self.pick(self.variants(("IQ2_XS", 5), ("Q8_0", 20)), 8, 32)
        self.assertEqual(label, "IQ2_XS"); self.assertNotIn("slower", why)

    def test_it_suggests_nothing_when_nothing_can_run(self):
        label, why = self.pick(self.variants(("Q4_K_M", 90)), 8, 32)
        self.assertIsNone(label); self.assertIn("smaller model", why)

    def test_unknown_memory_still_offers_the_usual_choice(self):
        self.assertEqual(self.pick(self.variants(("Q4_K_M", 5), ("Q8_0", 8)), 0, 0)[0], "Q4_K_M")
        self.assertEqual(self.pick([], 8, 32), (None, ""))


if __name__ == "__main__":
    unittest.main()


class DeletionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name).resolve(); self.addCleanup(self.tmp.cleanup)

    def info(self, path, kind="gguf", **extra):
        return {"kind": kind, "path": str(path), **extra}

    def test_a_split_model_deletes_every_part(self):
        parts = [self.root / "dl/acme/Big" / f"big-{i:05d}-of-00003.gguf" for i in (1, 2, 3)]
        for part in parts: part.parent.mkdir(parents=True, exist_ok=True); part.write_bytes(b"x" * 10)
        plan = library.deletion_plan(self.info(parts[0]))
        self.assertEqual(sorted(plan["files"]), parts); self.assertEqual(plan["files"][-1], parts[0]); self.assertEqual(plan["size"], 30)
        self.assertEqual(library.delete_files(plan["files"], tidy=[self.root / "dl"]), "")
        self.assertFalse((self.root / "dl/acme").exists())                      # the emptied folders go...
        self.assertTrue((self.root / "dl").is_dir())                            # ...but not the folder that was being tidied

    def test_a_trance_model_takes_its_tokenizer_file(self):
        model = self.root / "m.bin"; model.write_bytes(b"x" * 5); Path(str(model) + ".tok").write_bytes(b"y" * 3)
        plan = library.deletion_plan(self.info(model, "trance"))
        self.assertEqual([p.name for p in plan["files"]], ["m.bin.tok", "m.bin"]); self.assertEqual(plan["size"], 8)

    def test_folders_with_other_files_are_kept(self):
        model = self.root / "dl/acme/a.gguf"; model.parent.mkdir(parents=True); model.write_bytes(b"x"); (model.parent / "notes.txt").write_text("keep")
        library.delete_files([model], tidy=[self.root / "dl"])
        self.assertTrue((model.parent / "notes.txt").is_file())

    def test_folders_outside_the_tidy_list_are_never_removed(self):
        model = self.root / "elsewhere/a.gguf"; model.parent.mkdir(); model.write_bytes(b"x")
        library.delete_files([model], tidy=[self.root / "dl"])
        self.assertTrue(model.parent.is_dir())

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_cache_links_never_include_a_shared_blob_or_another_revision(self):
        repo = self.root / "hub/models--acme--Tiny"
        blob = repo / "blobs/abc123"
        link = repo / "snapshots/rev1/tiny.gguf"
        blob.parent.mkdir(parents=True); link.parent.mkdir(parents=True)
        blob.write_bytes(b"x"); link.symlink_to(blob)
        plan = library.deletion_plan(self.info(blob, listed_path=str(link)))
        self.assertEqual(plan["files"], [link])
        self.assertEqual(plan["size"], 0)

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_any_other_link_is_removed_without_touching_what_it_points_to(self):
        real = self.root / "keep/real.gguf"; real.parent.mkdir(); real.write_bytes(b"x" * 9)
        link = self.root / "dl/link.gguf"; link.parent.mkdir(); link.symlink_to(real)
        plan = library.deletion_plan(self.info(real, listed_path=str(link)))
        self.assertEqual(plan["files"], [link]); self.assertEqual(plan["size"], 0); self.assertTrue(plan["notes"])
        library.delete_files(plan["files"])
        self.assertTrue(real.is_file()); self.assertFalse(link.is_symlink())

    def test_a_failure_part_way_keeps_the_model_listed_and_removes_the_rest_on_retry(self):
        parts = [self.root / f"big-{i:05d}-of-00003.gguf" for i in (1, 2, 3)]
        for part in parts: part.write_bytes(b"x")
        plan = library.deletion_plan(self.info(parts[0]))
        self.assertEqual(plan["files"][-1], parts[0])                              # the listed file goes last
        real = Path.unlink
        def flaky(path, missing_ok=False):
            if path.name == parts[1].name: raise PermissionError(13, "Permission denied")
            return real(path, missing_ok=missing_ok)
        with patch.object(Path, "unlink", flaky):
            message = library.delete_files(plan["files"])
        self.assertIn("big-00002", message); self.assertIn("try again", message)
        self.assertTrue(parts[0].is_file()); self.assertFalse(parts[2].exists())   # nothing hidden: the model is still found, and what could go has gone
        self.assertEqual(library.delete_files(library.deletion_plan(self.info(parts[0]))["files"]), "")
        self.assertFalse(any(p.exists() for p in parts))

    def test_split_parts_with_a_capital_suffix_are_all_found(self):
        parts = [self.root / f"M-{i:05d}-of-00002.GGUF" for i in (1, 2)]
        for part in parts: part.write_bytes(b"x")
        self.assertEqual(sorted(library.deletion_plan(self.info(parts[0]))["files"]), parts)

    def test_folders_that_are_scanned_for_models_are_never_tidied_away(self):
        model = self.root / "home/.lmstudio/models/owner/repo/m.gguf"; model.parent.mkdir(parents=True); model.write_bytes(b"x")
        library.delete_files([model], tidy=[self.root / "home"], keep=[self.root / "home/.lmstudio/models"])
        self.assertFalse((self.root / "home/.lmstudio/models/owner").exists())
        self.assertTrue((self.root / "home/.lmstudio/models").is_dir())

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_a_trance_model_that_is_a_link_removes_only_the_link(self):
        real = self.root / "elsewhere/m.bin"; real.parent.mkdir(); real.write_bytes(b"x"); Path(str(real) + ".tok").write_bytes(b"y")
        link = self.root / "models/m.bin"; link.parent.mkdir(); link.symlink_to(real)
        plan = library.deletion_plan(self.info(real, "trance", listed_path=str(link)))
        self.assertEqual(plan["files"], [link]); self.assertTrue(plan["notes"])
        library.delete_files(plan["files"]); self.assertTrue(real.is_file()); self.assertTrue(Path(str(real) + ".tok").is_file())

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_a_link_inside_the_download_folder_counts_as_being_downloaded_into(self):
        page = FindModelsPage(self.root / "dl", base="http://127.0.0.1:9"); self.addCleanup(dispose, page)
        outside = self.root / "outside/x.gguf"; outside.parent.mkdir(); outside.write_bytes(b"x")
        link = self.root / "dl/acme/Repo/x.gguf"; link.parent.mkdir(parents=True); link.symlink_to(outside)
        page.worker = object(); page.active_root, page.active_repo = self.root / "dl", "acme/Repo"
        self.assertTrue(page.is_downloading_into([link])); self.assertFalse(page.is_downloading_into([outside]))
        page.worker = None

    def test_a_file_that_cannot_be_removed_is_reported(self):
        target = self.root / "a.gguf"; target.write_bytes(b"x")
        with patch.object(Path, "unlink", side_effect=PermissionError(13, "Permission denied")):
            self.assertIn("Permission denied", library.delete_files([target]))


class MyModelsHarness(unittest.TestCase):
    """A window with two downloaded models, shared by the managed and external model tests (it has no tests of its own)."""
    def setUp(self):
        from gui import app as appmod
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.dl = Path(self.tmp.name).resolve() / "downloads"
        self.model = write(self.dl / "acme/Tiny-GGUF/Tiny-Q4_K_M.gguf", *chat_model("Doomed"))
        self.other = write(self.dl / "acme/Other-GGUF/Other-Q4_K_M.gguf", *chat_model("Survivor"))
        scan = patch("gui.app.discover_gguf", return_value=[]); scan.start(); self.addCleanup(scan.stop)
        runs = patch("gui.app.latest_run", return_value=None); runs.start(); self.addCleanup(runs.stop)
        self.window = appmod.MainWindow(state_dir=Path(self.tmp.name) / "state"); self.window.timer.stop()
        self.window.show(); self.addCleanup(lambda: dispose(self.window))
        self.window.find_models_page.set_download_folder(self.dl); self.window._set_download_folder(str(self.dl))
        self.window.preferences["gguf_paths"] = [str(self.model.resolve()), str(self.other.resolve())]
        self.window.preferences["default_model"] = str(self.model.resolve())
        self.window.refresh_models(); self.window._show_page(7)

    def choose(self, row, label):
        """Open a row's three-dots menu and pick `label` (a real QMenu.exec would block); returns {label: (enabled, tooltip)}."""
        seen = {}
        class Menu(QMenu):
            def exec(menu, *args):
                for a in menu.actions(): seen[a.text()] = (a.isEnabled(), a.toolTip())
                return next((a for a in menu.actions() if a.text() == label and a.isEnabled()), None)
        with patch("gui.models_pages.QMenu", Menu): row.more_button.click()
        return seen

    def rows(self):
        from gui.models_pages import ModelRow
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)               # rows that were replaced are deleted later
        return {r.rec["title"]: r for r in self.window.my_models_page.findChildren(ModelRow)}


class DeleteFromMyModelsTests(MyModelsHarness):
    def test_deleting_asks_first_then_removes_only_that_model(self):
        self.choose(self.rows()["Doomed"], "Delete\u2026")
        prompt = self.window.delete_prompt
        self.assertTrue(prompt.isVisible()); self.assertIn("Doomed", prompt.title.text()); self.assertIn("Tiny-Q4_K_M.gguf", prompt.files.toPlainText())
        self.assertTrue(self.model.is_file())                                          # nothing is deleted by asking
        prompt.cancel_button.click(); self.assertTrue(self.model.is_file()); self.assertFalse(prompt.isVisible())
        self.choose(self.rows()["Doomed"], "Delete\u2026"); prompt.delete_button.click()
        self.assertFalse(self.model.exists()); self.assertTrue(self.other.is_file())
        self.assertFalse((self.dl / "acme/Tiny-GGUF").exists())
        self.assertEqual(sorted(self.rows()), ["Survivor"])
        self.assertIn("Deleted", self.window.statusBar().currentMessage())
        self.assertNotIn(str(self.model.resolve()), self.window.preferences["gguf_paths"]); self.assertEqual(self.window.preferences["default_model"], "")

    def test_the_menu_has_show_folder_and_delete_and_show_folder_opens_the_folder(self):
        row = self.rows()["Doomed"]; spy = Spy(row.folder_requested)
        with patch("gui.models_pages.QDesktopServices.openUrl") as opened: seen = self.choose(row, "Show folder")
        opened.assert_called_once()
        self.assertEqual(list(seen), ["Show folder", "Delete\u2026"]); self.assertTrue(seen["Delete\u2026"][0])
        self.assertEqual(spy, [[str(self.model.parent)]])
        self.assertFalse(self.window.delete_prompt.isVisible()); self.assertTrue(self.model.is_file())

    def test_the_row_shows_load_details_and_one_more_button(self):
        row = self.rows()["Doomed"]
        self.assertEqual([row.load_button.text(), row.details_button.text(), row.more_button.text()], ["Load", "Details", "\u22ef"])
        self.assertFalse(hasattr(row, "delete_button")); self.assertFalse(hasattr(row, "folder_button"))

    def test_the_loaded_model_cannot_be_deleted(self):
        path = str(self.model.resolve())
        with patch.object(type(self.window), "active_model", property(lambda s: path)):
            self.window.refresh_models()
            row = self.rows()["Doomed"]
            seen = self.choose(row, "Delete\u2026")
            self.assertFalse(seen["Delete\u2026"][0]); self.assertIn("Eject", seen["Delete\u2026"][1]); self.assertFalse(self.window.delete_prompt.isVisible())
            self.window._ask_delete_model(path)                                        # even if asked another way
            self.assertFalse(self.window.delete_prompt.isVisible()); self.assertIn("Eject", self.window.statusBar().currentMessage())
        self.assertTrue(self.model.is_file())

    def test_a_model_that_gets_loaded_while_the_question_is_open_is_not_deleted(self):
        path = str(self.model.resolve())
        self.choose(self.rows()["Doomed"], "Delete\u2026")
        with patch.object(type(self.window), "active_model", property(lambda s: path)):
            self.window.delete_prompt.delete_button.click()
        self.assertTrue(self.model.is_file()); self.assertIn("Eject", self.window.statusBar().currentMessage())

    def test_a_model_that_is_already_gone_just_leaves_the_list(self):
        self.model.unlink(); self.window._ask_delete_model(str(self.model.resolve()))
        self.assertFalse(self.window.delete_prompt.isVisible()); self.assertNotIn("Doomed", self.rows())

    def test_a_download_in_the_same_repository_blocks_deleting(self):
        with patch.object(self.window.find_models_page, "is_downloading_into", return_value=True):
            self.window._ask_delete_model(str(self.model.resolve()))
        self.assertFalse(self.window.delete_prompt.isVisible()); self.assertTrue(self.model.is_file())

    def test_enter_does_not_confirm_a_deletion(self):
        self.choose(self.rows()["Doomed"], "Delete\u2026")
        prompt = self.window.delete_prompt
        self.assertFalse(prompt.delete_button.autoDefault()); self.assertIs(self.window.focusWidget(), prompt.cancel_button)

    def test_a_deleted_download_can_be_downloaded_again(self):
        page = self.window.find_models_page
        self.assertTrue(page._has_files("acme/Tiny-GGUF"))
        self.choose(self.rows()["Doomed"], "Delete\u2026"); self.window.delete_prompt.delete_button.click()
        self.assertFalse(page._has_files("acme/Tiny-GGUF"))


class ExternalModelTests(MyModelsHarness):
    """External model files remain under the control of the owner."""
    def setUp(self):
        super().setUp()
        self.added = write(Path(self.tmp.name).resolve() / "elsewhere/Extra.gguf", *chat_model("Extra"))
        self.window.preferences["gguf_paths"].append(str(self.added)); self.window.refresh_models()

    def test_external_delete_warns_then_removes_the_original_only_after_confirmation(self):
        w = self.window
        path = str(self.added)
        w._delete_model(path, {"files": [self.added], "size": 0})
        self.assertTrue(self.added.exists())
        with patch("gui.library.default_model_folders", return_value=[self.dl, self.added.parent, self.dl / "cache"]):
            self.choose(self.rows()["Extra"], "Delete…")
            self.assertIn("LM Studio", w.delete_prompt.note.text())
            self.assertIn(path, w.delete_prompt.files.toPlainText())
            w.delete_prompt.cancel_button.click()
            self.assertTrue(self.added.exists())
            w._ask_delete_model(path)
            w.delete_prompt.delete_button.click()
        self.assertFalse(self.added.exists())
        self.assertTrue(self.added.parent.exists())
        self.assertNotIn(path, w.preferences["gguf_paths"])

    def test_replacing_external_file_while_confirmation_is_open_aborts(self):
        self.window._ask_delete_model(str(self.added))
        self.added.write_bytes(b"replacement")
        self.window.delete_prompt.delete_button.click()
        self.assertEqual(self.added.read_bytes(), b"replacement")

    def test_download_folder_changed_while_confirming_keeps_the_file(self):
        self.choose(self.rows()["Doomed"], "Delete…")
        self.window.preferences["download_dir"] = str(self.dl.parent / "new")
        self.window.delete_prompt.delete_button.click()
        self.assertTrue(self.model.is_file())

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_managed_folder_link_cannot_delete_an_external_file(self):
        link = self.dl / "Link.gguf"
        link.symlink_to(self.added)
        self.window.preferences["gguf_paths"] = [str(link)]
        self.window.refresh_models()
        self.window._ask_delete_model(str(self.added))
        self.assertIn(str(link), self.window.delete_prompt.files.toPlainText())
        self.assertIn("target is kept", self.window.delete_prompt.note.text())
        self.window.delete_prompt.delete_button.click()
        self.assertFalse(link.is_symlink())
        self.assertTrue(self.added.exists())

    def test_adding_the_default_model_again_keeps_it_the_default(self):
        self.window.preferences["default_model"] = str(self.added)
        with patch("gui.app.QFileDialog.getOpenFileName", return_value=(str(self.added), "")), patch.object(self.window, "_load_model"):
            self.window._browse_model()
        self.assertEqual(self.window.preferences["default_model"], str(self.added)); self.assertEqual(self.window.preferences["gguf_paths"].count(str(self.added)), 1)

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_a_link_deleted_outside_the_app_is_not_remembered_as_the_listed_path(self):
        link = Path(self.tmp.name).resolve() / "links/Linked.gguf"; link.parent.mkdir(); link.symlink_to(self.added)
        self.window.preferences["gguf_paths"] = [str(link)]; self.window.refresh_models()
        link.unlink(); self.window.preferences["gguf_paths"] = [str(self.added)]; self.window.refresh_models()
        self.assertNotIn("listed_path", next(m for m in self.window.models if m["path"] == str(self.added)))

    def test_a_stopped_runs_checkpoint_warns_before_it_is_deleted(self):
        checkpoint = Path(self.tmp.name).resolve() / "run/ckpt.bin"; checkpoint.parent.mkdir(); checkpoint.write_bytes(b"x")
        run = Path(self.tmp.name).resolve() / "run"
        import json; (run / "status.json").write_text(json.dumps({"status": "stopped", "checkpoint": str(checkpoint)}))
        self.window.training_dir = run
        self.assertTrue(self.window._is_resume_checkpoint(str(checkpoint.resolve())))
        self.assertFalse(self.window._is_resume_checkpoint(str(self.added)))
        (run / "status.json").write_text(json.dumps({"status": "finished", "checkpoint": str(checkpoint)}))
        self.assertFalse(self.window._is_resume_checkpoint(str(checkpoint.resolve())))


    def test_resume_needs_the_checkpoint_to_still_exist(self):
        import json
        from gui import app as appmod
        run = Path(self.tmp.name).resolve() / "run"; run.mkdir(); (run / "events.jsonl").write_text("")
        checkpoint = run / "ckpt.bin"; checkpoint.write_bytes(b"x")
        (run / "status.json").write_text(json.dumps({"status": "stopped", "checkpoint": str(checkpoint)}))
        self.window.training_dir = run; self.window.tail = appmod.EventTail(run)
        with patch.object(appmod, "run_alive", return_value=False):
            self.window._poll_training(); self.assertTrue(self.window.resume_button.isEnabled())
            checkpoint.unlink(); self.window._poll_training()
            self.assertFalse(self.window.resume_button.isEnabled()); self.assertIn("cannot be resumed", self.window.train_message.text())


class CompanionNoteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name).resolve(); self.addCleanup(self.tmp.cleanup)

    def test_shared_libraries_stay_protected_inside_a_download_folder(self):
        folders = [self.root / name for name in ("Models", "studio", "legacy", "hub")]
        with patch("gui.library.default_model_folders", return_value=folders):
            locations = library.ModelLocations(folders[0], self.root)
        for folder, source in zip(folders[1:], ("LM Studio", "LM Studio", "Hugging Face cache")):
            with self.subTest(folder=folder):
                self.assertEqual(locations.classify(folder / "model.gguf"), (source, False))
        self.assertTrue(locations.classify(self.root / "own.gguf")[1])

    def test_deleting_a_model_says_which_helper_files_stay(self):
        model = write(self.root / "m/Model-Q4_K_M.gguf", *chat_model("Model"))
        info = {"kind": "gguf", "path": str(model)}
        self.assertFalse(any("Companion" in note for note in library.deletion_plan(info)["notes"]))
        write(self.root / "m/mmproj-Model-f16.gguf", *chat_model("Projector"))
        plan = library.deletion_plan(info)
        self.assertEqual(plan["files"], [model])                                       # still only the model itself
        self.assertTrue(any("mmproj-Model-f16.gguf" in note and "kept" in note for note in plan["notes"]), plan["notes"])

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_classification_recognises_a_saved_link(self):
        real = write(self.root / "elsewhere/m.gguf", *chat_model("M")); link = self.root / "l/m.gguf"; link.parent.mkdir(); link.symlink_to(real)
        kw = dict(project_models=self.root / "p", download_folder=self.root / "d")
        self.assertEqual(library.ModelLocations(saved=[str(link)], **kw).classify(link), ("Added manually", False))
        self.assertEqual(library.ModelLocations(**kw).classify(real), ("Other folder", False))
