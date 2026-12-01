"""The My models / Find models pages, the library records behind them, and the version shown in Settings."""
from __future__ import annotations

import os
import struct
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from gui import APP_DEVELOPER, APP_DEVELOPER_HANDLE, APP_NAME, APP_REPO_URL, APP_VERSION, huggingface as hub, library
from gui.gguf import read_gguf_info
from gui.models_pages import FindModelsPage, MyModelsPage
from gui.settings import SettingsPage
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
        self.assertIn("2 models", page.intro.text()); self.assertIn("4.0 GB", page.intro.text())
        rows = page.findChildren(__import__("gui.models_pages", fromlist=["ModelRow"]).ModelRow)
        by_title = {r.rec["title"]: r for r in rows}
        self.assertTrue(by_title["Alpha"].loaded_badge.isVisibleTo(page) or not by_title["Alpha"].loaded_badge.isHidden())
        self.assertFalse(by_title["Alpha"].load_button.isEnabled()); self.assertTrue(by_title["Trance 1"].load_button.isEnabled())
        spy = Spy(page.load_requested); by_title["Trance 1"].load_button.click()
        self.assertEqual(spy[0], ["/m/t.bin"])

    def test_details_are_hidden_until_asked_for(self):
        page = MyModelsPage(); self.addCleanup(dispose, page); page.set_models(self.records(), ""); page.show()
        row = page.findChildren(__import__("gui.models_pages", fromlist=["ModelRow"]).ModelRow)[0]
        self.assertFalse(row.details.isVisible()); row.details_button.click(); self.assertTrue(row.details.isVisible())
        row.details_button.click(); self.assertFalse(row.details.isVisible())

    def test_an_empty_library_says_where_to_get_models(self):
        page = MyModelsPage(); self.addCleanup(dispose, page); page.set_models([], "")
        self.assertIn("Find models", page.intro.text())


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


if __name__ == "__main__":
    unittest.main()
