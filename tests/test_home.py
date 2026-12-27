"""First launch, isolated storage and maintenance with no real user settings or models."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import weakref

from PySide6.QtCore import QSettings, QThreadPool, QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QPushButton

from gui import home, bootstrap
from gui.home_ui import HomeDialog, StorageCard


class HomeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.root = self.base / "home with spaces" / "TranceLLM"
        settings = QSettings(str(self.base / "launch.ini"), QSettings.Format.IniFormat)
        self.enterContext(patch("PySide6.QtCore.QSettings", return_value=settings, Status=QSettings.Status))

    def test_cancel_and_reopen(self):
        dialog = HomeDialog(self.root)
        dialog.reject()
        self.assertFalse(self.root.exists())
        self.assertIsNone(home.remembered_home())
        dialog._confirm()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        self.assertEqual(set(p.name for p in self.root.iterdir()), set(home.FOLDERS))
        self.assertEqual(home.remembered_home(), self.root)
        (self.root / "Chats/chats.json").write_text("[]")
        (self.root / "Training").rmdir()
        with patch.object(HomeDialog, "exec", side_effect=AssertionError("unexpected setup")):
            self.assertEqual(bootstrap.saved_home()[0], self.root)
        self.assertTrue((self.root / "Training").is_dir())
        self.assertEqual((self.root / "Chats/chats.json").read_text(), "[]")

    def test_existing_missing_invalid_and_nested_folders(self):
        dialog = HomeDialog(self.root)
        dialog._select(self.base, existing=True)
        dialog._confirm()
        self.assertTrue(dialog.error.text())
        self.assertIsNone(home.remembered_home())
        self.assertFalse((self.base / "Settings").exists())
        home.prepare_home(self.root, create=True)
        with self.assertRaises(ValueError):
            home.prepare_home(self.root / "Models/TranceLLM", create=True)
        dialog._select(self.root, existing=True)
        dialog._confirm()
        self.assertEqual(home.remembered_home(), self.root)
        self.root.rename(self.base / "detached")
        saved, error = bootstrap.saved_home()
        self.assertIsNone(saved)
        self.assertIn(str(self.root), error)
        self.assertFalse(self.root.exists())

    def test_unrelated_files_and_blocked_locations(self):
        self.root.mkdir(parents=True)
        (self.root / "Settings").mkdir()
        (self.root / "Settings/home.txt").write_text("personal notes")
        self.assertFalse(home.is_home(self.root))
        with self.assertRaises(ValueError):
            home.prepare_home(self.root)
        item = self.root / "Models"
        item.write_text("keep")
        with self.assertRaises(ValueError):
            home.prepare_home(self.root, create=True)
        self.assertEqual(set(self.root.iterdir()), {item, self.root / "Settings"})
        self.assertEqual(item.read_text(), "keep")
        with patch("gui.home.tempfile.TemporaryFile", side_effect=PermissionError("read only")):
            dialog = HomeDialog(self.base / "empty")
            dialog._confirm()
            self.assertIn("read only", dialog.error.text())
            self.assertIsNone(home.remembered_home())

    def test_appimage_preferences_follow_folder_across_upgrades(self):
        with patch.dict(os.environ, {"APPIMAGE": str(self.base / "v1.AppImage")}):
            home.remember_home(self.root)
            os.environ["APPIMAGE"] = str(self.base / "v2.AppImage")
            self.assertEqual(home.remembered_home(), self.root)
            os.environ["APPIMAGE"] = str(self.base / "other/v1.AppImage")
            self.assertIsNone(home.remembered_home())

    def test_storage_card_and_backup(self):
        home.prepare_home(self.root, create=True)
        (self.root / "Settings/studio.lock").write_text("test")
        (self.root / "Chats/chats.json").write_text("[]")
        card = StorageCard(self.root)
        card.show()
        QThreadPool.globalInstance().waitForDone()
        self.app.processEvents()
        self.assertEqual(card.sizes["Chats"].text(), "2 B")
        self.assertIn("in home", card.usage.text())
        card.set_override()
        self.assertFalse(card.change.isEnabled())
        card.close()
        backup = self.base / "backup"
        home.backup_home(self.root, backup)
        self.assertTrue(home.is_home(backup))
        self.assertFalse((backup / "Settings/studio.lock").exists())
        self.assertEqual((backup / "Chats/chats.json").read_text(), "[]")
        with self.assertRaises(FileExistsError):
            home.backup_home(self.root, backup)
        with self.assertRaises(ValueError):
            home.backup_home(self.root, self.root / "Workspace/nested")

    def test_storage_buttons_and_window_lifetime(self):
        home.prepare_home(self.root, create=True)
        card = StorageCard(self.root)
        card.set_search_paths([str(self.base)])
        buttons = {b.text(): b for b in card.findChildren(QPushButton)}
        with patch("gui.home_ui.QDesktopServices.openUrl", return_value=True) as opened:
            buttons["Open folder"].click()
            self.assertEqual(Path(opened.call_args.args[0].toLocalFile()), self.root)
            buttons["Models"].click()
            self.assertEqual(Path(opened.call_args.args[0].toLocalFile()), self.root / "Models")
        requests = []
        card.maintenance_requested.connect(requests.append)
        buttons["Back up home…"].click()
        buttons["Clear partial downloads…"].click()
        self.assertEqual(requests, ["backup", "clear"])
        buttons["Remove"].click()
        self.assertEqual(card.paths, [])
        # Signal callbacks should not keep a closed card alive until Qt shuts down.
        ref = weakref.ref(card)
        del buttons, card
        self.assertIsNone(ref())

    def test_only_tracked_paused_parts_inside_models_qualify_for_cleanup(self):
        models = self.root / "Models"
        part = models / "owner/repo/model.gguf.part"
        part.parent.mkdir(parents=True)
        part.write_bytes(b"partial")
        (part.parent / "unrelated.gguf.part").touch()
        record = dict(id="one", root=str(models), files=[dict(path="model.gguf")],
                      kind="model", state="paused", repo_id="owner/repo")
        self.assertEqual(home.partial_downloads(self.root, [record]), {"one": {part}})
        for update in [dict(root=str(self.base)), dict(state="downloading"), dict(state="done"),
                       dict(files=[dict(path="../../model.gguf")])]:
            self.assertEqual(home.partial_downloads(self.root, [{**record, **update}]), {})

    def test_restore_rebases_internal_models_and_leaves_external_folders_alone(self):
        old = self.base / "original"
        model = str(old / "Models/local.gguf")
        external = str(self.base / "external")
        prefs = dict(home_dir=str(old), default_model=model, model_folders=[external],
                     model_sampling={model: {"top_k": 5}}, downloads=[dict(root=str(old / "Models"), paths=[model])])
        home.relocate_preferences(prefs, self.root)
        restored = str(self.root / "Models/local.gguf")
        self.assertEqual(prefs["default_model"], restored)
        self.assertEqual(prefs["model_sampling"][restored], {"top_k": 5})
        self.assertEqual(prefs["downloads"][0]["paths"], [restored])
        self.assertEqual(prefs["model_folders"], [external])

    def test_change_home_updates_next_launch_without_touching_current_files(self):
        home.prepare_home(self.root, create=True)
        (self.root / "Chats/chats.json").write_text("keep")
        card = StorageCard(self.root)
        new = self.base / "other"
        with patch("gui.home_ui.QFileDialog.getExistingDirectory", return_value=str(new)):
            dialog = HomeDialog(self.root, card)
            dialog._new()
            self.assertFalse(new.exists())
            dialog._confirm()
        self.assertEqual(bootstrap.saved_home()[0], new / "TranceLLM")
        self.assertEqual(card.root, self.root)
        self.assertEqual((self.root / "Chats/chats.json").read_text(), "keep")
        card.close()

    def test_close_and_escape_during_setup_never_write(self):
        from gui.app import MainWindow

        with patch("gui.home_ui.default_home", return_value=self.root):
            for escape in (True, False):
                window = MainWindow(setup_error="")
                overlay = window.home_overlay
                if escape:
                    QTimer.singleShot(0, lambda: QTest.keyClick(overlay.form.confirm, Qt.Key.Key_Escape))
                else:
                    QTimer.singleShot(0, window.close)
                self.assertIsNone(window.choose_home())
                self.assertFalse(window.isVisible())
                self.assertFalse(self.root.exists())
                self.assertIsNone(home.remembered_home())
                window.deleteLater()

    def test_real_first_launch_and_relaunch_bind_paths_before_use(self):
        script = """
from pathlib import Path
import sys
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from gui import bootstrap, home
from gui.home_ui import HomeOverlay
app = QApplication([])
target = Path(sys.argv.pop())
def interact():
    assert app.activeModalWidget() is None
    window = next(w for w in app.topLevelWidgets() if w.isVisible() and w.isWindow() and hasattr(w, 'home_overlay'))
    if not target.exists():
        overlay = window.home_overlay
        assert isinstance(overlay, HomeOverlay) and not overlay.form.isWindow()
        assert overlay.isVisible() and not window.centralWidget().isEnabled()
        window.resize(1050, 710)
        assert overlay.geometry() == window.rect()
        assert not hasattr(window, 'engine')
        overlay.form._select(target, existing=False)
        overlay.form.confirm.click()
    else:
        assert window.home_overlay is None
    def verify_open():
        assert window.isVisible() and window.centralWidget().isEnabled()
        assert window.home_overlay is None
        assert window.chat_dir == target / "Chats"
        assert window.settings_page.storage_card.root == target
        assert window.config_builder.root == target
        assert window.download_folder == target / "Models"
        assert window.engine.trance.process.workingDirectory() == str(target)
        app.quit()
    QTimer.singleShot(100, verify_open)
QTimer.singleShot(0, interact)
assert bootstrap.main() == 0
from gui import runtime, storage
assert storage.ROOT == target
assert runtime.ENGINE.parent == runtime.BUNDLE
assert (target / 'Settings/settings.json').is_file()
assert not (target / 'Chats/chats.json').exists()
assert not (target / 'data').exists()
"""
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen", XDG_CONFIG_HOME=str(self.base / "qt"), HOME=str(self.base))
        env.pop("TRANCE_PROJECT_DIR", None)
        if sys.platform != "linux":
            self.skipTest("XDG-isolated QSettings test")
        for _ in range(2):
            subprocess.run([sys.executable, "-c", script, str(self.root)], env=env, check=True, timeout=20)
