"""Validate ZIP layout on all systems and exercise the actual update helper on Windows."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from gui import portable_update as portable, version


class PortableTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "Portable & tools"
        self.root.mkdir()
        self.zip = self.root / portable.ARCHIVE

    def write_zip(self, extra=(), omitted=None, exe=b"new"):
        with zipfile.ZipFile(self.zip, "w", zipfile.ZIP_DEFLATED) as out:
            out.writestr(portable.ROOT + "/", b"")
            for name in [*sorted(portable.REQUIRED), *extra]:
                if name != omitted:
                    info = zipfile.ZipInfo(portable.ROOT + "/" + name)
                    info.filename = portable.ROOT + "/" + name  # Keep any backslash when writing on Windows.
                    out.writestr(info, exe if name == "TranceLLM.exe" else b"new")

    def test_layout_and_space(self):
        self.write_zip(["_internal/Qt6/bin/example.dll"])
        portable.validate_archive(self.zip, self.root)
        with patch("gui.portable_update.shutil.disk_usage") as usage:
            usage.return_value.free = 16
            with self.assertRaisesRegex(ValueError, "space"):
                portable.validate_archive(self.zip, self.root)
        with patch("gui.portable_update.tempfile.TemporaryDirectory", side_effect=PermissionError):
            with self.assertRaisesRegex(ValueError, "writable"):
                portable.validate_archive(self.zip, self.root)
        self.write_zip(omitted="_internal/engine/trance.exe")
        with self.assertRaisesRegex(ValueError, "missing"):
            portable.validate_archive(self.zip, self.root)

    def test_reject_unexpected_entries(self):
        for name in ("TranceLLM/Chats/chat.json", "trancellm.exe", "_internal/../notes",
                     "_internal/aux.txt", "_internal/file:stream", "_internal/a\\b", "_internal/ends."):
            with self.subTest(name=name):
                self.write_zip([name])
                with self.assertRaises(ValueError):
                    portable.validate_archive(self.zip, self.root)

    def test_recognition_requires_unmarked_portable_build(self):
        program = self.root / "TranceLLM.exe"
        program.touch()
        self.enterContext(patch.object(sys, "platform", "win32"))
        self.enterContext(patch.object(sys, "frozen", True, create=True))
        self.enterContext(patch.object(sys, "executable", str(program)))
        self.enterContext(patch.dict(os.environ, APPIMAGE=""))
        self.enterContext(patch.object(portable, "powershell", return_value="powershell.exe"))
        self.assertIsNone(version.portable_root())
        engine = self.root / "_internal/engine/trance.exe"
        engine.parent.mkdir(parents=True)
        engine.touch()
        self.assertEqual(version.portable_root(), self.root.resolve())
        (self.root / version.MARKER_NAME).write_text("unknown")
        self.assertIsNone(version.portable_root())

    @unittest.skipUnless(sys.platform == "win32", "requires Windows PowerShell")
    def test_relaunch_and_rollback_preserve_home_and_unrelated_files(self):
        system = Path(os.environ["SystemRoot"]) / "System32"
        old = (system / "whoami.exe").read_bytes()
        new = (system / "hostname.exe").read_bytes()
        app = self.root / "TranceLLM.exe"
        home = self.root / "TranceLLM/Chats/chat.json"
        home.parent.mkdir(parents=True)
        home.write_bytes(b"keep")
        extra = self.root / "notes.txt"
        extra.write_bytes(b"keep")
        log = self.root / "update.log"
        engine = self.root / "_internal/engine/trance.exe"
        engine.parent.mkdir(parents=True)
        for failure in ("partial", "hash", None):
            with self.subTest(failure=failure):
                app.write_bytes(old)
                engine.write_bytes(b"old")
                log.unlink(missing_ok=True)
                # Simulate a failure mid-swap by omitting the last entry after preflight.
                self.write_zip(omitted="LICENSE" if failure == "partial" else None, exe=new)
                digest = hashlib.sha256(self.zip.read_bytes()).hexdigest()
                process = portable.launch(self.root, self.zip, "0"*64 if failure == "hash" else digest,
                                          99999999, log, os.environ)
                self.assertEqual(process.wait(45), int(bool(failure)), log.read_bytes() if log.exists() else "")
                self.assertEqual(app.read_bytes(), old if failure else new)
                self.assertEqual(engine.read_bytes(), b"old" if failure else b"new")
                self.assertEqual(home.read_bytes(), b"keep")
                self.assertEqual(extra.read_bytes(), b"keep")
                self.assertFalse(list(self.root.glob(".trance-update-*")))
