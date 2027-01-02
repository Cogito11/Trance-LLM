"""Updating from Settings: versions, signatures, the manifest, downloading, applying an update, and the card that shows it.

Everything runs against a small local server standing in for the rolling release, so nothing touches the internet.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import warnings
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from gui import APP_VERSION, signing, updates, version
from gui.update_card import UpdateCard
from gui.update_controller import UpdateController

app = QApplication.instance() or QApplication([])
BIG = "9.9.9"
NAMES = {"appimage": f"TranceLLM-{BIG}-x86_64.AppImage", "deb": f"trance-llm_{BIG}_amd64.deb", "windows-installer": f"TranceLLM-{BIG}-windows-x86_64-setup.exe"}

try:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
except ImportError:                                           # only the cross-checks need it
    Ed25519PrivateKey = None


def dispose(widget):
    widget.close(); widget.deleteLater(); QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def wait_for(condition, timeout=10000):
    for _ in range(timeout // 20):
        if condition(): return True
        QTest.qWait(20)
    return condition()


def make_keys():
    key = Ed25519PrivateKey.generate()
    public = base64.b64encode(key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)).decode()
    return key, public


def manifest_for(files: dict[str, bytes], version=BIG) -> dict:
    return {"schema": 1, "version": version, "commit": "abc1234", "built": "2026-01-01T00:00:00Z",
            "assets": {key: {"name": NAMES[key], "size": len(files[NAMES[key]]), "sha256": hashlib.sha256(files[NAMES[key]]).hexdigest()} for key in NAMES}}


class ReleaseServer:
    """The rolling release: serves named files, with Range support, optionally slowly or ignoring Range."""

    def __init__(self, files: dict[str, bytes], *, slow: bool = False, ignore_range: bool = False):
        self.files, self.slow, self.ignore_range = dict(files), slow, ignore_range
        self.requests: list[tuple[str, str]] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass

            def do_GET(self):
                name = self.path.rsplit("/", 1)[-1]
                server.requests.append((name, self.headers.get("Range", "")))
                data = server.files.get(name)
                if data is None: self.send_error(404); return
                start, code = 0, 200
                found = None if server.ignore_range else __import__("re").match(r"bytes=(\d+)-", self.headers.get("Range", ""))
                if found: start, code = int(found.group(1)), 206
                body = data[start:]
                self.send_response(code); self.send_header("Content-Length", str(len(body)))
                if found: self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                self.end_headers()
                try:
                    for offset in range(0, len(body), 256 * 1024):
                        self.wfile.write(body[offset:offset + 256 * 1024])
                        if server.slow: time.sleep(0.02)
                except (BrokenPipeError, ConnectionResetError): pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.http.server_address[1]}/releases/download/rolling"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def stop(self):
        self.http.shutdown(); self.http.server_close()


class ReleaseFiles(unittest.TestCase):
    """A scratch folder, and a release at version 9.9.9 (newer than any real app version) served locally."""
    SIZE = 300_000

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.files = {name: os.urandom(self.SIZE) for name in NAMES.values()}
        self.manifest = manifest_for(self.files)

    def info(self, kind="appimage") -> updates.UpdateInfo:
        return updates.parse_manifest(json.dumps(self.manifest).encode(), kind=kind).update


class ReleaseCase(ReleaseFiles):
    def setUp(self):
        super().setUp()
        self.publish()

    def publish(self, *, slow=False, ignore_range=False, signature: str | None = None, raw: bytes | None = None):
        if getattr(self, "server", None): self.server.stop()
        served = dict(self.files)
        served[updates.MANIFEST_NAME] = raw if raw is not None else json.dumps(self.manifest).encode()
        if signature is not None: served[updates.SIGNATURE_NAME] = signature.encode()
        self.server = ReleaseServer(served, slow=slow, ignore_range=ignore_range); self.addCleanup(self.server.stop)

class VersionTests(unittest.TestCase):
    def test_versions_compare_as_numbers_not_text(self):
        self.assertTrue(updates.is_newer("0.10.0", "0.9.0")); self.assertTrue(updates.is_newer("1.0", "0.99.99"))
        self.assertFalse(updates.is_newer("0.7.2", "0.7.2")); self.assertFalse(updates.is_newer("0.7.1", "0.7.2"))
        self.assertEqual(updates.parse_version("1.2"), updates.parse_version("1.2.0")); self.assertEqual(updates.parse_version("v2.0.1"), updates.parse_version("2.0.1"))

    def test_a_prerelease_is_older_than_its_release(self):
        self.assertTrue(updates.is_newer("1.0.0", "1.0.0-beta.2")); self.assertFalse(updates.is_newer("1.0.0-beta.2", "1.0.0"))
        self.assertTrue(updates.is_newer("1.0.0-beta.10", "1.0.0-beta.2")); self.assertTrue(updates.is_newer("1.0.0-rc.1", "1.0.0-beta.9"))

    def test_nonsense_is_rejected(self):
        for text in ("", "latest", "1.2.3.4.5", "x.y"): self.assertRaises(ValueError, updates.parse_version, text)
        self.assertEqual(updates.parse_version(APP_VERSION)[1], (1,))           # the app's own version always parses


class SigningTests(unittest.TestCase):
    def test_rfc_8032_vectors(self):
        pk = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
        sig = bytes.fromhex("e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b")
        self.assertTrue(signing.verify(pk, b"", sig)); self.assertFalse(signing.verify(pk, b"x", sig))
        pk2 = bytes.fromhex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c")
        sig2 = bytes.fromhex("92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00")
        self.assertTrue(signing.verify(pk2, b"\x72", sig2))

    def test_garbage_never_verifies(self):
        self.assertFalse(signing.verify(b"short", b"m", b"s" * 64)); self.assertFalse(signing.verify(b"\x00" * 32, b"m", b"\x00" * 63))
        self.assertFalse(signing.verify(b"\xff" * 32, b"m", b"\xff" * 64)); self.assertFalse(signing.verify_base64("not base64!", b"m", "also not"))

    @unittest.skipIf(Ed25519PrivateKey is None, "the cryptography package is not installed")
    def test_agrees_with_the_cryptography_package(self):
        for size in (0, 1, 200, 5000):
            key, public = make_keys(); message = os.urandom(size); signature = base64.b64encode(key.sign(message)).decode()
            self.assertTrue(signing.verify_base64(public, message, signature))
            self.assertFalse(signing.verify_base64(public, message + b"!", signature))
            other = make_keys()[1]; self.assertFalse(signing.verify_base64(other, message, signature))


class ManifestTests(ReleaseFiles):
    def parse(self, manifest=None, *, kind="appimage", **extra):
        return updates.parse_manifest(json.dumps(manifest or self.manifest).encode(), kind=kind, **extra)

    def test_the_update_for_this_kind_of_install_is_picked_out(self):
        for kind, key in (("appimage", "appimage"), ("deb", "deb"), ("installer", "windows-installer")):
            result = self.parse(kind=kind)
            self.assertTrue(result.newer); self.assertEqual(result.update.name, NAMES[key]); self.assertEqual(result.update.size, self.SIZE)
            self.assertEqual(result.update.sha256, self.manifest["assets"][key]["sha256"]); self.assertEqual(result.update.commit, "abc1234")

    def test_up_to_date_and_unsupported_installs_get_no_download(self):
        self.assertEqual(self.parse({**self.manifest, "version": APP_VERSION}), updates.CheckResult(APP_VERSION, False, None))
        result = self.parse(kind="frozen"); self.assertTrue(result.newer); self.assertIsNone(result.update)       # a portable copy is told, not given a file
        self.assertIsNone(self.parse(kind="").update)

    def test_bad_manifests_are_refused(self):
        def bad(change, text):
            manifest = json.loads(json.dumps(self.manifest)); change(manifest)
            with self.assertRaises(updates.UpdateError, msg=text): self.parse(manifest)
        bad(lambda m: m.update(schema=2), "newer format")
        bad(lambda m: m.update(schema=True), "invalid schema")
        bad(lambda m: m.update(assets=["bad"]), "invalid assets")
        bad(lambda m: m.update(version="soon"), "no valid version")
        bad(lambda m: m["assets"].pop("appimage"), "no asset for this kind")
        bad(lambda m: m["assets"]["appimage"].update(name="../../evil.AppImage"), "path traversal in the name")
        bad(lambda m: m["assets"]["appimage"].update(name="sub/dir.AppImage"), "a folder in the name")
        bad(lambda m: m["assets"]["appimage"].update(name=".hidden.AppImage"), "a hidden file")
        bad(lambda m: m["assets"]["appimage"].update(name="evil.exe"), "wrong kind of file for an AppImage")
        bad(lambda m: m["assets"]["appimage"].update(sha256="ABC"), "bad checksum")
        bad(lambda m: m["assets"]["appimage"].update(size=0), "zero size")
        bad(lambda m: m["assets"]["appimage"].update(size=10 ** 13), "absurd size")
        bad(lambda m: m["assets"]["appimage"].update(size=True), "a boolean is not a size")
        with self.assertRaises(updates.UpdateError): updates.parse_manifest(b"not json", kind="appimage")

    @unittest.skipIf(Ed25519PrivateKey is None, "the cryptography package is not installed")
    def test_with_a_public_key_the_signature_must_verify(self):
        key, public = make_keys(); raw = json.dumps(self.manifest).encode(); good = base64.b64encode(key.sign(raw)).decode()
        self.assertTrue(updates.parse_manifest(raw, kind="deb", signature=good, public_key=public).update.signed)
        for signature in (None, "", good[:-4] + "AAAA", base64.b64encode(make_keys()[0].sign(raw)).decode()):
            with self.assertRaises(updates.UpdateError): updates.parse_manifest(raw, kind="deb", signature=signature, public_key=public)
        with self.assertRaises(updates.UpdateError): updates.parse_manifest(raw + b" ", kind="deb", signature=good, public_key=public)      # any change breaks it

    def test_without_a_key_the_update_is_marked_unsigned(self):
        self.assertFalse(self.parse().update.signed)

    def test_only_https_or_loopback_is_ever_contacted(self):
        with self.assertRaises(updates.UpdateError): updates.check_for_update("http://example.com/releases", kind="deb", public_key="")
        with self.assertRaises(updates.UpdateError): updates.check_for_update("file:///etc", kind="deb", public_key="")


class CheckAndDownloadTests(ReleaseCase):
    def test_check_reads_the_manifest_from_the_release(self):
        result = updates.check_for_update(self.server.base, kind="deb", public_key="")
        self.assertEqual((result.latest, result.newer, result.update.name), (BIG, True, NAMES["deb"]))
        self.assertEqual([name for name, _ in self.server.requests], [updates.MANIFEST_NAME])           # a key-less check fetches nothing else

    @unittest.skipIf(Ed25519PrivateKey is None, "the cryptography package is not installed")
    def test_check_fetches_and_enforces_the_signature_when_a_key_is_set(self):
        key, public = make_keys(); raw = json.dumps(self.manifest).encode()
        self.publish(signature=base64.b64encode(key.sign(raw)).decode(), raw=raw)
        self.assertTrue(updates.check_for_update(self.server.base, kind="deb", public_key=public).update.signed)
        self.publish(signature=base64.b64encode(make_keys()[0].sign(raw)).decode(), raw=raw)
        with self.assertRaises(updates.UpdateError): updates.check_for_update(self.server.base, kind="deb", public_key=public)

    def test_a_missing_manifest_and_an_unreachable_server_are_explained(self):
        self.publish(raw=b"")
        self.server.files.pop(updates.MANIFEST_NAME)
        with self.assertRaisesRegex(updates.UpdateError, "No update information"): updates.check_for_update(self.server.base, kind="deb", public_key="")
        self.server.stop(); self.addCleanup(lambda: None)
        with self.assertRaisesRegex(updates.UpdateError, "Could not reach"): updates.check_for_update(self.server.base, kind="deb", public_key="")

    def test_download_is_verified_and_gets_its_name_only_when_complete(self):
        info, target = self.info("deb"), self.folder / "stage"
        seen = []
        path = updates.download_update(info, target, base_url=self.server.base, progress=lambda done, total: seen.append((done, total)))
        self.assertEqual(path, target / info.name); self.assertEqual(path.read_bytes(), self.files[info.name])
        self.assertFalse((target / (info.name + ".part")).exists()); self.assertEqual(seen[-1], (self.SIZE, self.SIZE))

    def test_an_appimage_is_made_executable(self):
        path = updates.download_update(self.info("appimage"), self.folder / "stage", base_url=self.server.base)
        self.assertTrue(os.access(path, os.X_OK))

    def test_a_partial_download_resumes_with_a_range_request(self):
        info, target = self.info("deb"), self.folder / "stage"; target.mkdir()
        (target / (info.name + ".part")).write_bytes(self.files[info.name][:100_000])
        path = updates.download_update(info, target, base_url=self.server.base)
        self.assertEqual(path.read_bytes(), self.files[info.name]); self.assertIn((info.name, "bytes=100000-"), self.server.requests)

    def test_a_server_that_ignores_range_just_sends_the_whole_file_again(self):
        self.publish(ignore_range=True)
        info, target = self.info("deb"), self.folder / "stage"; target.mkdir()
        (target / (info.name + ".part")).write_bytes(self.files[info.name][:100_000])
        self.assertEqual(updates.download_update(info, target, base_url=self.server.base).read_bytes(), self.files[info.name])

    def test_a_file_that_fails_its_checksum_is_deleted_not_kept(self):
        self.manifest["assets"]["deb"]["sha256"] = "0" * 64
        info, target = self.info("deb"), self.folder / "stage"
        with self.assertRaisesRegex(updates.UpdateError, "checksum"): updates.download_update(info, target, base_url=self.server.base)
        self.assertEqual(list(target.iterdir()), [])

    def test_a_truncated_download_is_not_accepted(self):
        self.manifest["assets"]["deb"]["size"] = self.SIZE + 50                 # the manifest promises more than the server has
        info, target = self.info("deb"), self.folder / "stage"
        with self.assertRaises(updates.UpdateError): updates.download_update(info, target, base_url=self.server.base)
        self.assertFalse((target / info.name).exists())

    def test_an_already_downloaded_file_is_not_fetched_again(self):
        info, target = self.info("deb"), self.folder / "stage"
        updates.download_update(info, target, base_url=self.server.base); before = len(self.server.requests)
        updates.download_update(info, target, base_url=self.server.base)
        self.assertEqual(len(self.server.requests), before)

    def test_cancelling_keeps_the_partial_file_for_later(self):
        self.files = {name: os.urandom(6_000_000) for name in NAMES.values()}; self.manifest = manifest_for(self.files); self.publish(slow=True)
        info, target = self.info("deb"), self.folder / "stage"; flag = threading.Event()
        def progress(done, total):
            if done > 500_000: flag.set()
        with self.assertRaises(updates.Cancelled): updates.download_update(info, target, base_url=self.server.base, progress=progress, cancelled=flag.is_set)
        part = target / (info.name + ".part"); self.assertTrue(part.is_file()); self.assertLess(part.stat().st_size, 6_000_000)
        self.publish(); self.assertEqual(updates.download_update(info, target, base_url=self.server.base).read_bytes(), self.files[info.name])

    def test_a_download_refuses_when_there_is_no_room(self):
        info = updates.UpdateInfo(BIG, NAMES["deb"], 10 ** 15, "0" * 64, "deb")
        with self.assertRaisesRegex(updates.UpdateError, "free space"): updates.download_update(info, self.folder / "stage", base_url=self.server.base)


class TransferTests(ReleaseFiles):
    def setUp(self):
        super().setUp()
        self.asset = self.info("deb")
        self.body = self.files[self.asset.name]
        self.part = self.folder / (self.asset.name + ".part")
        self.part.write_bytes(self.body[:12])

    def reply(self, data, status=200, header=""):
        reply = io.BytesIO(data)
        reply.status = status
        reply.headers = {"Content-Range": header}
        return reply

    def test_range_must_match_before_appending(self):
        with patch("gui.updates._open", return_value=self.reply(self.body[11:], 206, "bytes 11-299999/300000")):
            with self.assertRaisesRegex(updates.UpdateError, "range"):
                updates.download_update(self.asset, self.folder)
        self.assertEqual(self.part.read_bytes(), self.body[:12])
        with patch("gui.updates._open", return_value=self.reply(self.body[12:], 206, "bytes 12-299999/300000")):
            self.assertEqual(updates.download_update(self.asset, self.folder).read_bytes(), self.body)

    def test_range_rejection_retries_once_from_zero(self):
        rejected = urllib.error.HTTPError("https://example.org", 416, "range", {}, None)
        with patch("gui.updates._open", side_effect=[rejected, self.reply(self.body)]) as request:
            self.assertEqual(updates.download_update(self.asset, self.folder).read_bytes(), self.body)
            self.assertNotIn("headers", request.call_args.kwargs)

    def test_oversized_payload_is_stopped_before_writing_extra_bytes(self):
        with patch("gui.updates._open", return_value=self.reply(self.body + b"x")):
            with self.assertRaisesRegex(updates.UpdateError, "larger"):
                updates.download_update(self.asset, self.folder)
        self.assertLessEqual(self.part.stat().st_size, self.asset.size)
        self.assertFalse((self.folder / self.asset.name).exists())


class ApplyTests(ReleaseFiles):
    def test_the_appimage_swap_keeps_the_old_file_as_previous(self):
        current = self.folder / "TranceLLM-0.0.1-x86_64.AppImage"; current.write_bytes(b"old")
        staged = self.folder / NAMES["appimage"]; staged.write_bytes(b"new")
        self.assertEqual(updates.swap_appimage(current, staged), current)
        self.assertFalse(staged.exists()); self.assertEqual((self.folder / (current.name + ".previous")).read_bytes(), b"old"); self.assertEqual(current.read_bytes(), b"new")
        with self.assertRaises(updates.UpdateError): updates.swap_appimage(staged, self.folder / "elsewhere" / "x.AppImage")

    def apply_appimage(self, args=("--flag",), fail_swap=False):
        current = self.folder / "TranceLLM-0.0.1-x86_64.AppImage"; current.write_bytes(b"old")
        staged = updates.staged_path(self.info(), self.folder); staged.write_bytes(self.files[self.info().name])
        state = self.folder / "state"
        real_replace = os.replace
        def replace(a, b):
            if fail_swap and a == staged: raise PermissionError("read-only")
            real_replace(a, b)
        with patch.dict(os.environ, {"APPIMAGE": str(current), "LD_LIBRARY_PATH": "/x", "_PYI_APPLICATION_HOME_DIR": "/y"}), \
                patch("gui.updates._spawn_linux") as spawn, patch("gui.updates.os.replace", replace):
            updates.apply_update(self.info("appimage"), staged, state, kind="appimage", args=list(args), pid=4242)
        return current, staged, state, spawn

    def test_restart_swaps_the_file_and_starts_the_new_one_after_the_app_exits(self):
        current, staged, state, spawn = self.apply_appimage()
        pid, mode, payload, log, command, env = spawn.call_args.args
        self.assertEqual((pid, mode, payload, command), (4242, "launch", "", [str(current), "--flag"]))
        self.assertTrue((self.folder / (current.name + ".previous")).exists())
        self.assertEqual(current.read_bytes(), self.files[self.info().name])
        self.assertFalse(staged.exists())
        self.assertNotIn("APPIMAGE", env); self.assertNotIn("_PYI_APPLICATION_HOME_DIR", env); self.assertEqual(env["PYINSTALLER_RESET_ENVIRONMENT"], "1")
        self.assertEqual(json.loads((state / updates.PENDING_NAME).read_text())["version"], BIG)

    def test_a_swap_that_fails_keeps_the_working_version_and_says_why(self):
        current, staged, state, spawn = self.apply_appimage(fail_swap=True)
        self.assertEqual(spawn.call_args.args[4][0], str(current)); self.assertTrue(current.exists())
        self.assertIn("Could not replace", (state / updates.LOG_NAME).read_text())
        self.assertEqual(current.read_bytes(), b"old")
        self.assertTrue(staged.exists())
        self.assertFalse(current.with_name(current.name + ".previous").exists())

    def test_failed_swap_on_a_drive_without_hard_links_restores_the_original(self):
        with patch("gui.updates.os.link", side_effect=OSError("unsupported")):
            current, staged, state, spawn = self.apply_appimage(fail_swap=True)
        self.assertEqual(current.read_bytes(), b"old")
        self.assertTrue(staged.exists())
        self.assertEqual(spawn.call_args.args[4][0], str(current))


    def test_the_deb_is_installed_through_pkexec_apt_after_exit(self):
        staged = self.folder / NAMES["deb"]; staged.write_bytes(self.files[staged.name])
        with patch("gui.updates._spawn_linux") as spawn, patch("gui.updates.shutil.which", return_value="/usr/bin/pkexec"):
            updates.apply_update(self.info("deb"), staged, self.folder / "state", kind="deb", args=["--x"], pid=7)
        pid, mode, payload, log, command, env = spawn.call_args.args
        self.assertEqual((pid, mode, payload, command), (7, "deb", str(staged), [updates.DEB_LAUNCHER, "--x"]))
        with patch("gui.updates.shutil.which", return_value=None), self.assertRaisesRegex(updates.UpdateError, "sudo apt install"):
            updates.apply_update(self.info("deb"), staged, self.folder / "state", kind="deb", pid=7)

    def test_the_windows_installer_is_run_silently_and_relaunches(self):
        command = updates.windows_helper_command(Path(r"C:\Users\Ann O'Neil\setup.exe"), 99, Path(r"C:\Users\Ann\update.log"))
        script = command[-1]
        self.assertEqual(command[0], "powershell.exe"); self.assertIn("Wait-Process -Id 99", script)
        self.assertLess(script.index("if (Get-Process -Id 99)"), script.index("Start-Process"))
        self.assertIn("'C:\\Users\\Ann O''Neil\\setup.exe'", script)                       # a quote in the path cannot end the string early
        for flag in ("/SILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/CLOSEAPPLICATIONS", "/RELAUNCH=1"): self.assertIn(f"'{flag}'", script)
        self.assertIn("-Wait", script); self.assertIn("/LOG=\"C:\\Users\\Ann\\update.log\"", script)

    def test_an_unsupported_install_cannot_apply(self):
        with self.assertRaises(updates.UpdateError): updates.apply_update(self.info("deb"), self.folder / "x", self.folder, kind="frozen")

    def test_startup_reports_whether_the_update_landed(self):
        state = self.folder / "state"; state.mkdir()
        self.assertIsNone(updates.startup_report(state))
        (state / updates.PENDING_NAME).write_text(json.dumps({"version": APP_VERSION}))
        notice = updates.startup_report(state); self.assertTrue(notice.ok); self.assertIn(APP_VERSION, notice.text); self.assertFalse((state / updates.PENDING_NAME).exists())
        (state / updates.PENDING_NAME).write_text(json.dumps({"version": BIG}))
        notice = updates.startup_report(state); self.assertFalse(notice.ok); self.assertIn("did not install", notice.text); self.assertIn(updates.LOG_NAME, notice.text)
        (state / updates.PENDING_NAME).write_text("garbage"); self.assertIsNone(updates.startup_report(state))

    def test_cleanup_only_removes_the_recorded_backup(self):
        current, _, state, _ = self.apply_appimage()
        previous = current.with_name(current.name + ".previous")
        unrelated = self.folder / "Other.AppImage.previous"
        unrelated.write_bytes(b"keep")
        (state / "updates").mkdir()
        newer = state / "updates" / "new.deb.part"
        newer.write_bytes(b"keep")
        with patch.dict(os.environ, {"APPIMAGE": str(current)}), patch("gui.updates.is_newer", return_value=False):
            receipt = updates.startup_report(state).receipt
            self.assertEqual(updates.startup_report(state).receipt, receipt, "early exit must not orphan the backup")
            updates.cleanup_after_update(state, "appimage", receipt)
            self.assertIsNone(updates.startup_report(state))
            self.assertFalse(previous.exists())
            previous.write_bytes(b"replacement")
            updates.cleanup_after_update(state, "appimage", receipt)
        self.assertEqual(previous.read_bytes(), b"replacement")
        self.assertTrue(current.exists())
        self.assertTrue(unrelated.exists())
        self.assertTrue(newer.exists())

    def test_failed_launch_restores_appimage_and_clears_pending(self):
        current = self.folder / "Old.AppImage"
        current.write_bytes(b"old")
        staged = updates.staged_path(self.info(), self.folder)
        staged.write_bytes(self.files[self.info().name])
        with patch.dict(os.environ, {"APPIMAGE": str(current)}), patch("gui.updates._spawn_linux", side_effect=OSError("busy")):
            with self.assertRaises(OSError):
                updates.apply_update(self.info(), staged, self.folder, kind="appimage")
        self.assertEqual(current.read_bytes(), b"old")
        self.assertFalse((self.folder / updates.PENDING_NAME).exists())

    def test_changed_payload_is_refused_before_handoff(self):
        staged = self.folder / NAMES["deb"]
        staged.write_bytes(b"x" * self.SIZE)
        with patch("gui.updates._spawn_linux") as spawn, self.assertRaisesRegex(updates.UpdateError, "changed"):
            updates.apply_update(self.info("deb"), staged, self.folder, kind="deb")
        spawn.assert_not_called()
        self.assertFalse((self.folder / updates.PENDING_NAME).exists())


@unittest.skipUnless(os.name == "posix" and shutil.which("sh"), "the helper script is a POSIX shell script")
class LinuxHelperTests(unittest.TestCase):
    """Runs the real helper script with stand-ins for pkexec and apt-get, so the order of events is what is tested."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name); bin_dir = self.dir / "bin"; bin_dir.mkdir()
        self.trace = self.dir / "trace.txt"
        (bin_dir / "pkexec").write_text('#!/bin/sh\necho "pkexec $*" >> "$TRACE"\nexec "$@"\n')
        (bin_dir / "apt-get").write_text('#!/bin/sh\necho "apt-get $*" >> "$TRACE"\nkill -0 "$APP_PID" 2>/dev/null && echo "APP STILL RUNNING" >> "$TRACE"\nexit "${APT_EXIT:-0}"\n')
        (self.dir / "launch").write_text('#!/bin/sh\necho "launched $*" >> "$TRACE"\n')
        for path in (*bin_dir.iterdir(), self.dir / "launch"): path.chmod(0o755)
        self.env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "TRACE": str(self.trace)}

    def run_helper(self, mode, payload, apt_exit=0):
        app = subprocess.Popen(["sleep", "0.6"]); threading.Thread(target=app.wait, daemon=True).start()        # the "app", reaped when it exits
        env = {**self.env, "APP_PID": str(app.pid), "APT_EXIT": str(apt_exit)}
        log = self.dir / "update.log"
        subprocess.run(["/bin/sh", "-c", updates.LINUX_HELPER, "trance-update", str(app.pid), mode, str(payload), str(log), str(self.dir / "launch"), "--flag"],
                       env=env, timeout=30, check=True)
        return self.trace.read_text().splitlines(), log

    def test_it_waits_for_the_app_installs_the_package_and_starts_the_app_again(self):
        payload = self.dir / "x.deb"; payload.write_bytes(b"deb")
        trace, log = self.run_helper("deb", payload)
        self.assertEqual(trace, [f"pkexec apt-get install -y {payload}", f"apt-get install -y {payload}", "launched --flag"])      # no "APP STILL RUNNING"
        self.assertFalse(payload.exists()); self.assertIn("installed", log.read_text())

    def test_a_failed_install_keeps_the_package_and_still_starts_the_app(self):
        payload = self.dir / "x.deb"; payload.write_bytes(b"deb")
        trace, log = self.run_helper("deb", payload, apt_exit=100)
        self.assertEqual(trace[-1], "launched --flag"); self.assertTrue(payload.exists()); self.assertIn("failed", log.read_text())

    def test_launch_mode_only_starts_the_app(self):
        trace, _ = self.run_helper("launch", "")
        self.assertEqual(trace, ["launched --flag"])


class ControllerTests(ReleaseCase):
    def controller(self, kind="installer", **extra):
        state = self.folder / "state"
        c = UpdateController(state, base_url=self.server.base, kind=kind, public_key="", **extra); self.addCleanup(lambda: (c.shutdown(), c.deleteLater()))
        return c

    def test_check_download_and_ready(self):
        c = self.controller(); states = []; c.changed.connect(lambda: states.append(c.state))
        self.assertEqual(c.state, "idle"); c.check()
        self.assertTrue(wait_for(lambda: c.state == "available")); self.assertIn(BIG, c.message); self.assertEqual(c.info.name, NAMES["windows-installer"])
        c.download(); self.assertEqual(c.state, "downloading")
        self.assertTrue(wait_for(lambda: c.state == "ready")); self.assertEqual(c.staged.read_bytes(), self.files[NAMES["windows-installer"]])
        self.assertEqual(c.staged.parent, self.folder / "state" / "updates"); self.assertIn("checking", states); self.assertIn("downloading", states)
        self.assertEqual(c.restart_problem(), "")

    def test_up_to_date(self):
        self.manifest["version"] = APP_VERSION; self.publish(); c = self.controller(); c.check()
        self.assertTrue(wait_for(lambda: c.state == "current")); self.assertIn(APP_VERSION, c.message); self.assertIsNone(c.info)

    def test_windows_portable_manifest_to_restart_and_cleanup(self):
        from gui import portable_update as portable
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            for file in portable.REQUIRED:
                archive.writestr(f"{portable.ROOT}/{file}", b"new")
        body = self.files[portable.ARCHIVE] = data.getvalue()
        self.manifest["assets"]["windows-portable"] = {
            "name": portable.ARCHIVE, "size": len(body), "sha256": hashlib.sha256(body).hexdigest()}
        self.publish()
        self.enterContext(patch("gui.update_controller.portable_root", return_value=self.folder))
        self.enterContext(patch("gui.updates.portable_root", return_value=self.folder))
        c = self.controller("frozen")
        c.check()
        self.assertTrue(wait_for(lambda: c.state == "available"))
        c.download()
        self.assertTrue(wait_for(lambda: c.state == "ready"), c.message)
        self.assertEqual(c.restart_problem(), "")
        with patch.object(portable, "launch") as launch:
            c.apply()
            self.assertEqual(launch.call_args.args[:3], (self.folder, c.staged, c.info.sha256))
        with patch("gui.updates.is_newer", return_value=False):
            notice = updates.startup_report(c.state_dir)
        self.assertTrue(notice.ok)
        updates.cleanup_after_update(c.state_dir, "frozen", notice.receipt)
        self.assertFalse(c.staged.exists())

    def test_an_unrecognized_portable_copy_is_told_about_the_new_version_but_cannot_install_it(self):
        c = self.controller("frozen"); self.assertFalse(c.can_install); c.check()
        self.assertTrue(wait_for(lambda: c.state == "manual")); self.assertIn(BIG, c.message); self.assertIn("portable", c.message)
        c.download(); self.assertEqual(c.state, "manual")                            # nothing to download
        with self.assertRaises(updates.UpdateError): c.apply()

    def test_errors_are_shown_and_can_be_retried(self):
        self.server.files.pop(updates.MANIFEST_NAME); c = self.controller(); c.check()
        self.assertTrue(wait_for(lambda: c.state == "error")); self.assertIn("No update information", c.message)
        self.server.files[updates.MANIFEST_NAME] = json.dumps(self.manifest).encode(); c.check()
        self.assertTrue(wait_for(lambda: c.state == "available"))

    def test_a_bad_download_is_an_error_not_a_ready_update(self):
        self.manifest["assets"]["windows-installer"]["sha256"] = "1" * 64; self.publish(); c = self.controller(); c.check()
        self.assertTrue(wait_for(lambda: c.state == "available")); c.download()
        self.assertTrue(wait_for(lambda: c.state == "error")); self.assertIn("checksum", c.message); self.assertIsNone(c.staged)

    def test_cancel_returns_to_available_and_resumes(self):
        self.files = {name: os.urandom(6_000_000) for name in NAMES.values()}; self.manifest = manifest_for(self.files); self.publish(slow=True)
        c = self.controller(); c.check(); self.assertTrue(wait_for(lambda: c.state == "available")); c.download()
        self.assertTrue(wait_for(lambda: c.done > 300_000)); c.cancel()
        self.assertTrue(wait_for(lambda: c.state == "available")); self.assertIn("continues", c.message)
        self.publish(); c.base_url = self.server.base; c.download(); self.assertTrue(wait_for(lambda: c.state == "ready"))

    def test_a_file_downloaded_earlier_goes_straight_to_ready(self):
        c = self.controller(); c.check(); self.assertTrue(wait_for(lambda: c.state == "available")); c.download(); self.assertTrue(wait_for(lambda: c.state == "ready"))
        again = self.controller(); again.check(); self.assertTrue(wait_for(lambda: again.state == "ready"))

    def test_restart_needs_a_downloaded_update(self):
        c = self.controller(); self.assertIn("no downloaded update", c.restart_problem())
        c.check(); wait_for(lambda: c.state == "available")
        with self.assertRaises(updates.UpdateError): c.apply()

    def test_restart_hands_over_to_apply_update(self):
        c = self.controller(); c.check(); wait_for(lambda: c.state == "available"); c.download(); self.assertTrue(wait_for(lambda: c.state == "ready"))
        with patch("gui.update_controller.apply_update") as apply: c.apply(["--x"])
        self.assertEqual(apply.call_args.args[:3], (c.info, c.staged, c.state_dir)); self.assertEqual(apply.call_args.kwargs, {"kind": "installer", "args": ["--x"]})

    def test_deb_without_pkexec_is_explained_before_the_app_closes(self):
        c = self.controller("deb"); c.check(); wait_for(lambda: c.state == "available"); c.download(); self.assertTrue(wait_for(lambda: c.state == "ready"))
        with patch("gui.update_controller.shutil.which", return_value=None): self.assertIn("sudo apt install", c.restart_problem())

    def test_the_new_version_reports_its_own_arrival(self):
        state = self.folder / "state"; state.mkdir()
        (state / updates.PENDING_NAME).write_text(json.dumps({"version": APP_VERSION}))
        with patch("gui.update_controller.QTimer.singleShot") as later: c = self.controller()
        self.assertTrue(c.notice.ok); later.assert_called_once()                                 # leftovers are cleaned up after it has run a while

    def test_appimage_download_does_not_replace_the_running_file_until_restart(self):
        current = self.folder / NAMES["appimage"]
        current.write_bytes(b"running")
        with patch.dict(os.environ, {"APPIMAGE": str(current)}):
            c = self.controller("appimage")
            c.check(); self.assertTrue(wait_for(lambda: c.state == "available"))
            c.download(); self.assertTrue(wait_for(lambda: c.state == "ready"))
            self.assertEqual(current.read_bytes(), b"running")
            self.assertNotEqual(c.staged, current)
            self.assertEqual(c.restart_problem(), "")
            c.check(); self.assertTrue(wait_for(lambda: c.state == "ready"))
            with patch("gui.updates._spawn_linux") as spawn:
                c.apply()
            self.assertEqual(spawn.call_args.args[4], [str(current)])
            self.assertEqual(current.read_bytes(), self.files[current.name])
            self.assertEqual(current.with_name(current.name + ".previous").read_bytes(), b"running")

    def test_changed_download_is_reported_before_closing(self):
        c = self.controller()
        c.check(); self.assertTrue(wait_for(lambda: c.state == "available"))
        c.download(); self.assertTrue(wait_for(lambda: c.state == "ready"))
        c.staged.write_bytes(b"changed")
        self.assertIn("changed", c.restart_problem())
        c.staged.unlink()
        self.assertIn("missing", c.restart_problem())

    def test_an_appimage_needs_a_writable_folder(self):
        image = self.folder / "TranceLLM.AppImage"; image.write_bytes(b"x")
        with patch.dict(os.environ, {"APPIMAGE": str(image)}):
            self.assertTrue(self.controller("appimage").can_install)
            with patch("gui.version.os.access", return_value=False): self.assertFalse(self.controller("appimage").can_install)


class UpdateCardTests(ReleaseCase):
    def setUp(self):
        super().setUp()
        self.c = UpdateController(self.folder / "state", base_url=self.server.base, kind="installer", public_key=""); self.addCleanup(lambda: (self.c.shutdown(), self.c.deleteLater()))
        self.card = UpdateCard(); self.addCleanup(lambda: dispose(self.card)); self.card.bind(self.c); self.card.show()

    def shown(self, *buttons): return {b for b in ("check", "download", "cancel", "restart", "releases") if getattr(self.card, f"{b}_button").isVisibleTo(self.card)} == set(buttons)

    def test_it_walks_through_check_download_restart(self):
        self.assertTrue(self.shown("check")); self.assertFalse(self.card.status.isVisible())
        self.assertIn("Nothing is checked until you press", self.card.check_button.toolTip())
        self.card.check_button.click(); self.assertFalse(self.card.check_button.isEnabled()); self.assertIn("Checking", self.card.check_button.text())
        self.assertTrue(wait_for(lambda: self.c.state == "available"))
        self.assertTrue(self.shown("check", "download")); self.assertIn(BIG, self.card.status.text()); self.assertIn("MB", self.card.download_button.text())
        self.assertIn("not signed", self.card.download_button.toolTip())                    # no key is configured in this test
        self.card.download_button.click(); self.assertTrue(self.shown("cancel")); self.assertTrue(self.card.progress.isVisibleTo(self.card))
        self.assertTrue(wait_for(lambda: self.c.state == "ready"))
        self.assertTrue(self.shown("check", "restart")); self.assertIn("installer", self.card.detail.text()); self.assertFalse(self.card.progress.isVisibleTo(self.card))
        seen = []; self.card.restart_requested.connect(lambda: seen.append(1)); self.card.restart_button.click(); self.assertEqual(seen, [1])

    def test_large_download_progress_and_clearing_a_previous_notice(self):
        self.card.show_notice("Wait for training.")
        self.c.total, self.c.done = 4 << 30, 3 << 30
        self.c._set("downloading", "Downloading")
        self.assertEqual(self.card.progress.value(), self.card.progress.maximum() * 3 // 4)
        self.assertFalse(self.card.detail.isVisible())

    def test_a_notice_explains_a_refused_restart(self):
        self.card.show_notice("A training run is in progress."); self.assertEqual(self.card.detail.text(), "A training run is in progress."); self.assertTrue(self.card.detail.isVisibleTo(self.card))

    def test_errors_and_manual_updates_offer_the_releases_page(self):
        self.server.files.pop(updates.MANIFEST_NAME); self.card.check_button.click(); self.assertTrue(wait_for(lambda: self.c.state == "error"))
        self.assertTrue(self.shown("check", "releases")); self.assertTrue(self.card.status.property("bad"))
        with patch("gui.update_card.QDesktopServices.openUrl") as opened: self.card.releases_button.click()
        self.assertEqual(opened.call_args.args[0].toString(), updates.RELEASES_PAGE)

    def test_without_a_controller_the_card_is_inert(self):
        card = UpdateCard(); self.addCleanup(lambda: dispose(card)); card.show()
        self.assertFalse(card.check_button.isEnabled()); card.check_button.click()


class MainWindowTests(ReleaseCase):
    """Restart to update from the real window: it refuses while work is in progress, and otherwise closes first and
    only then hands the update to the helper."""

    def setUp(self):
        super().setUp()
        from gui import app as appmod
        self.window = appmod.MainWindow(state_dir=self.folder / "state", binary=Path("/unused-cpu-test-engine"))
        self.addCleanup(lambda: dispose(self.window)); self.window.show()
        self.addCleanup(self.forget_quit_handlers)                 # a quit handler left behind would run in the next test
        self.card = self.window.settings_page.update_card

    @staticmethod
    def forget_quit_handlers():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try: QApplication.instance().aboutToQuit.disconnect()
            except (RuntimeError, TypeError): pass

    def make_ready(self):
        u = self.window.updater
        u.base_url, u.kind, u.public_key = self.server.base, "installer", ""
        u.check(); self.assertTrue(wait_for(lambda: u.state == "available")); u.download(); self.assertTrue(wait_for(lambda: u.state == "ready"))

    def test_the_card_is_in_settings_and_bound_to_the_updater(self):
        self.assertIs(self.card.controller, self.window.updater); self.assertTrue(self.window.settings_page.isAncestorOf(self.card))
        self.assertTrue(self.card.check_button.isEnabled())

    def test_it_refuses_while_a_reply_a_download_or_training_is_running(self):
        self.make_ready()
        with patch("gui.update_controller.apply_update") as apply:
            self.window.operation = "chat"; self.window._restart_to_update()
            self.assertIn("reply", self.card.detail.text()); self.assertTrue(self.window.isVisible())
            self.window.operation = None
            with patch.object(self.window, "_downloads_running", return_value=True): self.window._restart_to_update()
            self.assertIn("downloads", self.card.detail.text())
            with patch.object(self.window, "_training_running", return_value=True): self.window._restart_to_update()
            self.assertIn("training", self.card.detail.text())
        apply.assert_not_called(); self.assertTrue(self.window.isVisible())

    def test_it_closes_first_and_applies_as_the_app_quits(self):
        self.make_ready(); calls = []
        with patch.object(self.window.updater, "apply", lambda args=(): calls.append(list(args))):
            quits = []; real = QApplication.instance().aboutToQuit
            self.window.close = lambda: (quits.append("closed"), real.emit(), True)[2]         # closing the window ends the app, which announces it
            self.window.isVisible = lambda: False
            self.window._restart_to_update()
        self.assertEqual(quits, ["closed"]); self.assertEqual(len(calls), 1)

    def test_if_closing_is_cancelled_nothing_is_replaced(self):
        self.make_ready(); calls = []
        with patch.object(self.window.updater, "apply", lambda args=(): calls.append(1)):
            self.window.close = lambda: True; self.window.isVisible = lambda: True               # the close was ignored (for example, cancelled)
            self.window._restart_to_update(); QApplication.instance().aboutToQuit.emit()
        self.assertEqual(calls, []); self.assertIn("not closed", self.card.detail.text())

    def test_a_running_check_is_stopped_when_the_window_closes(self):
        self.files = {name: os.urandom(6_000_000) for name in NAMES.values()}; self.manifest = manifest_for(self.files); self.publish(slow=True)
        u = self.window.updater; u.base_url, u.kind, u.public_key = self.server.base, "installer", ""
        u.check(); wait_for(lambda: u.state == "available"); u.download(); wait_for(lambda: u.done > 100_000)
        started = time.monotonic(); self.window.close()
        self.assertLess(time.monotonic() - started, 5); self.assertFalse(u._task.isRunning())


class InstallKindTests(unittest.TestCase):
    def test_a_marker_file_beside_the_program_tells_the_packages_apart(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {}, clear=False):
            os.environ.pop("APPIMAGE", None)
            program = Path(folder) / "TranceLLM"; program.write_bytes(b"x")
            with patch.object(sys, "frozen", True, create=True), patch.object(sys, "executable", str(program)):
                self.assertEqual(version.install_kind(), version.FROZEN)                 # the portable zip has no marker
                (Path(folder) / "install-kind.txt").write_text("deb\n"); self.assertEqual(version.install_kind(), version.DEB)
                self.assertEqual(version.install_format(), "Debian package (.deb)"); self.assertTrue(version.can_update())
                (Path(folder) / "install-kind.txt").write_text("installer\r\n"); self.assertEqual(version.install_kind(), version.INSTALLER)
                (Path(folder) / "install-kind.txt").write_text("something else"); self.assertEqual(version.install_kind(), version.FROZEN); self.assertFalse(version.can_update())
                os.environ["APPIMAGE"] = str(program); self.assertEqual(version.install_kind(), version.APPIMAGE)     # an AppImage wins

    def test_an_installed_copy_keeps_its_project_in_documents(self):
        from gui.home import default_home
        with tempfile.TemporaryDirectory() as folder:
            for kind in ("deb", "installer"):
                with patch("gui.home.install_kind", return_value=kind), patch("PySide6.QtCore.QStandardPaths.writableLocation", return_value=folder):
                    project = default_home()
                    self.assertEqual(project, Path(folder) / "TranceLLM")
                    self.assertFalse(project.exists())  # only create after confirmation


class ReleaseManifestToolTests(ReleaseFiles):
    def test_the_tool_describes_exactly_the_files_in_the_folder(self):
        import make_update_manifest as tool
        release = self.folder / "release"; release.mkdir()
        names = tool.release_files("1.2.3"); self.assertEqual(set(names), {"appimage", "deb", "windows-installer", "windows-portable"})
        for name in names.values(): (release / name).write_bytes(os.urandom(1000))
        manifest = tool.build_manifest(release, "1.2.3", commit="deadbeef")
        self.assertEqual((manifest["schema"], manifest["version"], manifest["commit"]), (1, "1.2.3", "deadbeef"))
        for key, name in names.items():
            self.assertEqual(manifest["assets"][key], {"name": name, "size": 1000, "sha256": hashlib.sha256((release / name).read_bytes()).hexdigest()})
        (release / names["deb"]).unlink()
        with self.assertRaises(SystemExit): tool.build_manifest(release, "1.2.3")                    # never promise a file that is not there

    def test_what_the_tool_writes_is_what_the_app_accepts(self):
        import make_update_manifest as tool
        release = self.folder / "release"; release.mkdir()
        for name in tool.release_files(BIG).values(): (release / name).write_bytes(os.urandom(2000))
        raw = json.dumps(tool.build_manifest(release, BIG)).encode()
        for kind in ("appimage", "deb", "installer", "frozen"):
            result = updates.parse_manifest(raw, kind=kind); self.assertTrue(result.newer); self.assertEqual(result.update.size, 2000)

    @unittest.skipIf(Ed25519PrivateKey is None, "the cryptography package is not installed")
    def test_the_signature_the_tool_makes_verifies_in_the_app(self):
        import make_update_manifest as tool
        key = Ed25519PrivateKey.generate()
        seed = base64.b64encode(key.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption())).decode()
        public = base64.b64encode(key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)).decode()
        raw = b'{"schema": 1}\n'; self.assertTrue(signing.verify_base64(public, raw, tool.sign(raw, seed)))


if __name__ == "__main__":
    unittest.main()
