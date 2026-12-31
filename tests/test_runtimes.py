"""Runtime catalog, safe extraction, installation and resolution (no real downloads)."""
from __future__ import annotations

import hashlib
import io
import os
import shutil
import sys
import tarfile
import tempfile
import threading
import time
import unittest
import zipfile
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

from gui import runtimes
from gui.runtimes import (FLAVORS, PINNED_TAG, SERVER_NAME, Asset, Flavor, InstallError, RuntimeManager,
                          probe_version, recommend, safe_extract)

FAKE_SERVER = Path(__file__).resolve().parent / "fake_llama_server.py"


def pump(app, condition, timeout=15.0):
    end = time.monotonic() + timeout
    while not condition() and time.monotonic() < end:
        app.processEvents(); time.sleep(0.005)
    return condition()


def make_tar(path: Path, files: dict, *, top="llama-bTEST", links: dict | None = None):
    with tarfile.open(path, "w:gz") as tar:
        if top:
            d = tarfile.TarInfo(top); d.type = tarfile.DIRTYPE; d.mode = 0o755; tar.addfile(d)
        for name, data in files.items():
            info = tarfile.TarInfo(f"{top}/{name}" if top else name); info.size = len(data); info.mode = 0o755
            tar.addfile(info, io.BytesIO(data))
        for name, target in (links or {}).items():
            info = tarfile.TarInfo(f"{top}/{name}" if top else name); info.type = tarfile.SYMTYPE; info.linkname = target
            tar.addfile(info)


def make_zip(path: Path, files: dict, *, top=""):
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in files.items():
            zf.writestr(f"{top}/{name}" if top else name, data)


class CatalogTests(unittest.TestCase):
    def test_every_pinned_asset_is_well_formed(self):
        self.assertRegex(PINNED_TAG, r"^b\d+$")
        for (system, arch), flavors in FLAVORS.items():
            ids = [f.id for f in flavors]
            self.assertEqual(len(ids), len(set(ids)), (system, arch))
            for flavor in flavors:
                self.assertGreaterEqual(len(flavor.assets), 1)
                for asset in flavor.assets:
                    self.assertRegex(asset.sha256, r"^[0-9a-f]{64}$", asset.name)
                    self.assertTrue(asset.name.endswith(".zip" if system == "windows" else ".tar.gz"), asset.name)
                    if asset.name.startswith("llama-"): self.assertIn(PINNED_TAG, asset.name)
                if flavor.id.startswith("cuda"):
                    self.assertEqual(sum(a.name.startswith("cudart-") for a in flavor.assets), 1, "CUDA builds ship their runtime libraries")

    def test_platform_detection(self):
        cases = {("linux", "x86_64"): ("linux", "x64"), ("darwin", "arm64"): ("macos", "arm64"),
                 ("win32", "AMD64"): ("windows", "x64"), ("linux", "aarch64"): ("linux", "arm64")}
        for (sys_platform, machine), expected in cases.items():
            with patch.object(sys, "platform", sys_platform), patch("platform.machine", return_value=machine):
                self.assertEqual(runtimes.current_platform(), expected)

    def test_recommendation_uses_driver_architecture_and_vulkan_device(self):
        from gui.hardware import _nvidia_cards
        linux = FLAVORS[("linux", "x64")]
        def pick(text, vulkan=True):
            cards = tuple(_nvidia_cards(text))
            return recommend(linux, nvidia=bool(cards), cards=cards, vulkan=vulkan)
        self.assertEqual(pick("RTX 4060, 620.73.04, 8.9, 8188"), "cuda13")
        self.assertEqual(pick("RTX 2060, 580.95.01, 7.5, 6144"), "cuda13")
        self.assertEqual(pick("RTX 4060, 570.82, 8.9, 8188"), "cuda12")
        self.assertEqual(pick("GeForce MX130, 580.95, 5.0, 2048"), "vulkan")
        self.assertEqual(pick("GeForce MX130, 570.82, 2048"), "vulkan")
        self.assertEqual(pick("GeForce MX130, 570.82, 5.0, 2048", False), "cuda12")
        self.assertEqual(pick("GTX 1060, 510.75, 6.1, 6144", False), "cpu")
        self.assertEqual(pick("No devices were found", False), "cpu")
        self.assertEqual(pick(""), "vulkan")

    def test_recommendation_prefers_the_best_available_flavor(self):
        linux = FLAVORS[("linux", "x64")]
        self.assertEqual(recommend(linux, nvidia=True, vulkan=True), "cuda12")
        self.assertEqual(recommend(linux, nvidia=False, vulkan=True), "vulkan")
        self.assertEqual(recommend(linux, nvidia=False, vulkan=False), "cpu")
        self.assertEqual(recommend(FLAVORS[("macos", "arm64")], nvidia=False, vulkan=False), "metal")
        self.assertEqual(recommend(FLAVORS[("macos", "x64")], nvidia=False, vulkan=False), "cpu")


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_failed_publication_restores_installed_runtime(self):
        stage, dest = self.root / "stage", self.root / "installed"
        stage.mkdir(); dest.mkdir()
        (dest / SERVER_NAME).write_bytes(b"old")
        (stage / SERVER_NAME).write_bytes(b"new")
        replace = os.replace
        def fail_publish(source, target):
            if source == stage: raise OSError("busy")
            replace(source, target)
        with patch("gui.runtimes.os.replace", side_effect=fail_publish), self.assertRaisesRegex(OSError, "busy"):
            runtimes._publish_runtime(stage, dest)
        self.assertEqual((dest / SERVER_NAME).read_bytes(), b"old")
        runtimes._publish_runtime(stage, dest)
        self.assertEqual((dest / SERVER_NAME).read_bytes(), b"new")
        self.assertEqual(list(self.root.iterdir()), [dest])

    def test_tar_strips_the_shared_top_folder_and_keeps_links(self):
        make_tar(self.root / "a.tar.gz", {SERVER_NAME: b"x", "libllama.so.0": b"lib"}, links={"libllama.so": "libllama.so.0"})
        safe_extract(self.root / "a.tar.gz", self.root / "out")
        self.assertTrue((self.root / "out" / SERVER_NAME).is_file())
        self.assertTrue((self.root / "out" / "libllama.so").is_symlink())
        self.assertEqual((self.root / "out" / "libllama.so").read_bytes(), b"lib")

    def test_zip_with_files_at_the_root_is_left_alone_and_archives_merge(self):
        make_zip(self.root / "main.zip", {"llama-server.exe": b"exe"}, top="")
        make_zip(self.root / "cudart.zip", {"cudart64_12.dll": b"dll"}, top="")
        for name in ("main.zip", "cudart.zip"): safe_extract(self.root / name, self.root / "out")
        self.assertEqual(sorted(p.name for p in (self.root / "out").iterdir()), ["cudart64_12.dll", "llama-server.exe"])

    def test_a_cuda_runtime_lands_next_to_the_server_even_if_only_one_archive_has_a_top_folder(self):
        make_zip(self.root / "main.zip", {"llama-server.exe": b"exe"}, top="llama-bTEST")
        make_zip(self.root / "cudart.zip", {"cudart64_12.dll": b"dll"}, top="")
        for name in ("main.zip", "cudart.zip"): safe_extract(self.root / name, self.root / "out")
        self.assertEqual((self.root / "out" / "llama-server.exe").read_bytes(), b"exe")
        self.assertTrue((self.root / "out" / "cudart64_12.dll").is_file())

    def test_path_traversal_is_refused(self):
        with tarfile.open(self.root / "evil.tar.gz", "w:gz") as tar:
            info = tarfile.TarInfo("top/../../escape.txt"); info.size = 1; tar.addfile(info, io.BytesIO(b"x"))
        with self.assertRaises(InstallError): safe_extract(self.root / "evil.tar.gz", self.root / "out")
        make_zip(self.root / "evil.zip", {"../escape.txt": b"x"})
        with self.assertRaises(InstallError): safe_extract(self.root / "evil.zip", self.root / "out2")
        self.assertFalse((self.root / "escape.txt").exists())

    def test_links_that_point_outside_are_refused(self):
        make_tar(self.root / "link.tar.gz", {"a": b"x"}, links={"bad": "../../../etc/passwd"})
        with self.assertRaises(InstallError): safe_extract(self.root / "link.tar.gz", self.root / "out")

    def test_unknown_archive_types_are_refused(self):
        (self.root / "x.rar").write_bytes(b"")
        with self.assertRaises(InstallError): safe_extract(self.root / "x.rar", self.root / "out")


class _QuietServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address):   # clients that cancel mid-download are expected
        pass


class FileServer:
    def __init__(self, directory: Path):
        handler = partial(SimpleHTTPRequestHandler, directory=str(directory))
        handler.log_message = lambda *a: None
        self.server = _QuietServer(("127.0.0.1", 0), handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self):
        self.server.shutdown(); self.server.server_close()


@unittest.skipIf(os.name == "nt", "builds POSIX tar.gz fixtures")
class InstallAndResolveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)
        self.www = self.root / "www" / "bTEST"; self.www.mkdir(parents=True)
        script = FAKE_SERVER.read_bytes()
        make_tar(self.www / "runtime.tar.gz", {SERVER_NAME: script, "libx.so": b"lib"})
        make_tar(self.www / "extra.tar.gz", {"libcudart.so": b"cuda"})
        sha = lambda name: hashlib.sha256((self.www / name).read_bytes()).hexdigest()
        self.flavor = Flavor("cpu", "CPU", "detail", (Asset("runtime.tar.gz", sha("runtime.tar.gz")), Asset("extra.tar.gz", sha("extra.tar.gz"))), 1)
        self.files = FileServer(self.root / "www")
        self.custom = {"path": ""}
        self.active = {"name": ""}
        self.found_on_path = {"path": None}
        self.manager = RuntimeManager(self.root / "state", lambda: self.custom["path"], lambda v: self.custom.__setitem__("path", v),
                                      flavors=[self.flavor], tag="bTEST", base_url=self.files.url, bundled_dir=self.root / "bundled",
                                      path_lookup=lambda name: self.found_on_path["path"],
                                      get_active=lambda: self.active["name"], set_active=lambda v: self.active.__setitem__("name", v))
        self.failures, self.progress = [], []
        self.manager.install_failed.connect(self.failures.append)
        self.manager.progress.connect(lambda *a: self.progress.append(a))

    def tearDown(self):
        self.manager.close(); self.files.stop(); self.tmp.cleanup()

    def install(self):
        self.manager.start_install("cpu")
        self.assertTrue(pump(self.app, lambda: not self.manager.installing), "install never finished")
        self.app.processEvents()

    def test_download_verify_unpack_and_resolve(self):
        self.assertIsNone(self.manager.resolve())
        self.assertIn("Not installed", self.manager.status())
        self.install()
        info = self.manager.resolve()
        self.assertEqual((info.source, info.version, info.flavor), ("managed", "bTEST", "cpu"))
        self.assertTrue(os.access(info.path, os.X_OK))
        self.assertTrue((info.path.parent / "libcudart.so").is_file(), "the extra archive is merged next to the server")
        self.assertEqual(self.failures, [])
        self.assertTrue(any(total > 0 for _done, total, _text in self.progress))
        self.assertEqual(probe_version(info.path), "b4242")        # the installed binary really runs
        self.assertFalse(list((self.root / "state" / "runtimes" / "llama.cpp").glob(".*partial")), "no half-installed leftovers")

    def test_a_corrupted_download_is_rejected_and_nothing_is_installed(self):
        data = bytearray((self.www / "runtime.tar.gz").read_bytes()); data[-5] ^= 0xFF
        (self.www / "runtime.tar.gz").write_bytes(bytes(data))
        self.install()
        self.assertTrue(self.failures and "Checksum mismatch" in self.failures[0], self.failures)
        self.assertIsNone(self.manager.resolve())

    def test_missing_files_and_unreachable_servers_are_explained(self):
        (self.www / "extra.tar.gz").unlink()
        self.install()
        self.assertIn("404", self.failures[-1])
        self.files.stop(); self.failures.clear()
        self.install()
        self.assertIn("Could not reach", self.failures[-1])

    def test_cancel_leaves_no_install_and_no_error(self):
        slow = self.root / "www" / "bTEST" / "runtime.tar.gz"
        slow.write_bytes(slow.read_bytes() + os.urandom(6_000_000))     # big enough to still be downloading
        flavor = Flavor("cpu", "CPU", "d", (Asset("runtime.tar.gz", hashlib.sha256(slow.read_bytes()).hexdigest()),), 1)
        self.manager.flavors = [flavor]
        self.manager.start_install("cpu"); self.manager.cancel_install()
        self.assertTrue(pump(self.app, lambda: not self.manager.installing))
        self.app.processEvents()
        self.assertEqual(self.failures, [])
        self.assertIsNone(self.manager.resolve())

    def test_resolution_order_custom_then_download_then_bundled_then_path(self):
        on_path = self.root / "path-llama-server"; on_path.write_bytes(b"#!/bin/sh\n"); on_path.chmod(0o755)
        self.found_on_path["path"] = str(on_path)
        self.assertEqual(self.manager.resolve().source, "path")
        bundled = self.root / "bundled"; bundled.mkdir(); (bundled / SERVER_NAME).write_bytes(b"x")
        self.assertEqual(self.manager.resolve().source, "bundled")
        self.install()
        self.assertEqual(self.manager.resolve().source, "managed")
        mine = self.root / "mine"; mine.write_bytes(b"#!/bin/sh\n"); mine.chmod(0o755)
        self.manager.set_custom(str(mine))
        self.assertEqual(self.manager.resolve().source, "custom")
        self.assertEqual(self.custom["path"], str(mine))
        self.manager.clear_custom()
        self.assertEqual(self.manager.resolve().source, "managed")
        key = next(r.key for r in self.manager.installed() if r.source == "managed")
        self.manager.remove_install(key)
        self.assertEqual(self.manager.resolve().source, "bundled")

    def second_install(self):
        self.manager.flavors = [self.flavor, Flavor("vulkan", "Vulkan", "d", self.flavor.assets, 1)]
        self.install()
        self.manager.start_install("vulkan")
        self.assertTrue(pump(self.app, lambda: not self.manager.installing))
        self.app.processEvents()

    def test_installed_lists_every_runtime_with_name_path_size_and_the_one_in_use(self):
        self.assertEqual(self.manager.installed(), [])
        self.install()
        (row,) = self.manager.installed()
        self.assertEqual((row.source, row.name, row.removable, row.active), ("managed", "llama.cpp bTEST \u00b7 CPU", True, True))
        self.assertEqual(row.path, self.manager.resolve().path)
        self.assertEqual(row.folder, row.path.parent)
        self.assertGreater(row.size_bytes, 0)
        mine = self.root / "mine"; mine.write_bytes(b"#!/bin/sh\n"); mine.chmod(0o755)
        self.found_on_path["path"] = str(mine)
        bundled = self.root / "bundled"; bundled.mkdir(); (bundled / SERVER_NAME).write_bytes(b"x")
        rows = {r.source: r for r in self.manager.installed()}
        self.assertEqual(set(rows), {"managed", "bundled", "path"})
        self.assertTrue(rows["managed"].active); self.assertFalse(rows["bundled"].active or rows["path"].active)
        self.assertFalse(rows["bundled"].removable or rows["path"].removable)
        self.manager.set_custom(str(mine))
        rows = {r.source: r for r in self.manager.installed()}
        self.assertTrue(rows["custom"].active); self.assertFalse(rows["managed"].active)   # a chosen path overrides downloads

    def test_several_downloads_can_coexist_and_one_can_be_chosen(self):
        self.second_install()
        rows = self.manager.installed()
        self.assertEqual([r.name for r in rows], ["llama.cpp bTEST \u00b7 Vulkan", "llama.cpp bTEST \u00b7 CPU"])   # newest first
        self.assertEqual([r.active for r in rows], [True, False])        # a fresh download becomes the one in use
        self.manager.use("managed:bTEST-cpu")
        self.assertEqual(self.manager.resolve().flavor, "cpu")
        self.assertEqual([r.active for r in self.manager.installed()], [False, True])
        self.assertEqual(self.active["name"], "bTEST-cpu")
        mine = self.root / "mine"; mine.write_bytes(b"#!/bin/sh\n"); mine.chmod(0o755)
        self.manager.set_custom(str(mine))
        self.manager.use("managed:bTEST-vulkan")                         # choosing a download ends the custom override
        self.assertEqual(self.custom["path"], "")
        self.assertEqual(self.manager.resolve().flavor, "vulkan")
        self.manager.use("managed:does-not-exist")                       # unknown keys are ignored
        self.assertEqual(self.manager.resolve().flavor, "vulkan")

    def test_removing_one_download_keeps_the_others_and_refuses_anything_else(self):
        self.second_install()
        self.manager.remove_install("managed:bTEST-vulkan")
        self.assertEqual([r.name for r in self.manager.installed()], ["llama.cpp bTEST \u00b7 CPU"])
        self.assertEqual(self.active["name"], "", "removing the chosen download clears the choice")
        outside = self.root / "precious"; outside.mkdir(); (outside / "file").write_text("keep")
        for bad in ("managed:../../precious", "managed:", "custom", "path", "bundled"):
            self.manager.remove_install(bad)
        self.assertTrue((outside / "file").exists())
        self.assertEqual(len(self.manager.installed()), 1)

    def test_a_missing_custom_path_is_ignored(self):
        self.custom["path"] = str(self.root / "gone")
        self.assertIsNone(self.manager.resolve())

    def test_installing_a_download_clears_an_old_custom_choice(self):
        mine = self.root / "mine"; mine.write_bytes(b"#!/bin/sh\n"); mine.chmod(0o755)
        self.manager.set_custom(str(mine))
        self.install()
        self.assertEqual(self.custom["path"], "")
        self.assertEqual(self.manager.resolve().source, "managed")


    # ---- in-place updates
    def stage_builds(self, *tags):
        """Serve the same fake runtime under several build tags (b100, b200, ...), as a release server would."""
        for tag in tags: shutil.copytree(self.www, self.www.parent / tag)

    def installed_at(self, tag, *flavors):
        self.stage_builds(tag)
        self.manager.tag = tag
        self.manager.flavors = [Flavor(f, f.title(), "d", self.flavor.assets, 1) for f in flavors]
        for flavor in flavors:
            self.manager.start_install(flavor)
            self.assertTrue(pump(self.app, lambda: not self.manager.installing)); self.app.processEvents()

    def test_an_older_download_is_offered_an_update_to_the_pinned_build_only(self):
        self.installed_at("b100", "cpu")
        (row,) = self.manager.installed()
        self.assertEqual(row.update_tag, "")                                   # same build as the app pins: nothing to update
        self.manager.tag = "b200"; self.stage_builds("b200")
        (row,) = self.manager.installed()
        self.assertEqual(row.update_tag, "b200")
        self.manager.tag = "b50"; (row,) = self.manager.installed()
        self.assertEqual(row.update_tag, "")                                   # never a downgrade
        self.manager.tag = "b200"
        self.manager.flavors = [Flavor("vulkan", "Vulkan", "d", self.flavor.assets, 1)]
        (row,) = self.manager.installed(); self.assertEqual(row.update_tag, "")   # its flavor is not offered on this system
        self.manager.flavors = [Flavor("cpu", "CPU", "d", self.flavor.assets, 1)]
        self.manager.tag = "weird"; (row,) = self.manager.installed(); self.assertEqual(row.update_tag, "")   # unparsable: leave it alone

    def test_nothing_is_offered_for_runtimes_the_app_did_not_download(self):
        mine = self.root / "mine"; mine.write_bytes(b"#!/bin/sh\n"); mine.chmod(0o755)
        self.manager.set_custom(str(mine)); self.found_on_path["path"] = str(mine); self.manager.tag = "b200"
        self.assertEqual([r.update_tag for r in self.manager.installed()], ["", ""])
        for key in ("custom", "path", "bundled", "managed:nope", "managed:../x"): self.manager.update(key)
        self.assertFalse(self.manager.installing)

    def test_update_replaces_the_old_build_in_place_and_keeps_it_in_use(self):
        self.installed_at("b100", "cpu"); old_folder = self.manager.root / "b100-cpu"
        self.assertTrue(old_folder.is_dir()); self.assertEqual(self.active["name"], "b100-cpu")
        self.manager.tag = "b200"; self.stage_builds("b200")
        self.progress.clear(); self.manager.update("managed:b100-cpu")
        self.assertTrue(self.manager.installing)
        self.assertEqual(self.manager.updating_key, "managed:b100-cpu")        # the UI can show which row is updating
        self.assertTrue(pump(self.app, lambda: not self.manager.installing)); self.app.processEvents()
        self.assertEqual(self.failures, []); self.assertEqual(self.manager.updating_key, "")
        self.assertFalse(old_folder.exists(), "the old build is deleted once the new one is verified")
        (row,) = self.manager.installed()
        self.assertEqual((row.name, row.active, row.update_tag), ("llama.cpp b200 \u00b7 Cpu", True, ""))
        self.assertEqual(self.active["name"], "b200-cpu"); self.assertEqual(self.manager.resolve().version, "b200")
        self.assertTrue(os.access(self.manager.resolve().path, os.X_OK))
        self.assertTrue(any(total > 0 for _d, total, _t in self.progress))

    def test_updating_one_runtime_does_not_change_which_one_is_in_use(self):
        self.installed_at("b100", "cpu", "vulkan")
        self.assertEqual(self.active["name"], "b100-vulkan")                   # the last download is in use
        self.manager.tag = "b200"; self.stage_builds("b200")
        self.manager.update("managed:b100-cpu"); self.assertTrue(pump(self.app, lambda: not self.manager.installing)); self.app.processEvents()
        rows = {r.name: r for r in self.manager.installed()}
        self.assertEqual(set(rows), {"llama.cpp b200 \u00b7 Cpu", "llama.cpp b100 \u00b7 Vulkan"})
        self.assertTrue(rows["llama.cpp b100 \u00b7 Vulkan"].active); self.assertFalse(rows["llama.cpp b200 \u00b7 Cpu"].active)
        self.assertEqual(self.active["name"], "b100-vulkan")

    def test_updating_does_not_drop_a_custom_runtime_choice(self):
        self.installed_at("b100", "cpu")
        mine = self.root / "mine"; mine.write_bytes(b"#!/bin/sh\n"); mine.chmod(0o755); self.manager.set_custom(str(mine))
        self.manager.tag = "b200"; self.stage_builds("b200")
        self.manager.update("managed:b100-cpu"); self.assertTrue(pump(self.app, lambda: not self.manager.installing)); self.app.processEvents()
        self.assertEqual(self.custom["path"], str(mine))                       # an update is not a fresh choice, unlike a download

    def test_a_failed_update_leaves_the_working_runtime_untouched(self):
        self.installed_at("b100", "cpu"); self.manager.tag = "b200"; self.stage_builds("b200")
        bad = self.www.parent / "b200" / "runtime.tar.gz"; data = bytearray(bad.read_bytes()); data[-5] ^= 0xFF; bad.write_bytes(bytes(data))
        self.manager.update("managed:b100-cpu"); self.assertTrue(pump(self.app, lambda: not self.manager.installing)); self.app.processEvents()
        self.assertTrue(self.failures and "Checksum mismatch" in self.failures[0], self.failures)
        (row,) = self.manager.installed()
        self.assertEqual((row.name, row.active, row.update_tag), ("llama.cpp b100 \u00b7 Cpu", True, "b200"))   # still there, still offered
        self.assertTrue((self.manager.root / "b100-cpu").is_dir()); self.assertFalse((self.manager.root / "b200-cpu").exists())
        self.assertEqual(self.manager.updating_key, "")

    def test_a_cancelled_update_leaves_the_working_runtime_untouched_and_silent(self):
        self.installed_at("b100", "cpu"); self.manager.tag = "b200"; self.stage_builds("b200")
        slow = self.www.parent / "b200" / "runtime.tar.gz"; slow.write_bytes(slow.read_bytes() + os.urandom(6_000_000))
        self.manager.flavors = [Flavor("cpu", "Cpu", "d", (Asset("runtime.tar.gz", hashlib.sha256(slow.read_bytes()).hexdigest()),), 1)]
        self.failures.clear(); self.manager.update("managed:b100-cpu"); self.manager.cancel_install()
        self.assertTrue(pump(self.app, lambda: not self.manager.installing)); self.app.processEvents()
        self.assertEqual(self.failures, [])
        (row,) = self.manager.installed(); self.assertEqual((row.name, row.active), ("llama.cpp b100 \u00b7 Cpu", True))

    def test_update_is_refused_while_another_install_is_running_or_when_there_is_nothing_newer(self):
        self.installed_at("b100", "cpu")
        self.manager.update("managed:b100-cpu")                                # same build as pinned: nothing to do
        self.assertFalse(self.manager.installing)
        self.manager.tag = "b200"; self.stage_builds("b200")
        slow = self.www.parent / "b200" / "runtime.tar.gz"; slow.write_bytes(slow.read_bytes() + os.urandom(6_000_000))
        self.manager.flavors = [Flavor("cpu", "Cpu", "d", (Asset("runtime.tar.gz", hashlib.sha256(slow.read_bytes()).hexdigest()),), 1)]
        self.manager.update("managed:b100-cpu"); first = self.manager._thread
        self.manager.update("managed:b100-cpu"); self.assertIs(self.manager._thread, first)   # a second click starts nothing
        self.manager.cancel_install(); pump(self.app, lambda: not self.manager.installing)


class ExternalEnvironmentTests(unittest.TestCase):
    def test_bundled_library_paths_are_removed_only_when_frozen(self):
        from gui import runtime
        bundle = "/opt/app/_internal"
        env = {"LD_LIBRARY_PATH": f"{bundle}/cuda:{bundle}:/usr/lib/mine:/opt/other", "HOME": "/h"}
        with patch.object(runtime, "FROZEN", False):
            self.assertEqual(runtime.external_environment(env), env)
        with patch.object(runtime, "FROZEN", True), patch.object(runtime, "BUNDLE", Path(bundle)):
            cleaned = runtime.external_environment(env)
            self.assertEqual(cleaned["LD_LIBRARY_PATH"], "/usr/lib/mine:/opt/other")   # the user's own entries survive
            self.assertEqual(cleaned["HOME"], "/h")
            only_ours = runtime.external_environment({"LD_LIBRARY_PATH": f"{bundle}/cuda:{bundle}"})
            self.assertNotIn("LD_LIBRARY_PATH", only_ours)
            self.assertEqual(runtime.external_environment({"LD_LIBRARY_PATH": "/opt/app/_internal_other"})["LD_LIBRARY_PATH"], "/opt/app/_internal_other")
        self.assertEqual(env["LD_LIBRARY_PATH"].count(":"), 3, "the input mapping is not modified")


class VersionProbeTests(unittest.TestCase):
    @unittest.skipIf(os.name == "nt", "POSIX script")
    def test_build_number_is_parsed_from_version_output(self):
        self.assertEqual(probe_version(FAKE_SERVER), "b4242")
        self.assertEqual(probe_version(Path("/does/not/exist")), "")


if __name__ == "__main__":
    unittest.main()


# ---- finding and installing the latest release ----------------------------------------------------------------------

from http.server import BaseHTTPRequestHandler                      # noqa: E402
from gui.runtimes import CHANNELS, DiscoveryError, Release, discover, parse_assets   # noqa: E402

ASSET_ROW = ('<li data-view-component="true" class="Box-row"><span><a href="/ggml-org/llama.cpp/releases/download/{tag}/{name}" rel="nofollow">'
             '<span class="text-bold">{name}</span></a></span><span class="Truncate-text">sha256:{sha}</span></li>')


def asset_page(tag: str, files: dict) -> str:
    """The list of files GitHub shows for a release (name -> sha256), in the shape the real page has."""
    return "<html><ul>" + "".join(ASSET_ROW.format(tag=tag, name=n, sha=s) for n, s in files.items()) + "</ul></html>"


class ReleaseServer:
    """Serves what GitHub does for a check and a download: the pages a check reads and the files an install fetches."""

    def __init__(self, www: Path):
        self.www, self.latest, self.nightly = www, "v1.2.0", "b200"
        self.pages: dict = {}                    # tag -> {file name: sha256}
        self.atom = ["b201", "b200"]
        self.fail: dict = {}                     # path -> HTTP status to answer with
        self.hits: list = []
        server = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass
            def reply(self, code, body=b"", headers=()):
                self.send_response(code)
                for k, v in headers: self.send_header(k, v)
                self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            def do_GET(self):
                path = self.path.split("?")[0]; server.hits.append(path)
                if path in server.fail: return self.reply(server.fail[path])
                if path == "/releases/latest": return self.reply(302, headers=[("Location", f"/releases/tag/{server.latest}")])
                if path.startswith("/releases/tag/"): return self.reply(200, b"<html>release</html>")
                if path.endswith("/nightly-tag.txt"): return self.reply(200, server.nightly.encode())
                if path.startswith("/releases/expanded_assets/"):
                    tag = path.rsplit("/", 1)[1]; return self.reply(200, asset_page(tag, server.pages.get(tag, {})).encode())
                if path == "/releases.atom":
                    return self.reply(200, "".join(f'<entry><link rel="alternate" href="{server.url}/releases/tag/{t}"/></entry>' for t in server.atom).encode())
                file = server.www / path.lstrip("/")
                if file.is_file(): return self.reply(200, file.read_bytes())
                self.reply(404)
        self.httpd = _QuietServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def stop(self):
        self.httpd.shutdown(); self.httpd.server_close()


class ParseAndDiscoverTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.server = ReleaseServer(Path(self.tmp.name)); self.addCleanup(self.server.stop)
        self.sha = {n: hashlib.sha256(n.encode()).hexdigest() for n in ("llama-b200-bin-a.tar.gz", "llama-b200-bin-b.zip")}
        self.server.pages["b200"] = dict(self.sha)

    def find(self, channel="release"):
        return discover(channel, repo=self.server.url)

    def test_the_file_list_is_read_name_by_name_and_only_for_that_release(self):
        page = asset_page("b200", self.sha) + asset_page("b199", {"llama-b199-bin-a.tar.gz": "f" * 64})
        self.assertEqual(parse_assets(page, "b200"), self.sha)
        encoded = ASSET_ROW.format(tag="b200", name="a%20b.zip", sha="a" * 64)
        self.assertEqual(parse_assets(encoded, "b200"), {"a b.zip": "a" * 64}, "names are read the way a browser would")
        self.assertEqual(parse_assets("<li>no files here</li>", "b200"), {})
        self.assertEqual(parse_assets(ASSET_ROW.format(tag="b200", name="x.zip", sha="short"), "b200"), {}, "a file without a real SHA-256 is not offered")

    def test_a_numbered_release_leads_to_the_build_it_ships(self):
        release = self.find()
        self.assertEqual((release.tag, release.version, release.channel), ("b200", "v1.2.0", "release"))
        self.assertEqual(release.assets, self.sha); self.assertEqual(release.label(), "v1.2.0 \u00b7 b200"); self.assertGreater(release.checked, 0)
        self.assertNotIn("/releases.atom", self.server.hits, "the numbered channel does not read the build list")

    def test_the_newest_channel_skips_a_build_whose_files_are_not_up_yet(self):
        self.server.atom = ["b202", "b201", "b200"]; self.server.pages["b201"] = {"llama-b201-bin-a.tar.gz": "1" * 64}     # b202 is still building
        release = self.find("newest")
        self.assertEqual((release.tag, release.version, release.channel), ("b201", "", "newest")); self.assertEqual(release.label(), "b201")

    def test_every_way_it_can_go_wrong_is_explained(self):
        cases = [("a latest release that is not numbered", lambda: setattr(self.server, "latest", "b200"), "numbered release"),
                 ("a release that names no build", lambda: setattr(self.server, "nightly", "tonight"), "does not say which build"),
                 ("a build without files", lambda: self.server.pages.pop("b200"), "no downloads yet"),
                 ("rate limiting", lambda: self.server.fail.update({"/releases/latest": 429}), "limiting requests"),
                 ("a missing page", lambda: self.server.fail.update({"/releases/expanded_assets/b200": 404}), "404")]
        for what, break_it, words in cases:
            with self.subTest(what):
                self.setUp(); break_it()
                with self.assertRaises(DiscoveryError) as caught: self.find()
                self.assertIn(words, str(caught.exception))
        self.server.stop()
        with self.assertRaises(DiscoveryError) as caught: self.find()
        self.assertIn("Could not reach", str(caught.exception))
        with self.assertRaises(DiscoveryError): discover("sideways", repo=self.server.url)

    def test_a_saved_release_is_only_trusted_when_it_is_well_formed(self):
        good = Release("b200", "v1.2.0", dict(self.sha), "release", 5.0)
        again = Release.from_json(good.to_json())
        self.assertEqual((again.tag, again.version, again.assets, again.channel, again.checked), (good.tag, good.version, good.assets, good.channel, 5.0))
        bad = [None, "x", {}, {"tag": "v1"}, {**good.to_json(), "tag": "latest"}, {**good.to_json(), "assets": {"a": "nothex"}}, {**good.to_json(), "assets": {}},
               {**good.to_json(), "channel": "weird"}, {**good.to_json(), "version": "1.2"}, {**good.to_json(), "assets": [1]}]
        for data in bad: self.assertIsNone(Release.from_json(data), data)
        self.assertEqual(CHANNELS, ("release", "newest"))


@unittest.skipIf(os.name == "nt", "builds POSIX tar.gz fixtures")
class LatestInstallTests(unittest.TestCase):
    """RuntimeManager following the latest release: check, download that build, update to it, and fall back to the tested one."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)
        self.www = self.root / "www"; script = FAKE_SERVER.read_bytes()
        self.names = {"b100": ("llama-b100-bin-x.tar.gz", "cudart-llama-b100-bin-x.tar.gz"), "b200": ("llama-b200-bin-x.tar.gz", "cudart-llama-b200-bin-x.tar.gz")}
        self.sha = {}
        for tag, (main, extra) in self.names.items():
            (self.www / tag).mkdir(parents=True)
            make_tar(self.www / tag / main, {SERVER_NAME: script + f"\n# {tag}\n".encode(), "libx.so": b"lib"}); make_tar(self.www / tag / extra, {"libcudart.so": tag.encode()})
            for name in (main, extra): self.sha[name] = hashlib.sha256((self.www / tag / name).read_bytes()).hexdigest()
        self.server = ReleaseServer(self.www)
        self.server.pages["b200"] = {n: self.sha[n] for n in self.names["b200"]}
        self.flavor = Flavor("cpu", "CPU", "detail", tuple(Asset(n, self.sha[n]) for n in self.names["b100"]), 1)
        self.store = {"custom": "", "active": "", "latest": None, "channel": "release"}
        self.discoveries = []
        self.make_manager()
        self.failures = []; self.manager.install_failed.connect(self.failures.append)

    def make_manager(self, discover_fn=None):
        def find(channel):
            self.discoveries.append(channel); return (discover_fn or (lambda c: discover(c, repo=self.server.url)))(channel)
        self.manager = RuntimeManager(self.root / "state", lambda: self.store["custom"], lambda v: self.store.__setitem__("custom", v),
                                      flavors=[self.flavor], tag="b100", base_url=self.server.url, bundled_dir=self.root / "bundled", path_lookup=lambda n: None,
                                      get_active=lambda: self.store["active"], set_active=lambda v: self.store.__setitem__("active", v),
                                      discover=find, get_latest=lambda: self.store["latest"], set_latest=lambda v: self.store.__setitem__("latest", v),
                                      get_channel=lambda: self.store["channel"], set_channel=lambda v: self.store.__setitem__("channel", v))

    def tearDown(self):
        self.manager.close(); self.server.stop(); self.tmp.cleanup()

    def wait(self, done):
        self.assertTrue(pump(self.app, done), "timed out"); self.app.processEvents()

    def check(self):
        self.manager.check_for_updates(); self.wait(lambda: not self.manager.checking)

    def install(self, flavor="cpu"):
        self.manager.start_install(flavor); self.wait(lambda: not self.manager.installing)

    def test_a_check_finds_the_release_remembers_it_and_a_restart_still_knows(self):
        self.assertIsNone(self.manager.latest); self.assertEqual(self.manager.offered_tag(), "", "nothing is claimed before a look")
        self.check()
        self.assertEqual((self.manager.latest.tag, self.manager.latest.version), ("b200", "v1.2.0")); self.assertEqual(self.manager.offer_tag, "b200")
        self.assertEqual(self.store["latest"]["tag"], "b200")
        self.make_manager(); self.assertEqual(self.manager.latest.tag, "b200", "kept between launches")
        self.assertIn("Download installs it", self.manager.check_summary()[0]); self.assertIn("v1.2.0", self.manager.check_summary()[0])

    def test_a_failed_check_says_why_and_changes_nothing(self):
        self.server.fail["/releases/latest"] = 429; self.check()
        text, kind = self.manager.check_summary(); self.assertEqual(kind, "bad"); self.assertIn("limiting requests", text); self.assertIsNone(self.manager.latest)
        self.server.fail.clear(); self.check(); self.assertEqual(self.manager.check_summary()[1], "info"); self.assertEqual(self.manager.check_error, "")

    def test_it_never_offers_anything_older_than_the_build_this_app_was_tested_with(self):
        self.server.nightly = "b50"; self.server.pages["b50"] = {"llama-b50-bin-x.tar.gz": "a" * 64}; self.check()
        self.assertEqual(self.manager.latest.tag, "b50"); self.assertEqual(self.manager.offer_tag, "b100")
        self.install(); self.assertEqual(self.manager.resolve().version, "b100", "the tested build, not the older release")

    def test_a_download_installs_the_latest_build_after_checking_each_file_against_the_listed_hashes(self):
        self.install()
        info = self.manager.resolve()
        self.assertEqual((info.source, info.version), ("managed", "b200")); self.assertEqual(self.failures, [])
        self.assertTrue((info.path.parent / "libcudart.so").read_bytes() == b"b200")
        meta = __import__("json").loads((info.path.parent / "runtime.json").read_text()); self.assertEqual((meta["tag"], meta["release"]), ("b200", "v1.2.0"))
        self.assertEqual(self.manager.last_install_key, "managed:b200-cpu"); self.assertEqual(self.manager.install_note, "")
        self.assertEqual(self.manager.latest.tag, "b200", "what the download found is remembered")
        self.assertEqual(probe_version(info.path), "b4242")

    def test_a_download_that_does_not_match_the_listed_hash_is_discarded(self):
        data = bytearray((self.www / "b200" / self.names["b200"][0]).read_bytes()); data[-5] ^= 0xFF
        (self.www / "b200" / self.names["b200"][0]).write_bytes(bytes(data))
        self.install()
        self.assertTrue(self.failures and "Checksum mismatch" in self.failures[0], self.failures); self.assertIsNone(self.manager.resolve()); self.assertEqual(self.manager.last_install_key, "")

    def test_when_the_lookup_fails_the_tested_build_is_installed_and_the_note_says_so(self):
        def broken(channel): raise DiscoveryError("Could not reach github.com (offline).")
        self.make_manager(broken); self.install()
        self.assertEqual(self.manager.resolve().version, "b100"); self.assertEqual(self.failures, [])
        self.assertIn("Could not look up the latest release", self.manager.install_note); self.assertIn("b100", self.manager.install_note)

    def test_when_the_lookup_fails_a_release_found_earlier_is_used(self):
        self.check(); self.make_manager(lambda c: (_ for _ in ()).throw(DiscoveryError("offline"))); self.manager.latest = Release.from_json(self.store["latest"])
        self.install(); self.assertEqual(self.manager.resolve().version, "b200"); self.assertIn("found earlier", self.manager.install_note)

    def test_a_release_without_this_flavors_files_falls_back_to_the_tested_build(self):
        self.server.pages["b200"] = {self.names["b200"][0]: self.sha[self.names["b200"][0]]}        # the extra archive is not listed
        self.install()
        self.assertEqual(self.manager.resolve().version, "b100"); self.assertIn("has no CPU files", self.manager.install_note)

    def test_an_older_download_is_offered_the_update_and_gets_exactly_that_build_in_place(self):
        self.make_manager(lambda c: (_ for _ in ()).throw(DiscoveryError("offline")))          # the first install happens while offline
        self.install(); self.assertEqual(self.manager.resolve().version, "b100")
        self.make_manager(); self.assertEqual([r.update_tag for r in self.manager.installed()], [""], "no update is claimed before a check")
        self.check()
        row = next(r for r in self.manager.installed() if r.source == "managed")
        self.assertEqual(row.update_tag, "b200"); self.assertIn("is available", self.manager.check_summary()[0])
        self.assertIn("SHA-256 GitHub lists", self.manager.describe_update("b200")); self.assertIn("built into the app", self.manager.describe_update("b100"))
        looked, old_key = len(self.discoveries), row.key
        self.manager.use(old_key); self.manager.update(old_key); self.assertEqual(self.manager.updating_key, old_key)
        self.wait(lambda: not self.manager.installing)
        self.assertEqual(len(self.discoveries), looked, "an update installs what it offered, without another lookup")
        rows = [r for r in self.manager.installed() if r.source == "managed"]
        self.assertEqual([(r.version, r.active, r.update_tag) for r in rows], [("b200", True, "")], "the old build is gone and the new one took its place")
        self.assertIn("You have the latest", self.manager.check_summary()[0])

    def test_an_update_whose_download_ends_before_update_looks_back_still_replaces_the_old_build(self):
        from unittest.mock import patch as mock_patch
        from gui import runtimes as runtimes_module
        self.make_manager(lambda c: (_ for _ in ()).throw(DiscoveryError("offline"))); self.install(); self.make_manager(); self.check()
        key = next(r.key for r in self.manager.installed() if r.update_tag)
        with mock_patch.object(runtimes_module._InstallThread, "isRunning", return_value=False):          # as if the (tiny) download were already over
            self.manager.update(key)
        self.wait(lambda: self.manager.last_install_key == "managed:b200-cpu")
        self.assertEqual([r.key for r in self.manager.installed()], ["managed:b200-cpu"], "the old build was removed")

    # -- no stray windows

    def stray_windows(self, *own):
        return [w for w in QApplication.topLevelWidgets() if w.isVisible() and w not in own and type(w).__name__ == "RuntimeRow"]

    def test_clicking_update_opens_no_window_of_its_own(self):
        """The thread reports its plan the moment it starts, which rebuilds the rows again before the first rebuild's queued
        "show" has run. That show used to open the detached row as a separate window, with its progress bar and details."""
        self.make_manager(lambda c: (_ for _ in ()).throw(DiscoveryError("offline"))); self.install(); self.make_manager()
        card = self.card(); card.check_button.click(); self.wait(lambda: not self.manager.checking); self.app.processEvents()
        row = next(r for r in card.rows.values() if r.update_button.isVisible()); row.update_button.click()
        end = time.monotonic() + 10
        while time.monotonic() < end and list(card.rows) != ["managed:b200-cpu"]:
            self.app.processEvents(); self.assertEqual(self.stray_windows(), [], "a download row opened as a window"); time.sleep(0.01)
        self.app.processEvents(); self.assertEqual(self.stray_windows(), [])

    def test_clicking_download_opens_no_window_of_its_own_either(self):
        card = self.card(); card.rows["managed:b100-cpu"].download_button.click()
        for _ in range(60): self.app.processEvents(); self.assertEqual(self.stray_windows(), []); time.sleep(0.01)
        self.wait(lambda: self.manager.last_install_key != ""); self.app.processEvents(); self.assertEqual(self.stray_windows(), [])

    def test_rebuilding_the_rows_twice_in_one_turn_leaves_no_window(self):
        card = self.card(); card.refresh(); card.refresh(); card.refresh(); self.app.processEvents(); self.app.processEvents()
        self.assertEqual(self.stray_windows(), []); self.assertTrue(all(r.parent() is not None for r in card.rows.values()))

    def test_changing_the_channel_forgets_what_the_other_one_found(self):
        self.check(); self.assertIsNotNone(self.manager.latest)
        self.manager.set_channel("newest"); self.assertEqual((self.manager.channel, self.manager.latest, self.store["latest"]), ("newest", None, None))
        self.server.atom = ["b201"]; self.server.pages["b201"] = {n.replace("b200", "b201"): self.sha[n] for n in self.names["b200"]}; self.check()
        self.assertEqual((self.manager.latest.tag, self.discoveries[-1]), ("b201", "newest"))
        self.manager.set_channel("nonsense"); self.assertEqual(self.manager.channel, "newest")
        self.make_manager(); self.assertEqual(self.manager.latest.tag, "b201"); self.store["channel"] = "release"
        self.make_manager(); self.assertIsNone(self.manager.latest, "a result for the other channel is not used")

    # -- the Runtimes page

    def card(self):
        from gui.settings import RuntimeCard
        card = RuntimeCard(self.manager); self.addCleanup(card.deleteLater); card.resize(900, 700); card.show(); self.app.processEvents()
        return card

    def test_the_card_checks_on_request_and_says_what_it_found(self):
        card = self.card()
        self.assertTrue(card.check_button.isVisible()); self.assertEqual(card.check_button.text(), "Check for updates"); self.assertIn("Check for updates", card.check_label.text())
        self.assertFalse(card.channel_box.isChecked())
        self.assertEqual(card.rows["managed:b100-cpu"].version_tag.text(), "", "no build is named before a look")
        card.check_button.click()
        self.assertEqual(card.check_button.text(), "Checking\u2026"); self.assertFalse(card.check_button.isEnabled()); self.assertIn("Checking GitHub", card.check_label.text())
        self.wait(lambda: not self.manager.checking)
        self.assertEqual(card.check_button.text(), "Check for updates"); self.assertTrue(card.check_button.isEnabled())
        self.assertIn("v1.2.0", card.check_label.text()); self.assertIn("Download installs it", card.check_label.text())
        self.assertEqual(card.rows["managed:b200-cpu"].version_tag.text(), "b200", "the row now names the build a download would fetch")
        self.app.processEvents(); self.assertTrue(card.rows["managed:b200-cpu"].download_button.isVisibleTo(card))

    def test_the_card_shows_an_update_with_the_hash_tooltip_and_up_to_date_afterwards(self):
        self.make_manager(lambda c: (_ for _ in ()).throw(DiscoveryError("offline"))); self.install(); self.make_manager()
        card = self.card(); card.check_button.click(); self.wait(lambda: not self.manager.checking); self.app.processEvents()
        row = next(r for r in card.rows.values() if r.update_button.isVisible())
        self.assertTrue(row.update_badge.isVisible()); self.assertIn("SHA-256 GitHub lists", row.update_button.toolTip()); self.assertIn("is available", card.check_label.text())
        row.update_button.click()
        self.wait(lambda: list(card.rows) == ["managed:b200-cpu"])      # the new build is in and the old one is gone (that happens a moment after the download ends)
        self.assertEqual(self.manager.last_install_key, "managed:b200-cpu"); self.assertEqual([r.update_button.isVisible() for r in card.rows.values()], [False]); self.assertIn("You have the latest", card.check_label.text())
        self.assertEqual(card.check_label.objectName(), "configHint", "shown in the accent colour when up to date")

    def test_a_failed_check_shows_in_red_and_the_buttons_wait_during_an_install(self):
        card = self.card(); self.server.fail["/releases/latest"] = 429
        card.check_button.click(); self.wait(lambda: not self.manager.checking); self.app.processEvents()
        self.assertIn("limiting requests", card.check_label.text()); self.assertTrue(card.check_label.property("bad")); self.assertEqual(card.check_label.objectName(), "configHint")
        self.server.fail.clear(); self.manager.start_install("cpu"); self.app.processEvents()
        self.assertFalse(card.check_button.isEnabled()); self.assertFalse(card.channel_box.isEnabled())
        self.wait(lambda: not self.manager.installing); self.app.processEvents()
        self.assertTrue(card.check_button.isEnabled()); self.assertEqual(card.note.isVisible(), False)

    def test_the_channel_box_follows_the_choice_and_a_fallback_note_is_shown(self):
        card = self.card(); card.channel_box.setChecked(True)
        self.assertEqual((self.manager.channel, self.store["channel"]), ("newest", "newest")); self.assertTrue(card.channel_box.isChecked())
        self.make_manager(lambda c: (_ for _ in ()).throw(DiscoveryError("offline"))); card2 = self.card()
        self.assertTrue(card2.channel_box.isChecked(), "the saved choice is shown")
        card2.rows["managed:b100-cpu"].download_button.click(); self.wait(lambda: not self.manager.installing); self.app.processEvents()
        self.assertTrue(card2.note.isVisible()); self.assertIn("Could not look up the latest release", card2.note.text())

    def test_without_a_lookup_the_card_shows_no_update_controls(self):
        from gui.settings import RuntimeCard
        manager = RuntimeManager(self.root / "state3", lambda: "", lambda v: None, flavors=[self.flavor], tag="b100", base_url=self.server.url, path_lookup=lambda n: None)
        card = RuntimeCard(manager); self.addCleanup(card.deleteLater); card.show(); self.app.processEvents()
        self.assertFalse(card.check_button.isVisible() or card.check_label.isVisible() or card.channel_box.isVisible())
        self.assertEqual(card.rows["managed:b100-cpu"].version_tag.text(), "b100")
        manager.close()

    def test_closing_while_a_check_is_running_waits_for_it_and_does_not_crash(self):
        gate = threading.Event()
        def slow(channel):
            gate.wait(0.4); return discover(channel, repo=self.server.url)
        self.make_manager(slow); self.manager.check_for_updates()
        self.assertTrue(self.manager.checking, "checking from the first moment")
        started = time.monotonic(); self.manager.close()
        self.assertGreaterEqual(time.monotonic() - started, 0.3, "it waited for the lookup to end"); self.app.processEvents()

    def test_a_manager_without_a_lookup_keeps_to_its_own_catalog(self):
        manager = RuntimeManager(self.root / "state2", lambda: "", lambda v: None, flavors=[self.flavor], tag="b100", base_url=self.server.url, path_lookup=lambda n: None)
        self.assertFalse(manager.can_check); manager.check_for_updates(); self.assertFalse(manager.checking)
        self.assertEqual((manager.offer_tag, manager.offered_tag()), ("b100", "b100"))
        manager.start_install("cpu"); self.assertTrue(pump(self.app, lambda: not manager.installing)); self.assertEqual(manager.resolve().version, "b100")
        self.assertEqual(self.server.hits.count("/releases/latest"), 0)
        self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertFalse(manager.findChildren(runtimes._InstallThread))
        manager.close()
