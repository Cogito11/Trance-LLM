"""The .deb: built here from a stand-in app folder (the real one needs CUDA), then inspected with dpkg-deb."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))

import build_deb
import verify_deb
from gui import APP_SLUG, APP_VERSION


def fake_app_dir(folder: Path) -> Path:
    """What tools/build_appimage.py leaves in build/packaging/TranceLLM.AppDir, with tiny stand-in files."""
    app = folder / "app"
    for sub in ("_internal/engine", "_internal/cuda", "_internal/licenses"): (app / sub).mkdir(parents=True)
    (app / APP_SLUG).write_text("#!/bin/sh\necho ok\n"); (app / "_internal/engine/trance").write_text("#!/bin/sh\n")
    (app / "_internal/cuda/libcublas.so.12").write_bytes(b"lib"); (app / "_internal/licenses/LICENSE").write_text("license")
    (app / "AppRun").write_text("#!/bin/sh\n"); (app / "trance-llm.desktop").write_text("[Desktop Entry]\n"); (app / "trance-llm.svg").write_text("<svg/>")
    (app / ".DirIcon").symlink_to("trance-llm.svg")
    for path in (app / APP_SLUG, app / "_internal/engine/trance", app / "AppRun"): path.chmod(0o755)
    (app / "_internal/licenses/LICENSE").chmod(0o666)                     # group/other-writable on purpose: the package must not keep that
    return app


class VersionMappingTests(unittest.TestCase):
    def test_app_versions_become_debian_versions(self):
        self.assertEqual(build_deb.debian_version("0.7.2"), "0.7.2")
        self.assertEqual(build_deb.debian_version("v1.0.0-beta.1"), "1.0.0~beta.1")          # ~ sorts before the release
        self.assertEqual(build_deb.package_filename("0.7.3"), "trance-llm_0.7.3_amd64.deb")
        for bad in ("", "latest", "-1"): self.assertRaises(SystemExit, build_deb.debian_version, bad)

    def test_control_file_has_what_apt_needs(self):
        text = build_deb.control_text("0.7.2", 1234)
        fields = dict(line.split(": ", 1) for line in text.splitlines() if line and not line.startswith(" ") and ": " in line)
        self.assertEqual((fields["Package"], fields["Architecture"], fields["Installed-Size"]), (APP_SLUG, "amd64", "1234"))
        self.assertIn("<", fields["Maintainer"]); self.assertIn("libgl1", fields["Depends"]); self.assertIn("libc6 (>= 2.39)", fields["Depends"])
        self.assertTrue(text.endswith("\n")); self.assertIn("\n .\n", text)                                 # a blank line in a description is " ."


@unittest.skipUnless(shutil.which("dpkg-deb"), "dpkg-deb is not installed")
class BuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); folder = Path(cls.tmp.name)
        cls.app = fake_app_dir(folder)
        cls.package = build_deb.build(cls.app, folder / "out", work=folder / "root", compression="gzip")

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def test_the_package_has_the_expected_name_and_layout(self):
        self.assertEqual(self.package.name, build_deb.package_filename(APP_VERSION))
        verify_deb.check_layout(self.package)                                      # the same checks CI runs on the real package

    def test_files_are_owned_by_root_and_not_writable_by_others(self):
        listing = subprocess.check_output(["dpkg-deb", "--contents", str(self.package)], text=True)
        for line in listing.splitlines():
            mode, owner = line.split()[:2]; self.assertEqual(owner, "root/root", line); self.assertNotEqual(mode[5], "w", line); self.assertNotEqual(mode[8], "w", line)

    def test_the_marker_and_launcher_make_the_app_update_through_apt(self):
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run(["dpkg-deb", "-x", str(self.package), folder], check=True)
            root = Path(folder)
            self.assertEqual((root / "opt/trance-llm/install-kind.txt").read_text().strip(), "deb")
            launcher = (root / "usr/bin/trance-llm").read_text()
            self.assertIn("LD_LIBRARY_PATH", launcher); self.assertIn("/opt/trance-llm", launcher); self.assertIn('exec "$app/trance-llm" "$@"', launcher)
            self.assertTrue((root / "usr/share/doc/trance-llm/copyright").read_text().startswith("MIT License"))
            self.assertTrue((root / "opt/trance-llm/_internal/licenses/LICENSE").is_file())

    def test_the_appimage_only_files_stay_out(self):
        listing = subprocess.check_output(["dpkg-deb", "--contents", str(self.package)], text=True)
        for name in ("AppRun", ".DirIcon"): self.assertNotIn(f"opt/trance-llm/{name}", listing)

    def test_building_from_an_empty_folder_says_what_to_do(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(SystemExit, "build_appimage"):
            build_deb.build(Path(folder), Path(folder) / "out", work=Path(folder) / "root")


if __name__ == "__main__":
    unittest.main()
