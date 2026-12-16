"""The Windows installer: Inno Setup only runs on Windows, so what is checked here is the script's contract with the
app (the marker file, silent updating, the project folder) and the build tool's arguments. CI compiles and exercises
the real installer (tools/verify_installer.py)."""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))

import build_installer
from gui import APP_VERSION, updates, version

SCRIPT = (ROOT / "packaging/windows/trance-llm.iss").read_text(encoding="utf-8")


def setup_value(name: str) -> str:
    return re.search(rf"^{name}=(.*)$", SCRIPT, re.M).group(1).strip()


class ScriptTests(unittest.TestCase):
    def test_it_installs_for_the_current_user_so_updates_need_no_prompt(self):
        self.assertEqual(setup_value("PrivilegesRequired"), "lowest")
        self.assertNotIn("PrivilegesRequiredOverridesAllowed", SCRIPT)                      # a machine-wide install would prompt for administrator on every update
        self.assertEqual(setup_value("ArchitecturesInstallIn64BitMode"), "x64compatible")

    def test_the_app_id_is_a_fixed_guid_so_a_newer_installer_upgrades_in_place(self):
        self.assertRegex(setup_value("AppId"), r"^\{\{[0-9A-F]{8}(-[0-9A-F]{4}){3}-[0-9A-F]{12}\}$")

    def test_it_installs_the_marker_that_makes_the_app_update_through_the_installer(self):
        marker = (ROOT / "packaging/windows/install-kind.txt").read_text().strip()
        self.assertEqual(marker, "installer"); self.assertEqual(version._MARKERS[marker], version.INSTALLER)
        self.assertIn(r'Source: "{#SourceRoot}\packaging\windows\install-kind.txt"; DestDir: "{app}"', SCRIPT)
        self.assertIn(version.MARKER_NAME, SCRIPT)

    def test_a_silent_update_relaunches_only_when_asked(self):
        self.assertIn("RELAUNCH", SCRIPT); self.assertIn("Check: RelaunchRequested", SCRIPT); self.assertIn("skipifsilent", SCRIPT)
        for flag in re.findall(r"/([A-Z]+(?:=1)?)(?=['\"])", updates.windows_helper_command(Path("s.exe"), 1, Path("l"))[-1]):
            if flag.startswith("RELAUNCH"): self.assertEqual(flag, "RELAUNCH=1")

    def test_it_never_installs_or_deletes_the_project_folder(self):
        for name in ("configs", "models", "data"): self.assertNotIn(f"{{app}}\\{name}", SCRIPT)
        self.assertNotRegex(SCRIPT, r"\[Dirs\]")
        self.assertIn(r'Name: "{app}\_internal"', SCRIPT)                                   # only the program's own folder is cleaned up on uninstall

    def test_it_asks_for_every_value_the_build_tool_supplies(self):
        needed = set(re.findall(r"\{#(\w+)\}", SCRIPT)) - {"AppName", "AppExe", "RepoUrl"}
        command = " ".join(build_installer.iscc_command(Path("ISCC.exe"), app_source=Path("a"), output_dir=Path("o"), icon=Path("i.ico")))
        for name in needed: self.assertIn(f"/D{name}=", command, name)


class BuildToolTests(unittest.TestCase):
    def test_names_and_versions(self):
        self.assertEqual(build_installer.installer_filename("0.7.2"), "TranceLLM-0.7.2-windows-x86_64-setup.exe")
        self.assertEqual(build_installer.numeric_version("0.7.2"), "0.7.2.0"); self.assertEqual(build_installer.numeric_version("v1.2.3.4"), "1.2.3.4")
        self.assertEqual(build_installer.numeric_version("2.0.0-beta.1"), "2.0.0.0"); self.assertRaises(SystemExit, build_installer.numeric_version, "soon")

    def test_the_compiler_is_found_through_the_environment_or_its_usual_folders(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            iscc = Path(folder) / "Inno Setup 6"; iscc.mkdir(); (iscc / "ISCC.exe").write_bytes(b"")
            self.assertEqual(build_installer.find_iscc({"ISCC": str(iscc / "ISCC.exe"), "PATH": ""}), iscc / "ISCC.exe")
            self.assertEqual(build_installer.find_iscc({"ProgramFiles": folder, "PATH": ""}), iscc / "ISCC.exe")
            self.assertIsNone(build_installer.find_iscc({"PATH": ""}) if not __import__("shutil").which("ISCC") else None)

    def test_the_installer_name_matches_what_the_manifest_tool_expects(self):
        import make_update_manifest as tool
        self.assertEqual(tool.release_files(APP_VERSION)["windows-installer"], build_installer.installer_filename())


if __name__ == "__main__":
    unittest.main()
