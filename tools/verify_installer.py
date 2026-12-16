#!/usr/bin/env python3
"""Check the Windows installer by using it: install silently into a scratch folder, start the installed app in diagnostics
mode, run the installer again over the top (what Settings does to update), then uninstall.

It proves the installer installs the program with its engine and the install-kind marker, that the installed app finds
its project in Documents\\Trance LLM rather than beside itself, that a second run upgrades in place, and that uninstalling
removes the program but leaves the project folder. Windows only.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from build_installer import installer_filename  # noqa: E402


def silent(command: list[str], timeout: int = 900):
    subprocess.run(command, check=True, timeout=timeout)


def diagnostics(app: Path, project: Path | None, scratch: Path) -> dict:
    output = scratch / "diagnostics.txt"; output.unlink(missing_ok=True)
    command = [str(app / "TranceLLM.exe"), "--diagnostics"] + (["--project", str(project)] if project else [])
    subprocess.run(command, check=True, timeout=120, env={**os.environ, "TRANCE_OUTPUT_FILE": str(output), "QT_QPA_PLATFORM": "offscreen"})
    return json.loads(output.read_text(encoding="utf-8").strip().splitlines()[-1])


def main():
    assert os.name == "nt", "verify_installer.py runs on Windows"
    setup = ROOT / "dist" / installer_filename()
    assert setup.is_file(), f"{setup} was not built: run tools/build_installer.py first"
    with tempfile.TemporaryDirectory() as folder:
        scratch = Path(folder); app = scratch / "Trance LLM"
        flags = ["/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", f"/DIR={app}"]
        silent([str(setup), *flags, f"/LOG={scratch / 'install.log'}"])
        assert (app / "TranceLLM.exe").is_file() and (app / "unins000.exe").is_file()
        assert (app / "install-kind.txt").read_text().strip() == "installer"
        assert (app / "_internal/engine/trance.exe").is_file()
        # With an explicit project the installed app uses it ...
        explicit = scratch / "project"; explicit.mkdir()
        found = diagnostics(app, explicit, scratch)
        assert found["frozen"] is True and Path(found["project"]).resolve() == explicit.resolve(), found
        assert Path(found["engine"]).resolve() == (app / "_internal/engine/trance.exe").resolve(), found
        # ... and without one it makes Documents\Trance LLM, never a folder inside Program Files.
        found = diagnostics(app, None, scratch)
        project = Path(found["project"])
        assert project.name == "Trance LLM" and (project / "models").is_dir() and app not in project.parents, found
        # An update is this installer run again over the existing copy.
        silent([str(setup), *flags])
        assert (app / "TranceLLM.exe").is_file() and (app / "install-kind.txt").is_file()
        silent([str(app / "unins000.exe"), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"])
        assert not (app / "TranceLLM.exe").exists(), "the uninstaller left the program behind"
        assert (project / "models").is_dir(), "the uninstaller must leave the project folder alone"
    print(f"{setup.name}: ok")


if __name__ == "__main__":
    main()
