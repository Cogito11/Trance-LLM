#!/usr/bin/env python3
"""Build the Windows installer (dist/TranceLLM-<version>-windows-x86_64-setup.exe) with Inno Setup.

Run tools/build_windows.py first: the installer packs the program folder it leaves in dist/TranceLLM-windows-x86_64.
Inno Setup 6.3 or newer must be installed (https://jrsoftware.org/isinfo.php; ``choco install innosetup`` on a build
machine). The compiler is found through the ISCC environment variable, PATH or its usual install folders.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gui import APP_VERSION  # noqa: E402

DIST = ROOT / "dist"
BUILD = ROOT / "build/packaging-windows"
APP_FOLDER = DIST / "TranceLLM-windows-x86_64"
SCRIPT = ROOT / "packaging/windows/trance-llm.iss"


def installer_basename(version: str = APP_VERSION) -> str:
    return f"TranceLLM-{version}-windows-x86_64-setup"


def installer_filename(version: str = APP_VERSION) -> str:
    return installer_basename(version) + ".exe"


def numeric_version(version: str) -> str:
    """Windows file versions have four numbers: ``0.7.2`` becomes ``0.7.2.0``; a pre-release suffix is dropped."""
    numbers = re.match(r"v?(\d+(?:\.\d+){0,3})", version.strip())
    if not numbers: raise SystemExit(f"Cannot make a Windows version from {version!r}")
    parts = numbers.group(1).split(".")
    return ".".join((parts + ["0"] * 4)[:4])


def find_iscc(environ=None) -> Path | None:
    env = os.environ if environ is None else environ
    if env.get("ISCC") and Path(env["ISCC"]).is_file(): return Path(env["ISCC"])
    found = shutil.which("ISCC.exe") or shutil.which("ISCC")
    if found: return Path(found)
    for base in (env.get("ProgramFiles(x86)"), env.get("ProgramFiles"), env.get("LOCALAPPDATA") and str(Path(env["LOCALAPPDATA"]) / "Programs")):
        if base and (Path(base) / "Inno Setup 6/ISCC.exe").is_file(): return Path(base) / "Inno Setup 6/ISCC.exe"
    if os.name == "nt":
        for literal in (r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe", r"C:\Program Files\Inno Setup 6\ISCC.exe"):
            if Path(literal).is_file(): return Path(literal)
    return None


def iscc_command(iscc: Path, *, app_source: Path, output_dir: Path, version: str = APP_VERSION, icon: Path | None = None) -> list[str]:
    defines = {"AppVersion": version, "NumericVersion": numeric_version(version), "AppSource": str(app_source), "SourceRoot": str(ROOT),
               "OutputDir": str(output_dir), "OutputName": installer_basename(version)}
    if icon is not None: defines["IconFile"] = str(icon)
    return [str(iscc), "/Q", *(f"/D{name}={value}" for name, value in defines.items()), str(SCRIPT)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--app-folder", type=Path, default=APP_FOLDER, help="the program folder build_windows.py made")
    options = parser.parse_args()
    if os.name != "nt" and not os.environ.get("TRANCE_BUILD_ANY_OS"): raise SystemExit("The Windows installer is built on Windows.")
    app = options.app_folder.resolve()
    if not (app / "TranceLLM.exe").is_file(): raise SystemExit(f"{app} holds no TranceLLM.exe: run tools/build_windows.py first.")
    iscc = find_iscc()
    if iscc is None: raise SystemExit("Inno Setup was not found. Install it (choco install innosetup) or set ISCC to the path of ISCC.exe.")
    icon = BUILD / "trance.ico"
    DIST.mkdir(exist_ok=True)
    output = DIST / installer_filename()
    output.unlink(missing_ok=True)
    subprocess.run(iscc_command(iscc, app_source=app, output_dir=DIST, icon=icon if icon.is_file() else None), cwd=ROOT, check=True)
    if not output.is_file(): raise SystemExit(f"Inno Setup finished but {output} was not made.")
    print(f"{output}  {output.stat().st_size // (1 << 20)} MB  sha256 {hashlib.sha256(output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
