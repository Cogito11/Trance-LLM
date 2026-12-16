#!/usr/bin/env python3
"""Check the built .deb: its metadata and file layout, and with --install that it installs and starts.

Without --install this only reads the package, so it runs anywhere dpkg-deb does. With --install it installs the package
through apt (which also proves the dependencies resolve; needs root or sudo), starts /usr/bin/trance-llm in diagnostics
mode against a throwaway project and checks the answer, then removes the package again.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from gui import APP_SLUG, APP_VERSION  # noqa: E402
from build_deb import INSTALL_DIR, debian_version, package_filename  # noqa: E402


def field(package: Path, name: str) -> str:
    return subprocess.check_output(["dpkg-deb", "--field", str(package), name], text=True).strip()


def check_layout(package: Path):
    assert field(package, "Package") == APP_SLUG
    assert field(package, "Version") == debian_version(APP_VERSION), field(package, "Version")
    assert field(package, "Architecture") == "amd64"
    assert "libgl1" in field(package, "Depends")
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run(["dpkg-deb", "-x", str(package), folder], check=True)
        root = Path(folder)
        program = root / INSTALL_DIR
        for needed in (program / APP_SLUG, program / "_internal/engine/trance", root / "usr/bin" / APP_SLUG):
            assert needed.is_file() and os.access(needed, os.X_OK), f"{needed} is missing or not executable"
        assert (program / "install-kind.txt").read_text().strip() == "deb"
        assert any((program / "_internal/cuda").glob("libcublas.so*")), "the cuBLAS libraries are missing"
        for leftover in ("AppRun", ".DirIcon", f"{APP_SLUG}.desktop"):
            assert not (program / leftover).exists(), f"{leftover} belongs to the AppImage only"
        assert (root / f"usr/share/applications/{APP_SLUG}.desktop").is_file()
        assert (root / f"usr/share/icons/hicolor/scalable/apps/{APP_SLUG}.svg").is_file()
        assert (root / "usr/bin" / APP_SLUG).read_text().startswith("#!/bin/sh")
        for path in root.rglob("*"):
            if not path.is_symlink() and path.is_file(): assert not path.stat().st_mode & 0o022, f"{path} is writable by others"


def check_install(package: Path):
    sudo = [] if os.geteuid() == 0 else ["sudo"]
    subprocess.run([*sudo, "apt-get", "install", "-y", "--no-install-recommends", str(package.resolve())], check=True)
    try:
        with tempfile.TemporaryDirectory() as project:
            env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
            out = subprocess.check_output([f"/usr/bin/{APP_SLUG}", "--project", project, "--diagnostics"], env=env, text=True, timeout=120)
            answer = json.loads(out.strip().splitlines()[-1])
            assert answer["frozen"] is True and answer["engine_exists"] is True, answer
            assert answer["engine"].startswith(f"/{INSTALL_DIR}/"), answer["engine"]
    finally:
        subprocess.run([*sudo, "apt-get", "remove", "-y", APP_SLUG], check=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("package", nargs="?", type=Path, default=ROOT / "dist" / package_filename())
    parser.add_argument("--install", action="store_true", help="also install it, start it and remove it again")
    options = parser.parse_args()
    assert options.package.is_file(), f"{options.package} was not built: run tools/build_deb.py first"
    check_layout(options.package)
    if options.install: check_install(options.package)
    print(f"{options.package.name}: ok")


if __name__ == "__main__":
    main()
