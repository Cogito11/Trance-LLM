#!/usr/bin/env python3
"""Build the Debian package (dist/trance-llm_<version>_amd64.deb) from the app folder build_appimage.py leaves behind.

The .deb holds exactly the program the AppImage holds (Python, Qt, the Trance engine and the cuBLAS libraries), installed
under /opt/trance-llm with a launcher at /usr/bin/trance-llm, a menu entry and an icon. Nothing is compiled here: run
tools/build_appimage.py first. Your project folder (configs, data, models) is never part of the package; a deb install
keeps it in Documents/Trance LLM (gui/bootstrap.py), so upgrading or removing the package never touches your work.

``install-kind.txt`` beside the program tells the app it was installed by this package, which is how Settings knows to
update it through apt instead of replacing a file (gui/version.py, gui/updates.py).

The package depends on libgl1 and libegl1, which Qt needs and the AppImage also leaves to the system.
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
from gui import APP_DEVELOPER, APP_REPO_URL, APP_SLUG, APP_VERSION  # noqa: E402

BUILD = ROOT / "build/packaging"
DIST = ROOT / "dist"
APPDIR = BUILD / "TranceLLM.AppDir"
INSTALL_DIR = f"opt/{APP_SLUG}"
APPIMAGE_ONLY = ("AppRun", ".DirIcon", f"{APP_SLUG}.desktop", f"{APP_SLUG}.svg")        # files the AppImage needs and a package does not
DEPENDS = "libc6 (>= 2.39), libgl1, libegl1, libxkbcommon0, libfontconfig1, libdbus-1-3"
DEFAULT_MAINTAINER = f"{APP_DEVELOPER} <cogito11@users.noreply.github.com>"
DESCRIPTION = """Local CUDA model chat, comparison and training
 Trance LLM runs language models on your own NVIDIA GPU: chat with GGUF models
 through llama.cpp, or train and run small models with the built-in Trance
 engine. Everything stays on your computer. A current NVIDIA driver is needed.
 .
 Your chats, models and settings live in Documents/Trance LLM, not in the
 package, so upgrading or removing it never touches them."""


def debian_version(version: str) -> str:
    """The app version as a Debian version: ``1.0.0-beta.1`` becomes ``1.0.0~beta.1`` so it sorts before ``1.0.0``."""
    text = version.strip().lstrip("v").replace("-", "~", 1)
    if not re.fullmatch(r"\d[0-9A-Za-z.+~]*", text): raise SystemExit(f"Cannot make a Debian version from {version!r}")
    return text


def package_filename(version: str = APP_VERSION) -> str:
    return f"{APP_SLUG}_{debian_version(version)}_amd64.deb"


def control_text(version: str, installed_kib: int, maintainer: str = DEFAULT_MAINTAINER) -> str:
    return (f"Package: {APP_SLUG}\nVersion: {debian_version(version)}\nArchitecture: amd64\nMaintainer: {maintainer}\n"
            f"Installed-Size: {installed_kib}\nDepends: {DEPENDS}\nRecommends: pkexec | policykit-1\nSection: science\nPriority: optional\n"
            f"Homepage: {APP_REPO_URL}\nDescription: {DESCRIPTION}\n")


def copyright_text() -> str:
    notice = ("\n\nThird-party software bundled with the program (Qt, Python, the NVIDIA cuBLAS libraries) is under its own licenses,\n"
              f"copied to /{INSTALL_DIR}/_internal/licenses.\n")
    return (ROOT / "LICENSE").read_text(encoding="utf-8").rstrip() + notice


def stage(appdir: Path, root: Path, version: str, maintainer: str = DEFAULT_MAINTAINER) -> Path:
    """Lay the package out as the files it installs, plus DEBIAN/control, and return the staging folder."""
    if not (appdir / APP_SLUG).is_file(): raise SystemExit(f"{appdir} holds no {APP_SLUG} program: run tools/build_appimage.py first.")
    if root.exists(): shutil.rmtree(root)
    program = root / INSTALL_DIR
    program.parent.mkdir(parents=True)
    shutil.copytree(appdir, program, symlinks=True, ignore=lambda folder, names: set(APPIMAGE_ONLY) & set(names) if Path(folder) == appdir else set())
    (program / "install-kind.txt").write_text("deb\n", encoding="utf-8")
    launcher = root / "usr/bin" / APP_SLUG
    launcher.parent.mkdir(parents=True); shutil.copy2(ROOT / "packaging/deb" / APP_SLUG, launcher)
    desktop = root / f"usr/share/applications/{APP_SLUG}.desktop"
    desktop.parent.mkdir(parents=True); shutil.copy2(ROOT / f"packaging/{APP_SLUG}.desktop", desktop)
    icon = root / f"usr/share/icons/hicolor/scalable/apps/{APP_SLUG}.svg"
    icon.parent.mkdir(parents=True); shutil.copy2(ROOT / "gui/assets/trance.svg", icon)
    docs = root / f"usr/share/doc/{APP_SLUG}"
    docs.mkdir(parents=True); (docs / "copyright").write_text(copyright_text(), encoding="utf-8")
    normalize_modes(root)
    installed_kib = sum(f.stat().st_size for f in root.rglob("*") if f.is_file() and not f.is_symlink()) // 1024 + 1
    control = root / "DEBIAN/control"
    control.parent.mkdir(); control.write_text(control_text(version, installed_kib, maintainer), encoding="utf-8")
    control.parent.chmod(0o755)
    return root


def normalize_modes(root: Path):
    """Directories 755; a file is 755 if it was executable, 644 otherwise. Nothing is writable by group or others."""
    for folder, dirs, files in os.walk(root):
        os.chmod(folder, 0o755)
        for name in files:
            path = Path(folder) / name
            if path.is_symlink(): continue
            path.chmod(0o755 if path.stat().st_mode & 0o111 else 0o644)


def build(appdir: Path = APPDIR, output_dir: Path = DIST, *, version: str = APP_VERSION, maintainer: str = DEFAULT_MAINTAINER,
          compression: str = "xz", work: Path | None = None) -> Path:
    if not shutil.which("dpkg-deb"): raise SystemExit("dpkg-deb is needed to build the package (sudo apt install dpkg-dev).")
    root = stage(appdir, work or BUILD / "deb-root", version, maintainer)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / package_filename(version)
    temporary = output_dir / ("." + output.name + ".building")
    temporary.unlink(missing_ok=True)
    try:
        subprocess.run(["dpkg-deb", "--root-owner-group", f"-Z{compression}", "--build", str(root), str(temporary)], check=True)
        temporary.replace(output)                 # a finished file is renamed into place, like the AppImage
    finally:
        temporary.unlink(missing_ok=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--appdir", type=Path, default=APPDIR, help="the app folder build_appimage.py made")
    parser.add_argument("--maintainer", default=DEFAULT_MAINTAINER)
    parser.add_argument("--compression", default="xz", choices=("xz", "zstd", "gzip"))
    options = parser.parse_args()
    if sys.platform != "linux": raise SystemExit("The .deb is built on Linux.")
    output = build(options.appdir, DIST, maintainer=options.maintainer, compression=options.compression)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    print(f"{output}  {output.stat().st_size // (1 << 20)} MB  sha256 {digest}")


if __name__ == "__main__":
    main()
