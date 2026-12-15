#!/usr/bin/env python3
"""Build the Windows desktop app as a folder: TranceLLM.exe with everything it needs beside it in _internal.

This is the Windows counterpart of ``build_appimage.py`` and produces the same thing in a form Windows users expect. Python,
Qt, the native engine (``trance.exe``) and the cuBLAS DLLs are bundled with PyInstaller, so the CUDA Toolkit is not needed to
run it. The engine and the two cuBLAS DLLs are put side by side in ``_internal/engine``: Windows looks for a program's DLLs in
the program's own folder first, so the engine finds them without any PATH setting (the AppImage needs AppRun to set
LD_LIBRARY_PATH for the same reason).

The result is ``dist/TranceLLM-windows-x86_64/``; ``tools/verify_windows.py`` then checks that exact folder. The release
workflow copies its contents into the zip next to ``configs/``, ``data/`` and ``models/``, exactly as the AppImage is
copied on Linux, and the app finds those folders beside ``TranceLLM.exe`` (see ``portable_project`` in gui/bootstrap.py).
The engine is never rebuilt or modified here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gui import APP_NAME, APP_VERSION  # noqa: E402

BUILD = ROOT / "build/packaging-windows"
DIST = ROOT / "dist"
OUTPUT_NAME = "TranceLLM-windows-x86_64"
# The Windows name. Off Windows the program is only built to check this script, so it has no extension there.
EXE_NAME = "TranceLLM.exe" if os.name == "nt" else "TranceLLM"
ENGINE_NAME = "trance.exe" if os.name == "nt" else "trance"
CUBLAS_DLLS = ("cublas64_12.dll", "cublasLt64_12.dll")
EULA_URL = "https://docs.nvidia.com/cuda/eula/index.html"


def sha(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(1024 * 1024): digest.update(chunk)
    return digest.hexdigest()


def cuda_roots(environ=None) -> list[Path]:
    """Where a CUDA Toolkit may be installed: the variables the installer sets, then its default location."""
    env = os.environ if environ is None else environ
    roots = [Path(env[name]) for name in ("CUDA_PATH", "CUDA_HOME") if env.get(name)]
    roots += [Path(value) for name, value in sorted(env.items()) if name.startswith("CUDA_PATH_V") and value]
    program_files = Path(env.get("ProgramFiles", r"C:\Program Files"))
    toolkit = program_files / "NVIDIA GPU Computing Toolkit" / "CUDA"
    try: roots += sorted(toolkit.glob("v12.*"), reverse=True)
    except OSError: pass
    seen, out = set(), []
    for root in roots:
        if str(root) not in seen: seen.add(str(root)); out.append(root)
    return out


def cublas_search_dirs(environ=None) -> list[Path]:
    """Where the cuBLAS DLLs may live: an explicit override, then the toolkit's bin folders (its layout differs between releases)."""
    env = os.environ if environ is None else environ
    dirs = [Path(env["TRANCE_CUBLAS_DIR"])] if env.get("TRANCE_CUBLAS_DIR") else []
    for root in cuda_roots(env): dirs += [root / "bin", root / "bin" / "x64"]
    return dirs


def find_cublas(name: str, environ=None) -> Path | None:
    for directory in cublas_search_dirs(environ):
        if (directory / name).is_file(): return directory / name
    for root in cuda_roots(environ):                       # last resort, as the release workflow's `find` did: anywhere under the toolkit
        try: found = next(root.rglob(name), None)
        except OSError: found = None
        if found is not None: return found
    return None


def find_cuda_licenses(environ=None) -> list[tuple[str, Path]]:
    """(file name, source) pairs for the NVIDIA license text found in the toolkit, to ship beside the redistributed DLLs."""
    found: list[tuple[str, Path]] = []
    for root in cuda_roots(environ):
        for candidate in (root / "EULA.txt", root / "doc" / "EULA.txt", root / "LICENSE", root / "LICENSE.txt"):
            if candidate.is_file() and not any(n == "cuda-EULA.txt" for n, _ in found): found.append(("cuda-EULA.txt", candidate))
    return found


def pyinstaller_command(python: str, *, entry: Path, engine_dir: Path, icon: Path | None = None) -> list[str]:
    """The PyInstaller invocation. ``--add-data`` takes ``source<os.pathsep>destination`` (``;`` on Windows)."""
    def data(source: Path, destination: str) -> list[str]: return ["--add-data", f"{source}{os.pathsep}{destination}"]
    command = [python, "-m", "PyInstaller", "--noconfirm", "--clean", "--onedir", "--windowed", "--name", Path(EXE_NAME).stem,
               "--paths", str(ROOT), "--distpath", str(BUILD / "frozen"), "--workpath", str(BUILD / "pyinstaller"),
               "--specpath", str(BUILD), "--hidden-import", "gui.training_worker",
               *data(ROOT / "gui/assets", "gui/assets"), *data(engine_dir, "engine"), *data(ROOT / "gui/articles", "gui/articles"),
               *data(ROOT / "LICENSE", "licenses")]
    if icon is not None: command += ["--icon", str(icon)]
    return [*command, str(entry)]


def make_icon(destination: Path) -> Path | None:
    """Render the app's SVG logo to a Windows icon with Qt. The icon is a nicety: if it cannot be made the build goes on without one."""
    try:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QRectF, Qt
        from PySide6.QtGui import QGuiApplication, QImage, QPainter
        from PySide6.QtSvg import QSvgRenderer
        app = QGuiApplication.instance() or QGuiApplication(["icon"])
        renderer = QSvgRenderer(str(ROOT / "gui/assets/trance.svg"))
        image = QImage(256, 256, QImage.Format.Format_ARGB32); image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image); renderer.render(painter, QRectF(0, 0, 256, 256)); painter.end()
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not image.save(str(destination), "ICO"): return None
        del app
        return destination
    except Exception as error:                              # noqa: BLE001 - any failure here only costs the icon
        print(f"No icon this time ({error}); continuing without one", file=sys.stderr)
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=ROOT / ENGINE_NAME, help="Native engine to package; it is never rebuilt or modified by this script")
    options = parser.parse_args()
    if os.name != "nt" and not os.environ.get("TRANCE_BUILD_ANY_OS"):
        raise SystemExit("This build targets Windows x86_64: the engine and the cuBLAS DLLs are Windows files. Linux has tools/build_appimage.py.")
    engine = options.engine.resolve()
    if not engine.is_file(): raise SystemExit(f"Build the native engine ({ENGINE_NAME}) before packaging.")
    BUILD.mkdir(parents=True, exist_ok=True); DIST.mkdir(exist_ok=True)
    inputs = BUILD / "inputs"
    if inputs.exists(): shutil.rmtree(inputs)
    engine_dir = inputs / "engine"; engine_dir.mkdir(parents=True)
    shutil.copy2(engine, engine_dir / ENGINE_NAME)
    copied = {}
    for name in CUBLAS_DLLS:
        source = find_cublas(name)
        if source is None:
            raise SystemExit(f"Missing CUDA runtime library {name}. Looked in: " + ", ".join(map(str, cublas_search_dirs()))
                             + ". Set TRANCE_CUBLAS_DIR to the folder that holds it.")
        dest = engine_dir / name; shutil.copy2(source, dest); copied[name] = sha(dest)
    icon = make_icon(BUILD / "trance.ico")
    subprocess.run(pyinstaller_command(sys.executable, entry=ROOT / "packaging/entrypoint.py", engine_dir=engine_dir, icon=icon), cwd=ROOT, check=True)
    output = DIST / OUTPUT_NAME
    if output.exists(): shutil.rmtree(output)
    shutil.copytree(BUILD / "frozen" / Path(EXE_NAME).stem, output, symlinks=True)
    internal = output / "_internal"
    # PyInstaller may notice the DLLs and copy them to the top of _internal as well. Keep only the explicitly staged,
    # unmodified redistributables beside the engine, which is where Windows looks for them.
    for name in CUBLAS_DLLS:
        for duplicate in (internal / name, output / name): duplicate.unlink(missing_ok=True)
    licenses = internal / "licenses"; licenses.mkdir(exist_ok=True)
    notices = find_cuda_licenses()
    for filename, source in notices: shutil.copy2(source, licenses / filename)
    if not notices:
        # The hosted runner installs only nvcc and cuBLAS, which may leave out EULA.txt. Say so loudly rather than fail a build
        # over a file whose location differs between toolkit releases, and point at the license that governs the DLLs.
        print(f"::warning::No NVIDIA license text found in the CUDA Toolkit; wrote a notice pointing to {EULA_URL} instead. Check that the redistributed cuBLAS DLLs are covered.")
        (licenses / "cuda-EULA.txt").write_text("The cuBLAS libraries in the engine folder are NVIDIA software, redistributed under the\n"
                                                f"CUDA Toolkit End User License Agreement: {EULA_URL}\n", encoding="utf-8")
    try: qt_licenses = Path(__import__("PySide6").__file__).parent / "Qt/licenses"
    except ImportError: qt_licenses = Path()
    if qt_licenses.is_dir(): shutil.copytree(qt_licenses, licenses / "Qt", dirs_exist_ok=True)
    for name, digest in copied.items():
        assert sha(internal / "engine" / name) == digest, "CUDA runtime must be copied without modification"
    assert sha(internal / "engine" / ENGINE_NAME) == sha(engine), "Packaged engine must match the selected native binary"
    exe = output / EXE_NAME
    assert exe.is_file(), "PyInstaller did not produce the program"
    manifest = {"app_name": APP_NAME, "version": APP_VERSION, "platform": "windows-x86_64", "build_os": platform.platform(),
                "artifact": OUTPUT_NAME, "executable": EXE_NAME, "executable_sha256": sha(exe),
                "engine_sha256": sha(engine), "cuda_libraries": copied, "has_license_text": bool(notices),
                "python_version": platform.python_version(),
                "python_dependencies": subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines(),
                "includes_models": False, "includes_training_data": False}
    (DIST / f"{OUTPUT_NAME}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__": main()
