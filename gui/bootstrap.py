"""Desktop entry: resolve a saved home or start the in-window chooser."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


_PACKAGES = (("libGL.so", "libgl1"), ("libEGL.so", "libegl1"), ("libxkbcommon-x11", "libxkbcommon-x11-0"), ("libxkbcommon", "libxkbcommon0"),
             ("libfontconfig", "libfontconfig1"), ("libxcb-cursor", "libxcb-cursor0"), ("libdbus", "libdbus-1-3"))


def explain_startup_error(error):
    """A plain-English message when the app cannot start because the system lacks a graphics library, else None.

    The packaged app carries Qt and Python but uses the machine's own OpenGL stack, so a bare server image
    (or a minimal container) can lack it. Without this the user sees a Python traceback.
    """
    text=str(error)
    if "cannot open shared object file" not in text: return None
    library=text.split(":")[0].strip() or "a system library"
    package=next((pkg for prefix,pkg in _PACKAGES if library.startswith(prefix)),None)
    hint=f"On Ubuntu or Debian: sudo apt install {package}" if package else "Install the package that provides it with your system's package manager."
    return (f"Trance LLM could not start because this system is missing {library}, which the desktop interface needs.\n"
            f"{hint}\n(Desktops normally have it; minimal server images and containers often do not.)")


def saved_home():
    from .home import remembered_home, prepare_home
    saved = remembered_home()
    if saved:
        try:
            prepare_home(saved)
            return saved, None
        except (ValueError, OSError) as exc:
            return None, f"Could not open {saved}. {exc}"
    return None, ""


def say(text):
    """Print a line of machine-readable output (the answer to --diagnostics and similar flags).

    A packaged Windows app has no console, so ``sys.stdout`` is None there and a ``print`` would be lost. When
    ``TRANCE_OUTPUT_FILE`` names a file the line is appended to it as well, which is how the packaging check reads it.
    """
    if sys.stdout is not None: print(text,flush=True)
    target=os.environ.get("TRANCE_OUTPUT_FILE")
    if target:
        with open(target,"a",encoding="utf-8") as out: out.write(text+"\n")


def _configure_offscreen_fonts():
    # On Windows Qt's offscreen plugin uses FreeType, which otherwise looks
    # for a fonts directory inside the Qt bundle instead of the system fonts.
    if sys.platform == "win32" and os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        windows = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
        if windows:
            os.environ.setdefault("QT_QPA_FONTDIR", str(Path(windows) / "Fonts"))


def _verify_documents():
    """Round-trip real documents without letting a windowed build open a crash dialog in CI."""
    stage = "initializing Qt"
    try:
        from PySide6.QtGui import QGuiApplication
        from . import document_formats, document_writer
        app = QGuiApplication.instance() or QGuiApplication([])
        for suffix in document_formats.SUFFIXES:
            name = "check" + suffix
            stage = f"creating {name}"
            data = document_writer.create(name, "TranceLLM\nTest")
            stage = f"reading {name} ({len(data)} bytes)"
            if "TranceLLM" not in document_formats.extract(name, data):
                raise ValueError("Expected text was missing from the extracted document.")
    except Exception as error:
        say(json.dumps({"error": f"Document verification failed while {stage}: {type(error).__name__}: {error}"}))
        return False
    return True


def main():
    _configure_offscreen_fonts()
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument("--project",type=Path)
    parser.add_argument("--training-worker",type=Path)
    parser.add_argument("--diagnostics",action="store_true")
    parser.add_argument("--verify-documents", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--vulkan-probe", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--audio-probe",action="store_true",help=argparse.SUPPRESS)
    parser.add_argument("--whisper-worker", nargs=2, help=argparse.SUPPRESS)
    parser.add_argument("--live-pcm", nargs=2, type=int, help=argparse.SUPPRESS)
    parser.add_argument("--whisper-language", default="", help=argparse.SUPPRESS)
    parser.add_argument("--verify-detached-worker",type=Path,help=argparse.SUPPRESS)
    options,rest=parser.parse_known_args()
    if options.whisper_worker:
        from .whisper_worker import main as whisper_main
        return whisper_main(*options.whisper_worker, language=options.whisper_language, live_pcm=options.live_pcm)
    if options.vulkan_probe:
        from .vulkan_probe import main as probe_vulkan
        return probe_vulkan()
    if options.audio_probe:
        # A throwaway copy that only asks Qt Multimedia for the sound outputs, so a crash there cannot take the app down (gui/audio.py).
        from .audio import probe_main
        return probe_main(microphone="--microphone" in rest)
    frozen = bool(getattr(sys, "frozen", False))
    from .home import default_home, prepare_home, remembered_home
    external_project = os.environ.get("TRANCE_PROJECT_DIR")
    project = options.project or external_project
    headless = (options.diagnostics or options.training_worker or options.verify_detached_worker
                or any(arg in ("--screenshot", "--help", "-h") or arg.startswith("--screenshot=") for arg in rest))
    setup_error = None
    if project:
        project = Path(project).expanduser().resolve()
        if not project.is_dir():
            raise SystemExit(f"Project folder does not exist: {project}")
        if not headless:
            try:
                prepare_home(project, explicit=True)
            except (OSError, ValueError) as exc:
                raise SystemExit(f"Cannot open home: {exc}") from exc
    elif headless:
        if options.training_worker or options.verify_detached_worker:
            raise SystemExit("Supply --project PATH for a training worker")
        project = remembered_home() or default_home()
    else:
        project, setup_error = saved_home()
    if project is not None:
        os.environ["TRANCE_PROJECT_DIR"] = str(project)
    sys.argv=[sys.argv[0],*rest]
    if options.diagnostics:
        from .runtime import PROJECT,ENGINE,BUNDLE
        from .documentation import load_articles
        if options.verify_documents and not _verify_documents(): return 1
        say(json.dumps({"frozen":frozen,"project":str(PROJECT),"engine":str(ENGINE),"engine_exists":ENGINE.is_file(),"bundle":str(BUNDLE),"documentation_articles":len(load_articles())}))
        return 0
    if options.verify_detached_worker:
        # Packaging tests supply a mock CPU-only engine and an isolated project.
        # Exercise the same detached launch used by the Start training button,
        # then exit the parent immediately to test worker resource lifetime.
        from PySide6.QtCore import QCoreApplication
        app=QCoreApplication.instance() or QCoreApplication([])
        from .training import launch_training
        config=json.loads(options.verify_detached_worker.read_text())
        directory=launch_training(config)
        say(json.dumps({"run_dir":str(directory)}))
        return 0
    if options.training_worker:
        from .training_worker import run
        return run(options.training_worker)
    from .app import main as gui_main
    # --project was removed from argv above. Preserve an explicit home across update restarts,
    # but leave automatic selection to the new version.
    if not (options.project or external_project):
        os.environ.pop("TRANCE_PROJECT_DIR", None)
    return gui_main(setup_error=setup_error, home_override=bool(options.project or external_project))
