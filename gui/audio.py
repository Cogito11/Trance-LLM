"""Playing a reply's audio inside the app.

Playback uses Qt Multimedia (the ``PySide6-Addons`` package, which the app ships with). One thing needs care: on a Linux
computer with no usable sound server (a headless machine, a minimal VM, WSL without sound) Qt Multimedia does not raise
an error when it looks for an audio device, it crashes the whole program with a segmentation fault, which no ``try`` can
catch. So before the first clip is played on Linux, a short copy of the program (``--audio-probe``) tries to list the
sound outputs; if that copy crashes or finds none, nothing in this process ever touches Qt Multimedia. On Windows and
macOS there is no such problem and the probe is skipped.

When in-app playback is not possible (the package is missing, or there is no sound output) **Play** opens the clip in the
computer's default audio player instead, and says why once, so a spoken reply can always be heard. The clip's Download
button works either way.

``TRANCE_AUDIO`` overrides the check: ``qt`` always plays in the app, ``external`` never does, and ``silent`` plays
through Qt Multimedia without an audio device (the clip's clock runs and nothing is heard: for tests and screenshots).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices

PROBE_FLAG = "--audio-probe"
PROBE_TIMEOUT_MS = 10_000
MISSING_PACKAGE = "In-app playback needs the PySide6-Addons package, which is not installed here"
NO_OUTPUT = "Qt could not find a sound output on this computer"


def probe_main() -> int:
    """What the ``--audio-probe`` copy of the program runs: exit status 0 when Qt Multimedia lists at least one sound output.

    It needs no display (the offscreen platform is used). If Qt Multimedia crashes here, only this short-lived process is lost.
    """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtMultimedia import QMediaDevices
    app = QGuiApplication(["audio-probe"])
    count = len(QMediaDevices.audioOutputs())
    del app
    return 0 if count else 3


def probe_command() -> tuple[str, list[str]]:
    """The program and arguments that run the probe: this program again, from source or from the packaged app."""
    from .runtime import FROZEN, supervisor_program
    if FROZEN: return supervisor_program(), [PROBE_FLAG]
    return sys.executable, ["-m", "gui", PROBE_FLAG]


def _forced() -> str:
    return os.environ.get("TRANCE_AUDIO", "").strip().lower()


class AudioPlayback(QObject):
    """One player for the whole window: starting a clip stops the one that was playing."""
    changed = Signal()                  # the state or the position changed: the clip rows repaint
    fell_back = Signal(str)             # in-app playback is not possible, and why: the clip went to the system's player instead

    def __init__(self, parent=None):
        super().__init__(parent)
        self._player = self._output = None
        self._probe: QProcess | None = None
        self._probe_timer = QTimer(self); self._probe_timer.setSingleShot(True); self._probe_timer.setInterval(PROBE_TIMEOUT_MS)
        self._probe_timer.timeout.connect(self._probe_timed_out)
        self._waiting: list = []        # what to do once the probe has answered (the last Play press)
        self._told = False
        self.current = ""               # the file loaded in the player, or ""
        self._pending_ms = None         # a position to jump to once the file has loaded
        self.package = self._has_package()
        forced = _forced()
        # None = not known yet (Linux, not probed); True = Qt Multimedia may be used; False = it must not be
        if not self.package: self._sound = False
        elif forced in ("qt", "on", "silent"): self._sound = True
        elif forced in ("external", "off", "system"): self._sound = False
        else: self._sound = True if not sys.platform.startswith("linux") else None

    @staticmethod
    def _has_package() -> bool:
        try:
            import PySide6.QtMultimedia  # noqa: F401
            return True
        except ImportError:
            return False

    @property
    def available(self) -> bool:
        """Whether clips play inside the app (False once it is known they cannot, or while that is still unknown on Linux)."""
        return bool(self.package and self._sound)

    # ---- the sound check
    def _check_then(self, action):
        """Run ``action`` once the probe has said whether Qt Multimedia can be used (at once if that is already known)."""
        if self._sound is not None: action(); return
        self._waiting = [action]                                    # a second press while it checks replaces the first
        if self._probe is not None: return
        program, arguments = probe_command()
        probe = QProcess(self); self._probe = probe
        probe.finished.connect(lambda code, status: self._probe_done(code == 0 and status == QProcess.ExitStatus.NormalExit))
        probe.errorOccurred.connect(lambda _e: self._probe_done(False) if probe.state() == QProcess.ProcessState.NotRunning else None)
        self._probe_timer.start()                                   # a probe that hangs is a probe that failed
        probe.setWorkingDirectory(str(Path(__file__).resolve().parents[1]))
        probe.start(program, arguments)

    def _probe_timed_out(self):
        if self._probe is not None: self._probe.kill()              # its finished signal then reports the failure

    def _probe_done(self, ok: bool):
        if self._probe is None: return
        self._probe_timer.stop()
        self._probe.deleteLater(); self._probe = None
        self._sound = bool(ok)
        waiting, self._waiting = self._waiting, []
        for action in waiting: action()

    def _ensure(self) -> bool:
        """Create the player (once). False if it cannot be, in which case the caller uses the system's player."""
        if self._player is not None: return True
        if not self._sound: return False
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
            self._player = QMediaPlayer(self)
            if _forced() != "silent":
                self._output = QAudioOutput(self); self._player.setAudioOutput(self._output)
        except Exception:               # no backend after all: fall back
            self._player = self._output = None; self._sound = False; return False
        self._player.playbackStateChanged.connect(lambda _s: self.changed.emit())
        self._player.positionChanged.connect(lambda _p: self.changed.emit())
        self._player.mediaStatusChanged.connect(self._media_status)
        return True

    def _fall_back(self, path: str):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).resolve())))
        if not self._told:
            self._told = True
            if _forced() not in ("external", "off", "system"):      # asking for the system's player is not a problem to report
                self.fell_back.emit(MISSING_PACKAGE if not self.package else NO_OUTPUT)

    # ---- what the rows draw
    def is_current(self, path: str) -> bool:
        return bool(path) and path == self.current and self._player is not None

    def playing(self, path: str) -> bool:
        return self.is_current(path) and getattr(self._player.playbackState(), "name", "") == "PlayingState"

    def position_ms(self, path: str) -> int:
        return int(self._player.position()) if self.is_current(path) else 0

    def duration_ms(self, path: str) -> int:
        return int(self._player.duration()) if self.is_current(path) else 0

    # ---- what the person does
    def toggle(self, path: str):
        """Play a clip, pause it if it is playing, or resume it if it was paused."""
        self._check_then(lambda: self._toggle(path))

    def _toggle(self, path: str):
        if not self._ensure(): self._fall_back(path); return
        if self.playing(path): self._player.pause(); return
        if not self.is_current(path): self._load(path)
        elif self._player.position() >= max(1, self._player.duration()) - 30: self._player.setPosition(0)    # played to the end: start again
        self._player.play()

    def seek(self, path: str, milliseconds: int):
        """Jump to a position in a clip (loading it, paused, if it is not the current one)."""
        if self._sound is None or not self._ensure(): return
        if not self.is_current(path): self._load(path); self._pending_ms = max(0, int(milliseconds)); return
        self._player.setPosition(max(0, int(milliseconds)))

    def stop(self):
        if self._player is not None:
            self._player.stop(); self.current = ""
            self._player.setSource(QUrl()); self.changed.emit()

    def _load(self, path: str):
        self._player.stop()
        self.current, self._pending_ms = path, None
        self._player.setSource(QUrl.fromLocalFile(str(Path(path).resolve())))

    def _media_status(self, status):
        if getattr(status, "name", "") == "LoadedMedia" and self._pending_ms is not None:
            self._player.setPosition(self._pending_ms); self._pending_ms = None
        self.changed.emit()
