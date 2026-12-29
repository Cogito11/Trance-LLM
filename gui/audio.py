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

from PySide6.QtCore import QBuffer, QIODevice, QObject, QProcess, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices

PROBE_FLAG = "--audio-probe"
PROBE_TIMEOUT_MS = 10_000
MISSING_PACKAGE = "In-app playback needs the PySide6-Addons package, which is not installed here"
NO_OUTPUT = "Qt could not find a sound output on this computer"


def probe_main(*, microphone=False) -> int:
    """Exit with status 0 if Qt Multimedia detects the requested kind of device.

    It needs no display (the offscreen platform is used). If Qt Multimedia crashes here, only this short-lived process is lost.
    """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtMultimedia import QMediaDevices
    app = QGuiApplication(["audio-probe"])
    count = len(QMediaDevices.audioInputs() if microphone else QMediaDevices.audioOutputs())
    del app
    return 0 if count else 3


def probe_command() -> tuple[str, list[str]]:
    """The program and arguments that run the probe: this program again, from source or from the packaged app."""
    from .runtime import FROZEN, supervisor_program
    if FROZEN: return supervisor_program(), [PROBE_FLAG]
    return sys.executable, ["-m", "gui", PROBE_FLAG]


def _forced() -> str:
    return os.environ.get("TRANCE_AUDIO", "").strip().lower()


class DeviceProbe(QProcess):
    """Keep Qt audio enumeration isolated on Linux, including on input-only systems."""
    checked = Signal(bool)

    def __init__(self, parent, *, microphone=False):
        super().__init__(parent)
        program, arguments = probe_command()
        self.setProgram(program)
        self.setArguments(arguments + (["--microphone"] if microphone else []))
        self.setWorkingDirectory(str(Path(__file__).resolve().parents[1]))
        self.finished.connect(lambda code, status: self.checked.emit(code == 0 and status == QProcess.ExitStatus.NormalExit))
        self.errorOccurred.connect(self._error)
        QTimer.singleShot(PROBE_TIMEOUT_MS, self, self.kill)

    def _error(self, error):
        if error == QProcess.ProcessError.FailedToStart: self.checked.emit(False)


class AudioPlayback(QObject):
    """One player for the whole window: starting a clip stops the one that was playing."""
    reading_ended = Signal(str)       # empty on normal completion or interruption
    reading_progress = Signal()      # excludes position resets when Qt releases the buffer
    clip_requested = Signal()
    changed = Signal()                  # the state or the position changed: the clip rows repaint
    fell_back = Signal(str)             # in-app playback is not possible, and why: the clip went to the system's player instead

    def __init__(self, parent=None):
        super().__init__(parent)
        self._player = self._output = None
        self._probe: QProcess | None = None
        self._reading = None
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
        self._probe = DeviceProbe(self)
        self._probe.checked.connect(self._probe_done)
        self._probe.start()

    def _probe_done(self, ok: bool):
        if self._probe is None: return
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
        self._player.positionChanged.connect(self._position_changed)
        self._player.mediaStatusChanged.connect(self._media_status)
        self._player.errorOccurred.connect(self._player_error)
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
    def read_aloud(self, wav: bytes, *, offset=0, paused=False):
        """Play a transient reading without writing it to the chat or to a temporary file."""
        # A seek across parts replaces the buffer without advancing the reading queue.
        self._end_reading(notify=False)
        self.stop()
        self._reading_paused = paused
        self._pending_ms = offset or None
        self._reading = QBuffer(self)
        self._reading.setData(wav)
        self._reading.open(QIODevice.OpenModeFlag.ReadOnly)
        self._check_then(self._play_reading)

    def preview_state(self):
        if self._reading is None or self._player is None: return False, 0.0
        paused = self._player.playbackState().name == "PausedState"
        return paused, self._player.position() / max(1, self._player.duration())

    def toggle_preview(self):
        if self._reading is None: return
        self._reading_paused = not self._reading_paused
        if self._player is not None:
            if self._reading_paused: self._player.pause()
            else: self._player.play()

    def reading_position(self):
        if self._reading is None: return 0
        if self._pending_ms is not None: return self._pending_ms
        return self._player.position() if self._player is not None else 0

    def seek_reading(self, offset):
        if self._reading is None: return
        if self._player is None or not self._player.isSeekable():
            self._pending_ms = offset
        else:
            self._player.setPosition(offset)

    def _play_reading(self):
        if self._reading is None: return
        if not self._ensure():
            self._end_reading(MISSING_PACKAGE if not self.package else NO_OUTPUT)
            return
        self._player.setSourceDevice(self._reading, QUrl("reading.wav"))
        if self._reading_paused: self._player.pause()
        else: self._player.play()

    def _player_error(self, error, message):
        if self._reading is not None: self._end_reading(message or "Could not play the spoken message.")

    def _end_reading(self, error="", *, notify=True):
        buffer, self._reading = self._reading, None
        if buffer is None: return
        self._pending_ms = None
        self._waiting.clear()
        if self._player is not None:
            self._player.stop()
            self._player.setSource(QUrl())
        buffer.deleteLater()
        if notify: self.reading_ended.emit(error)

    def toggle(self, path: str):
        """Play a clip, pause it if it is playing, or resume it if it was paused."""
        self.clip_requested.emit()
        self._end_reading()
        self._check_then(lambda: self._toggle(path))

    def _toggle(self, path: str):
        if not self._ensure(): self._fall_back(path); return
        if self.playing(path): self._player.pause(); return
        if not self.is_current(path): self._load(path)
        elif self._player.position() >= max(1, self._player.duration()) - 30: self._player.setPosition(0)    # played to the end: start again
        self._player.play()

    def seek(self, path: str, milliseconds: int):
        """Jump to a position in a clip (loading it, paused, if it is not the current one)."""
        self.clip_requested.emit()
        if self._sound is None or not self._ensure(): return
        if not self.is_current(path): self._load(path); self._pending_ms = max(0, int(milliseconds)); return
        self._player.setPosition(max(0, int(milliseconds)))

    def stop(self):
        self._waiting.clear()
        self._pending_ms = None
        self._end_reading()
        if self._player is not None:
            self._player.stop(); self.current = ""
            self._player.setSource(QUrl()); self.changed.emit()

    def _load(self, path: str):
        self._end_reading()
        self._player.stop()
        self.current, self._pending_ms = path, None
        self._player.setSource(QUrl.fromLocalFile(str(Path(path).resolve())))

    def _position_changed(self, position):
        # Without an output device Qt's silent clock stops at duration without sending EndOfMedia.
        if self._reading is not None and self._output is None and 0 < self._player.duration() <= position:
            self._end_reading()
        elif self._reading is not None:
            self.reading_progress.emit()
        self.changed.emit()

    def _media_status(self, status):
        if getattr(status, "name", "") == "EndOfMedia": self._end_reading()
        if getattr(status, "name", "") == "LoadedMedia" and self._pending_ms is not None:
            self._player.setPosition(self._pending_ms); self._pending_ms = None
        self.changed.emit()
