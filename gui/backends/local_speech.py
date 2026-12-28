"""CPU speech engines running outside the GUI process. All audio travels through pipes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QTemporaryFile, Signal

from ..media import wav_info
from ..runtime import FROZEN, external_environment
from ..speech_text import split_for_speech


def piper_config(voice):
    """The standalone Piper reads one Unicode code point per eSpeak phoneme.

    Recent voices also list diphthongs as combined keys. The runtime emits
    their individual symbols, so keep those IDs and omit only redundant keys.
    """
    config = json.loads(Path(str(voice) + ".json").read_text(encoding="utf-8"))
    mapping = config.get("phoneme_id_map") if isinstance(config, dict) else None
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("The Piper voice has no phoneme ID map.")
    combined = [key for key in mapping if len(key) != 1]
    if not combined: return None
    for key in combined:
        if not key or not all(symbol in mapping for symbol in key):
            raise ValueError("This voice needs phonemes unsupported by the installed Piper runtime.")
        del mapping[key]
    # Never rewrite a downloaded or user-supplied voice. The temporary
    # configuration lives only for the duration of the child process.
    temp = QTemporaryFile()
    data = json.dumps(config, ensure_ascii=False).encode()
    if not temp.open() or temp.write(data) != len(data) or not temp.flush():
        raise OSError("Could not prepare the Piper voice configuration.")
    temp.close()
    return temp


class LocalSpeech(QObject):
    partial = Signal(str, str)
    audio = Signal(dict)
    finished = Signal(dict)
    failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.process = None
        self.streaming = False
        self._buffer = bytearray()

    def transcribe(self, library, model, wav, language=""):
        args = [] if FROZEN else ["-m", "gui"]
        args += ["--whisper-worker", str(library), str(model)]
        if isinstance(language, str) and language.isascii() and language.isalpha() and len(language) in (2, 3):
            args += ["--whisper-language", language]
        self._start(sys.executable, args, wav, 0)

    def start_stream(self, library, model, rate, channels):
        args = [] if FROZEN else ["-m", "gui"]
        args += ["--whisper-worker", str(library), str(model), "--live-pcm", str(rate), str(channels)]
        self._start(sys.executable, args, None, 0)

    def feed(self, chunk):
        if self.streaming and self.process.write(chunk) != len(chunk):
            self._fail("Could not send microphone audio to Moonshine.")

    def finish_stream(self):
        if self.streaming: self.process.closeWriteChannel()

    def speak(self, executable, voice, text):
        # Piper writes one complete RIFF stream per input line. Use a single
        # process for the message so the voice stays loaded between pieces.
        lines = [" ".join(s.splitlines()) for s in split_for_speech(text)]
        try: config = piper_config(voice)
        except (OSError, ValueError) as error:
            self._fail(f"Could not prepare the Piper voice. {error}")
            return
        args = ["-q", "-m", str(voice), "-f", "-"]
        if config: args += ["-c", config.fileName()]
        self._start(executable, args, ("\n".join(lines) + "\n").encode(), len(lines), config)

    def _start(self, program, args, data, parts, config=None):
        self.cancel()
        proc = self.process = QProcess(self)
        if config: config.setParent(proc)
        self._total, self._part = parts, 0
        if parts:
            env = QProcessEnvironment()
            for k, v in external_environment().items(): env.insert(k, v)
            proc.setProcessEnvironment(env)
            proc.setWorkingDirectory(str(Path(program).parent))
        elif not FROZEN:
            proc.setWorkingDirectory(str(Path(__file__).resolve().parents[2]))
        proc.readyReadStandardOutput.connect(self._read)
        proc.finished.connect(self._done)
        proc.errorOccurred.connect(self._error)
        self.streaming = data is None
        self._final = ""
        proc.start(str(program), args)
        if not self.streaming:
            proc.write(data)
            proc.closeWriteChannel()

    def _read(self):
        proc = self.sender()
        if proc is not self.process: return
        self._buffer.extend(bytes(proc.readAllStandardOutput()))
        if self.streaming:
            while b"\n" in self._buffer:
                line, _, self._buffer = self._buffer.partition(b"\n")
                try:
                    text, stable, final = json.loads(line)
                    if not isinstance(text, str) or not isinstance(stable, str): raise ValueError
                except (TypeError, ValueError):
                    self._fail("Moonshine returned an invalid transcript.")
                    return
                if final: self._final = text.strip()
                else: self.partial.emit(text, stable)
                if self.process is not proc: return
            return
        while self._total and len(self._buffer) >= 12:
            length = int.from_bytes(self._buffer[4:8], "little") + 8
            if self._buffer[:4] != b"RIFF" or not 44 <= length <= 64 << 20:
                self._fail("Piper returned invalid WAV data.")
                return
            if len(self._buffer) < length: break
            clip = bytes(self._buffer[:length])
            del self._buffer[:length]
            self._part += 1
            if self._part > self._total or not (wav_info(clip) or {}).get("seconds"):
                self._fail("Piper returned an invalid speech clip.")
                return
            self.audio.emit({"part": self._part, "total": self._total, "data": clip})
            if self.process is not proc: return

    def _done(self, code, status):
        proc = self.sender()
        if proc is not self.process: return
        self._read()
        if proc is not self.process: return
        if code or status == QProcess.ExitStatus.CrashExit:
            detail = bytes(proc.readAllStandardError()).decode("utf-8", "replace").strip().splitlines()
            self._fail(detail[-1][:240] if detail else "The speech runtime stopped. Check the selected model.")
            return
        result = {}
        if self._total:
            if self._part != self._total or self._buffer:
                self._fail("Piper did not finish the audio.")
                return
        else:
            result["text"] = self._final if self.streaming else self._buffer.decode("utf-8", "replace").strip()
            if not result["text"]:
                self._fail("No speech was recognized. Try recording again.")
                return
        self.cancel()
        self.finished.emit(result)

    def _error(self, error):
        if self.sender() is self.process and error == QProcess.ProcessError.FailedToStart:
            self._fail("Could not start the speech runtime. Reinstall it in More → Runtimes.")

    def _fail(self, error):
        self.cancel()
        self.failed.emit(error)

    def cancel(self):
        proc, self.process = self.process, None
        self.streaming = False
        self._buffer.clear()
        if proc is None: return
        if proc.state() == QProcess.ProcessState.NotRunning:
            proc.deleteLater()
        else:
            proc.finished.connect(proc.deleteLater)
            proc.kill()

    def close(self):
        self.cancel()
        for proc in self.findChildren(QProcess):
            if proc.state() != QProcess.ProcessState.NotRunning: proc.waitForFinished(2000)
