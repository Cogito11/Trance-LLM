"""Asynchronous Qt client for the persistent native JSON-lines engine."""
from __future__ import annotations

import codecs
import json
import os
from pathlib import Path
import signal
import time

from PySide6.QtCore import QObject, QProcess, Signal

from . import storage
from .runtime import ENGINE

MAX_EVENT_BYTES = 1024 * 1024  # Native stdout carries one small JSON object per line.


class EngineClient(QObject):
    load_progress = Signal(int, str)
    delta = Signal(str)
    prompt_progress = Signal(int, int, int)
    token_progress = Signal(int)
    started = Signal(dict)
    finished = Signal(dict)
    failed = Signal(str)
    state_changed = Signal(str)
    ready = Signal(str)
    loaded = Signal(dict)
    unloaded = Signal()                 # the engine lost its model without being asked to (it crashed or was stopped)

    def __init__(self, parent=None, binary: Path | None = None):
        super().__init__(parent)
        self.binary = binary or ENGINE
        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(storage.ROOT))
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.readyReadStandardError.connect(self._stderr)
        self.process.errorOccurred.connect(self._process_error)
        self.process.finished.connect(self._exited)
        self._buffer = b""
        self._errors = ""
        self._serial = 0
        self._id = None
        self._pending = None
        self._loaded = ""
        self._ready = False
        self._phase = "idle"
        self._cancelled = False
        self._decoder = None
        self._closed = False

    @property
    def busy(self):
        return self._pending is not None

    def generate(self, model: str, messages: list[dict], settings: dict):
        if self.busy:
            raise RuntimeError("The engine is already working")
        self._begin({"model": str(Path(model).resolve()), "messages": messages, **settings})

    def load(self, model: str):
        """Load a model without generating anything; `loaded` fires when it is ready, `failed` if it cannot be."""
        if self.busy:
            raise RuntimeError("The engine is already working")
        self._begin({"model": str(Path(model).resolve()), "load_only": True})

    def _begin(self, pending: dict):
        self._pending = pending
        self._cancelled = False
        self._closed = False
        self._errors = ""
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        if self.process.state() == QProcess.ProcessState.NotRunning:
            self._phase = "starting"
            self.state_changed.emit("Starting engine…")
            self._ready = False
            self._buffer = b""
            self.process.start(str(self.binary), ["engine"])
        elif self._ready:
            self._prepare()

    def _send(self, command, **fields):
        self._serial += 1
        self._id = self._serial
        request = {"id": self._id, "command": command, **fields}
        self.process.write((json.dumps(request, ensure_ascii=True) + "\n").encode())

    def _prepare(self):
        if not self._pending:
            return
        if self._loaded != self._pending["model"]:
            self._phase = "loading"
            self.state_changed.emit("Loading model…")
            self._send("load", model=self._pending["model"], load_progress=1)
        elif self._pending.get("load_only"):
            self._finish_load({"model": self._loaded})
        else:
            self._generate()

    def _finish_load(self, event):
        # Clear the request first: listeners of `loaded` check `busy` to decide whether the model can be ejected.
        self._pending = None
        self._phase = "idle"
        self.loaded.emit(event)

    def _generate(self):
        self._phase = "preparing"
        self.state_changed.emit("Preparing context…")
        fields = {k: v for k, v in self._pending.items() if k != "model"}
        self._first_token_seconds = None
        self._sent_at = time.monotonic()
        self._last_count_at = 0.0
        self._send("generate", prompt_progress=1, **fields)

    def _read(self):
        self._buffer += bytes(self.process.readAllStandardOutput())
        lines = self._buffer.split(b"\n")
        self._buffer = lines.pop()
        if len(self._buffer) > MAX_EVENT_BYTES or any(len(line) > MAX_EVENT_BYTES for line in lines):
            self._buffer = b""
            self._fail("Engine returned an oversized protocol message.")
            self.process.kill()
            return
        for line in lines:
            try:
                event = json.loads(line)
                if not isinstance(event, dict): raise ValueError("Expected an object")
            except (ValueError, RecursionError):
                self._fail("Engine returned an invalid protocol message. Rebuild the native binary.")
                self.process.kill()
                return
            kind = event.get("event")
            if kind == "ready":
                if event.get("protocol") != 1:
                    self._fail("Unsupported engine protocol")
                    self.process.kill()
                    return
                self._ready = True
                self.ready.emit(event.get("gpu", "GPU ready"))
                self._prepare()
                continue
            if event.get("id") != self._id:
                continue
            if kind == "loaded":
                self._loaded = event["model"]
                if self._pending and self._pending.get("load_only"):
                    self._finish_load(event)
                else:
                    self.loaded.emit(event)
                    self._generate()
            elif kind == "load_progress":
                percent = event.get("percent")
                if type(percent) is int and 0 <= percent <= 100:
                    self.load_progress.emit(percent, "Loading weights")
            elif kind == "generation_started":
                self._phase = "generating"
                self.started.emit(event)
            elif kind == "prompt_progress":
                self.prompt_progress.emit(event["processed"], event["total"], 0)
            elif kind == "delta":
                if self._first_token_seconds is None:
                    self._first_token_seconds = time.monotonic() - self._sent_at
                    self.state_changed.emit("Generating…")
                try:
                    text = self._decoder.decode(bytes.fromhex(event["bytes"]))
                except (ValueError, KeyError):
                    self._fail("Engine returned invalid streamed bytes")
                    self.process.kill()
                    return
                count = event.get("generated_tokens")
                if type(count) is int and 0 < count < 2**31 and time.monotonic() - self._last_count_at >= 0.1:
                    self.token_progress.emit(count)
                    self._last_count_at = time.monotonic()
                if text:
                    self.delta.emit(text)
            elif kind == "done":
                tail = self._decoder.decode(b"", final=True)
                if tail:
                    self.delta.emit(tail)
                self._pending = None
                self._phase = "idle"
                if self._first_token_seconds is not None:
                    event["first_token_seconds"] = self._first_token_seconds
                self.finished.emit(event)
            elif kind == "error":
                failed_loading = self._phase == "loading"
                self._fail(event.get("message", "Engine error"))
                if failed_loading:
                    # The engine drops its previous model before reading a new one, so after a failed load it
                    # may hold nothing. Restart it rather than guess what is on the GPU.
                    self.release()

    def _stderr(self):
        self._errors = (self._errors + bytes(self.process.readAllStandardError()).decode("utf-8", "replace"))[-8192:]

    def _process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._fail(f"Cannot start {self.binary.name}. Build the CUDA engine first.")

    def _exited(self, code, status):
        self._stderr()
        self._ready = False
        had_model, self._loaded = bool(self._loaded), ""
        self._buffer = b""
        if had_model and not self._closed:      # a deliberate release or close is not news; a crash or a cancel that kills the engine is
            self.unloaded.emit()
        if self._pending:
            if self._cancelled:
                self._pending = None
                self._phase = "idle"
                self.finished.emit({"reason": "cancelled", "generated_tokens": 0, "elapsed_seconds": 0})
            else:
                self._fail(self._errors.strip() or f"Engine exited with code {code}")

    def _fail(self, message):
        self._pending = None
        self._phase = "idle"
        self.failed.emit(message)

    def cancel(self):
        if not self.busy:
            return
        self._cancelled = True
        if self._phase == "generating" and hasattr(signal, "SIGUSR1"):
            try:
                os.kill(self.process.processId(), signal.SIGUSR1)
                self.state_changed.emit("Stopping response…")
                return
            except ProcessLookupError:
                pass
        self.process.kill()

    def release(self):
        """Release all GPU memory before a training run; callers must be idle."""
        if self.busy:
            raise RuntimeError("Stop generation before starting training")
        self._closed = True
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.kill()
            self.process.waitForFinished(3000)
        self._loaded = ""
        self._ready = False

    def close(self):
        self._closed = True
        self._pending = None
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.kill()
            self.process.waitForFinished(3000)
