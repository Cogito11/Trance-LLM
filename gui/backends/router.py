"""Pick the right backend for a model and present them to the window as one engine."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Signal, QProcess, QTimer

from .. import capabilities
from ..engine import EngineClient
from .llama_server import LlamaServerBackend

_SIGNALS = ("load_progress", "prompt_progress", "token_progress", "delta", "thinking", "tool_delta", "started", "finished", "failed", "state_changed", "ready", "loaded", "audio")
GGUF_ONLY_SETTINGS = ("thinking", "thinking_level", "speech", "tools", "tool_choice", "response_format")


def backend_kind(model: str) -> str:
    """"gguf" for llama.cpp models, "trance" for the native engine's checkpoints."""
    return "gguf" if str(model).lower().endswith(".gguf") else "trance"


class BackendRouter(QObject):
    load_progress = Signal(int, str)
    prompt_progress = Signal(int, int, int)
    token_progress = Signal(int)
    delta = Signal(str)
    thinking = Signal(str)
    tool_delta = Signal(int, str, str)
    started = Signal(dict)
    finished = Signal(dict)
    failed = Signal(str)
    state_changed = Signal(str)
    ready = Signal(str)
    loaded = Signal(dict)
    unloaded = Signal()
    audio = Signal(dict)

    def __init__(self, parent=None, *, binary: Path | None = None, resolver=lambda: None):
        super().__init__(parent)
        self.trance = EngineClient(self, binary=binary)
        self.llama = LlamaServerBackend(resolver, self)
        self._active = self.trance
        self._handoff = None
        self.loaded_model = ""          # path of the model currently held in memory, or ""
        self.capabilities = dict(capabilities.TEXT_ONLY)      # what the loaded model can do (see gui.capabilities)
        self._loaded_backend = None
        for backend in (self.trance, self.llama):
            backend.loaded.connect(self._note_loaded)   # connected first, so listeners of `loaded` already see loaded_model
            for name in _SIGNALS:
                if hasattr(backend, name):               # the native engine has no thinking channel
                    getattr(backend, name).connect(getattr(self, name))
        self.llama.unloaded.connect(lambda: self._clear_loaded(self.llama))
        self.trance.unloaded.connect(lambda: self._clear_loaded(self.trance))

    def _note_loaded(self, info: dict):
        self.loaded_model = info["model"]
        self.capabilities = dict(info.get("capabilities") or capabilities.TEXT_ONLY)
        self._loaded_backend = self.llama if backend_kind(info["model"]) == "gguf" else self.trance

    def _clear_loaded(self, backend=None):
        if self.loaded_model and (backend is None or backend is self._loaded_backend):
            self.loaded_model, self._loaded_backend = "", None
            self.capabilities = dict(capabilities.TEXT_ONLY)
            self.unloaded.emit()

    @property
    def backends(self):
        return (self.trance, self.llama)

    @property
    def busy(self) -> bool:
        return self._handoff is not None or any(b.busy for b in self.backends)

    def _release_then(self, backend, continuation):
        """Let Qt deliver process exit before another engine can claim GPU memory."""
        proc = backend.process
        if proc is None or proc.state() == QProcess.ProcessState.NotRunning:
            backend.release()
            continuation()
            return
        self._handoff = continuation
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.timeout.connect(proc.kill)

        def stopped(*_):
            proc.finished.disconnect(stopped)
            timer.stop()
            timer.deleteLater()
            resume, self._handoff = self._handoff, None
            if resume is not None:
                try:
                    backend.release()
                    resume()
                except (OSError, RuntimeError) as exc:
                    self.failed.emit(str(exc))

        proc.finished.connect(stopped)
        if backend is self.trance:
            proc.kill()
        else:
            timer.start(2500)
            proc.terminate()

    def _claim(self, model, start, *, force=False):
        if self.busy:
            raise RuntimeError("The engine is already working")
        chosen = self.llama if backend_kind(model) == "gguf" else self.trance
        other = self.trance if chosen is self.llama else self.llama
        replacing = force or self.loaded_model != str(Path(model).resolve())
        if replacing or self._loaded_backend is other:
            self._clear_loaded()
        self._active = chosen

        def ready():
            # Native loads reuse the process. llama.cpp uses a new process per model.
            if chosen is self.llama and chosen.running and replacing:
                self._release_then(chosen, lambda: start(chosen))
            else:
                start(chosen)

        self._release_then(other, ready)

    def load(self, model: str, *, force: bool = False):
        def start(chosen):
            if chosen is self.llama:
                chosen.load(model, force=force)
            else:
                chosen.load(model)
        self._claim(model, start, force=force)

    def generate(self, model: str, messages: list[dict], settings: dict):
        def start(chosen):
            options = settings
            if chosen is self.trance:
                options = {k: v for k, v in settings.items() if k not in GGUF_ONLY_SETTINGS}
            chosen.generate(model, messages, options)
        self._claim(model, start)

    def cancel(self):
        if self._handoff is not None:
            self._handoff = lambda: self.finished.emit({"reason": "cancelled", "generated_tokens": 0, "elapsed_seconds": 0})
        elif self._active is self.llama:
            self.llama.cancel_loading()
        else:
            self._active.cancel()

    def release(self, after=None):
        """GUI callers provide a continuation. Synchronous callers require all processes gone on return."""
        if self.busy:
            raise RuntimeError("Stop generation before starting training")
        self._clear_loaded()
        if after is None:
            for backend in self.backends:
                backend.release()
        else:
            self._release_then(self.trance, lambda: self._release_then(self.llama, after))

    def close(self):
        self._handoff = None
        for backend in self.backends:
            backend.close()
