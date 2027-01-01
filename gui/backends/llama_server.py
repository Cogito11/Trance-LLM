"""Chat with GGUF models through a managed local llama.cpp ``llama-server`` process.

Each instance runs one server, bound to 127.0.0.1 on a free port and protected by a
random per-launch API key. It stays loaded between messages for speed and is
stopped when another backend needs the GPU, before training, and on exit.
"""
from __future__ import annotations

from functools import partial
import http.client
import secrets
import socket
import threading
import time
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QThread, QTimer, Signal

import base64
import json

from .. import capabilities, media
from ..load_options import LoadOptions
from ..gguf import read_gguf_info
from ..runtime import external_environment
from ..speech_text import plain_speech_text, reading_chunks, split_for_speech, split_sentences
from .openai_stream import ChatStream, build_payload
from .speech import SpeechRequest, TranscriptionRequest, build_speech_payload

NO_RUNTIME = ("GGUF models need the llama.cpp runtime. Install it in More \u2192 Runtimes, "
              "or choose an existing llama-server there.")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _get_json(port: int, path: str, token: str):
    """GET a JSON document from the local server, or None if it is not there or not JSON (older servers lack some routes)."""
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        conn.request("GET", path, headers={"Authorization": f"Bearer {token}"})
        response = conn.getresponse()
        body = response.read(1 << 20)
        conn.close()
        return json.loads(body) if response.status == 200 else None
    except (OSError, http.client.HTTPException, ValueError):
        return None


def _count_prompt(port, token, model, prompt, settings):
    """Optional local template and tokenizer routes, with no generation or cache mutation."""
    def post(route, payload):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        try:
            conn.request("POST", route, json.dumps(payload).encode(),
                         {"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200: return {}
            value = json.loads(response.read(8 << 20))
            return value if isinstance(value, dict) else {}
        finally:
            conn.close()
    try:
        payload = build_payload(Path(model).name, prompt, settings)
        template = post("/apply-template", payload).get("prompt")
        if not isinstance(template, str): return None
        tokens = post("/tokenize", {"content": template, "parse_special": True, "add_special": True}).get("tokens")
        if isinstance(tokens, list) and tokens and all(type(t) is int for t in tokens): return len(tokens)
    except (OSError, http.client.HTTPException, ValueError, RecursionError):
        pass
    return None


def loading_progress(event):
    """Read a single llama-server /models/sse event. Each stage reports its own fraction."""
    if not isinstance(event, dict) or event.get("event") != "status_change": return None
    data = event.get("data")
    if not isinstance(data, dict): return None
    progress = data.get("progress")
    if not isinstance(progress, dict): return None
    stages, current, fraction = (progress.get(k) for k in ("stages", "current", "value"))
    if (not isinstance(stages, list) or not stages or not all(isinstance(s, str) for s in stages)
            or current not in stages or type(fraction) not in (float, int) or not 0 <= fraction <= 1):
        return None
    stage = stages.index(current)
    label = {"text_model": "Loading weights", "mmproj_model": "Loading projector",
             "spec_model": "Loading draft model"}.get(current, "Loading model")
    if len(stages) > 1: label += f" ({stage + 1}/{len(stages)})"
    # Stages count equally. The health endpoint alone confirms readiness.
    return int(100 * (stage + fraction) / len(stages)), label


class _HealthWaiter(QThread):
    progress = Signal(int, str)
    ready = Signal(object)          # what the model can do (see gui.capabilities)
    failed = Signal(str)

    def __init__(self, port: int, timeout: float, parent=None, *, token: str = "", projector: str = ""):
        super().__init__(parent)
        self.port, self.timeout, self.token, self.projector = port, timeout, token, projector
        self._cancel = threading.Event()

    def cancel(self):
        self._cancel.set()

    def _progress(self, deadline):
        """Older builds only expose health. Never let the optional stream block readiness."""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=0.65)
        try:
            conn.request("GET", "/models/sse", headers={"Authorization": f"Bearer {self.token}"})
            response = conn.getresponse()
            if response.status != 200 or "text/event-stream" not in response.getheader("Content-Type", ""):
                return False
            # Recheck health even if the stream only sends keep-alives.
            check_health = min(deadline, time.monotonic() + 2)
            while not self._cancel.is_set() and time.monotonic() < check_health:
                line = response.readline(65537)
                if not line or len(line) > 65536: break
                if not line.startswith(b"data:"): continue
                event = json.loads(line[5:])
                update = loading_progress(event)
                if update:
                    self.progress.emit(*update)
                    if update[0] == 100: break
                elif isinstance(event, dict) and event.get("event") == "status_change":
                    break
            return True
        except (ValueError, RecursionError):
            return False
        finally:
            conn.close()

    def run(self):
        stream = True
        deadline = time.monotonic() + self.timeout
        while not self._cancel.is_set() and time.monotonic() < deadline:
            try:
                conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=1.5)
                conn.request("GET", "/health")
                status = conn.getresponse().status
                conn.close()
                if status == 503 and stream:
                    stream = self._progress(deadline)
                if status == 200:
                    # Ask the server what the model can do while we are off the window's thread. A server that does not
                    # know these routes just gives a text-only model.
                    found = capabilities.from_server(_get_json(self.port, "/v1/models", self.token), _get_json(self.port, "/props", self.token), self.projector)
                    self.ready.emit(found); return
            except (OSError, http.client.HTTPException):
                pass   # not listening yet, or still loading (503)
            self._cancel.wait(0.25)
        if not self._cancel.is_set():
            self.failed.emit("The model took too long to load.")


class LlamaServerBackend(QObject):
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
    audio = Signal(dict)         # speech the model produced: {"data": WAV bytes, "content_type": str}

    def __init__(self, resolver, parent=None, *, context_cap: int = 8192, load_timeout: float = 900):
        super().__init__(parent)
        self._resolver = resolver            # () -> RuntimeInfo | None
        self.context_cap, self.load_timeout = context_cap, load_timeout
        self.cpu_only = False
        self.load_options: dict[str, LoadOptions] = {}
        self.contexts: dict[str, int] = {}   # the window each model should be started with (resolved path -> tokens); others get the cap
        self.projectors: dict[str, str] = {} # the multimodal projector file to start each model with (resolved path -> file), for models that see or speak
        self.process: QProcess | None = None
        self._port = 0
        self._token = ""
        self._model = ""
        self._pending: dict | None = None
        self._phase = "idle"
        self._cancelled = False
        self._stopping = False
        self._errors = ""
        self._stream: ChatStream | None = None
        self._waiter: _HealthWaiter | None = None
        self._runtime_label = ""
        self._context = 0
        self._caps = dict(capabilities.TEXT_ONLY)
        self._speech: SpeechRequest | None = None
        self._reply_parts: list[str] = []
        self._reply_info: dict = {}
        self._speech_plan_now: dict = {}
        self._speech_chunks: list[str] = []         # the text of an utterance, cut into pieces the model can say in one request
        self._speech_clips: list[bytes] = []        # the audio of the pieces said so far
        self._speech_elapsed = 0.0
        self._lock_voice = False                    # keeping one voice across the pieces of an utterance by feeding the first piece back in as a reference
        self._locked_reference: tuple[bytes, str] | None = None
        self._request_has_lock = False              # the request now running carries that reference
        self._no_reference_models: set[str] = set() # models that refused a reference: they are spoken to in the ordinary way

    @property
    def busy(self) -> bool:
        return self._pending is not None

    @property
    def running(self) -> bool:
        return self.process is not None and self.process.state() != QProcess.ProcessState.NotRunning

    # ---- public surface (mirrors EngineClient)
    def generate(self, model: str, messages: list[dict], settings: dict):
        if self.busy:
            raise RuntimeError("The engine is already working")
        model = str(Path(model).resolve())
        self._pending = {"model": model, "messages": messages, "settings": settings}
        self._cancelled, self._errors = False, ""
        if self.running and self._model == model and self._phase == "idle":
            self._request()
            return
        info = self._resolver()
        if info is None:
            QTimer.singleShot(0, self, lambda: self._fail(NO_RUNTIME)); return
        self._start_server(info, model)

    def load(self, model: str, *, force: bool = False):
        """Start the server on a model without generating anything; `loaded` fires when it is ready.
        `force` starts it again even when the model is already in memory, which is how a new context size takes effect."""
        if self.busy:
            raise RuntimeError("The engine is already working")
        model = str(Path(model).resolve())
        self._pending = {"model": model, "load_only": True}
        self._cancelled, self._errors = False, ""
        info = self._resolver()
        if info is None:
            QTimer.singleShot(0, self, lambda: self._fail(NO_RUNTIME)); return
        if self.running and self._model == model and self._phase == "idle" and not force:
            self._pending = None
            self.loaded.emit({"model": model, "parameters": 0, "context_length": self._context, "capabilities": self._caps})      # already in memory
        else:
            self._start_server(info, model)

    def transcribe(self, wav: bytes):
        """Transcribe on the already loaded speech server. Return text through finished."""
        if self.busy or not self.running or not self._model:
            raise RuntimeError("The dictation model is not ready.")
        self._pending = {"model": self._model}
        self._phase, self._cancelled = "transcribing", False
        request = TranscriptionRequest(f"http://127.0.0.1:{self._port}/v1/audio/transcriptions",
                                       {"model": Path(self._model).name, "wav": wav,
                                        "conversational": self._caps.get("audio_out", False)},
                                       {"Authorization": f"Bearer {self._token}"}, parent=self)
        request.done.connect(self._transcribed)
        request.failed.connect(self._transcription_failed)
        request.finished.connect(request.deleteLater)
        self._speech = request
        request.start()

    def _transcribed(self, result):
        self._speech = None
        self._finish(result)

    def _transcription_failed(self, message):
        self._speech = None
        self._fail(message)

    def cancel(self):
        if not self.busy: return
        self._cancelled = True
        if self._stream is not None and self._phase in ("preparing", "generating"):
            self.state_changed.emit("Stopping response\u2026")
            self._stream.cancel()
        elif self._speech is not None and self._phase in ("speaking", "transcribing"):
            self.state_changed.emit("Stopping\u2026")
            self._speech.cancel()
        else:                                   # still loading: abandon the server
            self._stop_process()
            self._finish({"reason": "cancelled", "generated_tokens": 0, "elapsed_seconds": 0})

    def cancel_loading(self):
        """From the window, keep the engine busy until the abandoned process has exited."""
        if not self.busy or self._phase != "loading" or not self.running:
            self.cancel()
            return
        self._cancelled = True
        self._retire_waiter()
        self.process.kill()

    def _retire_waiter(self):
        waiter, self._waiter = self._waiter, None
        if waiter is None: return
        # A worker can finish during cancellation or between the state check and connection.
        waiter.finished.connect(waiter.deleteLater)
        waiter.cancel()
        if waiter.isFinished(): waiter.deleteLater()

    def release(self, *, background=False):
        """Free GPU memory (before training or when another backend needs it); callers must be idle."""
        if self.busy:
            raise RuntimeError("Stop generation before starting training")
        self._stop_process(background=background)

    def close(self):
        self._clear_request()
        for worker in (self._stream, self._speech):
            if worker is not None: worker.cancel()
        self._stop_process()
        for worker in self.findChildren(QThread):
            if isinstance(worker, (ChatStream, SpeechRequest)): worker.wait(2000)
        self._stream = self._speech = None
        for proc in self.findChildren(QProcess):
            if proc.state() != QProcess.ProcessState.NotRunning:
                proc.kill()
                proc.waitForFinished(2500)
        for waiter in self.findChildren(_HealthWaiter):
            waiter.wait()

    # ---- server lifecycle
    def _context_for(self, model: str) -> int:
        try: native = read_gguf_info(Path(model))["context_length"]
        except ValueError: native = 0
        wanted = self.contexts.get(model) or self.context_cap
        return min(wanted, native) if native else wanted

    def _start_server(self, info, model: str):
        self._stop_process()
        try: self._port = free_port()
        except OSError as error:
            self._fail(f"Cannot start a local llama.cpp server. {error}")
            return
        self._token = secrets.token_hex(16)   # hex only: a key starting with '-' would be parsed as an option
        self._context = self._context_for(model)
        args = ["-m", model, "--host", "127.0.0.1", "--port", str(self._port), "--api-key", self._token,
                "-c", str(self._context), "-np", "1", "--no-webui",
                "--jinja"]       # the model's own chat template, which tool calls and the thinking switch need (newer builds default to it)
        args += self.load_options.get(model, LoadOptions()).arguments()
        if self.cpu_only: args += ["--device", "none", "--no-mmproj-offload"]
        projector = self.projectors.get(model, "")
        if projector and Path(projector).is_file(): args += ["--mmproj", projector]       # lets the model read pictures or speak
        else: projector = ""
        proc = QProcess(self)
        proc.setProgram(str(info.path)); proc.setArguments(args); proc.setWorkingDirectory(str(info.path.parent))
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        environment = QProcessEnvironment()
        for key, value in external_environment().items(): environment.insert(key, value)
        proc.setProcessEnvironment(environment)
        proc.readyReadStandardOutput.connect(self._collect)
        proc.errorOccurred.connect(self._process_error)
        proc.finished.connect(self._exited)
        self.process, self._stopping, self._phase = proc, False, "loading"
        self._runtime_label = "llama.cpp " + " \u00b7 ".join(p for p in (info.version, info.flavor) if p)
        self.state_changed.emit("Loading model\u2026")
        proc.start()
        self._waiter = _HealthWaiter(self._port, self.load_timeout, self, token=self._token, projector=projector)
        self._waiter.progress.connect(self._loading_progress)
        self._waiter.ready.connect(self._health_ready)
        self._waiter.failed.connect(self._load_failed)
        self._waiter.start()

    def _loading_progress(self, percent, stage):
        if self.sender() is self._waiter and self._phase == "loading" and not self._cancelled:
            self.load_progress.emit(percent, stage)

    def _health_ready(self, caps):
        if self.sender() is self._waiter and self.busy:
            self._server_ready(self._pending["model"], caps)

    def _server_ready(self, model: str, caps: dict | None = None):
        if not self.busy or self._phase != "loading": return
        load_only = bool(self._pending.get("load_only"))
        self._model, self._phase = model, "idle"
        self._caps = dict(caps or capabilities.TEXT_ONLY)
        if load_only: self._pending = None      # cleared first: listeners of `loaded` check `busy` to decide whether to allow eject
        self.loaded.emit({"model": model, "parameters": 0, "context_length": self._context, "capabilities": self._caps})
        self.ready.emit(self._runtime_label.strip())
        if not load_only: self._request()

    def prompt_counter(self, model):
        if self.running and self._model == model and not self.busy:
            return partial(_count_prompt, self._port, self._token, model)
        return None

    def _speech_plan(self) -> tuple[str, dict]:
        """("speak" | "reply" | "", the voice settings): speak the message itself (a speech-only model), write a reply and then
        speak it (a model that does both, with Voice reply on), or just write."""
        plan = (self._pending or {}).get("settings", {}).get("speech")
        if not isinstance(plan, dict) or plan.get("mode") not in ("speak", "reply"): return "", {}
        return plan["mode"], plan

    def _request(self):
        pending = self._pending
        if pending is None: return
        self._reply_parts, self._reply_info = [], {}
        mode, plan = self._speech_plan()
        if mode == "speak":                       # a text-to-speech model: the last message is what it should say
            last = next((m for m in reversed(pending["messages"]) if m.get("role") == "user"), {})
            content = last.get("content")
            text = content if isinstance(content, str) else " ".join(part.get("text", "") for part in content or [] if isinstance(part, dict))
            self.started.emit({}); self._speak(text.strip(), plan); return
        self._phase = "preparing"
        self.state_changed.emit("Preparing context\u2026")
        payload = build_payload(Path(pending["model"]).name, pending["messages"], pending["settings"])
        payload["return_progress"] = True
        payload["timings_per_token"] = True
        stream = ChatStream(f"http://127.0.0.1:{self._port}/v1/chat/completions", payload,
                            {"Authorization": f"Bearer {self._token}"}, parent=self)
        stream.prompt_progress.connect(self.prompt_progress)
        stream.token_progress.connect(self.token_progress)
        stream.started_stream.connect(self._stream_started)
        stream.delta.connect(self.delta)
        if mode == "reply": stream.delta.connect(self._remember_delta)
        stream.thinking.connect(self.thinking)
        stream.calling.connect(self._stream_calling)
        stream.tool_delta.connect(self._tool_delta)
        stream.done.connect(self._stream_done)
        stream.failed.connect(self._stream_failed)
        stream.finished.connect(stream.deleteLater)
        self._stream = stream
        stream.start()

    def _stream_started(self):
        self._phase = "generating"
        self.state_changed.emit("Generating\u2026")
        self.started.emit({})

    def _tool_delta(self, index, name, fragment):
        if self.sender() is self._stream and self._pending is not None:
            self.tool_delta.emit(index, name, fragment)

    def _stream_calling(self, name: str):
        self.state_changed.emit(f"Preparing a tool call: {name[:40]}\u2026")

    def _remember_delta(self, text: str):
        self._reply_parts.append(text)

    def _stream_done(self, info: dict):
        self._stream = None
        if self._pending is None: return
        info = {**info, "context_length": self._context}
        # Stop may have arrived after the worker queued its final event but
        # before the UI handled it. Never dispatch tools from a stopped turn.
        if self._cancelled:
            info.pop("tool_calls", None)
            info["reason"] = "cancelled"
        mode, plan = self._speech_plan()
        reply = "".join(self._reply_parts)
        if mode == "reply" and info.get("reason") != "cancelled" and not info.get("tool_calls") and reply.strip():
            self._reply_info = info                # the text is written; now it is spoken, and the reply finishes when the audio is ready
            self._speak(reply, plan, written=True)
        else:
            self._finish(info)

    # ---- speech
    def _speak(self, text: str, plan: dict, *, written: bool = False):
        """Say ``text``. A model's written reply (``written``) is first made plain, because Markdown marks are noise when
        spoken; text typed for a speech model is said as typed. Long text goes out in pieces, because a speech model stops
        after a fixed number of audio frames. Only saved chat audio needs to be joined into a single file."""
        prepared = plain_speech_text(text, assistant=True) if written else text.strip()
        # A model with no predefined voices and no reference clip invents a voice for every request, and may change it from one
        # sentence to the next. For such a model each sentence is its own request and the first one's audio is the voice for the
        # rest (see _speak_next). A model that turns out to refuse references is remembered and spoken to in the ordinary way.
        model = self._pending["model"]
        self._lock_voice = not plan.get("speaker_ref_b64") and not plan.get("voice") and not self._caps.get("voices") and model not in self._no_reference_models
        self._locked_reference, self._request_has_lock = None, False
        if plan.get("read_aloud"):
            chunks = reading_chunks(prepared, piper=False)
        else:
            chunks = split_sentences(prepared) if self._lock_voice else split_for_speech(prepared)
        self._speech_index = 0
        self._speech_plan_now, self._speech_chunks, self._speech_clips, self._speech_elapsed = plan, chunks, [], 0.0
        if not chunks:
            self._speech_failed("There is nothing to say: the message has no text."); return
        self._phase = "speaking"
        self._speak_next()

    def _speak_next(self):
        index, total = self._speech_index, len(self._speech_chunks)
        label = "Processing, please wait…" if self._speech_plan_now.get("read_aloud") else "Speaking…"
        self.state_changed.emit(label if total == 1 else f"{label} ({index + 1} of {total})")
        plan, self._request_has_lock = self._speech_plan_now, False
        if self._lock_voice and self._locked_reference is not None and index >= 1:
            clip, said = self._locked_reference
            plan = {**plan, "speaker_ref_b64": base64.b64encode(clip).decode("ascii"), "speaker_ref_text": said}
            self._request_has_lock = True
        payload = build_speech_payload(Path(self._pending["model"]).name, self._speech_chunks[index], plan)
        request = SpeechRequest(f"http://127.0.0.1:{self._port}/v1/audio/speech", payload, {"Authorization": f"Bearer {self._token}"}, parent=self)
        request.done.connect(self._speech_done)
        request.failed.connect(self._speech_failed)
        request.finished.connect(request.deleteLater)
        self._speech = request
        request.start()

    def _speech_done(self, result: dict):
        self._speech = None
        if self._pending is None: return
        info = dict(self._reply_info)
        if self._cancelled or result.get("cancelled"):
            self._finish({**info, "reason": "cancelled", "generated_tokens": info.get("generated_tokens", 0), "elapsed_seconds": info.get("elapsed_seconds", 0)}); return
        reading = self._speech_plan_now.get("read_aloud")
        if reading and not (media.wav_info(result["data"]) or {}).get("seconds"):
            self._speech_failed("The model returned empty or unreadable audio.")
            return
        self._speech_index += 1
        self._speech_elapsed += result.get("elapsed_seconds", 0)
        total = len(self._speech_chunks)
        if self._lock_voice and self._speech_index == 1 and total > 1:
            self._locked_reference = (result["data"], self._speech_chunks[0])           # the voice the model made up for the first sentence
        if reading:
            self.audio.emit({**result, "part": self._speech_index, "total": total})
            if self._pending is None: return  # playback can fail and cancel synchronously
        else:
            self._speech_clips.append(result["data"])
        if self._speech_index < total:
            self._speak_next(); return
        if not reading:
            try: audio = media.join_wavs(self._speech_clips)
            except ValueError as error:
                self._speech_failed(str(error)); return
            self.audio.emit({"data": audio, "content_type": result.get("content_type", "audio/wav")})
        self._finish({"reason": "stop", "generated_tokens": 0, "elapsed_seconds": 0, **info, "speech_seconds": self._speech_elapsed})

    def _speech_failed(self, message: str):
        self._speech = None
        if self._pending is None: return
        if self._cancelled:
            self._finish({"reason": "cancelled"}); return
        if self._request_has_lock:
            # This model would not take the reference. Remember that, drop it, and say the same piece again without one.
            self._no_reference_models.add(self._pending["model"])
            self._lock_voice, self._locked_reference, self._request_has_lock = False, None, False
            self._speak_next(); return
        if not self.running: message = self._server_message("The llama.cpp server stopped unexpectedly.")
        if self._reply_info:                       # the reply was written; only its voice is missing, so the text is kept
            self._finish({**self._reply_info, "speech_error": message})
        else:
            self._fail(message)

    def _stream_failed(self, message: str):
        self._stream = None
        if self._pending is None: return
        if not self.running:
            message = self._server_message("The llama.cpp server stopped unexpectedly.")
        self._fail(message)

    def _clear_request(self):
        # Do not keep the last prompt, voice reference or generated audio alive between turns.
        self._pending, self._phase = None, "idle"
        self._reply_parts.clear()
        self._reply_info = {}
        self._speech_plan_now = {}
        self._speech_clips.clear()
        self._speech_chunks.clear()
        self._locked_reference = None

    def _finish(self, info: dict):
        if self._pending is None: return
        self._clear_request()
        self.finished.emit(info)

    def _fail(self, message: str):
        was_busy = self._pending is not None
        self._clear_request()
        if was_busy: self.failed.emit(message)

    # ---- process events
    def _collect(self):
        if self.process is not None:
            text = bytes(self.process.readAllStandardOutput()).decode("utf-8", "replace")
            self._errors = (self._errors + text)[-12000:]

    def gpu_memory_failure(self, message: str) -> bool:
        """An allocation error can precede an uninformative final server traceback."""
        self._collect()
        log = (message + "\n" + self._errors).lower()
        return any(marker in log for marker in (
            "out of memory", "cudaerrormemoryallocation", "failed to allocate cuda",
            "failed to allocate vulkan", "vk_error_out_of_device_memory", "outofdevicememory",
            "failed to allocate metal", "hiperroroutofmemory",
        ))

    def _server_message(self, prefix: str) -> str:
        self._collect()
        if "unknown model architecture: 'whisper'" in self._errors.lower():
            return capabilities.WHISPER_NOTICE
        lines = [l.strip() for l in self._errors.splitlines() if l.strip()]
        important = [l for l in lines if "error" in l.lower() or "failed" in l.lower() or "unknown" in l.lower()]
        detail = " ".join((important or lines)[-2:])
        return f"{prefix} {detail}".strip()

    def _process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._fail(f"Cannot start the llama.cpp server at {self.process.program()}.")

    def _exited(self, code, status):
        if self._stopping: return
        had_model, self._model = bool(self._model), ""
        if had_model: self.unloaded.emit()      # the server died on its own; the model is gone
        self._retire_waiter()
        if self.busy and self._phase == "loading":
            if self._cancelled:
                self._finish({"reason": "cancelled", "generated_tokens": 0, "elapsed_seconds": 0})
            else:
                self._fail(self._server_message(f"llama-server could not load this model (exit {code})."))

    def _load_failed(self, message: str):
        if self.sender() is self._waiter and self.busy and self._phase == "loading":
            self._stop_process(); self._fail(message)

    def _stop_process(self, *, background=False):
        self._retire_waiter()
        proc, self.process, self._model = self.process, None, ""
        if proc is not None and proc.state() != QProcess.ProcessState.NotRunning:
            if background:
                # An idle speech server can take seconds to unload. Its exit must not affect a new server.
                proc.readyReadStandardOutput.disconnect(self._collect)
                proc.errorOccurred.disconnect(self._process_error)
                proc.finished.disconnect(self._exited)
                proc.finished.connect(proc.deleteLater)
                proc.kill()
                return
            self._stopping = True
            proc.terminate()
            if not proc.waitForFinished(2500):
                proc.kill(); proc.waitForFinished(2500)
        if proc is not None:
            proc.deleteLater()
