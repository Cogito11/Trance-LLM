"""On-demand speech for the chat window, independent of chat generation and history."""
from __future__ import annotations

from collections import deque
from pathlib import Path

from PySide6.QtCore import QObject, QTimer
from PySide6.QtGui import QTextCursor

from . import capabilities
from .backends.llama_server import LlamaServerBackend, NO_RUNTIME
from .backends.local_speech import LocalSpeech
from .speech_packages import engine_for, model_key
from .load_options import LoadOptions
from .media import clock
from .microphone import MAX_SECONDS, Microphone
from .speech_text import plain_speech_text


class SpeechController(QObject):
    """Share one speech server between dictation and reading. Only one can own the audio devices at a time."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        window.speech_packages.starter_ready.connect(self._use_starter)
        self.backend = LlamaServerBackend(lambda: window.runtimes.resolve(), self)
        self._reported = {}
        window.engine.loaded.connect(self._remember_capabilities)
        self.backend.loaded.connect(self._remember_capabilities)
        self.backend.loaded.connect(self._loaded)
        self.backend.failed.connect(self._failed)
        self.backend.finished.connect(self._finished)
        self.backend.audio.connect(self._play)
        self.backend.state_changed.connect(self._progress)
        self.local = LocalSpeech(self)
        self.local.audio.connect(self._play)
        self.local.partial.connect(window.composer.update_dictation)
        self.local.finished.connect(self._finished)
        self.local.failed.connect(self._failed)
        self._program = None
        self.idle = QTimer(self)
        self.idle.setSingleShot(True)
        self.idle.setInterval(120_000)
        self.idle.timeout.connect(self._unload)
        self.mic = Microphone(self)
        self.mic.stream_started.connect(self._start_live)
        self.mic.chunk.connect(self.local.feed)
        self.mic.started.connect(self._recording)
        self.mic.elapsed.connect(self._recording_time)
        self.mic.level.connect(self._input_level)
        self.mic.failed.connect(self._failed)
        self.mic.recorded.connect(self._recorded)
        window.audio.reading_ended.connect(self._ended)
        window.audio.clip_requested.connect(self._interrupt_reading)
        self._clips = deque()
        self._next_clip = QTimer(self)
        self._next_clip.setSingleShot(True)
        self._next_clip.timeout.connect(self._play_next)
        self._generation_status = ""
        window.mic_button.clicked.connect(self.dictate)
        window.memo_finish.clicked.connect(lambda: self.mic.finish())
        self._preview = -1
        window.attachment_strip.preview.connect(self.preview_memo)
        window.audio.changed.connect(self._preview_changed)
        window.speech_cancel.clicked.connect(self.cancel)
        self.model = ""
        self._phase = ""
        self._reading = None
        self._input = None
        self.refresh()

    @property
    def dictating(self):
        return self._phase in ("opening", "recording", "transcribing")

    @property
    def recording_memo(self):
        return self._phase in ("memo_opening", "memo_recording")

    @staticmethod
    def _signature(info):
        """A refreshed or replaced model/projector invalidates the server's earlier answer."""
        files = [info["path"]]
        if info.get("projector"): files.append(info["projector"])
        try: return tuple((path, Path(path).stat().st_mtime_ns) for path in files)
        except OSError: return None

    def _remember_capabilities(self, result):
        caps = result.get("capabilities")
        if not isinstance(caps, dict): return
        path = result["model"]
        info = next((m for m in self.window.models if m["path"] == path and m.get("kind") == "gguf"), None)
        if not info: return
        entry = self._signature(info), dict(caps)
        if self._reported.get(path) != entry:
            self._reported[path] = entry
            self.window._refresh_speech_card()

    def runtime_changed(self):
        self.release()
        self._reported.clear()
        self.window._refresh_speech_card()

    def abilities(self, info):
        known = self._reported.get(info["path"])
        if known and known[0] and known[0] == self._signature(info): return known[1]
        return self.window._abilities_of(info)

    def _use_starter(self, model):
        """Prepare new homes without enabling speech or replacing a previous choice."""
        w = self.window
        feature = "read_aloud" if model.engine == "piper" else "dictation"
        engine_key = feature + "_engine"
        if w.preferences.get(feature) or engine_key in w.preferences or w.preferences.get(feature + "_model"):
            return
        path = w.speech_packages.folder(model) / model.files[0].name
        w.preferences[engine_key] = model.engine
        w.preferences[model_key(feature, model.engine)] = str(path.resolve())
        w._save_preferences()
        w._refresh_speech_card()

    def configure(self, key, value):
        self.release()
        self.window.preferences[key] = value
        if key.endswith("_engine"): self.window._refresh_speech_card()
        self.refresh()
        self.window._save_preferences()

    def refresh(self):
        w = self.window
        w.mic_button.setVisible(w.preferences.get("dictation") is True)
        w.mic_button.setEnabled(not w.training_active and not self.recording_memo)
        w.mic_button.set_kind("stop" if self.dictating else "microphone")
        tip = {"opening": "Cancel dictation", "recording": "Finish and transcribe", "transcribing": "Cancel transcription"}.get(self._phase, "Start dictation")
        w.mic_button.setToolTip(tip)
        w.mic_button.setAccessibleName(tip)
        w.transcript.set_read_aloud(w.preferences.get("read_aloud") is True, self._reading)
        previewing = self._phase == "memo_preview"
        if previewing: self._preview_changed()
        else: w.attachment_strip.set_preview(-1, enabled=not (self.dictating or self.recording_memo))
        w.memo_finish.setVisible(self._phase == "memo_recording")
        w.speech_status.setVisible(bool(self._phase) and not previewing)
        w.speech_cancel.setVisible(bool(self._phase) and not previewing)
        cancel = "Discard voice memo" if self.recording_memo else "Cancel speech"
        w.speech_cancel.setAccessibleName(cancel)
        w.speech_cancel.setToolTip(cancel)

    def _input_level(self, level):
        if self._phase == "recording":
            self.window.mic_button.set_level(level)

    def _set_phase(self, phase, text=""):
        if phase != "recording": self.window.mic_button.set_level(0.)
        self._phase = phase
        self.window.speech_status.setText(text)
        self.refresh()

    def _progress(self, text):
        if self._reading is not None:
            if text == "Loading model…": return
            self._generation_status = text
            if self._phase == "reading": self.window.speech_status.setText(text)

    def _prepare(self, key):
        w = self.window
        if w.preferences.get(key) is not True: return False
        if w.training_active:
            w.statusBar().showMessage("Speech is unavailable during training.")
            return False
        if self._phase: self.cancel()
        if self.backend.busy:
            w.statusBar().showMessage("Please wait for the previous speech request to stop.", 3000)
            return False
        engine = engine_for(w.preferences, key)
        path = w.preferences.get(model_key(key, engine))
        self._program = None
        if engine != "llama":
            binary = w.speech_packages.binary(engine)
            if not binary:
                w.statusBar().showMessage(f"Install {engine.title()} in More → Runtimes → Speech.")
                return False
            if not isinstance(path, str) or path not in w.speech_packages.models(engine, w.models) or not Path(path).is_file():
                w.statusBar().showMessage(f"Choose a downloaded {engine.title()} model in Runtimes → Speech.")
                return False
            self._unload()
            w.audio.stop()
            self._program, self.model = binary, path
            return True
        info = next((m for m in w.models if m.get("kind") == "gguf" and m["path"] == path), None)
        if not info or not Path(path).is_file():
            name = "dictation" if key == "dictation" else "read aloud"
            w.statusBar().showMessage(f"Choose a downloaded {name} model in Runtimes → Speech.")
            return False
        if not capabilities.supports_speech(self.abilities(info), key):
            w.statusBar().showMessage(capabilities.DICTATION_NOTICES[info["architecture"]] if info.get("architecture") in capabilities.DICTATION_ENGINES
                                      else "Choose a compatible model in Runtimes → Speech.")
            return False
        if w.runtimes.resolve() is None:
            w.statusBar().showMessage(NO_RUNTIME)
            return False
        self.idle.stop()
        w.audio.stop()
        if self.model and self.model != path: self._unload()
        self.model = path
        # Reuse a warm CPU fallback until idle unload. The next cold load tries the GPU again.
        if not self.backend.running:
            self._set_device(cpu_only=w.preferences.get("speech_gpu", True) is not True)
        self.backend.projectors[path] = info.get("projector", "")
        return True

    def _set_device(self, *, cpu_only):
        self.backend.cpu_only = cpu_only
        self.backend.load_options[self.model] = LoadOptions(gpu_layers=0, kv_offload=False) if cpu_only else LoadOptions()

    def dictate(self):
        if self.recording_memo: return
        if self._phase == "recording":
            self.mic.finish()
        elif self.dictating:
            self.cancel()
        elif self._prepare("dictation"):
            self._set_phase("opening", "Opening microphone…")
            if engine_for(self.window.preferences, "dictation") == "moonshine":
                self.window.composer.begin_dictation()
                self.mic.start(streaming=True)
            else:
                self.mic.start()

    def _start_live(self, rate, channels):
        if self._phase == "opening" and self.window.composer.live_dictation:
            self.local.start_stream(self._program, self.model, rate, channels)

    def record_memo(self):
        w = self.window
        if (w.training_active or self.dictating or self.recording_memo or len(w.pending_memos) >= w.MAX_MEMOS
                or not w._can_send_memo()): return
        self.cancel()
        if self.backend.busy:
            w.statusBar().showMessage("Please wait for the previous speech request to stop.", 3000)
            return
        w.audio.stop()
        self._set_phase("memo_opening", "Opening microphone…")
        self.mic.start()

    def _preview_changed(self):
        if self._phase == "memo_preview":
            self.window.attachment_strip.set_preview(self._preview, *self.window.audio.preview_state())

    def preview_memo(self, index):
        w = self.window
        if self.dictating or self.recording_memo or not 0 <= index < len(w.pending_memos): return
        if self._phase == "memo_preview" and self._preview == index:
            w.audio.toggle_preview()
            return
        self.cancel()
        self._preview = index
        self._set_phase("memo_preview")
        w.audio.read_aloud(w.pending_memos[index]["data"])

    def stop_preview(self):
        if self._phase == "memo_preview": self.cancel()

    def _recording(self):
        if self._phase not in ("opening", "memo_opening"): return
        self._set_phase("memo_recording" if self.recording_memo else "recording")
        self._recording_time(0)

    def _recording_time(self, seconds):
        elapsed = f"{clock(seconds)} / {clock(MAX_SECONDS)}"
        if self.window.composer.live_dictation:
            self.window.speech_status.setText(f"Live dictation  ·  {elapsed}  ·  Stop to edit")
            return
        self.window.speech_status.setText(f"Recording voice memo  ·  {elapsed}" if self.recording_memo else
                                          f"Recording  {elapsed}  ·  Click the square to transcribe")

    def _recorded(self, wav):
        if self._phase == "memo_recording":
            self._reset()
            self.window._attach_memo(wav)
            return
        if self._phase != "recording": return
        if self.window.composer.live_dictation:
            self._set_phase("transcribing", "Finishing live dictation…")
            self.local.finish_stream()
            return
        self._input = wav
        self._set_phase("transcribing", "Loading dictation model…")
        self._load()

    def read_aloud(self, index):
        messages = (self.window.current_chat or {}).get("messages", [])
        if not 0 <= index < len(messages): return
        message = messages[index]
        if message is self._reading:
            self.cancel()
            return
        if self.dictating or self.recording_memo:
            self.window.statusBar().showMessage("Finish or cancel recording before reading a message.")
            return
        text = plain_speech_text(message.get("content") or "")
        if not text:
            self.window.statusBar().showMessage("This message has no text to read.", 3000)
            return
        if not self._prepare("read_aloud"): return
        self._reading, self._input = message, text
        self._set_phase("reading", "Loading read aloud model…")
        self._load()

    def _load(self):
        if self._program:
            data, self._input = self._input, None
            if self.dictating:
                self.window.speech_status.setText("Transcribing with Whisper…")
                self.local.transcribe(self._program, self.model, data, self.window.preferences.get("whisper_language", ""))
            else:
                self._progress("Processing, please wait…")
                self.local.speak(self._program, self.model, data)
            return
        try: self.backend.load(self.model)
        except (OSError, RuntimeError) as error: self._failed(str(error))

    def _loaded(self, info):
        caps = info["capabilities"]
        try:
            if self._phase == "transcribing":
                if not capabilities.supports_speech(caps, "dictation"):
                    raise ValueError("This model cannot transcribe audio. Check its mmproj file or choose another model in Runtimes → Speech.")
                self.window.speech_status.setText("Transcribing on CPU…" if self.backend.cpu_only else "Transcribing…")
                self.backend.transcribe(self._input)
            elif self._phase == "reading":
                if not capabilities.supports_speech(caps, "read_aloud"):
                    raise ValueError("This model cannot speak. Check its mmproj file or choose another model in Runtimes → Speech.")
                settings = self.window._model_sampling.get(self.model, {})
                voice = settings.get("voice")
                if voice not in caps["voices"]: voice = next(iter(caps["voices"]), "")
                saved = settings.get("speech")
                plan = self.window._voice_plan("speak", voice, saved if isinstance(saved, dict) else {})
                data, self._input = self._input, None
                self.backend.generate(self.model, [{"role": "user", "content": data}], {"speech": {**plan, "read_aloud": True}})
        except (ValueError, RuntimeError, OSError) as error:
            self._failed(str(error))

    def _play(self, result):
        if self._reading is None: return
        self._clips.append(result)
        if self._phase == "reading": self._play_next()

    def _play_next(self):
        result = self._clips.popleft()
        label = "Reading aloud…"
        if result["total"] > 1: label += f" ({result['part']} of {result['total']})"
        self._set_phase("playing", label)
        self.window.audio.read_aloud(result["data"])

    def _interrupt_reading(self):
        if self._reading is not None or self._phase == "memo_preview": self.cancel()

    def _ended(self, error):
        if self._phase == "memo_preview":
            self._reset(error)
            return
        if self._phase != "playing": return
        if error:
            self._reset(error)
            self.backend.cancel()
            self.local.cancel()
        elif self._clips:
            # Let Qt finish releasing this buffer before setting the next source.
            self._next_clip.start(0)
        elif self.backend.busy or self.local.process:
            self._set_phase("reading", self._generation_status)
        else:
            self._reset()

    def _finished(self, result):
        if self.recording_memo or self._phase == "memo_preview": return
        if self.window.composer.live_dictation:
            if self._phase == "transcribing": self.window.composer.end_dictation(result.get("text", ""))
        elif self._phase == "transcribing" and result.get("text"):
            composer = self.window.composer
            cursor = composer.textCursor()
            cursor.movePosition(QTextCursor.MoveOperation.End)
            prefix = "" if cursor.atBlockStart() or cursor.block().text()[-1:].isspace() else " "
            cursor.insertText(prefix + result["text"])
            composer.setTextCursor(cursor)
            composer.setFocus()
        if self._phase != "playing": self._reset()
        elif not self._program: self.idle.start()

    def _failed(self, error):
        # Keep the original recording until completion, but never replay spoken parts
        # or retry cancelled requests. A CPU failure falls through to the normal error.
        if (self._phase in ("transcribing", "reading") and self._input is not None
                and not self.backend.cpu_only and self.backend.gpu_memory_failure(error)):
            self.backend.release(background=True)
            self._set_device(cpu_only=True)
            self.window.speech_status.setText("GPU memory full. Retrying on CPU…")
            self._load()
            return
        playing = self._phase == "playing"
        self._reset(error if self._phase else "")
        if playing: self.window.audio.stop()

    def _reset(self, error=""):
        if self.window.composer.live_dictation:
            self.window.composer.end_dictation()
            self.mic.cancel()
            self.local.cancel()
        self._next_clip.stop()
        self._clips.clear()
        self._generation_status = ""
        self._reading = self._input = None
        if self._program:
            self._program, self.model = None, ""
        self._set_phase("")
        if self.model: self.idle.start()
        elif self.backend.running and not self.backend.busy: self._unload()
        if error: self.window.statusBar().showMessage(f"Speech failed. {error}")

    def message_changed(self, message):
        if self._reading is message: self.cancel()

    def cancel(self):
        if not self._phase: return
        playing = self._phase in ("playing", "memo_preview")
        self._reset()
        self.mic.cancel()
        if playing: self.window.audio.stop()
        self.local.cancel()
        self.backend.cancel_loading()

    def _unload(self):
        self.idle.stop()
        self.model = ""
        if not self.backend.busy: self.backend.release(background=True)

    def release(self):
        self.cancel()
        self._unload()

    def close(self):
        self.cancel()
        self.local.close()
        self.backend.close()
