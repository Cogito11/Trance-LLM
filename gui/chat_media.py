"""Chat attachments and model-provided speech, including storage and playback controls."""
from __future__ import annotations
import base64
from functools import partial
import shutil
import re
from pathlib import Path
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QFileDialog, QMenu
from . import capabilities, document_formats, documents, media
from .attachments import MAX_PICTURES, load_picture
from .backends.router import backend_kind
from .library import format_size
from .icons import sidebar_icon
from .storage import prompt_messages, file_entries, memo_names, audio_clips
from .workspace import PICTURE_SUFFIXES, WorkspaceError
from .composer import IMAGE_EXTENSIONS


def _load_attachment(source):
    try: return documents.load_document(source)
    except Exception as error: return str(error) or "Could not read this document."


class ChatMediaMixin:
    # ---- pictures and speech ---------------------------------------------------------------------------------------
    # Attachment and speech controls follow the running server's capabilities.

    @property
    def abilities(self) -> dict:
        """What the loaded model can do; a text-only record when none is loaded."""
        return dict(self.engine.capabilities) if self.active_model else dict(capabilities.TEXT_ONLY)

    def _abilities_of(self, info: dict) -> dict:
        """What a listed model can do: the server's answer for the loaded model, the files' hints for the others."""
        if info["path"] == self.active_model: return self.abilities
        return capabilities.file_hints(info)

    def _voice_key(self) -> str:
        return str(Path(self.active_model).resolve()) if self.active_model else ""

    MAX_MEMOS = 6

    def _can_send_memo(self):
        return bool(self.active_model and capabilities.supports_speech(self.abilities, "dictation"))

    def _update_media_controls(self):
        """Bring the attach button, the Voice switch and the Voice setting in line with the loaded model."""
        caps, model = self.abilities, self.active_model
        reads_files = bool(model and caps["text_out"])           # a speech-only model would only read a file out loud
        sees = bool(model and caps["vision"])
        if not model: tip = "Attach files. Load a model first."
        elif sees and reads_files: tip = "Attach pictures or text files, PDFs and Office documents (or paste or drop them into the message box)"
        elif reads_files: tip = "Attach text files, PDFs and Office documents (or paste or drop them into the message box). This model can\u2019t read pictures."
        elif sees: tip = "Attach pictures (or paste or drop them into the message box)"
        else: tip = "This model turns messages into speech and can\u2019t read attachments."
        if self._can_send_memo(): tip = "Attach a picture, document or voice memo" if sees else "Attach a document or voice memo"
        elif self.speech.recording_memo: self.speech.cancel()
        self.attach_button.setEnabled(sees or reads_files); self.attach_button.setToolTip(tip)
        if not sees and self.pending_images: self._clear_pictures()
        if model and not reads_files and self.pending_files: self.pending_files = []; self._refresh_strip()
        # Voice: a model that writes and speaks gets a switch; a speech-only model always speaks; any other has nothing to switch
        self.voice_button.blockSignals(True)
        if not model: on, enabled, tip = False, False, "Have replies read out loud, for models that can speak. Load a model first."
        elif not caps["audio_out"]: on, enabled, tip = False, False, "This model does not produce speech."
        elif not caps["text_out"]: on, enabled, tip = True, False, "This model turns every message you send into speech."
        else: on, enabled, tip = self.preferences.get("voice_reply", True) is not False, True, "Read replies out loud: the reply is written first, then spoken. The audio can be played or downloaded."
        self.voice_button.setChecked(on); self.voice_button.setEnabled(enabled); self.voice_button.setToolTip(tip)
        self.voice_button.setVisible(bool(model and caps["audio_out"]))      # only a model that can speak has anything to switch
        self.voice_button.blockSignals(False)
        self._fill_voices()
        self._fill_speech_controls()
        self._update_composer_hint()
        self._update_settings_enabled()

    def _fill_voices(self):
        caps, combo = self.abilities, self.voice_combo
        combo.blockSignals(True); combo.clear()
        if not self.active_model or not caps["audio_out"]: combo.addItem("N/A", "")
        elif caps["voices"]:
            for voice in caps["voices"]: combo.addItem(voice.replace("_", " ").title(), voice)
            saved = self._model_sampling.get(self._voice_key(), {}).get("voice")
            combo.setCurrentIndex(max(0, combo.findData(saved)))
        else: combo.addItem("Model default", "")
        combo.blockSignals(False)

    def _voice_picked(self, _index):
        key = self._voice_key()
        if key and self.voice_combo.currentData():
            self._model_sampling.setdefault(key, {})["voice"] = self.voice_combo.currentData(); self._save_preferences()

    def _voice_toggled(self, on):
        if self.abilities["audio_out"] and self.abilities["text_out"]:
            self.preferences = {**self.preferences, "voice_reply": bool(on)}; self._save_preferences()

    # -- the speech options of the loaded model
    MAX_REFERENCE_BYTES = 20 << 20

    def _speech_settings(self) -> dict:
        """The speech options saved for the loaded model: ``lang``, ``speed``, ``ref_file`` and ``ref_text`` (any may be missing)."""
        saved = self._model_sampling.get(self._voice_key(), {}).get("speech") if self.active_model else None
        return dict(saved) if isinstance(saved, dict) else {}

    def _store_speech(self, **changes):
        key = self._voice_key()
        if not key: return
        saved = self._speech_settings(); saved.update(changes)
        saved = {k: v for k, v in saved.items() if v not in ("", None) and not (k == "speed" and abs(v - 1.0) < 1e-9)}      # only what differs from the default is kept
        entry = self._model_sampling.setdefault(key, {})
        if saved: entry["speech"] = saved
        else: entry.pop("speech", None)
        self._sampling_save.start(300)

    def _fill_speech_controls(self):
        """Show the saved speech options of the loaded model (or the defaults when none is loaded)."""
        saved = self._speech_settings()
        for widget in (self.reference_text, self.language_combo, self.speed_spin): widget.blockSignals(True)
        self.reference_text.setText(saved.get("ref_text", "")); self.reference_text.setCursorPosition(0)      # show the start of a long transcript, not its end
        index = self.language_combo.findData(saved.get("lang", ""))
        if index >= 0: self.language_combo.setCurrentIndex(index)
        else: self.language_combo.setEditText(saved["lang"])                     # a code that is not in the list is kept as typed
        self.speed_spin.setValue(float(saved.get("speed", 1.0)))
        for widget in (self.reference_text, self.language_combo, self.speed_spin): widget.blockSignals(False)
        ref = saved.get("ref_file", "")
        if not ref: self.reference_button.set_label("None", placeholder=True)
        else: self.reference_button.set_label(Path(ref).name if Path(ref).is_file() else f"{Path(ref).name} (missing)")
        self.reference_button.setToolTip(ref or "Choose a short recording of a voice to copy")

    def _speech_edited(self, *_):
        if not self.active_model or not self.abilities["audio_out"]: return
        text = self.language_combo.currentText().strip()
        self._store_speech(lang="" if text.lower() == "auto" else text, speed=round(self.speed_spin.value(), 2), ref_text=self.reference_text.text().strip())

    def _reference_menu(self):
        if not self.reference_button.isEnabled(): return
        menu = QMenu(self)
        menu.addAction("Choose a clip\u2026", self._choose_reference)
        if self._speech_settings().get("ref_file"): menu.addAction("Remove the reference clip", self._clear_reference)
        menu.exec(self.reference_button.mapToGlobal(self.reference_button.rect().bottomLeft()))
        menu.deleteLater()

    def _choose_reference(self):
        start = self._speech_settings().get("ref_file") or str(Path.home())
        path, _ = QFileDialog.getOpenFileName(self, "Choose a reference voice clip", start, "Audio (*.wav *.mp3);;All files (*)")
        if not path: return
        try: size = Path(path).stat().st_size
        except OSError as error: self.statusBar().showMessage(f"Could not read that file: {error}"); return
        if size > self.MAX_REFERENCE_BYTES: self.statusBar().showMessage("That clip is too large. Use a recording of 30 seconds or less"); return
        self._store_speech(ref_file=str(Path(path).resolve()))
        self._fill_speech_controls(); self._update_settings_enabled()

    def _clear_reference(self):
        self._store_speech(ref_file="", ref_text="")
        self._fill_speech_controls(); self._update_settings_enabled()

    def _speech_plan(self, caps: dict):
        """How the next reply is spoken, for the backend: None for a plain text reply, else a dict with ``mode`` ("speak" | "reply"),
        ``voice``, and whichever of ``lang``, ``speed``, ``speaker_ref_b64`` and ``speaker_ref_text`` are set for this model.
        Raises ValueError (in words for the status bar) when the reference clip cannot be read."""
        if not caps["audio_out"]: return None
        if not caps["text_out"]: mode = "speak"                    # a speech-only model: the message itself is what it says
        elif self.voice_button.isChecked(): mode = "reply"         # write the reply, then speak it
        else: return None
        saved = self._speech_settings()
        return self._voice_plan(mode, self.voice_combo.currentData(), saved)

    @staticmethod
    def _voice_plan(mode, voice, saved):
        plan = {"mode": mode, "voice": voice or ""}
        if saved.get("lang"): plan["lang"] = saved["lang"]
        if saved.get("speed"): plan["speed"] = saved["speed"]
        if saved.get("ref_file"):
            try: clip = Path(saved["ref_file"]).read_bytes()
            except OSError as error: raise ValueError(f"Could not read the reference voice clip ({Path(saved['ref_file']).name}): {error.strerror or error}") from error
            plan.update(speaker_ref_b64=base64.b64encode(clip).decode("ascii"), voice="", voice_label="cloned voice")      # a predefined voice cannot go with a reference
            if saved.get("ref_text"): plan["speaker_ref_text"] = saved["ref_text"]
        return plan

    # -- attachments waiting in the message box
    def _attachment_menu(self):
        menu = self._chat_menu()
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.setToolTipsVisible(True)
        menu.setMinimumWidth(158)
        image = menu.addAction(sidebar_icon("image"), "Image", self._choose_images)
        image.setEnabled(bool(self.abilities["vision"]))
        if not image.isEnabled(): image.setToolTip("Load a model that can read images")
        file = menu.addAction(sidebar_icon("file"), "File", self._choose_files)
        file.setEnabled(bool(self.abilities["text_out"]))
        if self._can_send_memo():
            memo = menu.addAction(sidebar_icon("microphone"), "Voice memo", self.speech.record_memo)
            if len(self.pending_memos) >= self.MAX_MEMOS or self.speech.recording_memo or self.speech.dictating or self.training_active:
                memo.setEnabled(False)
                memo.setToolTip(f"Up to {self.MAX_MEMOS} voice memos per message" if len(self.pending_memos) >= self.MAX_MEMOS else "Recording is unavailable right now")
            else:
                memo.setToolTip("Record audio for the chat model. Review it before sending.")
        menu.popup(self.attach_button.mapToGlobal(QPoint(0, -menu.sizeHint().height() - 6)))

    def _choose_images(self):
        pictures = " ".join("*" + e for e in IMAGE_EXTENSIONS)
        paths, _ = QFileDialog.getOpenFileNames(self, "Attach images", str(Path.home()), f"Images ({pictures})")
        if paths: self._attach_pictures(paths)

    def _choose_files(self):
        filters = ["All files (*)", "Documents (*.pdf *.docx *.pptx *.xlsx)", "Text and data (*.txt *.md *.markdown *.csv *.tsv *.json *.jsonl *.xml *.yaml *.yml *.log)"]
        paths, _ = QFileDialog.getOpenFileNames(self, "Attach files", str(Path.home()), ";;".join(filters))
        if paths: self._attach(paths)

    def _attach_memo(self, wav):
        info = media.wav_info(wav)
        if not info or not info["seconds"]:
            self.statusBar().showMessage("The voice memo was empty. Try recording again.")
            return
        if len(self.pending_memos) >= self.MAX_MEMOS or sum(len(m["data"]) for m in self.pending_memos) + len(wav) > self.MAX_PROMPT_AUDIO:
            self.statusBar().showMessage("This message has reached its voice memo limit. Send the current memos first.")
            return
        self.pending_memos.append({"data": wav, "seconds": round(info["seconds"], 2), "waveform": media.waveform(wav)})
        self._refresh_strip()
        self.composer.setFocus()

    def _save_memos(self):
        clips = []
        try:
            for memo in self.pending_memos:
                name = media.store(self.chat_dir, memo["data"], "wav")
                clips.append({"file": name, "seconds": memo["seconds"]})
        except OSError:
            for clip in clips:
                try: (media.media_dir(self.chat_dir) / clip["file"]).unlink(missing_ok=True)
                except OSError: pass
            raise
        self.speech.stop_preview()
        self.pending_memos = []
        return clips[0] if len(clips) == 1 else clips

    def _attach(self, sources):
        """Add what was chosen, pasted or dropped: pictures for a model that sees, anything else as a document."""
        if not self.active_model: self.statusBar().showMessage("Load a model first"); return
        pictures = [s for s in sources if not isinstance(s, str) or s.lower().endswith(IMAGE_EXTENSIONS)]
        files = [s for s in sources if isinstance(s, str) and not s.lower().endswith(IMAGE_EXTENSIONS)]
        if pictures: self._attach_pictures(pictures)
        if files: self._attach_files(files)

    def _attach_pictures(self, sources):
        """Add pictures (file paths, or images pasted from the clipboard) to the message being written."""
        caps = self.abilities
        if not self.active_model: self.statusBar().showMessage("Load a model that can read pictures first"); return
        if not caps["vision"]:
            self.statusBar().showMessage(f"{self._model_name(self.active_model)} can\u2019t read pictures. Load a vision model (one with an mmproj file beside it) to attach them"); return
        for source in sources:
            if len(self.pending_images) >= MAX_PICTURES:
                self.statusBar().showMessage(f"At most {MAX_PICTURES} pictures can go with one message"); break
            try:
                picture = load_picture(source)
                name = media.store(self.chat_dir, picture["data"], picture["extension"])
            except (ValueError, OSError) as error:
                self.statusBar().showMessage(str(error)); continue
            self.pending_images.append({"file": name, "name": picture["name"], "width": picture["width"], "height": picture["height"], "thumb": picture["image"]})
        self._refresh_strip()
        self.composer.setFocus()

    def _attach_files(self, sources):
        """Reserve each position immediately. Extract formatted documents off the UI thread."""
        if not self.abilities["text_out"]:
            self.statusBar().showMessage("This model turns messages into speech and can\u2019t read attached files"); return
        for source in sources:
            if len(self.pending_files) >= documents.MAX_DOCUMENTS:
                self.statusBar().showMessage(f"At most {documents.MAX_DOCUMENTS} files can go with one message"); break
            if document_formats.supported(source):
                item = {"name": Path(source).name, "loading": True}
                self.pending_files.append(item)
                self.jobs.submit(("attachment", id(item)), partial(_load_attachment, source),
                                 partial(self._document_ready, self.pending_files, item))
            else:
                try: self.pending_files.append(self._store_document(documents.load_document(source)))
                except (ValueError, OSError) as error: self.statusBar().showMessage(str(error))
        self._refresh_strip()
        self.composer.setFocus()

    def _store_document(self, document):
        data = document["data"]
        item = {"file": media.store(self.chat_dir, data, document.get("extension", "txt")),
                "name": document["name"], "chars": document["chars"], "bytes": len(data)}
        if "text" in document:
            item["text_file"] = media.store(self.chat_dir, document["text"].encode("utf-8"), "txt")
        return item

    def _document_ready(self, draft, item, result):
        if draft is not self.pending_files and not any(draft is d for d in self._draft_files.values()): return
        index = next((i for i, entry in enumerate(draft) if entry is item), None)
        if index is None: return
        try:
            if isinstance(result, str): raise ValueError(result)
            draft[index] = self._store_document(result)
        except (OSError, ValueError) as error:
            draft.pop(index)
            self.statusBar().showMessage(str(error))
        if draft is self.pending_files: self._refresh_strip()

    def _remove_attachment(self, index):
        """The strip shows pictures, documents and recordings in that order."""
        if 0 <= index < len(self.pending_images): self.pending_images.pop(index)
        elif 0 <= index - len(self.pending_images) < len(self.pending_files):
            item = self.pending_files.pop(index - len(self.pending_images))
            if item.get("loading"): self.jobs.cancel(("attachment", id(item)))
        elif 0 <= (memo := index - len(self.pending_images) - len(self.pending_files)) < len(self.pending_memos):
            self.speech.stop_preview()
            self.pending_memos.pop(memo)
            self._refresh_strip()
            return
        else: return
        self._refresh_strip(); self._collect_media()

    def _clear_pictures(self):
        self.pending_images = []; self._refresh_strip()

    def _refresh_strip(self):
        items = [{"name": i["name"], "thumb": i["thumb"]} for i in self.pending_images]
        items += [{"name": f["name"], "kind": "file", "detail": "Reading…" if f.get("loading") else f"{format_size(f['bytes'])} \u00b7 {documents.tokens(f['chars'])}"} for f in self.pending_files]
        for index, memo in enumerate(self.pending_memos):
            name = "Voice memo" if len(self.pending_memos) == 1 else f"Voice memo {index + 1}"
            items.append({"name": name, "kind": "memo", "index": index, "detail": media.clock(memo["seconds"]),
                          "waveform": memo["waveform"]})
        self.attachment_strip.set_items(items)

    # -- attached files: the copies in the chat's workspace, and what the model is sent
    def _save_attachments(self, chat):
        """Copy what was attached into the chat's workspace folder, once. Whatever goes wrong is said, never fatal."""
        for message in chat.get("messages", []):
            waiting = [item for item in [*(message.get("images") or []), *(message.get("files") or [])]
                       if isinstance(item, dict) and "path" not in item]
            for item in waiting:
                source = media.path_of(self.chat_dir, item.get("file"))
                if source is None: continue
                name = str(item.get("name") or "file")
                if source.suffix in PICTURE_SUFFIXES and not name.lower().endswith(PICTURE_SUFFIXES): name += source.suffix
                elif source.suffix in PICTURE_SUFFIXES and Path(name).suffix.lower() != source.suffix:
                    name = str(Path(name).with_suffix(source.suffix))          # the picture may have been converted on the way in
                try: item["path"] = self._workspace_of(chat).add_attachment(name, source.read_bytes())
                except (WorkspaceError, OSError) as error:
                    self.statusBar().showMessage(f"Could not copy {name} into the workspace: {error}")
        if any("path" in item for m in chat.get("messages", []) for item in [*(m.get("images") or []), *(m.get("files") or [])] if isinstance(item, dict)):
            self.refresh_workspace_label()

    def _follow_attachment(self, chat, old: str, new: str):
        """The model renamed a file that was attached: later messages are told where it is now."""
        for message in chat.get("messages", []):
            for item in [*(message.get("images") or []), *(message.get("files") or [])]:
                if isinstance(item, dict) and item.get("path") == old: item["path"] = new

    def _read_document(self, entry: dict):
        source = media.path_of(self.chat_dir, entry.get("text_file") or entry.get("file"))
        try: return source.read_bytes().decode("utf-8-sig") if source else None
        except (OSError, UnicodeDecodeError): return None

    def _attachment_window(self, model) -> int:
        """The context window a request to ``model`` will have, which decides what counts as a small file."""
        if backend_kind(model) == "gguf":
            key, info = self._gguf_info(model)
            return self._chosen_context(key, (info or {}).get("context_length") or 0)
        info = next((m for m in self.models if m["path"] == model), None)
        return (info or {}).get("context_length") or 1024

    def _prompt_for_reply(self, chat) -> list:
        """The history, then the message the empty reply (the last one) is answering."""
        messages = chat["messages"]; asked = messages[-2]
        pictures = [i for i in asked.get("images") or [] if isinstance(i, dict) and "file" in i]
        return prompt_messages(messages[:-2], asked.get("content", ""), [i["file"] for i in pictures], file_entries(asked),
                               [i["path"] for i in pictures if isinstance(i.get("path"), str)], memo_names(asked))

    def _expand_pictures(self, prompt: list, vision: bool):
        """Turn the stored picture names in a prompt into what the model reads: ``image_url`` parts with the picture inline.
        A model that cannot see gets the words only (a turn of just pictures reads "[picture]"). Returns (prompt, pictures left out)."""
        out, left_out = [], 0
        for turn in prompt:
            names = turn.get("images")
            if not names: out.append(turn); continue
            turn = dict(turn)
            del turn["images"]
            if not vision:
                left_out += len(names)
                turn["content"] = turn["content"] or "[picture]"
                out.append(turn); continue
            parts = [{"type": "image_url", "image_url": {"url": url}} for url in (media.data_url(self.chat_dir, n) for n in names) if url]
            if turn["content"]: parts.append({"type": "text", "text": turn["content"]})
            turn["content"] = parts or turn["content"]
            out.append(turn)
        return out, left_out

    MAX_PROMPT_AUDIO = 32 << 20  # raw WAV bytes, before base64 and JSON serialization

    def _read_memo(self, name, limit=MAX_PROMPT_AUDIO):
        path = media.path_of(self.chat_dir, name)
        try:
            if path and path.suffix == ".wav" and not path.is_symlink() and path.stat().st_size <= limit:
                data = path.read_bytes()
                if media.wav_info(data): return data
        except OSError:
            pass
        return None

    def _expand_memos(self, prompt):
        """Send WAV input to chat directly. Bound the encoded history and prioritize recent audio."""
        remaining = self.MAX_PROMPT_AUDIO
        omitted = 0
        hears = self._can_send_memo()
        for turn in reversed(prompt):
            names = turn.pop("memos", ())
            if not names: continue
            if not hears:
                omitted += len(names)
                turn["content"] = turn["content"] or "[Voice memo omitted]"
                continue
            parts = []
            for name in reversed(names):
                data = self._read_memo(name, remaining)
                if not data:
                    omitted += 1
                    parts.append({"type": "text", "text": "[Voice memo omitted]"})
                    continue
                remaining -= len(data)
                parts.append({"type": "input_audio", "input_audio": {"format": "wav", "data": base64.b64encode(data).decode("ascii")}})
            content = turn["content"]
            if isinstance(content, list):
                turn["content"] = [*reversed(parts), *content]
            else:
                turn["content"] = list(reversed(parts))
                if content: turn["content"].append({"type": "text", "text": content})
        return omitted

    def _media_in_use(self):
        keep = media.message_files({"images": self.pending_images, "files": self.pending_files})
        for waiting in [*self._draft_images.values(), *self._draft_files.values()]:
            keep.update(media.message_files({"files": waiting}))
        chats = list(self.chats)
        for extra in (self.current_chat, self.reply_chat):
            if extra is not None and not any(extra is c for c in chats): chats.append(extra)
        return chats, keep

    def _collect_media(self):
        """Delete pictures, attached files and speech that no chat refers to any more (a deleted chat or message, a discarded temporary chat)."""
        if self.chat_store.problems: return  # unreadable chats may still reference files
        chats, keep = self._media_in_use()
        keep.update(self.history.unopened_media())
        media.collect_garbage(self.chat_dir, chats, keep=keep, verify=self.history.saved_media)

    def _audio_ready(self, payload):
        """A spoken reply arrived: keep it as a file and attach it to the reply that is being written."""
        if self.flow.chats.active: return
        message = self._active_message() if self.operation == "chat" else None
        if message is None: return
        data = payload.get("data") or b""
        info = media.wav_info(data) or {}
        try: name = media.store(self.chat_dir, data, "wav")
        except OSError as error:
            message["speech_error"] = f"could not save the audio: {error}"; return
        message["audio"] = {"file": name, "seconds": round(info.get("seconds", 0.0), 2), "voice": message.get("speech_voice", "")}
        message.pop("audio_pending", None)

    def _save_audio(self, index, clip=0):
        """Download: copy a message's audio file to where the person chooses."""
        chat = self.current_chat
        if not chat or not 0 <= index < len(chat["messages"]): return
        clips = audio_clips(chat["messages"][index])
        if not 0 <= clip < len(clips): return
        audio = clips[clip]
        source = media.path_of(self.chat_dir, audio.get("file"))
        if source is None: self.statusBar().showMessage("That audio file is no longer on disk"); return
        stem = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "-", chat.get("title", "")).strip(" .-") or "speech"
        suffix = f"-{clip + 1}" if len(clips) > 1 else ""
        path, _ = QFileDialog.getSaveFileName(self, "Save audio", f"{stem[:40]}{suffix}.wav", "WAV audio (*.wav)")
        if not path: return
        try: shutil.copyfile(source, path)
        except OSError as error: self.statusBar().showMessage(f"Could not save the audio: {error}"); return
        self.statusBar().showMessage(f"Saved audio to {path}")
