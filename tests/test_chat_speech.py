"""Speech settings and the chat controls. Never open a real microphone or play sound."""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from gui import capabilities, media
from gui.backends.speech import TranscriptionRequest
from gui.home import relocate_preferences
from gui.microphone import Microphone, pcm_wav

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_gguf import kv_bool, kv_str, write
from test_multimodal_window import HAVE_MULTIMEDIA, WindowCase, pump


class AudioRequestTests(unittest.TestCase):
    def test_in_memory_wav_and_transcription(self):
        wav = pcm_wav(bytes(16000), 16000, 1)
        self.assertEqual(media.wav_info(wav), {"seconds": 0.5, "sample_rate": 16000, "channels": 1, "bits": 16})
        request = TranscriptionRequest("http://127.0.0.1", {"model": "example.gguf", "wav": wav})
        data = request._body()
        boundary = request.headers["Content-Type"].split("boundary=")[1].encode()
        self.assertTrue(data.endswith(b"--" + boundary + b"--\r\n"))
        self.assertIn(b'name="file"; filename="dictation.wav"', data)
        self.assertIn(b'name="temperature"\r\n\r\n0\r\n', data)
        self.assertNotIn(b'name="prompt"', data)
        request.payload["conversational"] = True
        conversational = request._body()
        self.assertIn(b'name="prompt"\r\n\r\nTranscribe the speech verbatim.', conversational)
        self.assertIn(b'Do not answer questions', conversational)
        self.assertIn(wav, conversational)
        self.assertIn(wav, data)
        self.assertEqual(request._result(b'{"text":"  Hello! "}', None), {"text": "Hello!"})
        for invalid in (b"not json", b"{}", b'{"text":""}', b'{"text":42}'):
            with self.assertRaises(ValueError): request._result(invalid, None)

    def test_reference_encoder_is_not_a_transcriber_and_audio_input_is_not_tts(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            def hints(name, *fields):
                projector = write(Path(root) / ("mmproj-" + name + ".gguf"), kv_str("general.architecture", "clip"),
                                  kv_bool("clip.has_audio_encoder", True), *fields)
                caps = capabilities.file_hints({"name": name, "projector": str(projector)})
                return tuple(capabilities.supports_speech(caps, key) for key in ("dictation", "read_aloud"))
            generation = kv_bool("clip.has_gen_audio_encoder", True)
            self.assertEqual(hints("Voice", generation, kv_str("clip.audio.projector_type", "qwen3tts_spkenc")), (False, True))
            self.assertEqual(hints("Qwen3-TTS", generation), (False, True))
            self.assertEqual(hints("Qwen2-Audio"), (True, False))
            self.assertEqual(hints("Unknown", generation), (True, True))
            self.assertEqual(hints("LFM3-Omni", kv_bool("clip.has_gen_audio_encoder", False)), (True, False))

    def test_model_paths_follow_a_moved_home(self):
        root = Path.cwd()
        prefs = {"home_dir": str(root / "old"), "dictation_model": str(root / "old/Models/input.gguf"),
                 "read_aloud_model": str(root / "external.gguf")}
        relocate_preferences(prefs, root / "new")
        self.assertEqual(prefs["dictation_model"], str(root / "new/Models/input.gguf"))
        self.assertEqual(prefs["read_aloud_model"], str(root / "external.gguf"))


class ChatSpeechTests(WindowCase):
    def setUp(self):
        super().setUp()
        w = self.w
        self.assertTrue(pump(self.app, lambda: not w._initial_discovery))
        self.card = w.runtimes_page.speech_card
        w.current_chat["messages"] = [{"role": "user", "content": "Hello"},
                                     {"role": "assistant", "content": "The **sky** is blue.", "status": "complete"}]
        w._display_chat()
        self.app.processEvents()
        self.mic = w.speech.mic
        for method, action in (("start", self.mic.started.emit),
                               ("finish", lambda: self.mic.recorded.emit(pcm_wav(bytes(16000), 16000, 1)))):
            mock = patch.object(self.mic, method, side_effect=action)
            mock.start()
            self.addCleanup(mock.stop)

    def enable(self, key, model):
        self.card.checks[key].setChecked(True)
        combo = self.card.models[key]
        combo.setCurrentIndex(combo.findData(self.paths[model]))
        self.assertEqual(self.w.preferences[key + "_model"], self.paths[model])

    def highlighted(self):
        return [mark.cursor.selectedText() for mark in self.w.transcript.extraSelections()]

    def test_read_aloud_uses_only_the_output_outside_work(self):
        self.enable("read_aloud", "tts")
        w = self.w
        msg = w.current_chat["messages"][1]
        interim = "Let me check first. "
        msg.update(content=interim + "The **answer** is five.", thinking="Check the math.",
                   tools=[dict(name="calculate", label="Calculation", at=len(interim), status="ok")])
        steps = [dict(kind="thinking", start=0, open=True),
                 dict(kind="content", start=0, end=len(interim), open=True),
                 dict(kind="tool", index=0), dict(kind="content", start=len(interim))]
        for expanded in (False, True):
            with self.subTest(expanded=expanded), patch.object(w.speech, "_load"):
                if expanded: msg.update(activity=steps, work_open=True)
                w._display_chat()
                w.speech.read_aloud(1)
                self.assertEqual(w.speech._input, "The answer is five.")
                w.transcript.reading_position(0, 0, 1000)
                self.assertEqual(self.highlighted(), ["The"])
                w.speech.cancel()
        msg.update(content=interim, activity=steps[:-1])
        w._display_chat()
        with patch.object(w.speech, "_load") as load:
            w.speech.read_aloud(1)
            load.assert_not_called()
        self.assertNotIn(1, self.speakers())

    def test_long_reading_reveals_first_word_and_respects_manual_scrolling(self):
        self.enable("read_aloud", "tts")
        w = self.w
        view = w.transcript
        msg = w.current_chat["messages"][1]
        interim = "I will look that up. "
        msg.update(content=interim + "Sunlight contains many colors.\n\n" +
                   ("Blue light is scattered in the atmosphere.\n\n" * 120),
                   tools=[dict(name="search", at=len(interim), status="ok")])
        w._display_chat()
        self.app.processEvents()
        bar = view.verticalScrollBar()
        bar.setValue(bar.maximum())
        self.assertGreater(bar.value(), view.height())
        with patch.object(w.speech, "_load"):
            self.click(1)
            self.app.processEvents()
            view.reading_position(0, 0, 1000)
            self.assertEqual(self.highlighted(), ["Sunlight"])
            self.assertTrue(view.viewport().rect().intersects(next(view._spoken_rects()).toRect()))
            bar.setValue(bar.maximum())
            view.reading_position(0, 900, 1000)
            self.assertEqual(bar.value(), bar.maximum())
            view.reading_position(0, 0, 1000, seek=True)
            self.assertTrue(view.viewport().rect().intersects(next(view._spoken_rects()).toRect()))
            view.restyle()
            self.assertEqual(self.highlighted(), ["Sunlight"])
            w.speech.cancel()

    def test_formatted_work_reply_highlights_from_the_start_after_scrolling(self):
        self.enable("read_aloud", "tts")
        w = self.w
        view = w.transcript
        msg = w.current_chat["messages"][1]
        intro = "Sunlight contains many colors."
        interim = intro + " I will check. "
        answer = (intro + " A **link** to the code follows.\n\n" +
                  "Blue light is scattered in the atmosphere.\n\n" * 90 +
                  "Source: https://example.org/demo\n\n```python\nprint('blue')\n```")
        msg.update(content=interim + answer, thinking=intro,
                   tools=[dict(name="search", at=len(interim), status="ok", result=intro, open=True)],
                   activity=[dict(kind="thinking", start=0, open=True),
                             dict(kind="content", start=0, end=len(interim), open=True),
                             dict(kind="tool", index=0), dict(kind="content", start=len(interim))])
        for expanded in (False, True):
            with self.subTest(expanded=expanded), patch.object(w.speech, "_load"):
                msg["work_open"] = expanded
                w._display_chat()
                self.app.processEvents()
                bar = view.verticalScrollBar()
                bar.setValue(bar.maximum())
                self.click(1)
                self.app.processEvents()
                self.assertTrue(w.speech._input.startswith(intro))
                self.assertEqual(view._word_spans[0][0], view.toPlainText().rindex(intro))
                self.assertEqual(view._word_spans.count(None), 2)  # "Code omitted" has no visible words.
                w.speech._set_phase("reading")
                w.speech._play(dict(part=1, total=2, data=pcm_wav(bytes(16000 * 2 * 10), 16000, 1)))
                self.assertEqual(self.highlighted(), ["Sunlight"])
                self.assertTrue(next(view._spoken_rects()).intersects(view.viewport().rect()))
                for _ in range(2):  # Pause and resume both restore following.
                    bar.setValue(bar.maximum())
                    self.assertFalse(next(view._spoken_rects()).intersects(view.viewport().rect()))
                    w.read_pause.click()
                    self.assertTrue(next(view._spoken_rects()).intersects(view.viewport().rect()))
                w.speech.cancel()

    def speakers(self):
        return {i: (rect, tip, enabled) for i, parts in self.w.transcript._visible_footers()
                for name, rect, tip, enabled in parts if name == "speaker"}

    def click(self, index):
        rect, _, enabled = self.speakers()[index]
        self.assertTrue(enabled)
        QTest.mouseClick(self.w.transcript.viewport(), Qt.MouseButton.LeftButton,
                         Qt.KeyboardModifier.NoModifier, rect.center().toPoint())

    @unittest.skipUnless(HAVE_MULTIMEDIA, "needs QtMultimedia")
    def test_microphone_writes_pcm_to_memory_and_releases_on_stop_or_cancel(self):
        from PySide6.QtMultimedia import QtAudio
        mic = Microphone(self.w)
        recorded, errors = [], []
        mic.recorded.connect(recorded.append)
        mic.failed.connect(errors.append)
        with patch("PySide6.QtMultimedia.QMediaDevices") as devices, patch("PySide6.QtMultimedia.QAudioSource") as source:
            device = devices.defaultAudioInput.return_value
            device.isNull.return_value = True
            mic._open()
            self.assertIn("microphone", errors.pop())
            source.assert_not_called()
            device.isNull.return_value = False
            device.isFormatSupported.return_value = True
            stream = source.return_value
            stream.error.return_value = QtAudio.Error.NoError
            stream.state.return_value = QtAudio.State.ActiveState
            stream.start.side_effect = lambda buffer: buffer.write(bytes(16000))
            mic._open()
            stream.format.return_value = source.call_args.args[1]
            mic.finish()
            self.assertEqual(media.wav_info(recorded.pop())["seconds"], 0.5)
            mic._open()
            levels = []
            mic.level.connect(levels.append)
            mic._measure_level()
            self.assertEqual(levels[-1], 0)
            samples = b"\x00\x80" * 800
            mic._buffer.write(samples)
            mic._measure_level()
            self.assertEqual(levels[-1], 1)
            mic._measure_level()
            self.assertTrue(0 < levels[-1] < 1)
            self.assertEqual(mic._buffer.pos(), 16000 + len(samples))
            mic.cancel()
            self.assertEqual(levels[-1], 0)
            self.assertFalse(mic._meter.isActive())
            self.assertEqual(stream.stop.call_count, 2)
            self.assertFalse(mic._limit.isActive())
            self.assertFalse(recorded or errors)

    def test_independent_controls_on_by_default_and_saved(self):
        w = self.w
        self.assertTrue(w.mic_button.isVisible())
        self.assertEqual(set(self.speakers()), {0, 1})
        self.assertTrue(self.card.gpu.isChecked())
        self.enable("dictation", "audio")
        self.assertTrue(w.mic_button.isVisible())
        self.assertEqual(set(self.speakers()), {0, 1})
        self.enable("read_aloud", "tts")
        self.assertEqual(set(self.speakers()), {0, 1})
        self.card.checks["dictation"].click()
        self.assertTrue(w.mic_button.isHidden())
        self.assertEqual(set(self.speakers()), {0, 1})
        saved = json.loads((self.state / "settings.json").read_text())
        self.assertTrue(saved.get("read_aloud", True))
        self.assertFalse(saved["dictation"])
        self.assertEqual(saved["dictation_model"], self.paths["audio"])
        self.assertEqual(saved["read_aloud_model"], self.paths["tts"])

    def test_dictation_appends_and_never_sends_or_changes_the_chat_model(self):
        self.load("plain")
        self.card.gpu.click()
        self.enable("dictation", "audio")
        self.w._refresh_speech_card()
        self.assertFalse(self.card.gpu.isChecked())
        self.assertFalse(json.loads((self.state / "settings.json").read_text())["speech_gpu"])
        w = self.w
        w.composer.setPlainText("Already typed")
        w.mic_button.click()
        self.assertTrue(w.speech.dictating)
        self.mic.level.emit(.75)
        self.assertEqual(w.mic_button._level, .75)
        w._send_chat()
        self.assertFalse(self.sent)
        w.mic_button.click()
        self.assertTrue(pump(self.app, lambda: not w.speech.dictating))
        self.assertEqual(w.mic_button._level, 0.)
        self.assertEqual(w.composer.toPlainText(), "Already typed The sky is blue.", w.statusBar().currentMessage())
        self.assertEqual(w.active_model, self.paths["plain"])
        self.assertFalse(self.sent)
        self.assertFalse(self.media_files())
        self.assertIn("--no-mmproj-offload", w.speech.backend.process.arguments())
        w.speech.idle.timeout.emit()
        self.assertFalse(w.speech.backend.running)

    def test_gpu_load_failure_retries_the_recording_on_cpu_without_touching_chat(self):
        self.load("plain")
        self.enable("dictation", "audio")
        w = self.w
        pid = w.engine.llama.process.processId()
        w.composer.setPlainText("Draft")
        with patch.dict(os.environ, {"FAKE_GPU_OOM": "1"}):
            w.mic_button.click()
            w.mic_button.click()
            self.assertTrue(pump(self.app, lambda: "Retrying on CPU" in w.speech_status.text(), 5))
            self.assertTrue(pump(self.app, lambda: not w.speech.dictating))
        self.assertEqual(w.composer.toPlainText(), "Draft The sky is blue.", w.statusBar().currentMessage())
        self.assertEqual(w.engine.llama.process.processId(), pid)
        self.assertFalse(self.sent)
        self.assertIsNone(w.speech._input)
        self.assertTrue(self.card.gpu.isChecked())
        self.assertIn("--no-mmproj-offload", w.speech.backend.process.arguments())
        self.mic.start.assert_called_once()
        w.speech.idle.timeout.emit()
        w.mic_button.click()
        w.mic_button.click()
        self.assertTrue(pump(self.app, lambda: not w.speech.dictating))
        self.assertNotIn("--no-mmproj-offload", w.speech.backend.process.arguments())

    def test_cpu_retry_reuses_audio_and_never_retries_twice(self):
        self.enable("dictation", "audio")
        w = self.w
        backend = w.speech.backend
        seen = []
        def fail(wav):
            seen.append((wav, backend.cpu_only))
            backend.failed.emit("CUDA out of memory")
        with patch.object(backend, "transcribe", side_effect=fail):
            w.mic_button.click()
            w.mic_button.click()
            self.assertTrue(pump(self.app, lambda: not w.speech.dictating))
        self.assertEqual([cpu for _, cpu in seen], [False, True])
        self.assertIs(seen[0][0], seen[1][0])
        self.assertIn("out of memory", w.statusBar().currentMessage())
        self.assertFalse(w.composer.toPlainText())
        self.assertIsNone(w.speech._input)

    def test_cancelling_gpu_fallback_discards_recording(self):
        self.enable("dictation", "audio")
        w = self.w
        with patch.dict(os.environ, {"FAKE_GPU_OOM": "1"}):
            w.mic_button.click()
            w.mic_button.click()
            self.assertTrue(pump(self.app, lambda: "Retrying on CPU" in w.speech_status.text(), 5))
            w.speech_cancel.click()
            self.assertTrue(pump(self.app, lambda: not w.speech.backend.busy))
        self.assertFalse(w.speech._phase)
        self.assertIsNone(w.speech._input)
        self.assertFalse(w.composer.toPlainText())

    def test_read_aloud_falls_back_before_playback_without_repeating_audio(self):
        self.enable("read_aloud", "tts")
        w = self.w
        with patch.dict(os.environ, {"FAKE_GPU_OOM": "1"}), patch.object(w.audio, "read_aloud") as play:
            self.click(1)
            self.assertTrue(pump(self.app, lambda: w.speech._phase == "playing", 8))
            self.assertTrue(w.speech.backend.cpu_only)
            play.assert_called_once()
            w.audio.reading_ended.emit("")
            self.assertFalse(w.speech._phase)

    def test_unrelated_load_error_does_not_trigger_cpu_fallback(self):
        self.enable("dictation", "audio")
        w = self.w
        with patch.object(w.speech.backend, "load", side_effect=RuntimeError("Invalid model")) as load:
            w.mic_button.click()
            w.mic_button.click()
            load.assert_called_once()
        self.assertFalse(w.speech._phase)
        self.assertIn("Invalid model", w.statusBar().currentMessage())

    @unittest.skipUnless(HAVE_MULTIMEDIA, "needs QtMultimedia")
    def test_read_aloud_plays_in_memory_and_resets_at_the_end(self):
        self.enable("read_aloud", "tts")
        self.assertTrue(self.card.gpu.isChecked())
        w = self.w
        log = self.state / "requests.log"
        words = []
        def record_highlight():
            for word in self.highlighted():
                if not words or words[-1] != word: words.append(word)
        w.audio.changed.connect(record_highlight)
        with patch.dict(os.environ, {"FAKE_SPEECH_LOG": str(log)}):
            self.click(1)
            self.assertEqual(self.speakers()[1][1], "Stop reading")
            self.assertTrue(pump(self.app, lambda: w.speech._phase == "playing" or not w.speech._phase))
            self.assertEqual(w.speech._phase, "playing", w.statusBar().currentMessage())
            self.assertTrue(pump(self.app, lambda: not w.speech._phase, 6))
        w.audio.changed.disconnect(record_highlight)
        self.assertEqual(words[0], "The")
        self.assertEqual(words[-1], "blue")  # releasing the clip must not flash the first word again
        self.assertFalse(w.transcript.extraSelections())
        self.assertEqual(self.speakers()[1][1], "Read aloud")
        self.assertEqual(json.loads(log.read_text())["input"], "The sky is blue.")
        self.assertNotIn("--no-mmproj-offload", w.speech.backend.process.arguments())
        self.assertFalse(self.media_files())
        self.assertFalse(self.sent)
        self.assertFalse(w.active_model)
        self.click(0)
        self.click(0)
        self.assertTrue(pump(self.app, lambda: not w.speech.backend.busy))
        self.assertFalse(w.speech._phase)

    @unittest.skipUnless(HAVE_MULTIMEDIA, "needs QtMultimedia")
    def test_reading_pause_and_ten_second_jumps_cross_clip_boundaries(self):
        w = self.w
        speech = w.speech
        speech._reading = w.current_chat["messages"][1]
        speech._reading["content"] = "🌤 The **sky** is blue. The sun is out. Look up."
        w._display_chat()
        speech._set_phase("reading")
        w.transcript.prepare_reading(["The sky is blue.", "The sun is out.", "Look up."])
        clip = pcm_wav(bytes(16000 * 2 * 7), 16000, 1)
        for part in range(1, 4):
            speech._play(dict(part=part, total=3, data=clip))
        self.assertTrue(pump(self.app, lambda: w.audio.reading_position() > 0))
        w.read_pause.click()
        self.assertTrue(speech._paused)
        def skip(control):
            QTest.mouseClick(control, Qt.MouseButton.LeftButton)
            QTest.mouseMove(w.composer)
            self.assertFalse(control.hasFocus())
            self.assertFalse(control.isDown())
        skip(w.read_back)
        self.assertEqual(self.highlighted(), ["The"])
        speech.seek_reading(3000)
        self.assertEqual(self.highlighted(), ["sky"])
        w.read_back.click()
        skip(w.read_forward)
        self.assertEqual(speech._clip_index, 1)
        self.assertTrue(pump(self.app, lambda: w.audio.preview_state()[0] and w.audio._pending_ms is None))
        self.assertAlmostEqual(w.audio.reading_position(), 3000, delta=100)
        self.assertEqual(self.highlighted(), ["sun"])
        w.transcript.restyle()
        self.assertEqual(self.highlighted(), ["sun"])
        w.read_back.click()
        self.assertEqual(speech._clip_index, 0)
        self.assertEqual(self.highlighted(), ["The"])
        w.read_pause.click()
        self.assertTrue(pump(self.app, lambda: w.audio.reading_position() > 0))
        w.speech_cancel.click()
        self.assertFalse(speech._clips)
        self.assertTrue(w.read_pause.isHidden())
        self.assertEqual(self.highlighted(), [])

    def test_read_aloud_starts_early_and_drains_ready_audio_in_order(self):
        self.enable("read_aloud", "tts")
        w = self.w
        w.current_chat["messages"][1]["content"] = "The sky is clear and blue today. It is a nice day for a walk."
        w._display_chat()
        played = []
        with patch.dict(os.environ, {"FAKE_SPEECH_DELAY": "0.2"}), \
                patch.object(w.audio, "read_aloud", side_effect=lambda data: played.append(
                    (w.speech_status.text(), w.speech.backend.busy))):
            self.click(1)
            self.assertTrue(pump(self.app, lambda: "Processing, please wait… (1 of 2)" == w.speech_status.text()))
            self.assertTrue(pump(self.app, lambda: not w.speech.backend.busy))
            self.assertEqual(played, [("Reading aloud… (1 of 2)", True)])
            self.assertEqual(self.highlighted(), ["The"])
            w.audio.reading_ended.emit("")
            self.assertTrue(pump(self.app, lambda: len(played) == 2))
            self.assertEqual(played[1], ("Reading aloud… (2 of 2)", False))
            self.assertEqual(self.highlighted(), ["It"])
            w.audio.reading_ended.emit("")
            self.assertFalse(w.speech._phase)
            self.assertFalse(self.media_files())
            self.click(1)
            self.assertTrue(pump(self.app, lambda: len(played) == 3))
            w.audio.reading_ended.emit("")
            self.assertEqual(w.speech_status.text(), "Processing, please wait… (2 of 2)")
            w.audio.clip_requested.emit()
            self.assertTrue(pump(self.app, lambda: not w.speech.backend.busy))
            self.assertFalse(w.speech._phase)
            self.assertEqual(len(played), 3)

    def test_read_aloud_output_failure_stops_synthesis(self):
        self.enable("read_aloud", "tts")
        w = self.w
        w.current_chat["messages"][1]["content"] = "The sky is clear and blue today. It is a nice day for a walk."
        with patch.object(w.audio, "read_aloud", side_effect=lambda data: w.audio.reading_ended.emit("No output")) as play:
            self.click(1)
            self.assertTrue(pump(self.app, lambda: not w.speech.backend.busy))
            play.assert_called_once()
        self.assertFalse(w.speech._phase)
        self.assertIn("No output", w.statusBar().currentMessage())

    def test_whisper_warning_preserves_the_chat_model_and_prevents_recording(self):
        self.load("plain")
        w = self.w
        model = next(m for m in w.models if m["path"] == self.paths["audio"])
        model["architecture"] = "whisper"
        self.assertTrue(self.card.checks["dictation"].isChecked())
        w.preferences["dictation_model"] = model["path"]
        w.mic_button.click()
        self.mic.start.assert_not_called()
        self.assertIn("Whisper", w.statusBar().currentMessage())
        w.statusBar().clearMessage()
        self.assertFalse(w._load_model(model["path"]))
        self.assertIn("Whisper", w.statusBar().currentMessage())
        self.assertEqual(w.active_model, self.paths["plain"])

    def test_switching_chats_discards_recording_and_pending_result(self):
        self.enable("dictation", "audio")
        w = self.w
        w.mic_button.click()
        w._new_chat()
        self.assertFalse(w.speech.dictating)
        self.mic.recorded.emit(b"discarded")
        self.assertFalse(w.speech.backend.busy)
        w.mic_button.click()
        w.mic_button.click()
        self.assertTrue(w.speech.backend.busy)
        w._new_chat()
        self.assertTrue(pump(self.app, lambda: not w.speech.backend.busy))
        w.speech.backend.finished.emit({"text": "late result"})
        self.assertFalse(w.composer.toPlainText())

    def test_settings_only_offers_models_for_each_direction(self):
        def offered(key):
            combo = self.card.models[key]
            return {combo.itemData(i) for i in range(1, combo.count())}
        self.assertEqual(offered("dictation"), {self.paths["audio"]})
        self.assertEqual(offered("read_aloud"), {self.paths[k] for k in ("audio", "tts", "pocket")})
        self.enable("dictation", "audio")
        self.enable("read_aloud", "tts")
        self.w.speech.backend.loaded.emit({"model": self.paths["audio"],
                                           "capabilities": {**capabilities.TEXT_ONLY, "audio_in": True}})
        self.assertNotIn(self.paths["audio"], offered("read_aloud"))
        self.assertEqual(self.card.models["dictation"].currentData(), self.paths["audio"])
        self.assertEqual(self.card.models["read_aloud"].currentData(), self.paths["tts"])
        self.w.speech.backend.loaded.emit({"model": self.paths["audio"], "capabilities": capabilities.TEXT_ONLY})
        self.assertFalse(offered("dictation"))
        self.assertFalse(self.card.models["dictation"].isEnabled())
        self.assertIn("No compatible", self.card.models["dictation"].currentText())
        self.w.mic_button.click()
        self.mic.start.assert_not_called()

    def test_missing_selection_runtime_and_incompatible_model(self):
        w = self.w
        self.assertTrue(self.card.checks["dictation"].isChecked())
        w.mic_button.click()
        self.assertIn("Runtimes", w.statusBar().currentMessage())
        # An older setting can still point to an unsupported model. Hide it and refuse capture.
        w.preferences["dictation_model"] = self.paths["plain"]
        w._refresh_speech_card()
        self.assertFalse(self.card.models["dictation"].currentData())
        w.mic_button.click()
        self.assertIn("compatible", w.statusBar().currentMessage())
        self.enable("dictation", "audio")
        with patch.object(w.runtimes, "resolve", return_value=None):
            w.mic_button.click()
            self.assertIn("Runtimes", w.statusBar().currentMessage())
        self.mic.start.assert_not_called()
        # Simulate a model whose runtime disagrees with its on-disk encoder metadata.
        w.speech.backend.projectors.clear()
        w.speech.backend.load = lambda path: w.speech.backend.loaded.emit({"model": path, "capabilities": capabilities.TEXT_ONLY})
        w.mic_button.click()
        w.mic_button.click()
        self.assertTrue(pump(self.app, lambda: not w.speech.dictating))
        self.assertIn("cannot transcribe", w.statusBar().currentMessage())
        self.assertFalse(w.composer.toPlainText())
