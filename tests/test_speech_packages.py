"""Independent of internet, drivers, hardware and user downloads."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from gui.backends.local_speech import LocalSpeech, piper_config
from gui.library import delete_files, deletion_plan
from gui.microphone import pcm_wav
from gui.speech_packages import File, Installer, MODELS, Package, SpeechPackages, STARTER_MODELS, runtime_packages
from gui.whisper_worker import samples
from gui.huggingface import Repo, matches_task, STT, TTS

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_multimodal_window import WindowCase, pump


def archive():
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as out:
        out.writestr("piper/piper", "test")
    return data.getvalue()


def resource(name, data):
    return File("https://example.test/" + name, len(data), hashlib.sha256(data).hexdigest())


class PackageTests(unittest.TestCase):
    def test_piper_voice_links_keep_their_targets(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            directory = root / "Models" / "Piper"
            directory.mkdir(parents=True)
            for suffix in (".onnx", ".onnx.json"):
                target = root / ("original" + suffix)
                target.write_bytes(b"keep")
                try: (directory / ("alias" + suffix)).symlink_to(target)
                except OSError: self.skipTest("Cannot create symbolic links")
            manager = SpeechPackages(root)
            voice, = manager.voices()
            self.assertEqual(voice["path"], str(directory / "alias.onnx"))
            self.assertFalse(delete_files(deletion_plan(voice)["files"]))
            self.assertFalse(list(directory.iterdir()))
            for suffix in (".onnx", ".onnx.json"):
                self.assertEqual((root / ("original" + suffix)).read_bytes(), b"keep")

    def test_piper_compatibility_preserves_original_and_all_single_codepoints(self):
        with tempfile.TemporaryDirectory() as folder:
            voice = Path(folder) / "ryan.onnx"
            config = Path(str(voice) + ".json")
            original = {"phoneme_id_map": {"a": [2], "ɪ": [3], "aɪ": [4]}, "audio": {"sample_rate": 22050}}
            config.write_text(json.dumps(original))
            temp = piper_config(voice)
            self.assertEqual(json.loads(config.read_text()), original)
            del original["phoneme_id_map"]["aɪ"]
            self.assertEqual(json.loads(Path(temp.fileName()).read_text(encoding="utf-8")), original)
            config.write_text(json.dumps(original))
            self.assertIsNone(piper_config(voice))
            config.write_text(json.dumps({"phoneme_id_map": {"aɪ": [4]}}))
            with self.assertRaisesRegex(ValueError, "unsupported"):
                piper_config(voice)

    def test_catalog(self):
        for platform in ("linux", "windows"):
            runtimes = runtime_packages((platform, "x64"))
            self.assertEqual(set(runtimes), {"whisper", "piper"})
            for package in (*runtimes.values(), *MODELS):
                for asset in package.files:
                    self.assertRegex(asset.digest, "^[0-9a-f]{64}$")
                    self.assertGreater(asset.size, 0)
                    self.assertTrue(asset.url.startswith("https://"))
        for model in MODELS:
            if model.engine == "piper": self.assertEqual(model.files[1].name, model.files[0].name + ".json")
        self.assertEqual(runtime_packages(("linux", "other")), {})
        repo = Repo("handy-computer/whisper-small-gguf", pipeline=STT, architecture="whisper")
        self.assertTrue(matches_task(repo, STT))
        self.assertFalse(matches_task(repo, TTS))

    def test_bad_digest_leaves_no_partial_model(self):
        with tempfile.TemporaryDirectory() as root:
            package = Package("piper", "voice", "Voice", (resource("x.onnx", b"abc"), resource("x.onnx.json", b"def")))
            manager = SpeechPackages(Path(root))
            job = Installer(package, manager.folder(package), manager)
            with patch("urllib.request.urlopen", side_effect=[io.BytesIO(b"abc"), io.BytesIO(b"bad")]):
                job.run()
            self.assertIn("verification", job.error)
            self.assertEqual(list(job.target.parent.iterdir()), [])

    def test_mono_stereo_resampling(self):
        for rate in [16000, 44100, 48000]:
            frames = b"\x00\x40\x00\x00" * (rate // 10)
            pcm = samples(pcm_wav(frames, rate, 2))
            self.assertEqual(len(pcm), 1600)
            self.assertEqual(set(pcm), {0.25})
        with self.assertRaises(ValueError): samples(pcm_wav(b"", 16000, 1))


class LocalSpeechTests(WindowCase):
    def setUp(self):
        super().setUp()
        self.assertTrue(pump(self.app, lambda: not self.w._initial_discovery))
        self.manager = self.w.speech_packages
        self.card = self.w.runtimes_page.speech_card

    def install(self, engine):
        package = self.manager.runtimes[engine]
        folder = self.manager.folder(package)
        folder.mkdir(parents=True)
        (folder / package.binary).write_bytes(b"stub")
        (folder / ".installed").write_text(package.files[0].digest)
        model = next(m for m in MODELS if m.engine == engine)
        folder = self.manager.folder(model)
        folder.mkdir(parents=True)
        for f in model.files: (folder / f.name).write_bytes(b"stub")
        return str((folder / model.files[0].name).resolve())

    def test_library_search_filter_and_speech_file_management(self):
        w = self.w
        voice, stt = self.install("piper"), self.install("whisper")
        other = Path(voice).with_name("other.onnx")
        other.write_bytes(b"other")
        for path in (voice, stt):
            self.manager._record(self.manager.package_for_path(path), "done")
        w._show_page(7)
        page = w.my_models_page
        def visible():
            return {path for path, row in page._by_path.items() if not row.isHidden()}
        audio = self.paths["audio"]
        self.assertEqual(page._group(page._by_path[audio].rec), "gguf")
        for key in ("read_aloud", "dictation", "gguf"):
            page.modality.setCurrentIndex(0)
            page.filter.setCurrentIndex(0)
            selector = page.filter if key == "gguf" else page.modality
            self.assertGreaterEqual(selector.findData(key), 0)
            selector.setCurrentIndex(selector.findData(key))
            self.assertIn(audio, visible())
            self.assertEqual(voice in visible(), key == "read_aloud")
            self.assertEqual(stt in visible(), key != "read_aloud")
        page.filter.setCurrentIndex(page.filter.findData("piper"))
        self.assertEqual(visible(), {voice, str(other)})
        page.modality.setCurrentIndex(page.modality.findData("chat"))
        self.assertFalse(visible())
        page.filter.setCurrentIndex(0)
        self.assertIn(audio, visible())
        self.assertNotIn(stt, visible())
        page.modality.setCurrentIndex(0)
        page.search.setText("pIPer  onnx")
        self.assertEqual(visible(), {voice, str(other)})
        self.assertFalse(page._by_path[str(other)].load_button.isEnabled())
        page.search.setText("no-match-here")
        self.assertFalse(visible())
        self.assertIn("No matches", page.intro.text())
        page.search.clear()
        for path in (voice, stt):
            page._by_path[path].load_button.click()
            self.assertEqual(page._by_path[path].load_button.text(), "Selected")
        self.assertEqual(w.preferences["piper_model"], voice)
        self.assertEqual(w.preferences["whisper_model"], stt)
        self.assertFalse(w.preferences.get("dictation"))
        w._ask_delete_model(voice)
        prompt = w.delete_prompt
        self.assertIn(Path(voice).name + ".json", prompt.files.toPlainText())
        prompt.cancel_button.click()
        self.assertTrue(Path(voice).is_file())
        for path in (voice, stt):
            self.assertEqual(w.preferences["whisper_model"], stt)
            w._ask_delete_model(path)
            prompt.delete_button.click()
            self.assertFalse(Path(path).exists())
            self.assertNotIn(path, page._by_path)
        self.assertFalse(Path(voice + ".json").exists())
        self.assertTrue(other.is_file())
        self.assertTrue(self.manager.binary("piper"))
        self.assertTrue(self.manager.binary("whisper"))
        self.assertFalse(w.preferences["piper_model"])
        self.assertFalse(w.preferences["whisper_model"])
        self.assertFalse(w.downloads_page.records())

    def test_chat_model_with_both_speech_actions_keeps_load_button(self):
        from PySide6.QtWidgets import QMenu
        w = self.w
        w._show_page(7)
        path = self.paths["audio"]
        page = w.my_models_page
        page.search.setText("lfm3")
        for action, feature in (("Use for dictation", "dictation"), ("Use for read aloud", "read_aloud")):
            class Menu(QMenu):
                def exec(menu, *args):
                    return next(a for a in menu.actions() if a.text() == action)
            with patch("gui.models_pages.QMenu", Menu):
                page._by_path[path].more_button.click()
            self.assertEqual(w.preferences[feature + "_model"], path)
            self.assertEqual(page._by_path[path].load_button.text(), "Load")
        self.assertEqual(page._by_path[path].rec["selected"], ("dictation", "read_aloud"))

    def test_whisper_language_is_optional_and_saved(self):
        model = self.install("whisper")
        lang = self.card.language
        self.assertTrue(lang.isHidden())
        self.card.engines["dictation"].setCurrentIndex(1)
        self.assertFalse(lang.isHidden())
        self.assertEqual(lang.currentData(), "")
        lang.setCurrentIndex(lang.findData("en"))
        self.w._refresh_speech_card()
        self.assertEqual(lang.currentData(), "en")
        saved = json.loads((self.state / "settings.json").read_text())
        local = self.w.speech.local
        with patch.object(local, "_start") as start:
            local.transcribe(self.manager.binary("whisper"), model, b"wav", saved["whisper_language"])
            self.assertEqual(start.call_args.args[1][-2:], ["--whisper-language", "en"])

    def test_starter_never_overwrites_a_choice_or_enables_speech(self):
        self.install("piper")
        self.w.preferences["read_aloud_engine"] = "llama"
        self.manager.enqueue_runtime(self.manager.runtimes["piper"], include_model=True)
        self.assertIsNone(self.manager.worker)
        self.assertEqual(self.w.preferences["read_aloud_engine"], "llama")
        self.assertFalse(self.w.preferences.get("read_aloud"))
        self.w._refresh_speech_card()
        _, combo, use = self.card.rows["piper"]
        self.assertEqual(combo.currentData(), STARTER_MODELS["piper"])
        use.click()
        self.assertEqual(use.text(), "Selected")
        self.assertFalse(use.isEnabled())
        self.assertEqual(self.w.preferences["read_aloud_engine"], "piper")
        self.assertFalse(self.w.preferences.get("read_aloud"))

    def test_failed_runtime_drops_starter_and_runtime_only_retry_skips_voice(self):
        data = archive()
        package = Package("piper", "piper-test", "Piper", (resource("test.zip", data),), "piper")
        self.manager.runtimes["piper"] = package
        with patch("urllib.request.urlopen", side_effect=[OSError("offline"), io.BytesIO(data)]) as fetch:
            self.manager.enqueue_runtime(package, include_model=True)
            self.assertTrue(pump(self.app, lambda: not self.manager.worker))
            self.assertEqual(fetch.call_count, 1)
            self.assertEqual({r["state"] for r in self.w.downloads_page.records()}, {"failed"})
            self.manager.enqueue_runtime(package)
            self.assertTrue(pump(self.app, lambda: not self.manager.worker))
            self.assertEqual(fetch.call_count, 2)
        self.assertTrue(self.manager.installed(package))
        self.assertFalse(self.manager.installed(STARTER_MODELS["piper"]))

    def test_runtime_page_and_download_history(self):
        data = archive()
        package = Package("piper", "piper-test", "Piper", (resource("test.zip", data),), "piper")
        self.manager.runtimes["piper"] = package
        self.w.settings_page.manage_speech.click()
        self.assertEqual(self.w.pages.currentIndex(), 6)
        card = self.w.runtimes_page.speech_card
        button, combo, get = card.rows["piper"]
        self.assertEqual(combo.currentData().engine, "piper")
        with patch("urllib.request.urlopen", return_value=io.BytesIO(data)):
            button.click()
            self.assertTrue(self.w._downloads_running())
            self.assertTrue(pump(self.app, lambda: not self.manager.worker))
        self.assertTrue(self.manager.binary("piper"))
        self.assertEqual(self.w.downloads_page.records()[0]["state"], "done")
        self.manager.remove(package)
        self.assertIsNone(self.manager.binary("piper"))
        self.assertTrue(card.isVisible())
        self.assertTrue(self.w.runtimes_page.runtime_card.isVisible())
        self.assertLess(button.mapTo(card, button.rect().topLeft()).y(),
                        card.engines["read_aloud"].mapTo(card, card.engines["read_aloud"].rect().topLeft()).y())

    def test_independent_engines_preserve_preferences_and_work_without_llama(self):
        w = self.w
        card = self.card
        for key, provider in (("dictation", "whisper"), ("read_aloud", "piper")):
            path = self.install(provider)
            self.assertTrue(card.checks[key].isChecked())
            combo = card.models[key]
            combo.setCurrentIndex(combo.findData(self.paths["audio"]))
            selector = card.engines[key]
            selector.setCurrentIndex(1)
            self.assertEqual(combo.count(), 2)
            combo.setCurrentIndex(1)
            self.assertEqual(w.preferences[provider + "_model"], path)
            selector.setCurrentIndex(0)
            self.assertEqual(combo.currentData(), self.paths["audio"])
            selector.setCurrentIndex(1)
            self.assertEqual(combo.currentData(), path)
        self.assertFalse(card.gpu.isEnabled())
        saved = json.loads((self.state / "settings.json").read_text())
        self.assertEqual(saved["dictation_engine"], "whisper")
        self.assertEqual(saved["read_aloud_engine"], "piper")
        w.runtimes.resolve = lambda: None
        mic = w.speech.mic
        wav = pcm_wav(bytes(1600), 16000, 1)
        with patch.object(mic, "start", side_effect=mic.started.emit), patch.object(mic, "finish", side_effect=lambda: mic.recorded.emit(wav)), \
                patch.object(w.speech.local, "transcribe") as call:
            w.mic_button.click()
            w.mic_button.click()
            call.assert_called_once_with(self.manager.binary("whisper"), saved["whisper_model"], wav, "")
            w.speech.local.finished.emit({"text": "What is two plus two?"})
        self.assertEqual(w.composer.toPlainText(), "What is two plus two?")
        self.assertFalse(self.sent)
        w.current_chat["messages"] = [{"role": "user", "content": "Hello **world**."}]
        with patch.object(w.speech.local, "speak") as speak:
            w.speech.read_aloud(0)
            speak.assert_called_once_with(self.manager.binary("piper"), saved["piper_model"], "Hello world.")
            w.speech.cancel()
        self.assertFalse(w.speech.backend.running)

    def test_missing_runtime_and_incomplete_voice(self):
        card = self.card
        self.assertTrue(card.checks["dictation"].isChecked())
        card.engines["dictation"].setCurrentIndex(1)
        with patch.object(self.w.speech.mic, "start") as start:
            self.w.mic_button.click()
            start.assert_not_called()
        self.assertIn("Whisper", self.w.statusBar().currentMessage())
        voice = self.install("piper")
        Path(voice + ".json").unlink()
        card.engines["read_aloud"].setCurrentIndex(1)
        self.assertEqual(card.models["read_aloud"].count(), 1)

    def test_multi_clip_stream_and_cancel(self):
        local = LocalSpeech(self.w)
        clips, done, errors = [], [], []
        local.audio.connect(clips.append)
        local.finished.connect(done.append)
        local.failed.connect(errors.append)
        wav = pcm_wav(bytes(2000), 16000, 1)
        local._start(sys.executable, ["-c", "import sys;sys.stdout.buffer.write(sys.stdin.buffer.read())"], wav*2, 2)
        self.assertTrue(pump(self.app, lambda: local.process is None))
        self.assertEqual(clips, [dict(data=wav, part=i, total=2) for i in (1, 2)])
        self.assertEqual(done, [{}])
        local._start(sys.executable, ["-c", "print('broken audio')"], b"", 1)
        self.assertTrue(pump(self.app, lambda: local.process is None))
        self.assertEqual(len(errors), 1)
        local._start(sys.executable, ["-c", "import time;time.sleep(10)"], b"", 0)
        local.cancel()
        local.close()
        self.assertEqual(len(errors), 1)
        self.assertEqual(done, [{}])

    def test_piper_file_output_keeps_windows_line_endings_out_of_samples(self):
        local = LocalSpeech(self.w)
        wav = pcm_wav(b"\r\n\x00\n" * 400, 22050, 1)
        clips, errors = [], []
        local.audio.connect(clips.append)
        local.failed.connect(errors.append)
        voice = self.install("piper")
        script = r"""
import json, sys
from pathlib import Path
for line in sys.stdin:
    path = json.loads(line)["output_file"]
    Path(path).write_bytes(bytes.fromhex(sys.argv[1]))
    sys.stdout.buffer.write(path.encode() + b'\r\n')
    sys.stdout.buffer.flush()
"""
        start = local._start
        def launch(program, args, data, parts, config, directory):
            self.assertIn("--json-input", args)
            self.assertGreater(parts, 1)
            start(sys.executable, ["-c", script, wav.hex()], data, parts, config, directory)
        with patch("gui.backends.local_speech.PIPER_FILE_OUTPUT", True), patch.object(local, "_start", launch), \
                patch("gui.backends.local_speech.piper_config", return_value=None):
            local.speak("piper.exe", voice, "A sentence for the reader. " * 18)
        self.assertTrue(pump(self.app, lambda: local.process is None))
        self.assertEqual(errors, [])
        self.assertGreater(len(clips), 1)
        self.assertEqual(clips, [dict(data=wav, part=i+1, total=len(clips)) for i in range(len(clips))])

    def _moonshine(self):
        whisper = self.install("whisper")
        package = next(m for m in MODELS if m.engine == "moonshine")
        folder = self.manager.folder(package)
        folder.mkdir(parents=True)
        model = folder / package.files[0].name
        model.write_bytes(b"model")
        self.assertTrue(self.card.checks["dictation"].isChecked())
        selector = self.card.engines["dictation"]
        selector.setCurrentIndex(selector.findData("whisper"))
        self.card.models["dictation"].setCurrentIndex(1)
        self.w._show_page(7)
        self.w.my_models_page._by_path[str(model)].load_button.click()
        self.w._show_page(0)
        return whisper, str(model)

    def test_moonshine_shares_runtime_and_switching_back_preserves_whisper(self):
        whisper, model = self._moonshine()
        self.assertEqual(self.manager.binary("whisper"), self.manager.binary("moonshine"))
        self.assertEqual(self.w.preferences["moonshine_model"], model)
        self.assertTrue(self.card.language.isHidden())
        self.assertFalse(self.card.live_note.isHidden())
        combo = self.card.models["dictation"]
        self.assertEqual(combo.currentData(), model)
        self.assertEqual(combo.findData(whisper), -1)
        selector = self.card.engines["dictation"]
        selector.setCurrentIndex(selector.findData("whisper"))
        self.assertEqual(combo.currentData(), whisper)
        self.assertEqual(combo.findData(model), -1)
        self.assertFalse(self.card.language.isHidden())
        self.assertEqual(self.w.preferences["moonshine_model"], model)
        self.w._show_page(7)
        self.w._ask_delete_model(model)
        self.w.delete_prompt.delete_button.click()
        self.assertFalse(Path(model).exists())
        self.assertEqual(self.w.preferences["whisper_model"], whisper)
        self.assertTrue(self.manager.binary("moonshine"))

    def test_live_updates_are_replaced_and_cancel_restores_original_draft(self):
        self._moonshine()
        w = self.w
        local, mic = w.speech.local, w.speech.mic
        def start(streaming=False):
            self.assertTrue(streaming)
            mic.stream_started.emit(16000, 1)
            mic.started.emit()
        w.composer.setPlainText("Draft 👋")
        with patch.object(mic, "start", side_effect=start), patch.object(local, "start_stream") as opened, \
                patch.object(mic, "finish", side_effect=lambda: mic.recorded.emit(b"")), patch.object(local, "finish_stream") as stop:
            w.mic_button.click()
            opened.assert_called_once()
            self.assertTrue(w.composer.isReadOnly())
            local.partial.emit("Hello word", "Hello ")
            self.assertEqual(w.composer.toPlainText(), "Draft 👋 Hello word")
            selections = w.composer.extraSelections()
            self.assertEqual(selections[0].cursor.selectedText(), "word")
            w.speech_cancel.click()
            self.assertEqual(w.composer.toPlainText(), "Draft 👋")
            self.assertFalse(w.composer.isReadOnly())
            self.assertFalse(w.composer.extraSelections())
            w.mic_button.click()
            local.partial.emit("Hello word", "Hello ")
            local.partial.emit("Hello world", "Hello ")
            w.mic_button.click()
            stop.assert_called_once()
            local.finished.emit({"text": "Hello world!"})
            self.assertFalse(w.composer.isReadOnly())
            self.assertFalse(w.composer.extraSelections())
            self.assertEqual(w.composer.toPlainText(), "Draft 👋 Hello world!")
            w.composer.undo()
            self.assertEqual(w.composer.toPlainText(), "Draft 👋")
            w.mic_button.click()
            local.partial.emit("Wrong chat", "")
            w._new_chat()
            local.partial.emit("Too late", "")
            self.assertFalse(w.composer.toPlainText())
            self.assertFalse(self.sent)

    def test_streaming_pipe_delivers_partial_before_eof_and_final_only_after(self):
        local = self.w.speech.local
        partial, done, errors = [], [], []
        local.partial.connect(lambda a, b: partial.append((a, b)))
        local.finished.connect(done.append)
        local.failed.connect(errors.append)
        code = ('import sys,json; assert sys.stdin.buffer.read(4)==b"aaaa"; '
                'print(json.dumps(["one two","one ",False]),flush=True); '
                'assert sys.stdin.buffer.read()==b"tail"; print(json.dumps(["one two.","one two.",True]))')
        local._start(sys.executable, ["-c", code], None, 0)
        local.feed(b"aaaa")
        self.assertTrue(pump(self.app, lambda: bool(partial), 4))
        self.assertFalse(done)
        self.assertEqual(partial, [("one two", "one ")])
        local.feed(b"tail")
        local.finish_stream()
        self.assertTrue(pump(self.app, lambda: local.process is None))
        self.assertFalse(errors)
        self.assertEqual(done, [{"text": "one two."}])

    def test_microphone_chunks_preserve_order_and_partial_frames(self):
        from PySide6.QtCore import QBuffer, QIODevice
        mic = self.w.speech.mic
        chunks = []
        mic.chunk.connect(chunks.append)
        mic._buffer = QBuffer(mic)
        mic._buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        mic._sent = 0
        mic._frame_bytes = 4
        for block in (b"ab", b"cde", b"fghij"):
            mic._buffer.write(block)
            mic._flush_pcm()
        mic._send_pcm(mic._buffer.data() + b"kl")
        self.assertEqual(chunks, [b"abcd", b"efgh", b"ijkl"])
