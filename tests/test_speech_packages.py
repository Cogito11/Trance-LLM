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
from gui.speech_packages import File, Installer, MODELS, Package, SpeechPackages, runtime_packages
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
        self.card = self.w.settings_page.speech_card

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
        for key in ("read_aloud", "dictation", "gguf"):
            page.filter.setCurrentIndex(page.filter.findData(key))
            self.assertIn(audio, visible())
            self.assertEqual(voice in visible(), key == "read_aloud")
            self.assertEqual(stt in visible(), key != "read_aloud")
        page.filter.setCurrentIndex(0)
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

    def test_runtime_page_and_download_history(self):
        data = archive()
        package = Package("piper", "piper-test", "Piper", (resource("test.zip", data),), "piper")
        self.manager.runtimes = {"piper": package}
        self.card.manage.click()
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
        card.settings.click()
        self.assertEqual(self.w.pages.currentIndex(), 5)

    def test_independent_engines_preserve_preferences_and_work_without_llama(self):
        w = self.w
        card = self.card
        for key, provider in (("dictation", "whisper"), ("read_aloud", "piper")):
            path = self.install(provider)
            card.checks[key].click()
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
        card.checks["dictation"].click()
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
