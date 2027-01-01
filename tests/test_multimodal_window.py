"""Pictures and speech in the real window: attaching, sending, replies with audio, playback, clean-up and the guard rails.

The window runs against tests/fake_llama_server.py. A model's file name decides what that fake reports (``vl`` sees,
``audio`` hears and speaks, ``tts`` only speaks) exactly as the real server's answer follows from its projector, and the
projector files on disk carry real ``clip.*`` metadata. Playback uses QtMultimedia without an audio device (TRANCE_AUDIO=silent).
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QMimeData, QPoint, QUrl, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_gguf import chat_model, kv_bool, kv_str, write as write_gguf  # noqa: E402
from qt_cleanup import destroy_windows  # noqa: E402

from gui.chat_store import ChatStore
from gui import media, theme  # noqa: E402
from gui.app import MainWindow  # noqa: E402
from gui.attachments import MAX_PICTURES  # noqa: E402
from gui.gguf import read_gguf_info  # noqa: E402
from gui.runtimes import RuntimeInfo  # noqa: E402
from gui.storage import read_json  # noqa: E402

HERE = Path(__file__).resolve().parent
FAKE_ENGINE, FAKE_SERVER = HERE / "fake_engine.py", HERE / "fake_llama_server.py"
RUNTIME = RuntimeInfo(FAKE_SERVER, "custom", "b4242", "fake")

try:
    import PySide6.QtMultimedia  # noqa: F401
    HAVE_MULTIMEDIA = True
except ImportError:
    HAVE_MULTIMEDIA = False


def pump(app, condition, timeout=25.0):
    end = time.monotonic() + timeout
    while not condition() and time.monotonic() < end:
        app.processEvents(); time.sleep(0.005)
    return condition()


def picture(path: Path, size=(64, 48), color="#4aa3a2") -> str:
    image = QImage(*size, QImage.Format.Format_RGB32); image.fill(QColor(color)); image.save(str(path)); return str(path)


class WindowCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="trance-mm-")
        root = Path(self.temp.name); self.state, self.models, self.pics = root / "state", root / "models", root / "pics"
        self.models.mkdir(); self.pics.mkdir()
        env = patch.dict(os.environ, {"TRANCE_AUDIO": "silent", "FAKE_ENGINE_LOAD_SECONDS": "0.1"}); env.start(); self.addCleanup(env.stop)
        infos, self.paths = [], {}
        for key, name, title, projector, flags in (
                ("vl", "Qwen3-VL-4B-Q4_K_M.gguf", "Qwen3 VL 4B", "mmproj-Qwen3-VL-4B-Q8_0.gguf", dict(vision=True)),
                ("audio", "LFM3-Audio-2B-Q4_K_M.gguf", "LFM3 Audio 2B", "mmproj-LFM3-Audio-2B-Q8_0.gguf", dict(audio=True)),
                ("tts", "Kokoro-TTS-Q8_0.gguf", "Kokoro TTS", "mmproj-Kokoro-TTS-Q8_0.gguf", {}),
                ("pocket", "Pocket-TTS-Q8_0.gguf", "Pocket TTS", "mmproj-Pocket-TTS-Q8_0.gguf", {}),
                ("plain", "Llama-3B-Q4_K_M.gguf", "Llama 3B", None, {})):
            model = write_gguf(self.models / name, *chat_model(title, "llama", 8192, 15))
            if projector:
                write_gguf(self.models / projector, kv_str("general.architecture", "clip"), kv_bool("clip.has_vision_encoder", bool(flags.get("vision"))),
                           kv_bool("clip.has_audio_encoder", bool(flags.get("audio"))))
            infos.append(read_gguf_info(model)); self.paths[key] = str(model.resolve())
        self.patches = [patch("gui.app.latest_run", return_value=None), patch("gui.app.discover_models", return_value=[]), patch("gui.app.discover_gguf", return_value=infos)]
        for p in self.patches: p.start()
        self.w = MainWindow(state_dir=self.state, binary=FAKE_ENGINE); self.w.timer.stop()
        self.w.runtimes.resolve = lambda: RUNTIME; self.w.engine.llama._resolver = lambda: RUNTIME
        self.w.show()
        self.sent = []                                                  # (model, prompt, settings) of every request the window made
        real = self.w.engine.generate
        self.w.engine.generate = lambda model, prompt, settings: (self.sent.append((model, prompt, settings)), real(model, prompt, settings))[1]

    def tearDown(self):
        self.w.close(); destroy_windows(); self.app.processEvents()
        for p in reversed(self.patches): p.stop()
        theme_sheet = theme.apply_palette(theme.DEFAULT_PALETTE)
        if self.app.styleSheet() != theme_sheet: self.app.setStyleSheet(theme_sheet)
        self.temp.cleanup()

    # ---- helpers
    def load(self, key):
        self.w._load_model(self.paths[key])
        self.assertTrue(pump(self.app, lambda: self.w.active_model == self.paths[key] and not self.w._loading_model and not self.w.engine.busy), "model did not load")
        self.app.processEvents()

    def idle(self):
        self.assertTrue(pump(self.app, lambda: not self.w.engine.busy and self.w.operation is None), "window stayed busy"); self.app.processEvents()

    def send(self, text):
        self.w.composer.setPlainText(text); self.w._send_chat(); self.idle()
        return self.w.current_chat["messages"]

    def pic(self, name="a.png", **kw):
        return picture(self.pics / name, **kw)

    def media_files(self):
        folder = media.media_dir(self.state)
        return sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []


class AttachTests(WindowCase):
    def test_the_attach_button_follows_what_the_loaded_model_can_read(self):
        w = self.w
        self.assertFalse(w.attach_button.isEnabled()); self.assertIn("Load a model", w.attach_button.toolTip())   # nothing loaded
        self.load("plain"); self.assertTrue(w.attach_button.isEnabled())                                           # text files work with any model that writes
        self.assertIn("can\u2019t read pictures", w.attach_button.toolTip())
        self.load("vl"); self.assertTrue(w.attach_button.isEnabled()); self.assertIn("pictures or text files", w.attach_button.toolTip())
        self.load("tts"); self.assertFalse(w.attach_button.isEnabled())                                            # only speaks: nothing to attach

    def test_a_model_that_cannot_see_refuses_pictures_and_stores_nothing(self):
        self.load("plain")
        self.w._attach_pictures([self.pic()])
        self.assertEqual(self.w.pending_images, []); self.assertEqual(self.media_files(), [])
        self.assertIn("can\u2019t read pictures", self.w.statusBar().currentMessage())

    def test_attached_pictures_show_in_the_strip_and_ride_with_the_message(self):
        w = self.w; self.load("vl")
        w._attach_pictures([self.pic("a.png"), self.pic("b.png", color="#e8553a")])
        self.assertEqual([i["name"] for i in w.pending_images], ["a.png", "b.png"]); self.assertTrue(w.attachment_strip.isVisibleTo(w))
        messages = self.send("What is in these?")
        self.assertEqual([i["name"] for i in messages[0]["images"]], ["a.png", "b.png"])
        self.assertEqual(w.pending_images, []); self.assertFalse(w.attachment_strip.isVisibleTo(w))                # the box is empty again
        model, prompt, settings = self.sent[-1]
        parts = prompt[-1]["content"]
        self.assertEqual([p["type"] for p in parts], ["image_url", "image_url", "text"])                           # pictures first, then the words
        self.assertTrue(parts[0]["image_url"]["url"].startswith("data:image/png;base64,")); self.assertEqual(parts[2]["text"], "What is in these?")
        self.assertNotIn("speech", settings)
        self.assertEqual(messages[1]["content"], "Hello from the fake server."); self.assertEqual(len(self.media_files()), 2)

    def test_pictures_stay_in_the_conversation_for_later_questions(self):
        w = self.w; self.load("vl")
        w._attach_pictures([self.pic()]); self.send("first question")
        self.send("and a follow-up")
        prompt = self.sent[-1][1]
        self.assertEqual([t["role"] for t in prompt], ["user", "assistant", "user"])
        self.assertEqual([p["type"] for p in prompt[0]["content"]], ["image_url", "text"]); self.assertEqual(prompt[2]["content"], "and a follow-up")

    def test_a_picture_alone_is_a_message_and_a_text_model_never_receives_it(self):
        w = self.w; self.load("vl")
        w._attach_pictures([self.pic()]); messages = self.send("")
        self.assertEqual((messages[0]["content"], len(messages[0]["images"])), ("", 1)); self.assertEqual(w.current_chat["title"], "Picture chat")
        prompt, left_out = w._expand_pictures([{"role": "user", "content": "", "images": ["x.png"]}, {"role": "assistant", "content": "ok"},
                                               {"role": "user", "content": "now?", "images": ["y.png", "z.png"]}], vision=False)
        self.assertEqual(prompt, [{"role": "user", "content": "[picture]"}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "now?"}]); self.assertEqual(left_out, 3)

    def test_changing_to_a_model_that_cannot_see_drops_pictures_waiting_in_the_box(self):
        w = self.w; self.load("vl"); w._attach_pictures([self.pic()]); self.assertEqual(len(w.pending_images), 1)
        self.load("plain"); self.assertEqual(w.pending_images, []); self.assertFalse(w.attachment_strip.isVisibleTo(w))

    def test_a_chat_with_pictures_continues_with_a_text_model_and_says_what_was_left_out(self):
        w = self.w; self.load("vl"); w._attach_pictures([self.pic()]); self.send("describe")
        self.load("plain"); self.send("thanks")
        prompt = self.sent[-1][1]
        self.assertTrue(all(isinstance(t["content"], str) for t in prompt))
        self.assertIn("1 picture left out (this model can\u2019t read pictures)", w.current_chat["messages"][-1]["note"])     # stays on the reply, not on a status bar that is soon replaced

    def test_at_most_six_pictures_and_unreadable_files_are_refused_politely(self):
        w = self.w; self.load("vl")
        w._attach_pictures([self.pic(f"{i}.png") for i in range(MAX_PICTURES + 2)])
        self.assertEqual(len(w.pending_images), MAX_PICTURES); self.assertIn(f"At most {MAX_PICTURES}", w.statusBar().currentMessage())
        w._clear_pictures(); self.w._collect_media()
        junk = self.pics / "notes.png"; junk.write_text("this is not an image")
        w._attach_pictures([str(junk)]); self.assertEqual(w.pending_images, []); self.assertIn("not a picture", w.statusBar().currentMessage())

    def test_removing_a_picture_deletes_its_file(self):
        w = self.w; self.load("vl"); w._attach_pictures([self.pic("a.png"), self.pic("b.png")])
        self.assertEqual(len(self.media_files()), 2)
        w.attachment_strip.removed.emit(0)
        self.assertEqual([i["name"] for i in w.pending_images], ["b.png"]); self.assertEqual(len(self.media_files()), 1)

    def test_a_large_or_webp_picture_is_made_ready_for_llama_cpp(self):
        from gui.attachments import MAX_SIDE, load_picture
        big = picture(self.pics / "big.png", size=(MAX_SIDE * 2, 400))
        loaded = load_picture(big); self.assertEqual(loaded["width"], MAX_SIDE); self.assertEqual(loaded["extension"], "png" if loaded["image"].hasAlphaChannel() else "jpg")
        small = self.pic("small.png"); kept = load_picture(small); self.assertEqual(kept["data"], Path(small).read_bytes())    # a modest PNG is sent as it is
        QImage(40, 30, QImage.Format.Format_RGB32).save(str(self.pics / "x.webp"), "WEBP")
        if (self.pics / "x.webp").exists(): self.assertIn(load_picture(str(self.pics / "x.webp"))["extension"], ("png", "jpg"))   # stb_image cannot read WebP
        with self.assertRaises(ValueError): load_picture(str(self.pics / "missing.png"))

    def test_pictures_can_be_pasted_or_dropped_into_the_message_box(self):
        w = self.w; self.load("vl")
        pasted = QMimeData(); pasted.setImageData(QImage(30, 20, QImage.Format.Format_RGB32))
        w.composer.insertFromMimeData(pasted); self.assertEqual(len(w.pending_images), 1); self.assertEqual(w.pending_images[0]["name"], "pasted picture")
        dropped = QMimeData(); dropped.setUrls([QUrl.fromLocalFile(self.pic("d.png")), QUrl.fromLocalFile(str(self.pics / "readme.txt"))])
        self.assertTrue(w.composer.canInsertFromMimeData(dropped)); w.composer.insertFromMimeData(dropped)
        self.assertEqual([i["name"] for i in w.pending_images], ["pasted picture", "d.png"])                      # the text file is not a picture
        text = QMimeData(); text.setText("plain words"); w.composer.insertFromMimeData(text); self.assertEqual(w.composer.toPlainText(), "plain words")
        self.assertEqual(len(w.pending_images), 2)

    def test_pictures_waiting_in_one_chat_do_not_follow_you_into_another(self):
        w = self.w; self.load("vl")
        first = w.current_chat; w._attach_pictures([self.pic()])
        w._new_chat(); self.assertEqual(w.pending_images, []); second = w.current_chat
        w._attach_pictures([self.pic("b.png"), self.pic("c.png")]); self.assertEqual(len(w.pending_images), 2)
        w.current_chat = first; w._display_chat(); self.assertEqual([i["name"] for i in w.pending_images], ["a.png"])
        w.current_chat = second; w._display_chat(); self.assertEqual(len(w.pending_images), 2)
        self.assertEqual(len(self.media_files()), 3)                                                                # none were collected while waiting


class SpeechWindowTests(WindowCase):
    def test_voice_controls_follow_the_model(self):
        w = self.w
        self.assertFalse(w.voice_button.isVisibleTo(w)); self.assertEqual(w.voice_combo.currentText(), "N/A")                # nothing to switch for a model that cannot speak
        self.load("plain"); self.assertFalse(w.voice_button.isVisibleTo(w)); self.assertFalse(w.voice_button.isChecked()); self.assertIn("does not produce speech", w.voice_button.toolTip())
        self.load("audio")
        self.assertTrue(w.voice_button.isVisibleTo(w) and w.voice_button.isEnabled() and w.voice_button.isChecked())
        self.assertEqual([w.voice_combo.itemText(i) for i in range(w.voice_combo.count())], ["Female", "Male"]); self.assertTrue(w.setting_rows["Voice"].isEnabled())
        self.load("tts")
        self.assertTrue(w.voice_button.isVisibleTo(w)); self.assertFalse(w.voice_button.isEnabled()); self.assertTrue(w.voice_button.isChecked()); self.assertEqual(w.composer.placeholderText(), "Enter the text to be spoken\u2026")
        self.assertEqual([w.voice_combo.itemText(i) for i in range(w.voice_combo.count())], ["Alice", "Bob"])

    def test_a_reply_is_written_then_spoken_and_the_audio_is_kept(self):
        w = self.w; self.load("audio")
        messages = self.send("Tell me a joke")
        reply = messages[1]
        self.assertEqual(reply["content"], "Hello from the fake server."); self.assertEqual(reply["audio"]["voice"], "female")
        self.assertAlmostEqual(reply["audio"]["seconds"], 0.06 * len("Hello from the fake server."), places=1)
        stored = media.path_of(self.state, reply["audio"]["file"]); self.assertEqual(media.wav_info(stored.read_bytes())["sample_rate"], 24000)
        self.assertIn("of audio", reply["note"]); self.assertNotIn("audio_pending", reply); self.assertEqual(self.sent[-1][2]["speech"], {"mode": "reply", "voice": "female"})
        self.assertEqual(len(w.transcript._players), 1)                                                             # one player row under the reply
        saved = ChatStore(self.state).load()[0]; self.assertEqual(saved[0]["messages"][1]["audio"]["file"], reply["audio"]["file"])

    def test_the_chosen_voice_is_used_and_remembered_for_that_model(self):
        w = self.w; self.load("audio")
        w.voice_combo.setCurrentIndex(1); w.voice_combo.activated.emit(1)
        self.assertEqual(self.send("hello")[1]["audio"]["voice"], "male"); self.assertEqual(self.sent[-1][2]["speech"]["voice"], "male")
        self.load("tts"); self.load("audio"); self.assertEqual(w.voice_combo.currentData(), "male")                 # it comes back with the model
        self.assertEqual(read_json(self.state / "settings.json")["model_sampling"][self.paths["audio"]]["voice"], "male")

    def test_turning_voice_off_gives_a_plain_text_reply(self):
        w = self.w; self.load("audio"); w.voice_button.setChecked(False)
        reply = self.send("just text please")[1]
        self.assertNotIn("audio", reply); self.assertNotIn("speech", self.sent[-1][2]); self.assertEqual(self.media_files(), [])
        self.assertIs(read_json(self.state / "settings.json")["voice_reply"], False)

    def test_a_speech_only_model_turns_the_message_into_audio(self):
        w = self.w; self.load("tts")
        messages = self.send("Read this sentence aloud.")
        reply = messages[1]
        self.assertEqual((reply["content"], reply["status"]), ("", "complete")); self.assertEqual(reply["speech_mode"], "speak"); self.assertTrue(reply["audio"]["file"])
        self.assertIn("of audio \u00b7 generated in", reply["note"]); self.assertFalse(reply["note"].startswith("\u00b7"))
        self.assertEqual(self.sent[-1][2]["speech"], {"mode": "speak", "voice": "alice"})
        w.composer.setPlainText(""); w._send_chat(); self.assertEqual(len(w.current_chat["messages"]), 2)                # an empty box sends nothing, as for any model
        from gui.storage import completed_context
        self.assertEqual(completed_context(messages), [])                                                           # nothing of it is carried to a text model

    def test_a_voice_that_fails_keeps_the_written_reply_and_says_why(self):
        w = self.w; self.load("audio")
        with patch.object(w, "_speech_plan", return_value={"mode": "reply", "voice": "nobody"}):
            reply = self.send("hi")[1]
        self.assertEqual((reply["status"], reply["content"]), ("complete", "Hello from the fake server.")); self.assertNotIn("audio", reply)
        self.assertIn("could not speak this reply", reply["note"]); self.assertIn("unknown voice", reply["note"])
        self.assertIn("unknown voice", reply["speech_error"])
        self.assertIn("Couldn\u2019t turn this reply into speech", w.transcript.toPlainText())                       # visible in the chat, not only in a tooltip

    def test_a_speech_only_failure_is_a_failed_reply(self):
        w = self.w; self.load("tts")
        with patch.object(w, "_speech_plan", return_value={"mode": "speak", "voice": "nobody"}):
            reply = self.send("hi")[1]
        self.assertEqual(reply["status"], "failed"); self.assertIn("unknown voice", reply["note"])

    def test_stopping_while_it_speaks_keeps_what_was_written(self):
        w = self.w; self.load("audio")
        with patch.dict(os.environ, {"FAKE_SPEECH_DELAY": "30"}):
            self.load("tts"); self.load("audio")                                                                     # a fresh server picks up the delay
            w.composer.setPlainText("long one"); w._send_chat()
            self.assertTrue(pump(self.app, lambda: w.engine.llama._phase == "speaking" and w.current_chat["messages"][-1].get("audio_pending")))
            w._send_or_stop(); self.idle()
        reply = w.current_chat["messages"][-1]
        self.assertEqual((reply["status"], reply["content"]), ("cancelled", "Hello from the fake server.")); self.assertNotIn("audio", reply); self.assertNotIn("audio_pending", reply)

    def test_regenerating_retains_audio_until_the_versions_are_deleted(self):
        w = self.w; self.load("audio"); messages = self.send("hello"); old = messages[1]["audio"]["file"]
        w._generate_reply(1); self.idle()
        new = w.current_chat["messages"][1]["audio"]["file"]
        self.assertNotEqual(old, new)
        self.assertCountEqual(self.media_files(), [old, new])
        w._message_action("previous_version", 1)
        self.assertEqual(w.current_chat["messages"][1]["audio"]["file"], old)
        w._message_action("delete", 1)
        self.assertEqual(self.media_files(), [])

    def test_media_goes_when_the_chat_or_message_goes_but_not_while_a_branch_uses_it(self):
        w = self.w; self.load("vl"); w._attach_pictures([self.pic()]); self.send("look")
        self.assertEqual(len(self.media_files()), 1)
        w._branch_chat(1)                                                                                           # a branch shares the picture
        branch_id = w.current_chat["id"]; original = next(c for c in w.chats if c["id"] != branch_id)
        w._delete_chat(original["id"]); w.chat_delete_prompt.keep_button.click()       # the picture was also copied to its workspace
        self.assertEqual(len(self.media_files()), 1)                                                                # still used by the branch
        w._delete_chat(branch_id); w.chat_delete_prompt.keep_button.click(); self.assertEqual(self.media_files(), [])

    def test_downloading_a_reply_saves_an_identical_file(self):
        w = self.w; self.load("audio"); reply = self.send("hello")[1]
        dest = Path(self.temp.name) / "out.wav"
        with patch("gui.app.QFileDialog.getSaveFileName", return_value=(str(dest), "")): w._message_action("save_audio", 1)
        self.assertEqual(dest.read_bytes(), media.path_of(self.state, reply["audio"]["file"]).read_bytes())
        with patch("gui.app.QFileDialog.getSaveFileName", return_value=("", "")) as dialog:
            dest.unlink(); w._message_action("save_audio", 1); self.assertFalse(dest.exists()); dialog.assert_called_once()
        media.path_of(self.state, reply["audio"]["file"]).unlink()
        with patch("gui.app.QFileDialog.getSaveFileName") as dialog:
            w._message_action("save_audio", 1); dialog.assert_not_called(); self.assertIn("no longer on disk", w.statusBar().currentMessage())

    def test_export_mentions_pictures_and_audio(self):
        from gui.export import chat_markdown
        w = self.w; self.load("audio"); self.send("hello")
        chat = {"title": "T", "messages": [{"role": "user", "content": "look", "images": [{"name": "cat.png"}, {"name": "dog.png"}]}, *w.current_chat["messages"][1:]]}
        text = chat_markdown(chat)
        self.assertIn("*2 pictures: cat.png, dog.png*", text); self.assertIn("*Spoken reply, 1.6 s of audio, voice: female*", text)


@unittest.skipUnless(HAVE_MULTIMEDIA, "QtMultimedia (PySide6-Addons) is not installed")
class PlayerTests(WindowCase):
    def player(self, name):
        for index, _row, parts in self.w.transcript._visible_players():
            for part, rect, tip, enabled in parts:
                if part == name: return index, rect, tip, enabled
        self.fail(f"no {name} on screen")

    def click(self, name, fraction=0.5):
        _i, rect, _tip, _en = self.player(name); vp = self.w.transcript.viewport()
        point = QPoint(int(rect.left() + rect.width() * fraction), int(rect.center().y()))
        QTest.mouseClick(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point); self.app.processEvents()

    def test_play_pause_seek_and_the_clock_on_a_real_clip(self):
        w = self.w; self.load("audio"); self.send("hello world")
        path, seconds = w.transcript._audio_info(1); self.assertAlmostEqual(seconds, 1.62, places=1)
        self.assertTrue(w.audio.available)
        self.click("play"); self.assertTrue(pump(self.app, lambda: w.audio.position_ms(path) > 300, 8)); self.assertTrue(w.audio.playing(path))
        self.assertAlmostEqual(w.audio.duration_ms(path) / 1000, seconds, delta=0.1)                                  # the decoder agrees with the header
        self.assertEqual(self.player("play")[2], "Pause")
        self.click("play"); self.app.processEvents(); self.assertFalse(w.audio.playing(path)); self.assertEqual(self.player("play")[2], "Play")
        self.click("seek", 0.75); self.assertAlmostEqual(w.audio.position_ms(path), 0.75 * w.audio.duration_ms(path), delta=0.12 * w.audio.duration_ms(path))
        w.transcript.viewport().update(); self.app.processEvents()
        pixmap = w.transcript.grab(); self.assertFalse(pixmap.isNull())                                              # the row paints with a moving position without error

    def test_a_missing_audio_file_disables_the_player_instead_of_failing(self):
        w = self.w; self.load("audio"); reply = self.send("hi")[1]
        media.path_of(self.state, reply["audio"]["file"]).unlink(); w.transcript.render(w.current_chat["messages"]); self.app.processEvents()
        for name in ("play", "seek", "download"):
            _i, _r, tip, enabled = self.player(name); self.assertFalse(enabled); self.assertIn("no longer on disk", tip)
        self.click("play")                                                                                           # a click on a disabled control does nothing

    def test_forcing_the_system_player_hands_the_file_over_without_a_complaint(self):
        from gui.audio import AudioPlayback
        with patch.dict(os.environ, {"TRANCE_AUDIO": "external"}), patch("gui.audio.QDesktopServices.openUrl") as opened:
            playback = AudioPlayback(); told = []; playback.fell_back.connect(told.append)
            self.assertFalse(playback.available)
            clip = Path(self.temp.name) / "c.wav"; clip.write_bytes(b"RIFF"); playback.toggle(str(clip))
        opened.assert_called_once(); self.assertEqual(opened.call_args[0][0].toLocalFile(), str(clip.resolve())); self.assertEqual(told, [])   # it was asked for

    def test_a_missing_package_falls_back_and_says_why_once(self):
        from gui import audio
        with patch.dict(os.environ, {"TRANCE_AUDIO": ""}), patch.object(audio.AudioPlayback, "_has_package", staticmethod(lambda: False)), \
             patch("gui.audio.QDesktopServices.openUrl") as opened:
            playback = audio.AudioPlayback(); told = []; playback.fell_back.connect(told.append)
            clip = Path(self.temp.name) / "c.wav"; clip.write_bytes(b"RIFF")
            playback.toggle(str(clip)); playback.toggle(str(clip))
        self.assertEqual(opened.call_count, 2); self.assertEqual(told, [audio.MISSING_PACKAGE])

    def test_the_sound_probe_decides_on_linux_and_a_crash_means_no_in_app_playback(self):
        from gui import audio
        clip = Path(self.temp.name) / "c.wav"; clip.write_bytes(b"RIFF")
        for program, expect_app in (("import sys; sys.exit(0)", True), ("import os, signal; os.kill(os.getpid(), signal.SIGSEGV)", False), ("import sys; sys.exit(3)", False)):
            with self.subTest(program=program), patch.dict(os.environ, {"TRANCE_AUDIO": ""}), patch("gui.audio.sys.platform", "linux"), \
                 patch("gui.audio.probe_command", return_value=(sys.executable, ["-c", program])), patch("gui.audio.QDesktopServices.openUrl") as opened:
                playback = audio.AudioPlayback(); told, played = [], []; playback.fell_back.connect(told.append)
                playback._toggle = lambda path, real=playback._toggle: played.append(path) if playback._sound else real(path)    # only record a real in-app start
                self.assertIsNone(playback._sound)                                                              # not known until the first Play
                playback.toggle(str(clip)); playback.toggle(str(clip))                                          # a second press while it checks must not start a second probe
                self.assertTrue(pump(self.app, lambda: playback._sound is not None, 20), "the probe never answered")
                self.assertEqual(playback._sound, expect_app)
                self.assertEqual(played, [str(clip)] if expect_app else []); self.assertEqual(opened.call_count, 0 if expect_app else 1)
                self.assertEqual(told, [] if expect_app else [audio.NO_OUTPUT])
                playback.deleteLater()

    def test_the_probe_flag_is_wired_into_the_program(self):
        import subprocess
        repo = Path(__file__).resolve().parents[1]
        env = {**os.environ, "TRANCE_AUDIO": "", "QT_QPA_PLATFORM": "offscreen"}
        run = subprocess.run([sys.executable, "-m", "gui", "--audio-probe"], cwd=repo, env=env, capture_output=True, timeout=60)
        self.assertIn(run.returncode, (0, 3, -11, 139), run.stderr[-300:])                     # answered: sound found, none found, or a crash it survived
        self.assertNotIn(b"Traceback", run.stderr)


class SpeechOptionTests(WindowCase):
    def clip(self, name="me.wav"):
        path = self.pics / name; path.write_bytes(fake_openai_wav()); return str(path)

    def choose(self, path):
        with patch("gui.app.QFileDialog.getOpenFileName", return_value=(path, "")): self.w._choose_reference()

    def enabled(self):
        return {title: row.field.isEnabled() for title, row in self.w.setting_rows.items()}

    def test_the_speech_rows_follow_the_model_and_the_reference_clip(self):
        w = self.w; speech = ("Voice", "Reference voice", "Reference text", "Language", "Speed")
        self.load("plain"); self.assertFalse(any(self.enabled()[t] for t in speech))
        self.assertFalse(w.setting_sections["speech"].isVisibleTo(w) or any(w.setting_rows[t].isVisibleTo(w) for t in speech))          # none of it is shown for a model that cannot speak
        self.load("tts")
        self.assertTrue(w.setting_sections["speech"].isVisibleTo(w) and all(w.setting_rows[t].isVisibleTo(w) for t in speech))
        on = self.enabled(); self.assertTrue(on["Voice"] and on["Reference voice"] and on["Language"] and on["Speed"]); self.assertFalse(on["Reference text"])    # nothing to transcribe yet
        self.assertEqual(w.reference_button.label(), "None")
        self.choose(self.clip())
        on = self.enabled(); self.assertEqual(w.reference_button.label(), "me.wav")
        self.assertTrue(on["Reference text"]); self.assertFalse(on["Voice"])                                             # a reference replaces the predefined voice
        self.assertIn("reference voice clip is in use", w.setting_rows["Voice"].toolTip())
        w._clear_reference(); on = self.enabled(); self.assertTrue(on["Voice"]); self.assertFalse(on["Reference text"]); self.assertEqual(w.reference_button.label(), "None")

    def test_each_model_remembers_its_own_options_and_only_what_differs_from_the_default(self):
        w = self.w; self.load("tts")
        w.speed_spin.setValue(1.4); w.language_combo.setEditText("en-gb"); w._speech_edited(); self.choose(self.clip()); w.reference_text.setText("hello there"); w._speech_edited()
        saved = read_json_after(self, w)["model_sampling"][self.paths["tts"]]["speech"]
        self.assertEqual((saved["speed"], saved["lang"], saved["ref_text"]), (1.4, "en-gb", "hello there")); self.assertTrue(saved["ref_file"].endswith("me.wav"))
        self.load("audio")
        self.assertEqual((w.speed_spin.value(), w.language_combo.currentText(), w.reference_button.label(), w.reference_text.text()), (1.0, "Auto", "None", ""))    # not carried over
        self.load("tts")
        self.assertEqual((w.speed_spin.value(), w.language_combo.currentText(), w.reference_button.label(), w.reference_text.text()), (1.4, "en-gb", "me.wav", "hello there"))
        w.speed_spin.setValue(1.0); w.language_combo.setEditText("Auto"); w.reference_text.clear(); w._speech_edited(); w._clear_reference()
        self.assertNotIn("speech", read_json_after(self, w)["model_sampling"][self.paths["tts"]])                      # all defaults again: nothing is kept

    def test_the_clip_language_and_speed_go_to_the_model_and_the_reply_says_it_is_a_cloned_voice(self):
        w = self.w; self.load("tts")
        self.choose(self.clip()); w.reference_text.setText("the words in the clip"); w.language_combo.setEditText("de"); w.speed_spin.setValue(1.25); w._speech_edited()
        reply = self.send("Guten Tag")[1]
        plan = self.sent[-1][2]["speech"]
        self.assertEqual((plan["mode"], plan["voice"], plan["lang"], plan["speed"], plan["speaker_ref_text"]), ("speak", "", "de", 1.25, "the words in the clip"))
        import base64; self.assertEqual(base64.b64decode(plan["speaker_ref_b64"]), Path(w._speech_settings()["ref_file"]).read_bytes())
        self.assertEqual((reply["status"], reply["audio"]["voice"]), ("complete", "cloned voice"))

    def test_a_model_that_needs_a_reference_says_so_and_works_with_one(self):
        w = self.w; self.load("pocket")
        failed = self.send("hello")[1]
        self.assertEqual(failed["status"], "failed"); self.assertIn("needs a speaker reference", failed["note"])
        self.choose(self.clip()); w._generate_reply(1); self.idle()
        self.assertEqual(w.current_chat["messages"][1]["status"], "complete"); self.assertTrue(w.current_chat["messages"][1]["audio"]["file"])

    def test_a_model_that_cannot_change_pace_keeps_the_written_reply_and_says_why(self):
        w = self.w; self.load("audio"); w.speed_spin.setValue(1.5); w._speech_edited()
        reply = self.send("hi")[1]
        self.assertEqual((reply["status"], reply["content"]), ("complete", "Hello from the fake server.")); self.assertIn("does not support speed", reply["speech_error"])
        self.assertIn("Couldn\u2019t turn this reply into speech", w.transcript.toPlainText())

    def test_an_unreadable_reference_clip_stops_the_send_before_anything_is_added(self):
        w = self.w; self.load("tts"); clip = self.clip("gone.wav"); self.choose(clip); Path(clip).unlink()
        w.composer.setPlainText("hello"); w._send_chat()
        self.assertIn("Could not read the reference voice clip (gone.wav)", w.statusBar().currentMessage()); self.assertEqual(w.current_chat["messages"], [])
        self.assertEqual(w.reference_button.label(), "gone.wav (missing)")
        self.assertEqual(w.composer.toPlainText(), "hello")                                                              # what was typed is still there

    def test_a_clip_that_is_too_large_is_refused(self):
        w = self.w; self.load("tts"); big = self.pics / "big.wav"; big.write_bytes(b"0" * 1024)
        with patch.object(type(w), "MAX_REFERENCE_BYTES", 100): self.choose(str(big))
        self.assertEqual(w.reference_button.label(), "None"); self.assertIn("too large", w.statusBar().currentMessage())


def fake_openai_wav() -> bytes:
    import fake_openai
    return fake_openai.make_wav(0.5)


def read_json_after(case, w):
    case.app.processEvents(); w._save_preferences()
    return read_json(case.state / "settings.json")


class PanelSectionTests(WindowCase):
    def header(self, key):
        return self.w.setting_sections[key].header

    def click(self, widget):
        QTest.mouseClick(widget, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, widget.rect().center() - QPoint(40, 0)); self.app.processEvents()

    def test_every_group_of_settings_is_a_rounded_outline_with_its_own_rows(self):
        w = self.w; self.load("tts")
        self.assertEqual(list(w.setting_sections), ["sampling", "output", "speech", "model"])
        owners = {title: key for key, box in w.setting_sections.items() for title, row in w.setting_rows.items() if box.isAncestorOf(row)}
        self.assertEqual(owners, {"Temperature": "sampling", "Top P": "sampling", "Top K": "sampling", "Seed": "sampling", "Max tokens": "output", "Thinking": "output",
                                  "Voice": "speech", "Reference voice": "speech", "Reference text": "speech", "Language": "speech", "Speed": "speech", "Context": "model",
                                  "GPU layers": "model", "KV cache": "model", "KV offload": "model"})
        self.assertTrue(all(box.objectName() == "settingsSection" for box in w.setting_sections.values()))
        self.assertTrue(w.setting_sections["model"].isAncestorOf(w.apply_context))                                 # the button belongs to the section it applies to

    def test_clicking_a_header_folds_and_unfolds_its_section_and_nothing_else(self):
        w = self.w; self.load("tts")
        rows = [w.setting_rows[t] for t in ("Temperature", "Top P", "Top K", "Seed")]
        self.assertTrue(all(r.isVisibleTo(w) for r in rows))
        self.click(self.header("sampling"))
        self.assertFalse(w.setting_sections["sampling"].is_expanded()); self.assertFalse(any(r.isVisibleTo(w) for r in rows))
        self.assertTrue(w.setting_rows["Max tokens"].isVisibleTo(w) and w.setting_rows["Voice"].isVisibleTo(w))     # the others stay open
        self.assertTrue(w.reset_sampling.isVisibleTo(w))                                                           # Reset is on the header and still works folded
        self.click(self.header("sampling")); self.assertTrue(all(r.isVisibleTo(w) for r in rows))

    def test_a_header_can_be_used_from_the_keyboard(self):
        w = self.w; self.load("plain"); header = self.header("output")
        header.setFocus(); QTest.keyClick(header, Qt.Key.Key_Space); self.assertFalse(w.setting_sections["output"].is_expanded())
        QTest.keyClick(header, Qt.Key.Key_Return); self.assertTrue(w.setting_sections["output"].is_expanded())
        self.assertIn("Output section", header.accessibleName())

    def test_folded_groups_stay_folded_after_a_restart(self):
        w = self.w; self.load("plain"); self.click(self.header("sampling")); self.click(self.header("model"))
        self.assertEqual(read_json_after(self, w)["folded_sections"], ["model", "sampling"])
        second = MainWindow(state_dir=self.state, binary=FAKE_ENGINE); second.timer.stop()
        try:
            self.assertEqual({k: b.is_expanded() for k, b in second.setting_sections.items()}, {"sampling": False, "output": True, "speech": True, "model": False})
            self.assertEqual(read_json(self.state / "settings.json")["folded_sections"], ["model", "sampling"])        # restoring did not rewrite it
        finally:
            second.close()

    def test_the_speech_group_is_there_only_for_a_model_that_speaks_even_when_it_is_folded(self):
        w = self.w; self.load("tts"); self.click(self.header("speech"))
        self.assertTrue(w.setting_sections["speech"].isVisibleTo(w)); self.assertFalse(w.setting_sections["speech"].is_expanded())
        self.load("plain"); self.assertFalse(w.setting_sections["speech"].isVisibleTo(w))

    def test_the_attach_button_is_a_circle_with_a_plus(self):
        b = self.w.attach_button
        self.assertEqual((b._kind, b._circle, b.width(), b.height()), ("plus", True, 32, 32))
        self.assertEqual(b.accessibleName(), "Add attachment")
        self.load("vl"); self.assertTrue(b.isEnabled()); image = b.grab().toImage()
        self.assertEqual(image.pixelColor(0, 0).alpha() if image.hasAlphaChannel() else 0, 0)                      # the corner is outside the circle: nothing is drawn there


class TranscriptMediaTests(WindowCase):
    def test_a_message_whose_picture_has_gone_still_renders(self):
        w = self.w; self.load("vl"); w._attach_pictures([self.pic()]); self.send("look")
        for f in media.media_dir(self.state).iterdir(): f.unlink()
        w.transcript._thumbs.clear(); w.transcript.render(w.current_chat["messages"]); self.app.processEvents()
        self.assertIn("picture no longer available", w.transcript.toPlainText())

    def test_clicking_a_picture_opens_it_in_the_system_viewer(self):
        w = self.w; self.load("vl"); w._attach_pictures([self.pic()]); self.send("look")
        name = w.current_chat["messages"][0]["images"][0]["file"]
        with patch("gui.widgets.QDesktopServices.openUrl") as opened:
            w.transcript._link_clicked(QUrl(f"image:{name}"))
            w.transcript._link_clicked(QUrl("image:../../etc/passwd"))                                                # never a path outside the media folder
        opened.assert_called_once(); self.assertEqual(opened.call_args[0][0].toLocalFile(), str(media.path_of(self.state, name)))

    def test_a_reply_with_audio_and_no_text_is_not_labelled_as_empty(self):
        w = self.w; self.load("tts"); self.send("say this")
        self.assertNotIn("No response text", w.transcript.toPlainText())


if __name__ == "__main__":
    unittest.main()
