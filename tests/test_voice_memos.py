"""Chat audio input with a simulated microphone and a loopback llama.cpp server."""
import base64
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu

from gui import media
from gui.chat_store import ChatStore
from gui.export import chat_markdown
from gui.microphone import pcm_wav
from gui.storage import prompt_messages

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_multimodal_window import WindowCase


class VoiceMemoTests(WindowCase):
    wav = pcm_wav(bytes(32000), 16000, 1)

    def menu(self):
        button = self.w.attach_button
        button.click()
        self.app.processEvents()
        menu = QApplication.activePopupWidget()
        self.assertIsInstance(menu, QMenu)
        self.assertLess(menu.geometry().bottom(), button.mapToGlobal(QPoint()).y())
        return menu, {a.text(): a for a in menu.actions()}

    def pick(self, title):
        menu, actions = self.menu()
        self.assertTrue(actions[title].isEnabled())
        QTest.mouseClick(menu, Qt.MouseButton.LeftButton, pos=menu.actionGeometry(actions[title]).center())
        self.app.processEvents()

    def test_menu_filters_and_separate_file_dialogs(self):
        self.load("plain")
        menu, actions = self.menu()
        self.assertEqual(list(actions), ["Image", "File"])
        self.assertFalse(actions["Image"].isEnabled())
        menu.close()
        doc = self.pics / "notes.txt"
        doc.write_text("hello")
        with patch("gui.chat_media.QFileDialog.getOpenFileNames", return_value=([str(doc)], "")):
            self.pick("File")
        self.assertEqual(self.w.pending_files[0]["name"], doc.name)
        self.load("vl")
        with patch("gui.chat_media.QFileDialog.getOpenFileNames", return_value=([str(self.pic())], "")) as dialog:
            self.pick("Image")
            self.assertIn("*.png", dialog.call_args.args[-1])
        self.assertEqual(len(self.w.pending_images), 1)

    def test_record_review_send_and_replay_only_user_audio(self):
        w = self.w
        log = self.state / "chat-requests.jsonl"
        with patch.dict(os.environ, FAKE_REQUEST_LOG=str(log)):
            self.load("audio")
        mic = w.speech.mic
        self.assertFalse(w.mic_button.isVisible())
        with patch.object(mic, "start", side_effect=mic.started.emit), patch.object(mic, "finish", side_effect=lambda: mic.recorded.emit(self.wav)):
            self.pick("Voice memo")
            self.assertTrue(w.memo_finish.isVisible())
            self.assertTrue(w.speech.recording_memo)
            w._send_chat()
            self.assertFalse(self.sent)
            w.memo_finish.click()
        self.assertFalse(w.speech.recording_memo)
        self.assertTrue(w.attachment_strip.isVisible())
        self.assertFalse(w.composer.toPlainText())
        self.assertFalse(self.media_files())
        self.assertFalse(self.sent)
        with patch.object(w.audio, "read_aloud") as preview:
            w.attachment_strip._buttons[0].click()
            preview.assert_called_once_with(self.wav)
            self.assertEqual(w.attachment_strip._buttons[0].toolTip(), "Pause voice memo 1")
            w.attachment_strip._buttons[0].click()
        user, reply = self.send("")
        self.assertFalse(w.attachment_strip.isVisible())
        self.assertFalse(w.pending_memos)
        self.assertEqual(reply["status"], "complete")
        self.assertEqual(user["audio"]["seconds"], 1)
        stored = media.path_of(self.state, user["audio"]["file"])
        self.assertEqual(stored.read_bytes(), self.wav)
        self.assertEqual(ChatStore(self.state).load()[0][0]["messages"][0], user)
        self.assertIn("Voice memo, 1.0 s", chat_markdown(w.current_chat))
        self.assertEqual([i for i, _ in w.transcript._players], [(0, 0), (1, 0)])
        w._generate_reply(1)
        self.idle()
        self.send("What did I say?")
        requests = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual(len(requests), 3)
        for request in requests:
            parts = [part for turn in request["messages"] if isinstance(turn["content"], list)
                     for part in turn["content"] if part["type"] == "input_audio"]
            self.assertEqual(len(parts), 1)
            self.assertEqual(base64.b64decode(parts[0]["input_audio"]["data"]), self.wav)
            self.assertEqual(parts[0]["input_audio"]["format"], "wav")
        self.load("plain")
        self.send("Continue")
        self.assertEqual(self.sent[-1][1][0]["content"], "[Voice memo omitted]")
        self.assertEqual(w.current_chat["messages"][-1]["memos_left_out"], 1)
        w._delete_message(0)
        self.assertFalse(stored.exists())

    def test_drafts_removal_and_cancellation(self):
        w = self.w
        self.load("audio")
        mic = w.speech.mic
        with patch.object(mic, "start", side_effect=mic.started.emit):
            w.speech.record_memo()
            w.speech_cancel.click()
            mic.recorded.emit(self.wav)
            self.assertFalse(w.pending_memos)
            w.speech.record_memo()
            w._new_chat()
            mic.recorded.emit(self.wav)
            self.assertFalse(w.speech.recording_memo)
            self.assertFalse(w.pending_memos)
        first = w.current_chat
        w._attach_memo(self.wav)
        w._new_chat()
        self.assertFalse(w.pending_memos)
        w.current_chat = first
        w._display_chat()
        self.assertEqual(w.pending_memos[0]["data"], self.wav)
        self.load("plain")
        w._send_chat()
        self.assertFalse(self.sent)
        self.assertIn("hears speech", w.statusBar().currentMessage())
        w.attachment_strip.removed.emit(0)
        self.assertFalse(w.pending_memos)
        self.assertFalse(self.media_files())

    def test_save_error_missing_audio_and_regeneration(self):
        self.load("audio")
        w = self.w
        w._attach_memo(self.wav)
        w.composer.setPlainText("Describe this sound")
        with patch("gui.media.store", side_effect=OSError("disk full")):
            w._send_chat()
        self.assertFalse(self.sent)
        self.assertTrue(w.pending_memos)
        w._send_chat()
        self.idle()
        self.assertEqual(self.sent[-1][1][0]["content"][-1], {"type": "text", "text": "Describe this sound"})
        user, reply = w.current_chat["messages"]
        media.path_of(self.state, user["audio"]["file"]).unlink()
        w._generate_reply(1)
        self.assertIs(w.current_chat["messages"][1], reply)
        self.assertIn("no longer available", w.statusBar().currentMessage())
        self.assertEqual(len(self.sent), 1)

    def test_merged_turns_keep_both_memos_and_omit_cancelled_turns(self):
        question = {"role": "user", "content": "", "audio": {"file": "a.wav"}}
        self.assertEqual(prompt_messages([question], "", memos=["b.wav"])[0]["memos"], ["a.wav", "b.wav"])
        cancelled = {"role": "assistant", "status": "cancelled", "content": "partial"}
        self.assertEqual(prompt_messages([question, cancelled], "next"), [{"role": "user", "content": "next"}])

    def test_picture_and_text_survive_with_memo_and_budget_prefers_newest_recording(self):
        w = self.w
        first = media.store(self.state, self.wav, "wav")
        second = media.store(self.state, self.wav, "wav")
        picture = media.store(self.state, Path(self.pic()).read_bytes(), "png")
        prompt = prompt_messages([{"role": "user", "audio": {"file": first}},
                                  {"role": "assistant", "content": "ok", "status": "complete"}],
                                 "look", images=[picture], memos=[second])
        prompt, _ = w._expand_pictures(prompt, True)
        with patch.object(w, "_can_send_memo", return_value=True), patch.object(w, "MAX_PROMPT_AUDIO", len(self.wav)):
            self.assertEqual(w._expand_memos(prompt), 1)
        self.assertEqual(prompt[0]["content"][0]["text"], "[Voice memo omitted]")
        self.assertEqual([p["type"] for p in prompt[-1]["content"]], ["input_audio", "image_url", "text"])
        self.assertEqual(prompt[-1]["content"][-1]["text"], "look")
        self.assertTrue(all("memos" not in turn for turn in prompt))

    def test_inline_waveforms_pause_and_multiple_memos_in_order(self):
        from test_multimodal_window import pump
        from array import array
        w = self.w
        self.load("audio")
        w.voice_button.setChecked(False)
        w._attach_files([str(self._document())])
        data = pcm_wav(array("h", [0] * 16000 + [2000] * 16000).tobytes(), 16000, 1)
        w._attach_memo(self.wav)
        w._attach_memo(data)
        strip = w.attachment_strip
        self.assertEqual([item["kind"] for item in strip._items], ["file", "memo", "memo"])
        self.assertGreater(len(set(strip._items[2]["waveform"])), 1)
        self.assertEqual(strip._items[2]["detail"], "0:02")
        self.assertEqual(strip._rect(0).height(), strip._rect(1).height())
        if w.audio.available:
            strip._buttons[1].click()
            self.assertTrue(pump(self.app, lambda: strip._progress > 0, 5))
            strip._buttons[1].click()
            self.assertTrue(pump(self.app, lambda: strip._paused, 2))
            strip._buttons[1].click()
            self.assertTrue(pump(self.app, lambda: not strip._paused, 2))
        strip.removed.emit(0)
        user, reply = self.send("Compare them")
        self.assertEqual(reply["status"], "complete")
        self.assertEqual([clip["seconds"] for clip in user["audio"]], [1, 2])
        self.assertEqual([k for k, _ in w.transcript._players], [(0, 0), (0, 1)])
        self.assertEqual([base64.b64decode(p["input_audio"]["data"]) for p in self.sent[0][1][0]["content"][:-1]], [self.wav, data])
        self.assertEqual(chat_markdown(w.current_chat).count("Voice memo,"), 2)
        saved = self.state / "second.wav"
        with patch("gui.chat_media.QFileDialog.getSaveFileName", return_value=(str(saved), "")):
            w.transcript._activate((0, 1), "download")
        self.assertEqual(saved.read_bytes(), data)
        self.assertEqual(media.message_files(user), {a["file"] for a in user["audio"]})
        self.assertEqual(ChatStore(self.state).load()[0][0]["messages"][0], user)
        w._delete_message(0)
        self.assertFalse(self.media_files())

    def _document(self):
        doc = self.pics / "memo.txt"
        doc.write_text("Hello")
        return doc

    def test_partial_save_keeps_all_drafts_and_cleans_incomplete_files(self):
        self.load("audio")
        w = self.w
        w._attach_memo(self.wav)
        w._attach_memo(self.wav)
        first = media.store(self.state, self.wav, "wav")
        with patch("gui.media.store", side_effect=[first, OSError("disk full")]):
            w._send_chat()
        self.assertEqual(len(w.pending_memos), 2)
        self.assertFalse(self.sent)
        self.assertFalse(self.media_files())
        w.attachment_strip.removed.emit(1)
        self.assertEqual(len(w.pending_memos), 1)
