"""Images and speech, below the window: capability parsing, the media store, image-aware prompts and the llama.cpp backend.

No GPU and no model are needed: llama-server is replaced by tests/fake_llama_server.py, which answers the same routes the
real one does (``/v1/models`` and ``/props`` for what a model can do, ``/v1/audio/speech`` for synthesis).
"""
from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PySide6.QtWidgets import QApplication

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_openai  # noqa: E402
from test_backends import FAKE_SERVER, Recorder, pump  # noqa: E402

from gui import capabilities, media  # noqa: E402
from gui.speech_text import CHUNK_CHARS, ReadingGuide, plain_speech_text, split_for_speech, split_sentences  # noqa: E402
from gui.backends.llama_server import LlamaServerBackend  # noqa: E402
from gui.backends.router import BackendRouter  # noqa: E402
from gui.backends.speech import build_speech_payload  # noqa: E402
from gui.runtimes import RuntimeInfo  # noqa: E402
from gui.storage import completed_context, prompt_messages  # noqa: E402

SETTINGS = {"temperature": 0.7, "top_p": 0.9, "top_k": 30, "max_new_tokens": 50, "seed": -1}


class CapabilityTests(unittest.TestCase):
    def test_a_text_model_that_reports_nothing_is_text_only(self):
        found = capabilities.from_server(None, None)
        self.assertEqual((found["vision"], found["audio_in"], found["audio_out"], found["text_out"], found["voices"]), (False, False, False, True, []))

    def test_modalities_and_voices_come_from_the_server(self):
        models = {"data": [{"architecture": {"input_modalities": ["text", "image", "audio"], "output_modalities": ["text", "audio"]}}]}
        found = capabilities.from_server(models, {"voices": ["female", {"id": "male"}, "female"]}, "/m/mmproj.gguf")
        self.assertTrue(found["vision"] and found["audio_in"] and found["audio_out"] and found["text_out"])
        self.assertEqual(found["voices"], ["female", "male"])
        self.assertEqual(found["projector"], "/m/mmproj.gguf")

    def test_a_speech_only_model_has_audio_without_text(self):
        models = {"data": [{"architecture": {"input_modalities": ["text"], "output_modalities": ["audio"]}}]}
        found = capabilities.from_server(models, {})
        self.assertTrue(found["audio_out"]); self.assertFalse(found["text_out"])
        self.assertEqual(capabilities.describe(found), ["Text to speech"])

    def test_an_older_server_only_says_vision_in_props(self):
        found = capabilities.from_server({"data": [{"id": "x"}]}, {"modalities": {"vision": True}})
        self.assertTrue(found["vision"]); self.assertTrue(found["text_out"])

    def test_the_projector_beside_a_model_is_found_and_the_wrong_one_is_not(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for name in ("LFM3-Audio-2B-Q4_K_M.gguf", "mmproj-LFM3-Audio-2B-F16.gguf", "mmproj-LFM3-Audio-2B-Q8_0.gguf", "mmproj-Other-7B-Q8_0.gguf", "Lonely-1B-Q4_K_M.gguf"):
                (d / name).write_bytes(b"x")
            self.assertEqual(capabilities.find_projector(d / "LFM3-Audio-2B-Q4_K_M.gguf").name, "mmproj-LFM3-Audio-2B-F16.gguf")     # a speech model's codec: full precision wins
            self.assertIsNone(capabilities.find_projector(d / "Lonely-1B-Q4_K_M.gguf"))                                            # several projectors, none for it
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); (d / "model-Q4_K_M.gguf").write_bytes(b"x"); (d / "mmproj-something-else.gguf").write_bytes(b"x")
            self.assertEqual(capabilities.find_projector(d / "model-Q4_K_M.gguf").name, "mmproj-something-else.gguf")             # the only one in the folder

    def test_a_vision_projector_prefers_q8_and_a_speech_projector_prefers_full_precision(self):
        names = ["mmproj-M-F16.gguf", "mmproj-M-Q8_0.gguf", "mmproj-M-Q4_0.gguf", "mmproj-M-BF16.gguf"]
        self.assertEqual(capabilities.pick_projector("M-Q4_K_M.gguf", names), "mmproj-M-Q8_0.gguf")
        self.assertEqual(capabilities.pick_projector("M-TTS-Q4_K_M.gguf", [n.replace("M-", "M-TTS-") for n in names]), "mmproj-M-TTS-F16.gguf")
        self.assertIsNone(capabilities.pick_projector("Z-Q4_K_M.gguf", names)); self.assertIsNone(capabilities.pick_projector("Z.gguf", []))

    def test_speech_names(self):
        self.assertTrue(capabilities.speech_hint("LFM3-Audio-2B-Q4_K_M.gguf"))
        self.assertTrue(capabilities.speech_hint("Kokoro-82M"))
        self.assertFalse(capabilities.speech_hint("Qwen3-8B-Instruct-Q4_K_M.gguf"))


class MediaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.state = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_stored_files_are_found_by_name_and_names_that_are_not_ours_are_refused(self):
        name = media.store(self.state, b"data", "PNG")
        self.assertTrue(name.endswith(".png"))
        self.assertEqual(media.path_of(self.state, name).read_bytes(), b"data")
        for bad in ("../settings.json", "/etc/passwd", "a.png", "", None, 5):
            self.assertIsNone(media.path_of(self.state, bad))

    def test_a_picture_becomes_a_data_url(self):
        name = media.store(self.state, b"\x89PNG", "png")
        self.assertEqual(media.data_url(self.state, name), "data:image/png;base64,iVBORw==")
        self.assertIsNone(media.data_url(self.state, "0" * 32 + ".png"))

    def test_linked_media_is_never_read_written_or_collected(self):
        outside = self.state / "other"
        outside.mkdir()
        name = "a" * 32 + ".txt"
        original = outside / name
        original.write_bytes(b"keep")
        folder = media.media_dir(self.state)
        try:
            folder.symlink_to(outside, target_is_directory=True)
        except OSError:
            self.skipTest("links are unavailable")
        self.assertIsNone(media.path_of(self.state, name))
        with self.assertRaises(OSError):
            media.store(self.state, b"data", "txt")
        self.assertEqual(media.collect_garbage(self.state, []), 0)
        self.assertEqual(list(outside.iterdir()), [original])
        folder.unlink()
        folder.mkdir()
        (folder / name).symlink_to(original)
        self.assertIsNone(media.path_of(self.state, name))
        self.assertEqual(original.read_bytes(), b"keep")

    def test_wav_length_for_pcm_float_and_streamed_files(self):
        wav = fake_openai.make_wav(1.5, 24000)
        info = media.wav_info(wav)
        self.assertAlmostEqual(info["seconds"], 1.5, places=2); self.assertEqual(info["sample_rate"], 24000)
        streamed = wav[:40] + b"\xff\xff\xff\xff" + wav[44:]                        # the size a streamed WAV carries
        self.assertAlmostEqual(media.wav_info(streamed)["seconds"], 1.5, places=2)
        import struct
        header = b"RIFF" + struct.pack("<I", 36 + 16) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 3, 1, 24000, 96000, 4, 32) + b"data" + struct.pack("<I", 96000)
        self.assertAlmostEqual(media.wav_info(header + bytes(96000))["seconds"], 1.0, places=3)                    # 32-bit float, which `wave` refuses
        self.assertIsNone(media.wav_info(b"not a wav at all"))

    def test_clock(self):
        self.assertEqual((media.clock(0), media.clock(7.4), media.clock(65)), ("0:00", "0:07", "1:05"))

    def test_files_no_chat_refers_to_are_collected_and_shared_ones_survive(self):
        kept_image, kept_audio, orphan = (media.store(self.state, b"x", e) for e in ("png", "wav", "png"))
        chats = [{"messages": [{"role": "user", "images": [{"file": kept_image}]}, {"role": "assistant", "audio": {"file": kept_audio}}]},
                 {"messages": [{"role": "user", "images": [{"file": kept_image}]}]}]            # a duplicated chat shares the same file
        self.assertEqual(media.collect_garbage(self.state, chats), 1)
        self.assertIsNone(media.path_of(self.state, orphan)); self.assertIsNotNone(media.path_of(self.state, kept_image))
        self.assertEqual(media.collect_garbage(self.state, [], keep={kept_audio}), 1)            # only what is still wanted stays
        self.assertIsNotNone(media.path_of(self.state, kept_audio))


class PromptTests(unittest.TestCase):
    def test_a_chat_without_pictures_is_exactly_as_before(self):
        history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello", "status": "complete"}]
        self.assertEqual(prompt_messages(history, "next"), [*completed_context(history), {"role": "user", "content": "next"}])
        self.assertNotIn("images", prompt_messages(history, "next")[-1])

    def test_pictures_ride_with_their_turn_and_a_picture_alone_is_a_message(self):
        history = [{"role": "user", "content": "what is this?", "images": [{"file": "a.png"}]}, {"role": "assistant", "content": "a cat", "status": "complete"},
                   {"role": "user", "content": "", "images": [{"file": "b.png"}]}, {"role": "assistant", "content": "also a cat", "status": "complete"}]
        context = completed_context(history)
        self.assertEqual([t.get("images") for t in context], [["a.png"], None, ["b.png"], None])
        new = prompt_messages(history, "and now?", ["c.png"])
        self.assertEqual(new[-1], {"role": "user", "content": "and now?", "images": ["c.png"]})

    def test_a_waiting_question_keeps_its_pictures_when_the_next_one_is_joined(self):
        history = [{"role": "user", "content": "first", "images": [{"file": "a.png"}]}]
        joined = prompt_messages(history, "second", ["b.png"])
        self.assertEqual(joined, [{"role": "user", "content": "first\n\nsecond", "images": ["a.png", "b.png"]}])

    def test_a_reply_that_is_only_speech_is_left_out_with_its_question(self):
        history = [{"role": "user", "content": "say hi"}, {"role": "assistant", "content": "", "status": "complete", "audio": {"file": "x.wav"}}]
        self.assertEqual(completed_context(history), [])


class SpeechTextTests(unittest.TestCase):
    def test_only_assistant_speech_skips_leading_reasoning_tags(self):
        text = "<think>Draft\nnotes.</think>\n\nThe **answer**."
        self.assertEqual(plain_speech_text(text, assistant=True), "The answer.")
        self.assertEqual(plain_speech_text("<think>Unfinished", assistant=True), "")
        self.assertIn("Draft", plain_speech_text(text))

    def test_reading_guide_tracks_repeated_words_and_skips_unspoken_formatting(self):
        guide = ReadingGuide(["Hello, hello.", "Code omitted.", "你好"])
        # The first occurrence is in reasoning. The emoji uses two UTF-16 positions in Qt.
        blocks = [(0, "Hello"), (10, "🌍 Hello, hello."), (30, "print(42)"), (50, "你好")]
        self.assertEqual(guide.locations(blocks),
                         [(13, 18), (20, 25), None, None, (50, 51), (51, 52)])
        self.assertEqual(guide.word_at(0, 500, 1000), 0)  # pause after the comma
        self.assertEqual(guide.word_at(0, 900, 1000), 1)
        self.assertEqual(guide.word_at(2, 0, 1000), 4)
        self.assertIsNone(guide.word_at(3, 0, 1000))

    def test_late_speech_substitutions_cannot_take_the_opening_words(self):
        opening = "Code and a link to examples. " + "The first sentence is followed by another. " * 25
        guide = ReadingGuide([opening, "Code omitted.", "See link."])
        url = "https://example.org/demo"
        spans = guide.locations([(0, opening), (2000, "print(42)"), (2050, "See " + url)])
        self.assertEqual(spans[0], (0, 4))
        self.assertTrue(all(spans[:-4]))
        self.assertEqual(spans[-4:], [None, None, (2050, 2053), (2054, 2054 + len(url))])

    def test_a_markdown_reply_is_made_plain_for_the_voice(self):
        md = "# Robot jokes\n\nHere is **one** that is *quite* good, see [the source](https://example.com/x) or https://foo.bar/baz.\n\n- first item\n- second `item` here\n\n```python\nprint('hi')\n```\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n> quoted snake_case_name and 5*3 = 15"
        out = plain_speech_text(md)
        self.assertEqual(out.split("\n\n"), ["Robot jokes.", "Here is one that is quite good, see the source or link.", "first item. second item here.", "Code omitted.", "a, b. 1, 2.", "quoted snake_case_name and 5*3 = 15."])
        for noise in ("*", "#", "```", "http", "|", "]("): self.assertNotIn(noise.replace("*", "**") if noise == "*" else noise, out)

    def test_text_that_fits_is_one_piece_and_long_text_is_cut_at_sentence_ends(self):
        self.assertEqual(split_for_speech("Short and sweet."), ["Short and sweet."]); self.assertEqual(split_for_speech("   "), [])
        sentences = [f"This is sentence number {i} and it has a fair few words in it." for i in range(30)]
        pieces = split_for_speech(" ".join(sentences))
        self.assertGreater(len(pieces), 3); self.assertTrue(all(len(p) <= CHUNK_CHARS for p in pieces))
        self.assertEqual(" ".join(pieces), " ".join(sentences))                                                      # nothing lost, nothing repeated
        self.assertTrue(all(p.endswith(".") for p in pieces))                                                        # every cut is at a sentence end

    def test_paragraphs_start_fresh_and_a_sentence_without_an_end_is_cut_at_a_comma_or_space(self):
        self.assertEqual(split_for_speech("A" * 10 + ".\n\n" + "B" * 10 + ".", 12), ["A" * 10 + ".", "B" * 10 + "."])
        long = ", ".join(f"word{i}" for i in range(200))
        pieces = split_for_speech(long, 100)
        self.assertTrue(all(len(p) <= 100 for p in pieces)); self.assertEqual(" ".join(pieces).replace(", ", ",").replace(" ", ""), long.replace(", ", ",").replace(" ", ""))

    def test_the_speaker_tag_in_force_is_carried_into_the_next_piece(self):
        script = "<|speaker:0|> " + " ".join(f"Alice says thing {i}." for i in range(20)) + " <|speaker:1|> " + " ".join(f"Bob answers {i}." for i in range(20))
        pieces = split_for_speech(script, 120)
        self.assertTrue(all(p.startswith("<|speaker:") for p in pieces[1:] + pieces[:1]), pieces[:3])              # no piece is left without a voice
        self.assertTrue(pieces[-1].startswith("<|speaker:1|>")); self.assertIn("Bob", pieces[-1])


class SentenceSplitTests(unittest.TestCase):
    def test_each_sentence_is_a_piece_and_tiny_ones_join_their_neighbour(self):
        text = "The first sentence is long enough to stand alone. Yes. The third sentence is also long enough. Is this the end? It is the end of the paragraph."
        self.assertEqual(split_sentences(text), ["The first sentence is long enough to stand alone.", "Yes. The third sentence is also long enough.", "Is this the end? It is the end of the paragraph."])
        self.assertEqual(split_sentences("One sentence only."), ["One sentence only."]); self.assertEqual(split_sentences(" "), [])

    def test_paragraphs_are_cuts_and_speaker_tags_are_carried(self):
        self.assertEqual(split_sentences("First paragraph is fairly short.\n\nSecond paragraph is also short."), ["First paragraph is fairly short.", "Second paragraph is also short."])
        pieces = split_sentences("<|speaker:1|> Hello there my dear friend. How are you doing today my friend?")
        self.assertEqual(pieces, ["<|speaker:1|> Hello there my dear friend.", "<|speaker:1|> How are you doing today my friend?"])


class WavJoinTests(unittest.TestCase):
    def test_pieces_are_joined_with_a_pause_and_keep_their_format(self):
        a, b = fake_openai.make_wav(1.0), fake_openai.make_wav(0.5)
        joined = media.join_wavs([a, b, a], pause_seconds=0.2); info = media.wav_info(joined)
        self.assertAlmostEqual(info["seconds"], 1.0 + 0.5 + 1.0 + 2 * 0.2, places=2); self.assertEqual((info["sample_rate"], info["channels"], info["bits"]), (24000, 1, 16))
        self.assertIs(media.join_wavs([a]), a)
        import wave, io
        with wave.open(io.BytesIO(joined)) as w: self.assertEqual(w.getnframes(), int(24000 * 2.9))                  # a file other programs read too

    def test_pieces_in_different_formats_or_not_wav_are_refused(self):
        with self.assertRaisesRegex(ValueError, "same format"): media.join_wavs([fake_openai.make_wav(0.2, 24000), fake_openai.make_wav(0.2, 16000)])
        with self.assertRaisesRegex(ValueError, "readable WAV"): media.join_wavs([fake_openai.make_wav(0.2), b"nope"])
        with self.assertRaises(ValueError): media.join_wavs([])


class SpeechPayloadTests(unittest.TestCase):
    def test_a_reference_clip_replaces_the_predefined_voice_and_language_and_speed_are_sent_only_when_asked(self):
        ref = base64.b64encode(b"clip").decode()
        payload = build_speech_payload("m", "hi", {"voice": "alice", "speaker_ref_b64": ref, "speaker_ref_text": "what it says", "lang": "en", "speed": 1.25})
        self.assertEqual(payload, {"model": "m", "input": "hi", "response_format": "wav", "speaker_ref_b64": ref, "speaker_ref_text": "what it says", "lang": "en", "speed": 1.25})
        plain = build_speech_payload("m", "hi", {"voice": "alice", "lang": "", "speed": 1.0, "speaker_ref_text": "orphan"})
        self.assertEqual(plain, {"model": "m", "input": "hi", "response_format": "wav", "voice": "alice"})           # speed 1 and no clip: nothing extra, no orphan transcript


class SpeechSamplingTests(unittest.TestCase):
    def test_text_sampling_never_overrides_the_models_own_audio_sampling(self):
        payload = build_speech_payload("m.gguf", "hello", {"temperature": 0.7, "top_k": 30, "voice": "female", "seed": -1})
        self.assertEqual(payload, {"model": "m.gguf", "input": "hello", "response_format": "wav", "voice": "female"})
        self.assertEqual(build_speech_payload("m", "x", {"seed": 5})["seed"], 5)


class BackendCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.dir = Path(self.tmp.name)
        self.runtime = RuntimeInfo(FAKE_SERVER, "custom", "b4242", "fake")
        self.backend = LlamaServerBackend(lambda: self.runtime, load_timeout=20)
        self.rec = Recorder(self.backend, "delta", "started", "finished", "failed", "loaded", "audio", "state_changed")

    def tearDown(self):
        self.backend.close(); self.tmp.cleanup()

    def model(self, name, projector=True):
        path = self.dir / name; path.write_bytes(b"GGUF-not-really")
        if projector:
            mm = self.dir / ("mmproj-" + name); mm.write_bytes(b"GGUF-proj")
            self.backend.projectors[str(path.resolve())] = str(mm)
        return path

    def ask(self, model, content="hi", settings=SETTINGS, timeout=20):
        self.rec.events.clear(); self.rec.text.clear()
        self.backend.generate(str(model), [{"role": "user", "content": content}], settings)
        self.assertTrue(pump(self.app, lambda: not self.backend.busy, timeout), "backend stayed busy")
        self.app.processEvents()


class VisionBackendTests(BackendCase):
    def test_a_text_model_without_a_projector_starts_plainly(self):
        self.ask(self.model("plain.gguf", projector=False))
        self.assertNotIn("--mmproj", self.backend.process.arguments())
        caps = self.rec.payload("loaded")["capabilities"]
        self.assertEqual((caps["vision"], caps["audio_out"], caps["text_out"]), (False, False, True))

    def test_the_projector_is_passed_and_the_model_reports_vision(self):
        path = self.model("tiny-vl.gguf")
        self.ask(path)
        args = self.backend.process.arguments()
        self.assertEqual(args[args.index("--mmproj") + 1], str(self.dir / "mmproj-tiny-vl.gguf"))
        caps = self.rec.payload("loaded")["capabilities"]
        self.assertTrue(caps["vision"]); self.assertFalse(caps["audio_out"])
        self.assertEqual(caps["projector"], str(self.dir / "mmproj-tiny-vl.gguf"))
        self.assertEqual("".join(self.rec.text), "Hello from the fake server.")

    def test_a_projector_that_has_gone_is_not_passed(self):
        path = self.model("tiny-vl.gguf"); (self.dir / "mmproj-tiny-vl.gguf").unlink()
        self.ask(path)
        self.assertNotIn("--mmproj", self.backend.process.arguments())

    def test_picture_parts_reach_the_server_untouched(self):
        # the request body is built by build_payload; a content list must pass through as it is
        from gui.backends.openai_stream import build_payload
        parts = [{"type": "text", "text": "what is this?"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]
        self.assertEqual(build_payload("m", [{"role": "user", "content": parts}], {})["messages"][0]["content"], parts)


class SpeechBackendTests(BackendCase):
    def test_a_text_and_speech_model_reports_its_voices(self):
        self.ask(self.model("tiny-audio.gguf"))
        caps = self.rec.payload("loaded")["capabilities"]
        self.assertTrue(caps["audio_out"] and caps["text_out"] and caps["audio_in"])
        self.assertEqual(caps["voices"], ["female", "male"])

    def test_voice_reply_writes_the_text_then_speaks_it(self):
        self.ask(self.model("tiny-audio.gguf"), settings={**SETTINGS, "speech": {"mode": "reply", "voice": "male"}})
        self.assertEqual("".join(self.rec.text), "Hello from the fake server.")
        audio = self.rec.payload("audio")
        self.assertFalse(self.backend._speech_clips)
        self.assertFalse(self.backend._reply_parts)
        self.assertIsNone(self.backend._locked_reference)
        info = media.wav_info(audio["data"])
        self.assertAlmostEqual(info["seconds"], 0.06 * len("Hello from the fake server."), places=1)     # the fake sizes the clip by what it was asked to say
        names = self.rec.names()
        self.assertLess(names.index("started"), names.index("audio")); self.assertLess(names.index("audio"), names.index("finished"))
        finished = self.rec.payload("finished")
        self.assertEqual(finished["reason"], "stop"); self.assertEqual(finished["generated_tokens"], 6)
        self.assertIn("Speaking\u2026", [v for n, v in self.rec.events if n == "state_changed"])

    def test_a_speech_only_model_speaks_the_message_itself(self):
        self.ask(self.model("tiny-tts.gguf"), content="Read this aloud please", settings={**SETTINGS, "speech": {"mode": "speak", "voice": "alice"}})
        self.assertEqual(self.rec.text, [])
        self.assertAlmostEqual(media.wav_info(self.rec.payload("audio")["data"])["seconds"], 0.06 * len("Read this aloud please"), places=1)
        caps = self.rec.payload("loaded")["capabilities"]
        self.assertTrue(caps["audio_out"]); self.assertFalse(caps["text_out"])
        self.assertEqual(self.rec.payload("finished")["reason"], "stop")

    def test_a_rejected_voice_fails_a_speech_only_model_with_the_servers_words(self):
        self.ask(self.model("tiny-tts.gguf"), settings={**SETTINGS, "speech": {"mode": "speak", "voice": "nobody"}})
        self.assertIn("unknown voice 'nobody'", self.rec.payload("failed"))
        self.assertIsNone(self.rec.payload("audio"))

    def test_a_voice_that_fails_after_a_written_reply_keeps_the_text(self):
        self.ask(self.model("tiny-audio.gguf"), settings={**SETTINGS, "speech": {"mode": "reply", "voice": "nobody"}})
        self.assertEqual("".join(self.rec.text), "Hello from the fake server.")
        self.assertIsNone(self.rec.payload("failed"))
        finished = self.rec.payload("finished")
        self.assertEqual(finished["reason"], "stop"); self.assertIn("unknown voice", finished["speech_error"])

    def test_a_text_only_model_asked_to_speak_fails_clearly(self):
        self.ask(self.model("plain.gguf", projector=False), settings={**SETTINGS, "speech": {"mode": "speak"}})
        self.assertIn("cannot generate audio", self.rec.payload("failed"))

    def test_stopping_while_it_speaks(self):
        with patch.dict(os.environ, {"FAKE_SPEECH_DELAY": "30"}):
            path = self.model("tiny-tts.gguf")
            self.backend.generate(str(path), [{"role": "user", "content": "a long text"}], {**SETTINGS, "speech": {"mode": "speak", "voice": "alice"}})
            self.assertTrue(pump(self.app, lambda: self.backend._phase == "speaking", 20))
            self.backend.cancel()
            self.assertTrue(pump(self.app, lambda: not self.backend.busy, 10), "cancel did not stop the synthesis")
        self.assertEqual(self.rec.payload("finished")["reason"], "cancelled")
        self.assertIsNone(self.rec.payload("audio"))

    def run_logged(self, name, content, plan, settings=SETTINGS):
        log = self.dir / "speech.log"; log.unlink(missing_ok=True)
        with patch.dict(os.environ, {"FAKE_SPEECH_LOG": str(log)}):
            self.ask(self.model(name), content=content, settings={**settings, "speech": plan})
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    def test_long_text_goes_out_in_pieces_and_none_of_it_is_cut_off(self):
        text = " ".join(f"This is sentence number {i} and it has a fair few words in it." for i in range(40))     # about 2,500 characters: far past the fake's 400
        sent = self.run_logged("tiny-tts.gguf", text, {"mode": "speak", "voice": "alice"})
        self.assertGreater(len(sent), 5); self.assertTrue(all(len(r["input"]) <= CHUNK_CHARS for r in sent))
        self.assertEqual(" ".join(r["input"] for r in sent), text)
        seconds = media.wav_info(self.rec.payload("audio")["data"])["seconds"]
        self.assertAlmostEqual(seconds, sum(0.06 * len(r["input"]) for r in sent) + 0.18 * (len(sent) - 1), places=1)    # all of it spoken, a pause between pieces
        self.assertLess(0.06 * 400, seconds)                                                                          # a single request would have stopped at 24 s
        states = [v for n, v in self.rec.events if n == "state_changed" and str(v).startswith("Speaking")]
        self.assertEqual(states[0], f"Speaking\u2026 (1 of {len(sent)})"); self.assertEqual(states[-1], f"Speaking\u2026 ({len(sent)} of {len(sent)})")

    def test_a_reply_is_spoken_plain_and_a_short_one_is_a_single_request(self):
        sent = self.run_logged("tiny-audio.gguf", "hi", {"mode": "reply", "voice": "male"})
        self.assertEqual([(r["input"], r["voice"]) for r in sent], [("Hello from the fake server.", "male")])

    def test_a_reference_clip_clones_the_voice_and_a_model_that_needs_one_works_with_it(self):
        ref = base64.b64encode(b"RIFFfake").decode()
        refused = self.run_logged("pocket-tts.gguf", "hello", {"mode": "speak"})
        self.assertEqual(refused, []); self.assertIn("needs a speaker reference", self.rec.payload("failed"))
        sent = self.run_logged("pocket-tts.gguf", "hello there", {"mode": "speak", "speaker_ref_b64": ref, "speaker_ref_text": "words in the clip", "lang": "en"})
        self.assertEqual([{k: v for k, v in r.items() if k != "pitch"} for r in sent],
                         [{"input": "hello there", "voice": None, "lang": "en", "speed": None, "ref": True, "ref_len": len(ref), "ref_text": "words in the clip"}])
        self.assertIsNotNone(self.rec.payload("audio"))

    def test_speed_reaches_a_model_that_supports_it_and_is_refused_by_one_that_does_not(self):
        sent = self.run_logged("tiny-tts.gguf", "fast words", {"mode": "speak", "voice": "alice", "speed": 1.5})
        self.assertEqual(sent[0]["speed"], 1.5)
        self.run_logged("tiny-audio.gguf", "fast words", {"mode": "reply", "voice": "male", "speed": 1.5})            # LFM3-Audio cannot change pace
        finished = self.rec.payload("finished"); self.assertIn("does not support speed", finished["speech_error"])      # the written reply survives

    SENTENCES = "The weather today is lovely and warm. We are going to the beach this afternoon. Bring a towel and some sunscreen. Dinner will be at seven o'clock."

    def test_a_model_with_no_voice_of_its_own_keeps_one_voice_across_the_sentences(self):
        sent = self.run_logged("qwen3-tts-base.gguf", self.SENTENCES, {"mode": "speak"})
        self.assertEqual(len(sent), 4)                                                                        # one request per sentence
        self.assertFalse(sent[0]["ref"]); self.assertTrue(all(r["ref"] for r in sent[1:]))                    # the first sentence makes up a voice, the rest follow it
        self.assertEqual({r["ref_text"] for r in sent[1:]}, {"The weather today is lovely and warm."})        # with what was said, so it clones closely
        self.assertTrue(all(abs(r["pitch"] - sent[0]["pitch"]) < 10 for r in sent[1:]), [r["pitch"] for r in sent])   # every sentence in the first one's voice
        self.assertIsNotNone(self.rec.payload("audio")); self.assertIsNone(self.rec.payload("failed"))

    def test_without_the_lock_a_model_with_no_voice_changes_voice_between_requests(self):
        # the control for the test above: asked sentence by sentence with no reference, the fake (like Qwen3-TTS Base) draws a new voice each time
        pitches = set()
        for _ in range(3):
            pitches |= {r["pitch"] for r in self.run_logged("qwen3-tts-base.gguf", "A single sentence that is long enough.", {"mode": "speak"})}
        self.assertGreater(len(pitches), 1)

    def test_a_voice_the_model_offers_or_a_clip_the_person_chose_is_never_replaced(self):
        long = " ".join(self.SENTENCES for _ in range(3))
        voiced = self.run_logged("tiny-tts.gguf", long, {"mode": "speak", "voice": "alice"})
        self.assertGreater(len(voiced), 1); self.assertFalse(any(r["ref"] for r in voiced))                    # a predefined voice already holds
        ref = base64.b64encode(fake_openai.make_wav(0.5, tone=300.0)).decode()
        cloned = self.run_logged("qwen3-tts-base.gguf", self.SENTENCES, {"mode": "speak", "speaker_ref_b64": ref, "speaker_ref_text": "mine"})
        self.assertEqual(len(cloned), 1); self.assertTrue(cloned[0]["ref"] and cloned[0]["ref_text"] == "mine")   # the person's clip is used as it is, in ordinary pieces

    def test_a_model_that_refuses_references_is_spoken_to_normally_and_remembered(self):
        sent = self.run_logged("soprano.gguf", self.SENTENCES, {"mode": "speak"})
        self.assertIsNone(self.rec.payload("failed")); self.assertIsNotNone(self.rec.payload("audio"))        # the refusal is not an error
        self.assertEqual([r["input"] for r in sent][0], "The weather today is lovely and warm."); self.assertFalse(any(r["ref"] for r in sent))
        self.assertEqual(" ".join(r["input"] for r in sent), self.SENTENCES)                                   # nothing was lost or said twice
        again = self.run_logged("soprano.gguf", self.SENTENCES, {"mode": "speak"})
        self.assertEqual([r["input"] for r in again], [self.SENTENCES])                                       # next time: ordinary pieces, no sentence-by-sentence, no refused request

    def test_the_router_forwards_audio_and_knows_what_the_loaded_model_can_do(self):
        router = BackendRouter(binary=None, resolver=lambda: self.runtime); rec = Recorder(router, "audio", "loaded", "finished")
        try:
            path = self.model("tiny-audio.gguf"); router.llama.projectors[str(path.resolve())] = str(self.dir / "mmproj-tiny-audio.gguf")
            self.assertFalse(router.capabilities["audio_out"])
            router.load(str(path)); self.assertTrue(pump(self.app, lambda: router.loaded_model != ""))
            self.assertTrue(router.capabilities["audio_out"]); self.assertEqual(router.capabilities["voices"], ["female", "male"])
            router.generate(str(path), [{"role": "user", "content": "hi"}], {**SETTINGS, "speech": {"mode": "reply"}})
            self.assertTrue(pump(self.app, lambda: not router.busy)); self.app.processEvents()
            self.assertIsNotNone(rec.payload("audio"))
            router.release(); self.assertFalse(router.capabilities["audio_out"])                  # back to text only once ejected
        finally:
            router.close()


if __name__ == "__main__":
    unittest.main()
