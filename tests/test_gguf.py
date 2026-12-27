"""GGUF header reading and discovery, using hand-built files (no gguf package needed)."""
from __future__ import annotations

import os
import struct
import tempfile
import unittest
from pathlib import Path

from gui.gguf import discover_gguf, read_chat_template, read_gguf_info, read_projector_abilities, supports_thinking, thinking_can_turn_off, thinking_levels


def _s(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def kv_str(key, value): return _s(key) + struct.pack("<I", 8) + _s(value)
def kv_u32(key, value): return _s(key) + struct.pack("<I", 4) + struct.pack("<I", value)
def kv_bool(key, value): return _s(key) + struct.pack("<I", 7) + struct.pack("<?", value)
def kv_f32(key, value): return _s(key) + struct.pack("<I", 6) + struct.pack("<f", value)
def kv_u32_array(key, values): return _s(key) + struct.pack("<I", 9) + struct.pack("<IQ", 4, len(values)) + b"".join(struct.pack("<I", v) for v in values)
def kv_str_array(key, values): return _s(key) + struct.pack("<I", 9) + struct.pack("<IQ", 8, len(values)) + b"".join(_s(v) for v in values)


def gguf_bytes(*kvs: bytes, version=3) -> bytes:
    return b"GGUF" + struct.pack("<IQQ", version, 0, len(kvs)) + b"".join(kvs)


def write(path: Path, *kvs: bytes, **kw) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(gguf_bytes(*kvs, **kw)); return path


def chat_model(name="Test Model", arch="llama", ctx=4096, file_type=15, label=None):
    kvs = [kv_str("general.architecture", arch), kv_str("general.name", name), kv_u32("general.file_type", file_type),
           kv_u32(f"{arch}.context_length", ctx), kv_u32(f"{arch}.block_count", 4)]
    if label: kvs.append(kv_str("general.size_label", label))
    return kvs


class ReadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_reads_the_fields_the_picker_needs(self):
        path = write(self.root / "m.gguf", *chat_model("Qwen Tiny", "qwen3", 32768, 15, "0.6B"),
                     kv_str_array("tokenizer.ggml.tokens", ["a", "b"]))
        info = read_gguf_info(path)
        self.assertEqual((info["title"], info["architecture"], info["context_length"], info["quantization"], info["size_label"]),
                         ("Qwen Tiny", "qwen3", 32768, "Q4_K_M", "0.6B"))
        self.assertEqual((info["kind"], info["name"], info["size_bytes"]), ("gguf", "m.gguf", path.stat().st_size))

    def test_skips_arrays_before_the_keys_it_wants_and_stops_at_the_tokenizer(self):
        path = write(self.root / "m.gguf", kv_u32_array("some.array", [1, 2, 3]), kv_str_array("some.strings", ["x", "yy"]),
                     *chat_model(), kv_str_array("tokenizer.ggml.tokens", ["zzzz"] * 1000))
        self.assertEqual(read_gguf_info(path)["context_length"], 4096)

    def test_unknown_quantization_and_missing_name_fall_back_gracefully(self):
        path = write(self.root / "weird-name.gguf", kv_str("general.architecture", "llama"), kv_u32("general.file_type", 999))
        info = read_gguf_info(path)
        self.assertIsNone(info["quantization"]); self.assertEqual(info["title"], "weird-name"); self.assertEqual(info["context_length"], 0)

    def test_rejects_things_that_are_not_usable_models(self):
        (self.root / "empty.gguf").write_bytes(b"")
        (self.root / "text.gguf").write_text("hello world, this is not a model file at all")
        (self.root / "trunc.gguf").write_bytes(gguf_bytes(*chat_model())[:40])
        write(self.root / "v1.gguf", *chat_model(), version=1)
        write(self.root / "noarch.gguf", kv_str("general.name", "x"))
        write(self.root / "proj.gguf", *chat_model(arch="clip"))
        for name in ("empty", "text", "trunc", "v1", "noarch", "proj"):
            with self.assertRaises(ValueError, msg=name): read_gguf_info(self.root / f"{name}.gguf")
        with self.assertRaises(ValueError): read_gguf_info(self.root / "missing.gguf")


class ChatTemplateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_reads_a_template_that_sits_after_large_tokenizer_arrays(self):
        template = "{% if enable_thinking %}<think>{% endif %}{{ messages }}"
        path = write(self.root / "m.gguf", *chat_model(), kv_str_array("tokenizer.ggml.tokens", ["tok%d" % n for n in range(5000)]),
                     kv_u32_array("tokenizer.ggml.token_type", list(range(5000))), kv_str("tokenizer.chat_template", template), kv_u32("tokenizer.ggml.eos_token_id", 2))
        self.assertEqual(read_chat_template(path), template)

    def test_a_model_without_a_template_gives_an_empty_string(self):
        self.assertEqual(read_chat_template(write(self.root / "m.gguf", *chat_model())), "")

    def test_unreadable_files_raise_value_error(self):
        (self.root / "empty.gguf").write_bytes(b"")
        (self.root / "text.gguf").write_text("not a model, just some words to make it long enough to read")
        (self.root / "trunc.gguf").write_bytes(gguf_bytes(*chat_model(), kv_str("tokenizer.chat_template", "x" * 100))[:70])
        for name in ("empty", "text", "trunc"):
            with self.assertRaises(ValueError, msg=name): read_chat_template(self.root / f"{name}.gguf")
        with self.assertRaises(ValueError): read_chat_template(self.root / "missing.gguf")

    def test_thinking_support_is_recognised_from_the_template(self):
        for yes in ("{% if enable_thinking %}x{% endif %}", "assistant: <think>\n", "{{ message.reasoning_content }}", "{{ reasoning_effort }}"):
            self.assertTrue(supports_thinking(yes), yes)
        for no in ("", "<start_of_turn>user\n{{ content }}<end_of_turn>", "[INST] {{ content }} [/INST]"):
            self.assertFalse(supports_thinking(no), no)

    def test_a_template_that_takes_a_reasoning_effort_offers_levels_and_an_on_off_one_does_not(self):
        gpt_oss = "{% set e = reasoning_effort | default('medium') %}Reasoning: {{ e }}"
        self.assertEqual(thinking_levels(gpt_oss), ("low", "medium", "high"))
        self.assertEqual(thinking_levels("{{ reasoning_effort }}"), ("low", "medium", "high"))
        self.assertEqual(thinking_levels("{% if reasoning_effort == 'minimal' %}x{% endif %}{{ reasoning_effort }}"), ("minimal", "low", "medium", "high"))
        for none in ("", "{% if enable_thinking %}<think>{% endif %}", "assistant: <think>\n", "{{ message.reasoning_content }}"):
            self.assertEqual(thinking_levels(none), (), none)
        self.assertFalse(thinking_can_turn_off(gpt_oss))                               # a model that always reasons has no Off
        self.assertTrue(thinking_can_turn_off("{% if enable_thinking %}x{% endif %}{{ reasoning_effort }}"))


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_finds_nested_models_sorted_by_title_and_ignores_the_rest(self):
        write(self.root / "a" / "b" / "zeta.gguf", *chat_model("Zeta"))
        write(self.root / "alpha.gguf", *chat_model("alpha"))
        write(self.root / "mmproj-vision.gguf", *chat_model(arch="clip"))
        (self.root / "notes.txt").write_text("hi"); (self.root / "broken.gguf").write_bytes(b"nope")
        found = discover_gguf([self.root])
        self.assertEqual([m["title"] for m in found], ["alpha", "Zeta"])

    def test_importance_matrix_files_are_not_models_but_a_model_named_for_one_is(self):
        from gui.gguf import helper_kind
        for name in ("imatrix_unsloth.gguf", "imatrix.gguf", "Qwen3.8-27B-imatrix.gguf", "imatrix_unsloth.dat"):
            self.assertEqual(helper_kind(name), "imatrix", name)
        for name in ("m-Q4_K_M-imatrix.gguf", "imatrix-Q4_K_M.gguf", "imatrix-model-IQ4_XS.gguf", "model.gguf"):
            self.assertEqual(helper_kind(name), "", name)
        write(self.root / "model.gguf", *chat_model("Model"))
        matrix = write(self.root / "imatrix_unsloth.gguf", *chat_model("Matrix"))
        self.assertEqual([m["title"] for m in discover_gguf([self.root])], ["Model"])
        with self.assertRaisesRegex(ValueError, "Importance matrix"):
            read_gguf_info(matrix)

    def test_the_shared_split_name_pattern(self):
        from gui.gguf import SPLIT_PART
        found = SPLIT_PART.match("Big-Q4_K_M-00002-of-00005.GGUF")
        self.assertEqual((found["stem"], int(found["index"]), int(found["count"]), found["ext"]), ("Big-Q4_K_M", 2, 5, ".GGUF"))
        for name in ("Big-Q4_K_M.gguf", "Big-2-of-5.gguf", "Big-00002-of-00005.gguf.part", "Big-00002-of-00005.bin"): self.assertIsNone(SPLIT_PART.match(name), name)

    def test_sampling_cache_tracks_file_changes_and_returns_independent_values(self):
        from unittest.mock import patch
        from gui.gguf import read_sampling_metadata
        path = write(self.root / "cached.gguf", kv_f32("general.sampling.temp", 0.5))
        read_sampling_metadata(path).clear()
        with patch("gui.gguf._walk_metadata", side_effect=AssertionError("unnecessary scan")):
            self.assertEqual(read_sampling_metadata(path), {"temperature": 0.5})
        write(path, *chat_model("Updated"))
        self.assertEqual(read_sampling_metadata(path), {})

    def test_template_and_sampling_readers_still_agree_after_sharing_a_walker(self):
        from gui.gguf import read_chat_template, read_sampling_metadata
        path = write(self.root / "t.gguf", *chat_model("T"), kv_str("tokenizer.chat_template", "{{ x }}"), kv_str_array("tokenizer.ggml.tokens", ["a", "b"]),
                     kv_f32("general.sampling.temp", 0.5))
        self.assertEqual(read_chat_template(path), "{{ x }}"); self.assertEqual(read_sampling_metadata(path), {"temperature": 0.5})
        bare = write(self.root / "b.gguf", *chat_model("B"))
        self.assertEqual(read_chat_template(bare), ""); self.assertEqual(read_sampling_metadata(bare), {})
        with self.assertRaises(ValueError): read_chat_template(self.root / "missing.gguf")

    def test_mtp_drafters_are_not_listed_or_added_as_models(self):
        write(self.root / "model.gguf", *chat_model("Model"))
        drafter = write(self.root / "MTP" / "mtp-model.gguf", *chat_model("Drafter"))
        self.assertEqual([m["title"] for m in discover_gguf([self.root])], ["Model"])
        with self.assertRaisesRegex(ValueError, "MTP drafter"):
            read_gguf_info(drafter)

    def test_only_the_first_part_of_a_split_model_is_listed(self):
        for part in (1, 2, 3):
            write(self.root / f"big-{part:05d}-of-00003.gguf", *chat_model("Big"))
        self.assertEqual([Path(m["path"]).name for m in discover_gguf([self.root])], ["big-00001-of-00003.gguf"])

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_symlinked_duplicates_are_listed_once(self):
        real = write(self.root / "blobs" / "real.gguf", *chat_model("Real"))
        (self.root / "snap").mkdir(); (self.root / "snap" / "link.gguf").symlink_to(real)
        self.assertEqual(len(discover_gguf([self.root])), 1)

    def test_missing_folders_limits_and_depth_are_handled(self):
        for n in range(5): write(self.root / f"m{n}.gguf", *chat_model(f"M{n}"))
        write(self.root / "1" / "2" / "3" / "deep.gguf", *chat_model("Deep"))
        self.assertEqual(discover_gguf([self.root / "nope"]), [])
        self.assertEqual(len(discover_gguf([self.root], limit=3)), 3)
        self.assertNotIn("Deep", [m["title"] for m in discover_gguf([self.root], max_depth=2)])


if __name__ == "__main__":
    unittest.main()


class ProjectorTests(unittest.TestCase):
    def test_a_projector_says_what_it_can_encode(self):
        with tempfile.TemporaryDirectory() as d:
            both = write(Path(d) / "mmproj-a.gguf", kv_str("general.architecture", "clip"), kv_bool("clip.has_vision_encoder", True), kv_bool("clip.has_audio_encoder", True))
            vision = write(Path(d) / "mmproj-b.gguf", kv_str("general.architecture", "clip"), kv_bool("clip.has_vision_encoder", True))
            silent = write(Path(d) / "mmproj-c.gguf", kv_str("general.architecture", "clip"))       # a speech model's projector holds a codec, not an encoder
            self.assertEqual(read_projector_abilities(both), {"vision": True, "audio": True})
            self.assertEqual(read_projector_abilities(vision), {"vision": True, "audio": False})
            self.assertEqual(read_projector_abilities(silent), {"vision": False, "audio": False})
            (Path(d) / "junk.gguf").write_bytes(b"not gguf")
            with self.assertRaises(ValueError): read_projector_abilities(Path(d) / "junk.gguf")


class CodecTests(unittest.TestCase):
    def test_speech_codecs_are_companions_not_models(self):
        from gui.gguf import helper_kind
        for name in ("qwen-tokenizer-12hz-Q4_K_M.gguf", "qwen-tokenizer-12hz-Q8_0.gguf", "WavTokenizer-Large-75-F16.gguf", "model-codec-F16.gguf", "x-vocoder.gguf"):
            self.assertEqual(helper_kind(name), "codec", name)
        for name in ("qwen-talker-1.7b-base-Q8_0.gguf", "Qwen3-8B-Q4_K_M.gguf", "Llama-3.2-3B-Instruct-Q4_K_M.gguf", "mmproj-M-F16.gguf"):
            self.assertNotEqual(helper_kind(name), "codec", name)
        with tempfile.TemporaryDirectory() as d:
            codec = write(Path(d) / "qwen-tokenizer-12hz-Q4_K_M.gguf", kv_str("general.architecture", "qwen3-tts"))
            with self.assertRaisesRegex(ValueError, "loaded together with a speech model"): read_gguf_info(codec)
            self.assertEqual(discover_gguf([Path(d)]), [])                                                          # and it is not listed
