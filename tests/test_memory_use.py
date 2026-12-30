"""The guess at how much memory a model takes: its arithmetic, and the places it is shown."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_gguf import chat_model, kv_u32, kv_u32_array, write as write_gguf  # noqa: E402
from test_model_picker import WindowCase  # noqa: E402

from gui import memory_use  # noqa: E402
from gui.gguf import read_gguf_info  # noqa: E402
from gui.models_pages import ModelRow  # noqa: E402


class EstimateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def model(self, *extra, name="m.gguf"):
        return read_gguf_info(write_gguf(self.root / name, *chat_model("M", "llama", 32768, 15), *extra))

    def test_estimate_cache_reuses_disk_sizes_until_refresh(self):
        info = self.model()
        cache = memory_use.EstimateCache()
        before = memory_use.estimate(info, 1024)
        after = memory_use.estimate(info, 2048)
        with patch.object(memory_use, "shard_paths", wraps=memory_use.shard_paths) as shards:
            self.assertEqual(cache.estimate(info, 1024), before)
            self.assertEqual(cache.estimate(info, 2048), after)
            self.assertEqual(shards.call_count, 1)
            cache.clear()
            self.assertEqual(cache.estimate(info, 1024), before)
            self.assertEqual(shards.call_count, 2)

    def test_quantization_reduces_only_the_cache_part_of_the_estimate(self):
        info = self.model()
        sizes = [memory_use.estimate(info, 1024, cache_type=key) for key in ("f16", "q8_0", "q4_0")]
        self.assertGreater(sizes[0], sizes[1])
        self.assertGreater(sizes[1], sizes[2])

    def test_a_longer_window_costs_more_by_the_size_of_the_cache(self):
        info = dict(self.model(), layers=32, width=4096, heads=32, kv_heads=8)
        cache = memory_use.estimate(info, 16384) - memory_use.estimate(info, 8192)
        self.assertEqual(cache, 8192 * 32 * 8 * (128 + 128) * 2)

    def test_the_file_is_read_for_what_sizes_the_cache(self):
        info = self.model(kv_u32("llama.attention.head_count_kv", 4), kv_u32("llama.attention.key_length", 64), kv_u32("llama.attention.value_length", 32))
        self.assertEqual((info["kv_heads"], info["key_length"], info["value_length"]), (4, 64, 32))

    def test_hybrid_attention_counts_only_active_unshared_layers_and_caps_local_cache(self):
        info = self.model(kv_u32("llama.embedding_length", 2048),
                          kv_u32_array("llama.attention.head_count", [16] * 4),
                          kv_u32_array("llama.attention.head_count_kv", [0, 2, 4, 4]),
                          kv_u32("llama.attention.sliding_window", 512),
                          kv_u32_array("llama.attention.sliding_window_pattern", [0, 1, 0, 0]),
                          kv_u32("llama.attention.key_length_swa", 64),
                          kv_u32("llama.attention.value_length_swa", 64),
                          kv_u32("llama.attention.shared_kv_layers", 1))
        self.assertEqual(memory_use._cache_bytes(info, 8192), 2 * (1024 * 2 * 128 + 8192 * 4 * 256))
        self.assertEqual(memory_use.estimate(info, 32768) - memory_use.estimate(info, 8192),
                         (32768 - 8192) * 4 * 256 * 2)

    def test_full_attention_interval_excludes_recurrent_layers(self):
        info = self.model(kv_u32("llama.embedding_length", 1024), kv_u32("llama.attention.head_count", 8),
                          kv_u32("llama.full_attention_interval", 4))
        self.assertEqual(memory_use._cache_bytes(info, 1024), 1024 * 8 * 256 * 2)

    def test_every_part_of_a_split_model_and_the_projector_count(self):
        first = self.model(name="big-00001-of-00002.gguf")
        alone = memory_use.estimate(first, 1024)
        (self.root / "big-00002-of-00002.gguf").write_bytes(b"x" * 5_000_000)
        (self.root / "mmproj.gguf").write_bytes(b"x" * 3_000_000)
        self.assertEqual(memory_use.estimate(dict(first, projector=str(self.root / "mmproj.gguf")), 1024), alone + 8_000_000)

    def test_it_warns_only_when_the_computer_looks_short(self):
        for memory, need, expected in (((8 << 30, 16 << 30), 4 << 30, ("gpu", "")), ((8 << 30, 16 << 30), 10 << 30, ("ram", "partly on the CPU, slower")),
                                       ((0, 16 << 30), 10 << 30, ("ram", "")), ((0, 8 << 30), 10 << 30, ("no", "may not fit on this computer")),
                                       ((0, 0), 10 << 30, ("", ""))):
            with patch("gui.hardware.memory", return_value=memory): self.assertEqual(memory_use.fits(need), expected, memory)
        with patch("gui.hardware.memory", return_value=(2 << 30, 16 << 30)):
            self.assertEqual(memory_use.fits(4 << 30, gpu_only=True)[0], "no")


class ShownTests(WindowCase):
    def test_the_picker_and_my_models_show_it(self):
        model = write_gguf(Path(self.temp.name) / "Shown-Q4_K_M.gguf", *chat_model("Shown", "llama", 32768, 15))
        self.gguf.append(read_gguf_info(model))
        w = self.window()
        entry = next(e for e in w._model_entries() if e["title"] == "Shown")
        self.assertRegex(entry["details"], r"~[\d.]+ [MG]B memory")
        w._refresh_library()
        with patch.object(memory_use, "estimate", side_effect=AssertionError("estimated while the picker was closed")):
            w._set_busy(True); w._set_busy(False)
        row = next(r for r in w.my_models_page.findChildren(ModelRow) if r.rec["title"] == "Shown")
        self.assertIn("memory", row.summary_label.text()); self.assertIn("Memory when loaded", [name for name, _ in row.rec["facts"]])


if __name__ == "__main__":
    unittest.main()
