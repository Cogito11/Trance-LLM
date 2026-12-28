"""Per-model generation settings for GGUF models: sampling defaults from the file, the context window and Apply and reload."""
from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from test_gguf import chat_model, kv_str, kv_u32, write as write_gguf, _s  # noqa: E402
from test_model_picker import WindowCase  # noqa: E402
from gui.gguf import default_context, model_sampling_defaults, read_gguf_info, read_sampling_metadata  # noqa: E402
from gui.load_options import LoadOptions
from gui.storage import read_json  # noqa: E402


def kv_f32(key, value): return _s(key) + struct.pack("<I", 6) + struct.pack("<f", value)


class SamplingDefaultsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name); self.addCleanup(self.tmp.cleanup)

    def test_values_stored_in_the_file_are_read_even_after_the_tokenizer_keys(self):
        path = write_gguf(self.root / "m.gguf", *chat_model(), kv_str("tokenizer.chat_template", "x"),
                          kv_f32("general.sampling.temp", 0.6), kv_f32("general.sampling.top_p", 0.95), kv_u32("general.sampling.top_k", 20))
        self.assertEqual(read_sampling_metadata(path), {"temperature": float(struct.unpack("<f", struct.pack("<f", 0.6))[0]), "top_p": float(struct.unpack("<f", struct.pack("<f", 0.95))[0]), "top_k": 20})
        values = model_sampling_defaults(path, read_gguf_info(path))
        self.assertEqual((values["source"], values["top_k"]), ("file", 20)); self.assertAlmostEqual(values["temperature"], 0.6, places=5)

    def test_a_file_that_says_nothing_gets_llama_cpps_defaults(self):
        path = write_gguf(self.root / "plain.gguf", *chat_model("Plain Model"))
        self.assertEqual(model_sampling_defaults(path, read_gguf_info(path)),
                         {"temperature": 0.8, "top_p": 0.95, "top_k": 40, "source": "generic"})

    def test_gpt_oss_gets_its_authors_values_unless_the_file_says_otherwise(self):
        path = write_gguf(self.root / "gpt-oss-20b-mxfp4.gguf", *chat_model("gpt-oss-20b", "gpt-oss"))
        self.assertEqual(model_sampling_defaults(path, read_gguf_info(path)),
                         {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "source": "family"})
        other = write_gguf(self.root / "gpt-oss-b.gguf", *chat_model("gpt-oss-20b", "gpt-oss"), kv_u32("general.sampling.top_k", 5))
        values = model_sampling_defaults(other, read_gguf_info(other))
        self.assertEqual((values["top_k"], values["temperature"], values["source"]), (5, 1.0, "file"))

    def test_an_unreadable_file_falls_back_instead_of_raising(self):
        bad = self.root / "bad.gguf"; bad.write_bytes(b"nope")
        self.assertEqual(model_sampling_defaults(bad)["source"], "generic")

    def test_default_context(self):
        self.assertEqual((default_context(131072), default_context(131072, True), default_context(4096, True), default_context(0)), (8192, 16384, 4096, 8192))


class SidebarTests(WindowCase):
    use_fakes = True

    def setUp(self):
        super().setUp()
        root = Path(self.temp.name) / "models"
        self.oss = read_gguf_info(write_gguf(root / "gpt-oss.gguf", *chat_model("GPT OSS", "gpt-oss", 131072, 15),
                                             kv_str("tokenizer.chat_template", "{% if reasoning_effort %}Reasoning: {{ reasoning_effort }}{% endif %}")))
        self.gguf.append(self.oss)

    def load(self, w, path):
        w._load_model(path); self.idle(w)

    def enabled(self, w):
        """Which rows are usable right now."""
        return {title: row.field.isEnabled() for title, row in w.setting_rows.items()}

    def test_settings_for_loaded_model_are_independent_of_selection_preference(self):
        w = self.window()
        w._select_model(self.gguf[0]["path"])
        self.idle(w)
        w._open_model_picker()
        self.assertFalse(w.model_picker.loading_settings.isChecked())
        self.assertTrue(w.model_picker.settings_button.isVisible())
        w.model_picker.settings_button.click()
        self.assertFalse(w.model_picker.isVisible())
        self.assertTrue(w.loading_prompt.isVisible())
        self.assertEqual(w.loading_prompt.load_button.text(), "Reload model")
        w.loading_prompt.context.setValue(3072)
        w.loading_prompt.load_button.click()
        self.idle(w)
        self.assertEqual(w.context_spin.value(), 3072)
        self.assertFalse(w.model_picker.loading_settings.isChecked())

    def test_loading_popup_is_optional_and_cancel_does_not_change_the_model(self):
        w = self.window()
        path = self.gguf[0]["path"]
        w._open_model_picker()
        self.assertFalse(w.model_picker.loading_settings.isChecked())
        w.model_picker.loading_settings.click()
        QTest.mouseClick(w.model_picker.list.viewport(), Qt.MouseButton.LeftButton, pos=self.row(w, path))
        popup = w.loading_prompt
        self.assertTrue(popup.isVisible())
        self.assertFalse(w.engine.busy)
        popup.fields.layers.setValue(0)
        popup.context.setValue(2048)
        QTest.keyClick(popup, Qt.Key.Key_Escape)
        self.assertFalse(popup.isVisible())
        self.assertFalse(w.active_model)
        self.assertNotIn(path, w._model_sampling)
        w._choose_default_model()
        self.assertFalse(w.model_picker.loading_settings.isVisible())
        w.model_picker.dismiss()
        w._select_model(self.trance[0]["path"])
        self.idle(w)
        self.assertFalse(popup.isVisible())
        self.assertEqual(w.active_model, self.trance[0]["path"])

    def test_loading_popup_and_generation_share_values_and_launch_flags(self):
        w = self.window({"show_loading_settings": True})
        path = self.gguf[0]["path"]
        w._select_model(path)
        d = w.loading_prompt
        self.assertEqual(d.fields.values(), LoadOptions())
        d.context.setValue(3072)
        d.fields.layers.setValue(2)
        d.fields.cache.setCurrentIndex(1)
        d.fields.offload.setCurrentIndex(1)
        d.load_button.click()
        self.idle(w)
        self.assertEqual(w.context_spin.value(), 3072)
        self.assertEqual(w.loading_fields.values(), LoadOptions(2, "q8_0", False))
        self.assertFalse(w.apply_context.isEnabled())
        args = w.engine.llama.process.arguments()
        self.assertIn("--no-kv-offload", args)
        for flag, value in (("--gpu-layers", "2"), ("--cache-type-k", "q8_0"), ("--cache-type-v", "q8_0"), ("--flash-attn", "on")):
            self.assertEqual(args[args.index(flag) + 1], value)
        w.loading_fields.cache.setCurrentIndex(2)
        self.assertTrue(w.apply_context.isEnabled())
        self.assertNotIn("q4_0", w.engine.llama.process.arguments())
        w.apply_context.click()
        self.idle(w)
        self.assertIn("q4_0", w.engine.llama.process.arguments())
        w.close()
        again = self.window()
        again._select_model(path)
        self.assertTrue(again.loading_prompt.isVisible())
        self.assertEqual(again.loading_prompt.fields.values(), LoadOptions(2, "q4_0", False))
        self.assertEqual(again.loading_prompt.context.value(), 3072)
        again.loading_prompt.dismiss()
        again._select_model(self.gguf[1]["path"])
        self.assertEqual(again.loading_prompt.fields.values(), LoadOptions())

    def test_prompt_bar_reflects_progress_only_until_generation(self):
        w = self.window()
        w.operation = "chat"
        w.engine.prompt_progress.emit(800, 1000, 512)
        self.assertTrue(w.prompt_bar.isVisible())
        self.assertIn("80%", w.statusBar().currentMessage())
        self.assertIn("512 cached", w.statusBar().currentMessage())
        w.engine.state_changed.emit("Generating…")
        self.assertFalse(w.prompt_bar.isVisible())
        w.operation = None

    def test_every_setting_is_shown_and_only_the_ones_that_do_not_apply_are_dimmed(self):   # the speech section is shown only for a model that can speak
        w = self.window()
        SPEECH = ["Voice", "Reference voice", "Reference text", "Language", "Speed"]
        every = ["Temperature", "Top P", "Top K", "Seed", "Max tokens", "Thinking", *SPEECH, "Context", "GPU layers", "KV cache", "KV offload"]
        self.assertEqual(list(w.setting_rows), every)
        self.assertFalse(w.setting_sections["speech"].isVisibleTo(w) or any(w.setting_rows[t].isVisibleTo(w) for t in SPEECH))      # a model that cannot speak is not shown speech options
        for state in ("none", "trance", "gguf"):
            if state == "trance": self.load(w, self.trance[0]["path"])
            if state == "gguf": self.load(w, self.oss["path"])
            self.assertEqual({t for t, row in w.setting_rows.items() if row.isVisibleTo(w.settings)}, set(every) - set(SPEECH), state)      # all shown but the speech section, which only a model that speaks gets
            self.assertTrue(w.apply_context.isVisibleTo(w.settings))
            if state == "gguf": self.assertEqual({t for t, on in self.enabled(w).items() if not on}, set(SPEECH))          # none of these models speaks
            else: self.assertEqual({t for t, on in self.enabled(w).items() if not on}, {"Thinking", *SPEECH, "Context", "GPU layers", "KV cache", "KV offload"})
            if state == "trance": self.assertIn("fixed context window", w.setting_rows["Context"].toolTip())
            if state == "none": self.assertIn("Load a model", w.setting_rows["Context"].toolTip())
        self.load(w, self.gguf[0]["path"])                                         # a model with no thinking mode dims only Thinking
        self.assertEqual({t for t, on in self.enabled(w).items() if not on}, {"Thinking", "Voice", "Reference voice", "Reference text", "Language", "Speed"})
        self.assertIn("does not have a thinking mode", w.setting_rows["Thinking"].toolTip())
        self.assertIn("does not produce speech", w.setting_rows["Voice"].toolTip())

    def test_the_panel_names_the_model_its_values_belong_to(self):
        w = self.window()
        self.assertEqual(w.settings_scope.text(), "No model loaded")
        self.load(w, self.oss["path"]); self.assertIn("GPT OSS", w.settings_scope.text()); self.assertIn("GGUF", w.settings_scope.text())
        self.load(w, self.trance[0]["path"]); self.assertIn("Trance engine", w.settings_scope.text())

    def test_hovering_a_row_shows_its_description_in_the_help_strip(self):
        w = self.window(); help_text = w.settings_help
        self.assertEqual(help_text.text(), w.DEFAULT_HELP)
        w.setting_rows["Top K"].help_changed.emit(w.setting_rows["Top K"].full_help()); self.assertIn("K most likely", help_text.text())
        w.setting_rows["Top K"].help_changed.emit(""); self.assertEqual(help_text.text(), w.DEFAULT_HELP)
        row = w.setting_rows["Context"]; self.assertIn("Not available", row.toolTip()); self.assertIn("Not available", row.full_help())

    def test_sliders_and_inputs_move_together(self):
        w = self.window(); self.load(w, self.oss["path"])
        w.temperature_slider.setValue(w.temperature_slider.maximum()); self.assertEqual(w.temperature.value(), 2.0)
        w.temperature.setValue(1.0); self.assertEqual(w.temperature_slider.value(), 95)
        w.top_k.setValue(500); self.assertEqual(w.top_k_slider.value(), w.top_k_slider.maximum())     # the box can go past the slider's reach
        w.context_slider.setValue(0); self.assertEqual(w.context_spin.value(), 2048)
        w.context_slider.setValue(w.context_slider.maximum()); self.assertEqual(w.context_spin.value(), 131072)
        w.context_spin.setValue(16384); self.assertTrue(0 < w.context_slider.value() < w.context_slider.maximum())

    def test_loading_a_gguf_shows_its_own_values_and_trance_models_keep_theirs(self):
        w = self.window({"temperature": 0.5, "top_p": 0.9, "top_k": 30, "seed": 123})
        self.assertEqual((w.temperature.value(), w.top_k.value(), w.seed.value()), (0.5, 30, 123))
        self.load(w, self.oss["path"])
        self.assertEqual((w.temperature.value(), w.top_p.value(), w.top_k.value()), (1.0, 1.0, 0))
        self.assertEqual((w.seed.value(), w.seed.text()), (-1, "Random"))
        self.assertIn("authors recommend", w.sampling_note.text()); self.assertFalse(w.reset_sampling.isEnabled())
        self.assertEqual((w.temperature_slider.value(), w.top_k_slider.value()), (95, 0))      # the handles follow the model's values
        self.load(w, self.trance[0]["path"])
        self.assertEqual((w.temperature.value(), w.top_p.value(), w.top_k.value(), w.seed.value()), (0.5, 0.9, 30, 123))
        self.assertEqual(w.sampling_note.text(), "Shared by every Trance model.")
        self.assertTrue(w.reset_sampling.isEnabled())                                   # these differ from the usual defaults
        QTest.mouseClick(w.reset_sampling, Qt.MouseButton.LeftButton)
        self.assertEqual((w.temperature.value(), w.top_p.value(), w.top_k.value()), (0.8, 0.95, 40)); self.assertFalse(w.reset_sampling.isEnabled())

    def test_trance_models_show_their_fixed_context_window(self):
        w = self.window(); self.load(w, self.trance[1]["path"])
        self.assertEqual(w.context_spin.value(), 1024); self.assertFalse(w.context_spin.isEnabled() or w.context_slider.isEnabled())
        self.assertFalse(w.apply_context.isEnabled()); self.assertIn("Fixed for Trance", w.context_note.text())

    def test_edits_belong_to_one_model_and_can_be_reset(self):
        w = self.window()
        self.load(w, self.gguf[0]["path"])
        self.assertEqual((w.temperature.value(), w.top_k.value()), (0.8, 40)); self.assertIn("usual defaults", w.sampling_note.text())
        w.temperature.setValue(0.3); self.assertTrue(w.reset_sampling.isEnabled())
        self.load(w, self.oss["path"]); self.assertEqual(w.temperature.value(), 1.0)
        self.load(w, self.gguf[0]["path"]); self.assertAlmostEqual(w.temperature.value(), 0.3)           # remembered for that model
        QTest.mouseClick(w.reset_sampling, Qt.MouseButton.LeftButton)
        self.assertEqual(w.temperature.value(), 0.8); self.assertFalse(w.reset_sampling.isEnabled())
        self.assertNotIn(self.gguf[0]["path"], w._model_sampling)

    def test_gguf_edits_do_not_leak_into_the_values_saved_for_trance_models(self):
        w = self.window({"temperature": 0.5})
        self.load(w, self.oss["path"]); w.top_k.setValue(7); w._save_preferences()
        saved = read_json(self.state / "settings.json")
        self.assertEqual((saved["temperature"], saved["seed"], saved["seed_gguf"]), (0.5, 4004, -1))
        self.assertEqual(saved["model_sampling"][self.oss["path"]]["top_k"], 7)
        again = self.window()                                                         # a fresh window starts from the saved values
        self.assertEqual((again.temperature.value(), again.seed.value()), (0.5, 4004))
        self.load(again, self.oss["path"]); self.assertEqual(again.top_k.value(), 7)

    def test_the_context_choice_applies_only_when_the_model_is_reloaded(self):
        w = self.window(); path = self.oss["path"]
        self.load(w, path)
        self.assertEqual(w.engine.llama._context, 16384)                               # a model that thinks starts with a larger window
        self.assertEqual(w.context_spin.value(), 16384); self.assertFalse(w.apply_context.isEnabled())
        self.assertEqual((w.context_spin.minimum(), w.context_spin.maximum()), (2048, 131072))
        w.context_slider.setValue(w.context_slider.value() + 100)                       # dragging the slider is the same as typing
        pending = w.context_spin.value(); self.assertGreater(pending, 16384)
        w.context_spin.setValue(32768)
        self.assertTrue(w.apply_context.isEnabled()); self.assertIn("Reload to use 32,768", w.context_note.text())
        self.assertEqual(w.engine.llama._context, 16384)                               # nothing changes until Apply
        QTest.mouseClick(w.apply_context, Qt.MouseButton.LeftButton); self.idle(w)
        self.assertEqual((w.engine.llama._context, w._context_window()), (32768, 32768))
        self.assertFalse(w.apply_context.isEnabled()); self.assertEqual(w.active_model, path)
        self.assertEqual(w.context_label.toolTip().split(" / ")[-1].split(" ")[0], "32,768")
        self.assertEqual(w.max_tokens.maximum(), 32767)
        self.assertEqual(read_json(self.state / "settings.json")["model_sampling"][path]["context"], 32768)
        self.load(w, self.gguf[0]["path"]); self.load(w, path)
        self.assertEqual(w.engine.llama._context, 32768)                               # remembered for this model

    def test_the_whole_panel_locks_while_the_engine_is_busy(self):
        w = self.window(); self.load(w, self.oss["path"])
        w.context_spin.setValue(8192); self.assertTrue(w.apply_context.isEnabled())
        w._set_busy(True)
        self.assertFalse(w.apply_context.isEnabled() or any(self.enabled(w).values()) or w.reset_sampling.isEnabled())
        self.assertNotIn("Not available", w.setting_rows["Temperature"].toolTip())     # busy is not "does not apply"
        w._set_busy(False); self.assertTrue(w.apply_context.isEnabled())
        self.assertEqual({t for t, on in self.enabled(w).items() if not on}, {"Voice", "Reference voice", "Reference text", "Language", "Speed"})   # unlocked again; speech never applied to this model

    def test_thinking_in_the_panel_and_under_the_message_box_are_one_setting(self):
        w = self.window(); self.load(w, self.oss["path"])
        combo, button = w.think_combo, w.think_button
        self.assertEqual([combo.itemText(i) for i in range(combo.count())], ["Low", "Medium", "High"])
        self.assertEqual(combo.currentText(), "Medium")
        combo.setCurrentIndex(2); combo.activated.emit(2)
        self.assertEqual(button.level(), "high")
        button.set_level("low"); button.level_changed.emit("low"); self.assertEqual(combo.currentText(), "Low")
        self.assertEqual(w._generation_settings(w.active_model)["thinking_level"], "low")
        self.load(w, self.trance[0]["path"])
        self.assertEqual((combo.currentText(), combo.isEnabled()), ("N/A", False))


if __name__ == "__main__":
    unittest.main()
