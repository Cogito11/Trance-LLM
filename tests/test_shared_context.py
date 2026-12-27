"""In-window tool controls and the exact prompts sent to each chat backend."""
import copy
from pathlib import Path
import sys
from unittest.mock import patch

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from gui.chat_store import ChatStore
from gui import shared_context

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_model_picker import WindowCase  # noqa: E402


class SharedContextTests(WindowCase):
    def setUp(self):
        super().setUp()
        self.w = self.window()
        self.generate = self.enterContext(patch.object(self.w.engine, "generate"))
        self.load(self.trance[0])

    def load(self, model):
        self.w.engine.loaded_model = model["path"]
        self.w._active_model_changed()

    def send(self, text="hello"):
        self.w.composer.setPlainText(text)
        self.w._send_chat()
        return self.generate.call_args.args[1]

    def finish(self):
        self.w._delta("reply")
        self.w._finished(dict(reason="stop", generated_tokens=5, prompt_tokens=100, context_length=512))

    def test_tabs_independent_switches_and_reset(self):
        w = self.w
        self.assertEqual([tab.text() for tab in w.panel_tabs], ["Generation", "Tools"])
        self.assertTrue(w.setting_sections["sampling"].isVisibleTo(w))
        w.panel_tabs[1].click()
        self.assertTrue(w.tools.section.isVisibleTo(w))
        self.assertFalse(w.setting_sections["sampling"].isVisibleTo(w))
        self.assertEqual(len(w.tools.switches), 7)
        self.assertFalse(any(s.isChecked() for s in w.tools.switches.values()))
        for key, switch in w.tools.switches.items():
            QTest.mouseClick(switch, Qt.MouseButton.LeftButton)
            self.assertEqual(w.tools.enabled_keys, {key})
            values = w._context_preview(w.tools.enabled_keys)
            self.assertEqual(list(values), [key])
            QTest.keyClick(switch, Qt.Key.Key_Space)
            self.assertFalse(w.tools.enabled_keys)
        w.tools.switches["usage"].click()
        w.tools.switches["generation"].click()
        self.assertEqual(w.panel_tabs[1].text(), "Tools · 2")
        w._show_page(1)
        self.assertTrue(w.setting_sections["sampling"].isVisibleTo(w))
        self.assertFalse(w.tools.isVisibleTo(w))
        w._show_page(0)
        self.assertTrue(w.tools.isVisibleTo(w))
        w.tools.reset.click()
        self.assertFalse(w.tools.enabled_keys)

    def test_live_previews_follow_the_model_and_fit_the_short_window(self):
        w = self.w
        w.resize(1250, w.minimumHeight())
        w.panel_tabs[1].click()
        for switch in w.tools.switches.values():
            switch.click()
        model = w.tools.switches["model"]
        self.assertIn("Trance", model.detail.text())
        self.load(self.gguf[0])
        self.assertIn("Qwen Tiny", model.detail.text())
        # Nested scroll layouts may need several Qt event turns after the model changes.
        for _ in range(30):
            QTest.qWait(10)
            if all(s.height() >= s.heightForWidth(s.width()) for s in w.tools.switches.values()):
                break
        for switch in w.tools.switches.values():
            self.assertGreaterEqual(switch.height(), switch.heightForWidth(switch.width()))
        w.tools.clear()
        self.assertNotIn("Qwen Tiny", model.detail.text())

    def test_off_is_unchanged_and_regeneration_uses_fresh_values(self):
        w = self.w
        with patch.object(shared_context.hardware, "memory", side_effect=AssertionError("unexpected hardware query")):
            self.assertEqual(self.send(), [{"role": "user", "content": "hello"}])
            self.finish()
            w.tools.switches["timezone"].click()
            w._generate_reply(1)
            text = self.generate.call_args.args[1][0]["content"]
            self.assertIn("Time zone:", text)
            self.assertNotIn("Date and time:", text)
            self.assertTrue(text.endswith("\n\nhello"))
            self.finish()
            w.tools.clear()
            self.assertEqual(self.send("again"), [dict(role="user", content="hello"), dict(role="assistant", content="reply"),
                                                    dict(role="user", content="again")])
        self.assertNotIn("Shared context", str(ChatStore(self.state).load()[0]))

    def test_gguf_context_excludes_paths_and_uses_previous_turn_counts(self):
        w = self.w
        self.send()
        self.finish()
        self.load(self.gguf[0])
        for switch in w.tools.switches.values():
            switch.click()
        with patch.object(shared_context.hardware, "memory", return_value=(8 << 30, 32 << 30)):
            prompt = self.send("how much?")
        self.assertEqual([p["role"] for p in prompt], ["user", "assistant", "user"])
        text = prompt[-1]["content"]
        for title, _ in shared_context.OPTIONS.values():
            self.assertIn(title + ":", text)
        for expected in ("105 tokens", "4,096", "Qwen Tiny", "8.0 GiB GPU", "32.0 GiB RAM",
                         "2 prior messages", "Temperature", "chat age", "how much?"):
            self.assertIn(expected, text)
        self.assertNotIn(str(self.state.parent), text)
        self.assertEqual(w.current_chat["messages"][-2]["content"], "how much?")
        self.assertNotIn("Shared context", str(ChatStore(self.state).load()[0]))

    def test_per_chat_in_memory_only(self):
        w = self.w
        w.tools.switches["model"].click()
        self.assertIn("Model information: Trance", self.send()[0]["content"])
        self.finish()
        w._new_chat(temporary=True)
        self.assertFalse(w.tools.enabled_keys)
        w.tools.switches["hardware"].click()
        w._select_chat(0)
        self.assertEqual(w.tools.enabled_keys, {"model"})
        w._branch_chat(0)
        self.assertFalse(w.tools.enabled_keys)
        w._select_chat(1)
        self.assertEqual(w.tools.enabled_keys, {"model"})
        w.close()
        reopened = self.window()
        reopened._select_chat(1)
        self.assertFalse(reopened.tools.enabled_keys)

    def test_speech_only_preserves_the_exact_script(self):
        w = self.w
        w.tools.switches["model"].click()
        w.engine.capabilities.update(audio_out=True, text_out=False)
        self.load(self.gguf[0])
        self.assertFalse(w.tools.section.isEnabled())
        self.assertEqual(self.send("Say this."), [dict(role="user", content="Say this.")])

    def test_multimodal_preserves_images_and_original_text(self):
        picture = {"type": "image_url", "image_url": {"url": "example"}}
        for parts in ([picture], [picture, dict(type="text", text="explain")]):
            prompt = [dict(role="user", content=parts)]
            before = copy.deepcopy(prompt)
            result = shared_context.with_context(prompt, {"model": "Demo"})
            self.assertEqual(prompt, before)
            self.assertEqual(result[0]["content"][0], picture)
            self.assertIn("Model information: Demo", result[0]["content"][1]["text"])
            self.assertEqual(len(result[0]["content"]), 2)
            if len(parts) > 1:
                self.assertTrue(result[0]["content"][1]["text"].endswith("explain"))
