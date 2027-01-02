"""Generation and Tools sidebar, per-model sampling and loading settings."""
from __future__ import annotations
from pathlib import Path
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QWidget, QHBoxLayout, QVBoxLayout, QFrame, QStackedWidget, QScrollArea, QLineEdit
from . import shared_context, tool_session
from . import memory_use
from .backends.router import backend_kind
from .gguf import GENERIC_SAMPLING, model_sampling_defaults
from .tool_panel import ProfilePrompt, ToolSwitches
from .widgets import (
    CollapsibleSection, DropdownButton, LinkedSlider, NoWheelComboBox, NoWheelDoubleSpinBox, NoWheelSpinBox,
    SettingRow, SidePanel, SlidingPane, ThinkButton
)
from .loading_prompt import LoadingFields, CONTEXT_HELP, context_mapping
from .ui_helpers import label, button, segmented_bar

GENERATION_WIDTH = 280


class GenerationPanelMixin:
    def _build_generation(self, layout):
        self.settings = SidePanel(GENERATION_WIDTH); self.settings.setObjectName("settings")
        outer = QVBoxLayout(self.settings); outer.setContentsMargins(1,0,0,0); outer.setSpacing(0)
        self.panel_bar, self.panel_tabs = segmented_bar(("Generation", "Tools"), self._select_panel)
        tabs = QHBoxLayout(); tabs.setContentsMargins(12, 18, 12, 0); tabs.addWidget(self.panel_bar)
        outer.addLayout(tabs)
        self.panel_stack = QStackedWidget(); self.panel_stack.setObjectName("generationContent"); outer.addWidget(self.panel_stack, 1)
        self._chat_panel = 0
        self.panel_tabs[0].setChecked(True)
        content = QWidget(); content.setObjectName("generationContent")
        self.tools = shared_context.SharedContext(self._context_preview)
        self.agent_tools = ToolSwitches(self.preferences.get("tool_call_limit", tool_session.DEFAULT_LIMIT), self.tools)
        if not self.home_overlay: self.profile_prompt = ProfilePrompt(self, self.agent_tools)
        self.agent_tools.set_profiles(self.preferences.get("tool_profiles"))
        self.agent_tools.profiles_changed.connect(self._save_tool_profiles)
        self._apply_tool_preferences()
        if not self.home_overlay: self.agent_tools.confirm_terminal.connect(self.terminal_consent.ask)
        self.agent_tools.limit_changed.connect(self._tool_limit_changed)
        self.agent_tools.limit_row.help_changed.connect(self._show_setting_help)
        self.tools.count_changed.connect(self._tool_count_changed)
        self.agent_tools.count_changed.connect(self._tool_count_changed)
        if not self.home_overlay: self.agent_tools.count_changed.connect(self.flow.sync_permissions)
        self.agent_tools.workspace_requested.connect(self._choose_workspace)
        tools_page = QWidget(); tools_page.setObjectName("generationContent")
        tools_box = QVBoxLayout(tools_page); tools_box.setContentsMargins(0,0,0,0); tools_box.setSpacing(0)
        tools_box.addWidget(self.agent_tools); tools_box.addStretch()
        for page in (content, tools_page):
            scroll = QScrollArea(); scroll.setObjectName("generationScroll"); scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setWidget(page); self.panel_stack.addWidget(scroll)
        settings = QVBoxLayout(content); settings.setContentsMargins(12,12,12,12); settings.setSpacing(10)
        self.settings_scope = label("No model loaded","settingsScope"); self.settings_scope.setWordWrap(True); settings.addWidget(self.settings_scope)
        self.temperature = NoWheelDoubleSpinBox(); self.temperature.setRange(.05,2); self.temperature.setSingleStep(.05); self.temperature.setValue(self.preferences.get("temperature",.8))
        self.top_p = NoWheelDoubleSpinBox(); self.top_p.setRange(.01,1); self.top_p.setSingleStep(.05); self.top_p.setValue(self.preferences.get("top_p",.95))
        self.top_k = NoWheelSpinBox(); self.top_k.setRange(0,1024); self.top_k.setValue(self.preferences.get("top_k",40))
        self.max_tokens = NoWheelSpinBox(); self.max_tokens.setRange(0,1023); self.max_tokens.setSpecialValueText("No limit")
        # Small Trance models do best with a modest cap; chat models should be left to finish their answer. Remember each separately.
        self._max_values = {"trance": self.preferences.get("max_new_tokens",160), "gguf": self.preferences.get("max_new_tokens_gguf",0)}
        self._max_kind = "trance"; self.max_tokens.setValue(self._max_values["trance"])
        self.max_tokens.valueChanged.connect(lambda value: self._max_values.__setitem__(self._max_kind, value))
        # Trance models keep a fixed seed so a reply can be repeated; GGUF models start with a random one ("Random" is -1 for llama.cpp).
        self._seed_values = {"trance": self.preferences.get("seed",4004), "gguf": self.preferences.get("seed_gguf",-1)}
        self.seed = NoWheelSpinBox(); self.seed.setRange(0,2**31-1); self.seed.setValue(self._seed_values["trance"])
        self._sampling_kind = "trance"
        self._trance_values = {"temperature": self.temperature.value(), "top_p": self.top_p.value(), "top_k": self.top_k.value()}
        saved_sampling = self.preferences.get("model_sampling")        # per GGUF model: its sampling values and its context window
        self._model_sampling = {k: v for k, v in saved_sampling.items() if isinstance(k, str) and isinstance(v, dict)} if isinstance(saved_sampling, dict) else {}
        self._sampling_save = QTimer(self.settings); self._sampling_save.setSingleShot(True); self._sampling_save.timeout.connect(self._save_preferences)
        for spin in (self.temperature, self.top_p, self.top_k): spin.valueChanged.connect(self._sampling_edited)
        self.seed.valueChanged.connect(lambda _v: self._sampling_save.start(600))
        self.context_spin = NoWheelSpinBox(); self.context_spin.setSingleStep(256); self.context_spin.setGroupSeparatorShown(True); self.context_spin.setKeyboardTracking(False)
        self.think_combo = NoWheelComboBox(); self.think_combo.activated.connect(self._think_combo_picked)
        self.voice_combo = NoWheelComboBox(); self.voice_combo.activated.connect(self._voice_picked)
        # Speech options beyond the voice. Each model keeps its own; a model that lacks one rejects it with a message that is shown on the reply.
        self.reference_button = DropdownButton(); self.reference_button.clicked.connect(self._reference_menu)
        self.reference_text = QLineEdit(); self.reference_text.setPlaceholderText("What the clip says"); self.reference_text.editingFinished.connect(self._speech_edited)
        self.language_combo = NoWheelComboBox(); self.language_combo.setEditable(True); self.language_combo.lineEdit().setPlaceholderText("Auto")
        for code in ("", "en", "zh", "de", "es", "fr", "it", "ja", "ko", "pt", "ru"): self.language_combo.addItem(code or "Auto", code)
        self.language_combo.activated.connect(self._speech_edited); self.language_combo.lineEdit().editingFinished.connect(self._speech_edited)
        self.speed_spin = NoWheelDoubleSpinBox(); self.speed_spin.setRange(.25, 4.0); self.speed_spin.setSingleStep(.05); self.speed_spin.setDecimals(2); self.speed_spin.setValue(1.0)
        self.speed_spin.valueChanged.connect(lambda _v: self._speech_edited())
        self.top_k_slider = LinkedSlider.scaled(self.top_k, 0, 200, 1)
        self.temperature_slider = LinkedSlider.scaled(self.temperature, .05, 2, 100); self.top_p_slider = LinkedSlider.scaled(self.top_p, .01, 1, 100)
        self.context_slider = LinkedSlider(self.context_spin, to_pos=lambda v: 0, to_value=lambda p: 0, maximum=1)
        self.context_spin.valueChanged.connect(lambda _v: self._update_apply_state())
        self.setting_rows = {}
        self.setting_sections = {}                                   # key -> CollapsibleSection: each group of settings is a rounded outline that can be folded
        current = [settings]                                         # where the next row goes: the open section's body
        def row(title, field, help_text, slider=None):
            widget = SettingRow(title, field, help_text, slider); widget.help_changed.connect(self._show_setting_help)
            self.setting_rows[title] = widget; current[0].addWidget(widget); return widget
        def section(key, title, trailing=None):
            box = CollapsibleSection(title, trailing); box.toggled.connect(lambda open_, k=key: self._section_toggled(k, open_))
            self.setting_sections[key] = box; settings.addWidget(box); current[0] = box.body
        self.reset_sampling = button("Reset", self._reset_sampling); self.reset_sampling.setObjectName("linkButton")
        self.reset_sampling.setCursor(Qt.CursorShape.PointingHandCursor)
        section("sampling", "SAMPLING", self.reset_sampling)
        row("Temperature", self.temperature, "Controls randomness. Lower values give more predictable replies; higher values add variety.", self.temperature_slider)
        row("Top P", self.top_p, "Keeps likely next tokens up to this total probability. Lower values narrow the choices.", self.top_p_slider)
        row("Top K", self.top_k, "Limits each choice to the K most likely tokens. Set 0 to allow the whole vocabulary.", self.top_k_slider)
        self.sampling_note = label("","parameterDescription"); self.sampling_note.setWordWrap(True); current[0].addWidget(self.sampling_note)    # where the three values above came from
        row("Seed", self.seed, "Use the same seed with an identical model, prompt and settings to repeat a response. GGUF models start with Random, a new seed every time.")
        section("output", "OUTPUT")
        row("Max tokens", self.max_tokens, "Caps the reply length. No limit lets the model finish its answer, up to what its context window holds.")
        row("Thinking", self.think_combo, "Lets a model that supports it reason before it answers. The reasoning is shown in a fold above the reply.")
        # The speech section is only there for a model that can speak, so the panel stays as short as it was for every other model.
        section("speech", "SPEECH")
        row("Voice", self.voice_combo, "The voice a model that can speak uses for its audio replies, from the voices that model offers. Each model remembers its own.")
        row("Reference voice", self.reference_button, "A short recording (wav or mp3) of a voice to copy. Only models that can clone a voice use it, and some need one. It replaces the predefined voice. A model with no voice of its own makes one up; without a clip, the app keeps the first sentence's voice for the rest of the reply.")
        row("Reference text", self.reference_text, "What is said in the reference clip. Some models (such as Qwen3-TTS) clone more closely with it.")
        row("Language", self.language_combo, "The language of the text, as a code such as en, de or zh. Auto leaves it to the model. Not every model uses it.")
        row("Speed", self.speed_spin, "How fast the voice speaks, relative to the model's own pace (1 is normal). Only some models can change it; the others say so.")
        section("model", "MODEL")
        row("Context", self.context_spin, CONTEXT_HELP, self.context_slider)
        self.loading_fields = LoadingFields(self.settings, row)
        self.loading_fields.changed.connect(self._update_apply_state)
        self.context_note = label("","parameterDescription"); self.context_note.setWordWrap(True); current[0].addWidget(self.context_note)
        self.apply_context = button("Apply and reload", self._apply_context, primary=True); current[0].addWidget(self.apply_context)
        settings.addStretch()
        # The description of whatever setting is hovered or focused lives here, so the rows themselves stay compact and nothing scrolls.
        self.settings_help = label(self.DEFAULT_HELP,"parameterDescription"); self.settings_help.setWordWrap(True); self.settings_help.setAlignment(Qt.AlignmentFlag.AlignTop)
        help_box = QFrame(); help_box.setObjectName("settingsHelp"); help_layout = QVBoxLayout(help_box); help_layout.setContentsMargins(20,12,20,14)
        help_layout.addWidget(self.settings_help); help_box.setFixedHeight(106); outer.addWidget(help_box)
        self.right_pane = SlidingPane(self.settings)
        layout.addWidget(self.right_pane)
        self._restore_sections()

    # ---- the generation panel -----------------------------------------------------------------------------------------
    # One fixed layout for every model: sampling, output, then the model's context window. A setting that does not apply to
    # the loaded model stays in place, dimmed, with a tooltip that says why. Trance models share one set of values. Each
    # GGUF model starts from what its file (or its authors) recommend and remembers what you change, along with its
    # context window, which only takes effect when the model is reloaded.

    def _section_toggled(self, key, open_):
        """Remember which groups of settings are folded, so the panel comes back the way it was left."""
        folded = set(self.preferences.get("folded_sections", []))
        (folded.discard if open_ else folded.add)(key)
        self.preferences = {**self.preferences, "folded_sections": sorted(folded)}
        self._save_preferences()

    def _restore_sections(self):
        for key in self.preferences.get("folded_sections", []):
            box = self.setting_sections.get(key)
            if box is not None:
                box.blockSignals(True); box.set_expanded(False); box.blockSignals(False)

    DEFAULT_HELP = "Hover or select a setting to see what it does."
    SPEECH_ROWS = ("Voice", "Reference voice", "Reference text", "Language", "Speed")

    def _select_panel(self, index):
        if self.pages.currentIndex() == 0:
            self._chat_panel = index
        self.panel_stack.setCurrentIndex(index)
        for i, tab in enumerate(self.panel_tabs):
            tab.setChecked(i == index)
        self._show_setting_help("")

    def _save_tool_profiles(self, profiles):
        self.preferences["tool_profiles"] = profiles
        self._save_preferences()

    def _apply_tool_preferences(self):
        def read_keys(name):
            keys = self.preferences.get(name)
            return {k for k in keys if isinstance(k, str)} if isinstance(keys, list) else set()
        defaults, hidden = read_keys("default_tools"), read_keys("hidden_tools")
        self.agent_tools.apply_behavior(self.preferences)
        for panel in (self.tools, self.agent_tools):
            panel.configure(defaults, hidden)

    def _tool_count_changed(self, *_):
        count = len(self.tools.enabled_keys) + len(self.agent_tools.enabled_keys)
        self.panel_tabs[1].setText(f"Tools · {count}" if count else "Tools")

    def _show_setting_help(self, text):
        if self.panel_stack.currentIndex() == 1 and not text:
            text = ("Applies to this chat, from your next message or regenerated reply. "
                    "Set defaults and visibility in More → Tools. The turn limit is shared across chats.")
        self.settings_help.setText(text or self.DEFAULT_HELP)

    def _sampling_widgets(self):
        return {"temperature": self.temperature, "top_p": self.top_p, "top_k": self.top_k}

    def _current_trance_values(self):
        if self._sampling_kind == "trance": return {name: widget.value() for name, widget in self._sampling_widgets().items()}
        return dict(self._trance_values)

    def _sampling_edited(self, _value=None):
        if self._sampling_kind == "gguf" and self.active_model:
            key = str(Path(self.active_model).resolve())
            self._model_sampling.setdefault(key, {}).update({name: widget.value() for name, widget in self._sampling_widgets().items()})
        self._update_reset_state()
        self._sampling_save.start(600)

    def _show_model_settings(self):
        """Fill the whole panel for the loaded model (or for none), and say which settings apply to it."""
        path = self.active_model
        kind = "gguf" if path and backend_kind(path) == "gguf" else "trance"
        if self._sampling_kind == "trance": self._trance_values = self._current_trance_values()
        self._seed_values[self._sampling_kind] = self.seed.value()
        widgets = [*self._sampling_widgets().values(), self.seed]
        for widget in widgets: widget.blockSignals(True)
        key, info = self._gguf_info(path) if path else ("", None)
        if kind == "gguf":
            self._model_default = model_sampling_defaults(Path(key), info)
            values = {**{n: self._model_default[n] for n in self._sampling_widgets()}, **{n: v for n, v in self._model_sampling.get(key, {}).items() if n in self._sampling_widgets()}}
            self.seed.setMinimum(-1); self.seed.setSpecialValueText("Random")
        else:
            self._model_default = {**GENERIC_SAMPLING, "source": "trance"}
            values = self._trance_values
            self.seed.setMinimum(0); self.seed.setSpecialValueText("")
        for name, widget in self._sampling_widgets().items(): widget.setValue(values[name])
        self.seed.setValue(self._seed_values[kind])
        for widget in widgets: widget.blockSignals(False)
        for slider in (self.temperature_slider, self.top_p_slider, self.top_k_slider): slider.follow()
        self._sampling_kind = kind
        self._model_kind = kind if path else ""
        title = self._model_name(path) if path else ""
        self.settings_scope.setText(f"{title}  \u00b7  {'llama.cpp (GGUF)' if kind == 'gguf' else 'Trance engine'}" if path else "No model loaded")
        self._fill_context(key, info, kind)
        self._update_reset_state()
        self._sync_thinking_combo()

    def _update_reset_state(self):
        source = self._model_default.get("source", "trance")
        self.sampling_note.setText({"file": "Values from the model's file.", "family": "Values its authors recommend.",
                                    "generic": "llama.cpp's usual defaults.", "trance": "Shared by every Trance model."}[source])
        self.reset_sampling.setEnabled(any(abs(widget.value() - self._model_default[name]) > 1e-9 for name, widget in self._sampling_widgets().items()))
        self.reset_sampling.setToolTip({"file": "Back to the values stored in the model's file", "family": "Back to the values the model's authors recommend",
                                        "generic": "Back to llama.cpp's usual defaults. This model's file lists none, so its page may recommend others.",
                                        "trance": "Back to the usual defaults (0.8, 0.95, 40)"}[source])

    def _reset_sampling(self):
        if self._sampling_kind == "gguf" and self.active_model:
            key = str(Path(self.active_model).resolve())
            saved = self._model_sampling.get(key, {})
            for name in self._sampling_widgets(): saved.pop(name, None)
            if not saved: self._model_sampling.pop(key, None)
            self._show_model_settings()
        else:
            for name, widget in self._sampling_widgets().items(): widget.setValue(GENERIC_SAMPLING[name])
        self._sampling_save.start(600)

    # -- context window
    def _fill_context(self, key, info, kind):
        """Set the context spin box and slider for the loaded model: a range for GGUF, the fixed window for Trance, a dash for none."""
        spin = self.context_spin
        spin.blockSignals(True)
        self.loading_fields.fill(info, self._load_options(info))
        if kind == "gguf":
            native = (info or {}).get("context_length") or 0
            chosen = self.engine_context_for(key) or self._chosen_context(key, native)
            self._native_context = native
            context_mapping(spin, self.context_slider, native, chosen)
        elif kind == "trance" and info:
            window = info.get("context_length") or 0
            spin.setSpecialValueText(""); spin.setRange(window, window); spin.setValue(window); self._native_context = window
            self.context_slider.retarget(lambda v: 1, lambda p: window, 1)
        else:
            spin.setRange(0, 0); spin.setSpecialValueText("\u2013"); spin.setValue(0); self._native_context = 0
            self.context_slider.retarget(lambda v: 0, lambda p: 0, 1)
        spin.blockSignals(False)
        self.context_slider.follow()
        self._update_apply_state()

    def engine_context_for(self, key):
        """The window the loaded model is actually running with, or 0."""
        return self._engine_context.get(key, 0) if key == self.engine.loaded_model else 0

    def _update_apply_state(self):
        if not hasattr(self, "apply_context"): return
        path = self.active_model; pending = self.context_spin.value()
        gguf = bool(path) and backend_kind(path) == "gguf"
        running = self.engine_context_for(str(Path(path).resolve())) if gguf else 0
        info = next((m for m in self.models if m["path"] == path), None)
        options = self.loading_fields.values()
        loaded = self._load_options(info)
        context_changed = bool(running and pending and pending != running)
        changed = context_changed or (gguf and options != loaded)
        idle = not self._busy and not self.training_active
        self.apply_context.setEnabled(changed and idle)
        if context_changed: note = f"Reload to use {pending:,} tokens (running {running:,})."
        elif changed: note = "Reload to apply the new loading settings."
        elif gguf: note = f"Up to {self._native_context:,} tokens for this model." if self._native_context else ""
        elif path: note = "Fixed for Trance models."
        else: note = ""
        if info:
            def need(window, settings):
                return memory_use.rounded(self.memory_estimates.estimate(info, window, settings.cache_type))
            now = f" (now {need(running, loaded)})" if context_changed or options.cache_type != loaded.cache_type else ""
            guess = f"About {need(pending or running, options)} of memory with this window{now}."
            note = f"{note}\n{guess}" if note else guess
        self.context_note.setText(note); self.context_note.setVisible(bool(note))
        self._update_settings_enabled()

    def _update_settings_enabled(self):
        """Dim the rows that do not apply to the loaded model, and lock the whole panel while the engine is busy."""
        if not hasattr(self, "setting_rows"): return
        idle = not self._busy and not self.training_active
        kind = getattr(self, "_model_kind", "")
        button = getattr(self, "think_button", None)
        thinking = bool(button is not None and button.isEnabled())
        speaks = bool(self.abilities["audio_out"]) if hasattr(self, "engine") else False
        reasons = {"Context": "Trance models have a fixed context window." if kind == "trance" else "Load a model to set its context window.",
                   "Thinking": (button.toolTip() if button is not None else ""),
                   "Voice": "Load a model that can speak to choose its voice." if not self.active_model else "This model does not produce speech."}
        speech_only = speaks and not self.abilities["text_out"]
        self.tools.set_speech_only(speech_only)
        if hasattr(self, "engine"): self._update_tool_support(speech_only)
        cloning = bool(speaks and self._speech_settings().get("ref_file"))
        for title in ("Reference voice", "Language", "Speed"): reasons[title] = reasons["Voice"]
        reasons["Reference text"] = reasons["Voice"] if not speaks else "Choose a reference voice clip first."
        if cloning: reasons["Voice"] = "A reference voice clip is in use. Remove it to pick a predefined voice."
        applies = {"Context": kind == "gguf", "Thinking": thinking, "Voice": speaks and not cloning, "Reference voice": speaks, "Reference text": cloning,
                   "Language": speaks, "Speed": speaks}
        for title in LoadingFields.titles:
            applies[title] = kind == "gguf"
            reasons[title] = "Available for GGUF models."
        for title, widget in self.setting_rows.items():
            fits = applies.get(title, True)
            widget.set_available(fits and idle, "" if fits else reasons.get(title, ""))
        self.setting_sections["speech"].setVisible(speaks)                   # the whole group, outline and all, only for a model that speaks
        self.reset_sampling.setEnabled(self.reset_sampling.isEnabled() and idle)

    # -- tools
    def _update_tool_support(self, speech_only):
        """Only a GGUF model that writes can call tools; say so where the switches are."""
        model = self.active_model
        blocked = warning = ""
        if model and backend_kind(model) != "gguf": blocked = "Tools need a GGUF model. Trance models cannot call them."
        elif speech_only: blocked = "Tools are paused for speech-only models."
        elif model and not self._template_has_tools(model):
            warning = "This model\u2019s chat template does not mention tools, so it may not use them well."
        self.agent_tools.set_model_support(blocked, warning)

    def _template_has_tools(self, model):
        self._thinking_info(model)
        cached = self._think_cache.get(model)
        return cached is None or cached.mentions_tools is not False

    # -- thinking, mirrored from the Think button under the message box
    def _sync_thinking_combo(self):
        combo, button = self.think_combo, getattr(self, "think_button", None)
        combo.blockSignals(True); combo.clear()
        if button is None or not button.isEnabled():
            combo.addItem("N/A", "")
        elif button.has_levels():
            for level in ((ThinkButton.OFF,) if button._can_off else ()) + button.levels(): combo.addItem(level.capitalize(), level)
            combo.setCurrentIndex(max(0, combo.findData(button.level())))
        else:
            combo.addItem("Off", "off"); combo.addItem("On", "on"); combo.setCurrentIndex(1 if button.isChecked() else 0)
        combo.blockSignals(False)
        self._update_settings_enabled()

    def _think_combo_picked(self, _index):
        button, data = self.think_button, self.think_combo.currentData()
        if not data: return
        if button.has_levels(): button.set_level(data); self._save_preferences()
        else: button.setChecked(data == "on")             # toggled saves the preference itself

    def _apply_context(self):
        path = self.active_model; size = self.context_spin.value()
        if not path or backend_kind(path) != "gguf" or not size or self.engine.busy or self.flow.active or self.training_active: return
        key = str(Path(path).resolve())
        self._load_with_options(key, size, self.loading_fields.values())

    def sampling(self):
        return {"temperature":self.temperature.value(),"top_p":self.top_p.value(),"top_k":self.top_k.value(),
                "max_new_tokens":self.max_tokens.value(),"seed":self.seed.value()}

    def _apply_max_tokens(self, kind, maximum):
        """Show the remembered limit for this kind of model without overwriting the other kind's value."""
        self.max_tokens.blockSignals(True)
        self.max_tokens.setMaximum(maximum); self._max_kind = kind
        self.max_tokens.setValue(min(self._max_values[kind], maximum))
        self.max_tokens.blockSignals(False)

    def _sampling_for(self, model):
        """Use the destination's settings even before its server is loaded."""
        if model == self.active_model: return self.sampling()
        kind = backend_kind(model)
        if kind == "gguf":
            key, info = self._gguf_info(model)
            defaults = model_sampling_defaults(Path(key), info)
            saved = self._model_sampling.get(key, {})
            values = {k: saved.get(k, defaults[k]) for k in self._sampling_widgets()}
        else:
            values = self._current_trance_values()
        return dict(values, max_new_tokens=self._max_values[kind],
                    seed=self.seed.value() if self._sampling_kind == kind else self._seed_values[kind])

    def _generation_settings(self, model, base=None, *, preview=False):
        """Sampling settings for one request, adapted to the kind of model."""
        settings = dict(self.sampling() if base is None else base)
        if not preview and backend_kind(model) == "gguf" and model != self.active_model: self._prepare_gguf(model)          # a server started for this request uses the chosen window
        if backend_kind(model) == "trance" and not settings.get("max_new_tokens"):
            info = next((m for m in self.models if m["path"] == model), None)
            settings["max_new_tokens"] = max(1, (info["context_length"] if info else 1024) // 2)   # "No limit": half the window leaves room for the prompt
        supported, levels, can_off = self._thinking_info(model) if backend_kind(model) == "gguf" else (False, (), False)
        if levels:                                                      # several thinking levels: send the chosen one
            level = self._chosen_thinking_level(levels, can_off)
            if level == ThinkButton.OFF: settings["thinking"] = False
            else:
                settings["thinking_level"] = level
                if can_off: settings["thinking"] = True
        elif supported:
            settings["thinking"] = self.think_button.isChecked()        # models without a thinking mode get no switch at all
        return settings
