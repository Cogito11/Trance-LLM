"""Trance LLM: chat, comparison and training around the native CUDA engine."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime
from functools import partial
import json
import math
import sys
import random
import shutil
import re
from pathlib import Path
import time
import uuid
import tempfile
from PySide6.QtCore import Qt, QTimer, QLockFile, QEventLoop
from PySide6.QtGui import QDesktopServices, QGuiApplication, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QFrame, QComboBox, QStackedWidget,
    QScrollArea, QFileDialog, QSplitter, QMessageBox, QMenu, QLineEdit, QListWidget, QSizePolicy
)
from . import agent_tools, capabilities, documents, media, shared_context, tool_session
from .background import BackgroundJobs
from .model_catalog import scan_models
from .chat_history import ChatHistory
from .chat_search import ChatSearch
from .chat_sidebar import ChatSidebarMixin
from .chat_actions import ChatActionsMixin
from .home_ui import HomeOverlay
from .home import partial_downloads, relocate_preferences
from .attachments import MAX_PICTURES, load_picture
from . import memory_use
from .audio import AudioPlayback
from .backends.router import BackendRouter, backend_kind
from .gguf import GENERIC_SAMPLING, discover_gguf, model_sampling_defaults, read_chat_template
from .library import format_size
from .edit_prompt import EditPrompt
from .rename_prompt import RenamePrompt
from .close_prompt import ClosePrompt
from .delete_prompt import DeletePrompt
from .runtime_prompt import RuntimePrompt
from .runtimes import RuntimeManager, discover as discover_release
from . import APP_NAME, hardware
from . import storage
from .storage import (
    atomic_json, read_json, completed_context, prompt_messages, discover_models, file_entries,
    validate_config
)
from .training import EventTail, latest_run, launch_training, run_alive
from .approval_prompt import ApprovalPrompt
from .tool_flow import ToolFlow
from .ticks import MessageTicks
from .tool_panel import ToolSwitches
from .workspace import PICTURE_SUFFIXES, WorkspaceError, folder_for
from .workspace_prompt import ChatDeletePrompt, WorkspacePrompt
from .composer import AttachmentStrip, Composer, IMAGE_EXTENSIONS
from .conversation_list import ConversationList
from .icons import LineIconButton, sidebar_icon
from .transcript import Transcript
from .widgets import (
    CollapsibleSection, DropdownButton, LinkedSlider, NoWheelComboBox, NoWheelDoubleSpinBox,
    NoWheelSpinBox, PageStack, PaneToggle, ReflowRow, SendStopButton, SettingRow, ShrinkableLabel,
    SidePanel, ThinkButton, round_popup, style_combo_popup, STYLE
)
from .model_picker import ModelPicker
from . import theme
from .theme import COLORS as C
from .ui_helpers import fit_combo, label, human_size, button, segmented_bar, friendly
from .secondary_pages import GENERATION_PAGES, SecondaryPagesMixin
from .workspace_management import WorkspaceManagementMixin
from .training_ui import TrainingMixin
from .model_management import ModelManagementMixin


SIDEBAR_WIDTH, GENERATION_WIDTH = 230, 280           # the two side panels
# Side panels the person can hide: side -> the saved preference that says it is hidden. The sidebar can be hidden on any
# screen; the generation panel only exists on Chat and Compare, and its button is on Chat.
PANES = {"left": "hide_sidebar", "right": "hide_generation"}
GREETINGS = ("Welcome", "What\u2019s up next?", "What are we making today?", "Ready when you are", "What\u2019s on your mind?",
             "Let\u2019s get started", "What shall we explore?", "Good to see you")
SUGGESTIONS = ("Write a fantasy story", "Explain how black holes work", "Make me an email template", "Plan a trip to Rome",
               "Teach me a card trick", "Brainstorm names for a caf\u00e9", "Give me a beginner workout", "Explain recursion simply",
               "Write a poem about the sea", "Summarize the plot of Hamlet", "Help me learn some Spanish", "Suggest a quick dinner",
               "Draft a polite apology", "Tell me a fun space fact", "Describe a futuristic city", "Explain how vaccines work")


class MainWindow(ChatSidebarMixin, ChatActionsMixin, WorkspaceManagementMixin, ModelManagementMixin,
                 TrainingMixin, SecondaryPagesMixin, QMainWindow):
    def _chat_menu(self):
        menu = QMenu(self)
        round_popup(menu)
        return menu

    def __init__(self, *, state_dir=None, binary=None, setup_error=None):
        super().__init__()
        self.home_overlay = None
        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(QIcon(str(Path(__file__).parent/"assets/trance.svg")))
        self.resize(1300, 860)
        self.setMinimumHeight(690)          # one minimum height for every screen. The width is not fixed either: it is the sidebar plus PageStack.MIN_WIDTH on every screen
        self.statusBar().hide()
        self.statusBar().messageChanged.connect(lambda message: self.statusBar().setVisible(bool(message) and message != "Ready"))
        if setup_error is not None:
            # Show the real chat layout, with no history, services or file access until confirmation.
            self.preferences = {}
            self.home_overlay = HomeOverlay(self, setup_error)
            self._build()
            self.centralWidget().setEnabled(False)
            self.setting_sections["speech"].hide()
            self.sections[0].setChecked(True)
            self.new_chat_button.setChecked(True)
            return
        self._initialize(state_dir, binary)

    def choose_home(self):
        loop = QEventLoop()
        overlay = self.home_overlay
        overlay.form.finished.connect(loop.quit)
        self.show()
        overlay.open()
        overlay.form.confirm.setFocus()
        loop.exec()
        if not overlay.form.result():
            self.close()
            return None
        return overlay.form.path

    def _initialize(self, state_dir=None, binary=None):
        if self.home_overlay:
            self.home_overlay.hide()
            self.home_overlay.deleteLater()
            self.home_overlay = None
        hardware.start()
        self.state_dir = Path(state_dir or storage.STATE)
        self.chat_dir = Path(state_dir or storage.CHATS)
        self.workspace_dir = Path(state_dir) / "Workspace" if state_dir else storage.ROOT / "Workspace"
        self.jobs = BackgroundJobs(self)
        self.history = ChatHistory(self.chat_dir)
        self.chat_store = self.history.store
        self.search_index = ChatSearch(self.chat_store, self)
        self.search_index.matches.connect(self._show_chat_matches)
        self.chats, self.folders = self.history.chats, self.history.folders
        self.preferences = self._read_state(self.state_dir / "settings.json", {})
        if not isinstance(self.preferences, dict): self.preferences = {}
        relocate_preferences(self.preferences, storage.ROOT)
        self._theme_name = self.preferences.get("theme") if self.preferences.get("theme") in theme.THEMES else theme.DEFAULT_PALETTE
        self._apply_stylesheet(self._theme_name)
        QGuiApplication.styleHints().colorSchemeChanged.connect(self._system_scheme_changed)
        self.current_chat = None
        self._temporary_id = None
        self.operation = None
        self.reply_chat = None                       # the chat a reply is being written into: not always the one that is open
        self._drafts, self._draft_chat_id = {}, None   # what was typed in each chat's message box, kept while another chat is open
        self.comparison = None
        self.compare_index = 0
        self.compare_cancelled = False
        self.training_dir = None
        self.tail = None
        self.training_active = False
        self.training_base_step = 0
        self.section_last = {0: 0, 1: 2, 2: 5}  # last page opened in each sidebar section
        self._busy = False
        self._tool_templates = {}       # model -> whether its chat template mentions tools
        self._last_render, self._render_cost = 0.0, 0.0
        self._think_started = 0.0
        self._render_timer = QTimer(self); self._render_timer.setSingleShot(True); self._render_timer.setInterval(40)
        self._render_timer.timeout.connect(self._render_active)
        self._engine_error = False
        self._closing = False
        self._loading_model = ""        # the model being loaded right now, or ""
        self._runtime_model = ""        # the GGUF model waiting for a llama.cpp runtime to finish installing
        self.models = []
        self._model_records = {}
        self._initial_discovery = True
        self.memory_estimates = memory_use.EstimateCache()
        self.audio = AudioPlayback(self)          # plays the speech a model produced (see gui/audio.py)
        self.audio.fell_back.connect(lambda why: self.statusBar().showMessage(f"{why}, so the clip opened in your default audio player instead"))
        self.pending_images = []                  # pictures attached to the message being written: {"file", "name", "width", "height", "thumb"}
        self._draft_images = {}                   # the same, put away for each chat that is not open
        self.pending_files = []                   # text files attached to the message being written: {"file", "name", "chars", "bytes"}
        self._draft_files = {}
        self.runtimes = RuntimeManager(self.state_dir, lambda: self.preferences.get("llama_server_path", ""), self._set_llama_path, self,
                                       runtime_dir=None if state_dir else storage.ROOT / "Runtimes",
                                       get_active=lambda: self.preferences.get("llama_runtime", ""), set_active=self._set_llama_runtime,
                                       discover=discover_release, get_latest=lambda: self.preferences.get("runtime_latest"), set_latest=self._set_runtime_latest,
                                       get_channel=lambda: self.preferences.get("runtime_channel", "release"), set_channel=self._set_runtime_channel)
        self.engine = BackendRouter(self, binary=binary, resolver=self.runtimes.resolve)
        self.flow = ToolFlow(self)                   # runs the tools a reply asks for
        self.engine.delta.connect(self._delta)
        self.engine.started.connect(self._generation_started)
        self.engine.finished.connect(self._finished)
        self.engine.failed.connect(self._failed)
        self.engine.state_changed.connect(self._engine_state)
        self.engine.audio.connect(self._audio_ready)
        self.engine.ready.connect(self._engine_ready)
        self.engine.loaded.connect(self._model_loaded)
        self.engine.thinking.connect(self._thinking_delta)
        self.engine.unloaded.connect(self._model_unloaded)
        self.runtimes.changed.connect(self._update_welcome)
        self._build()
        self._pane_shortcuts = [QShortcut(QKeySequence(keys), self, activated=lambda side=side: self._toggle_pane(side))
                                for side, keys in (("left", "Ctrl+B"), ("right", "Ctrl+Shift+B"))]
        self.refresh_models()
        self._refresh_chats()
        self._collect_media()
        if self.chats:
            self._select_chat(0)
        if self.current_chat is None:
            self._new_chat()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll_training)
        self.timer.start(1000)
        previous = latest_run()
        if previous:
            self._attach_training(previous)
        for combo in self.findChildren(QComboBox): style_combo_popup(combo)    # every drop-down list gets the same polish
        self._show_page(0)
        self._update_status()
        self.statusBar().clearMessage()
        if self.chat_store.problems: self.statusBar().showMessage(self.chat_store.problems[0])


    def _read_state(self, path, default):
        try:
            return read_json(path, default)
        except (ValueError, OSError):
            if path.exists():
                path.rename(path.with_name(path.stem + ".unreadable-" + str(int(time.time())) + ".json"))
            return default

    def _build(self):
        central = QWidget(); layout = QHBoxLayout(central); layout.setContentsMargins(0,0,0,0); layout.setSpacing(0)
        self.setCentralWidget(central)
        sidebar = self.sidebar = QFrame(); sidebar.setObjectName("sidebar"); sidebar.setFixedWidth(SIDEBAR_WIDTH)
        left = QVBoxLayout(sidebar); left.setContentsMargins(18,28,18,20); left.setSpacing(10)
        brand = QHBoxLayout(); brand.setSpacing(8)
        brand.addWidget(label("TRANCE", "brand")); brand.addWidget(label("LLM", "brandAccent")); brand.addStretch()
        left.addLayout(brand); left.addSpacing(12)
        self.nav = {}
        # One click reaches any section; the list below the rule follows the section.
        bar, self.sections = segmented_bar(("Chat", "Train", "More"), self._open_section)
        left.addWidget(bar)
        rule = QFrame(); rule.setObjectName("sidebarRule"); rule.setFixedHeight(1); left.addWidget(rule)
        self.section_stack = QStackedWidget(); self.section_stack.setObjectName("sectionStack"); left.addWidget(self.section_stack,1)

        def panel():
            widget = QWidget(); widget.setObjectName("sidebarPanel")
            box = QVBoxLayout(widget); box.setContentsMargins(0,4,0,0); box.setSpacing(8)
            self.section_stack.addWidget(widget)
            return box

        def nav_button(box, page, name):
            nav = button(name, lambda checked=False, page=page: self._show_page(page)); nav.setObjectName("nav"); nav.setCheckable(True)
            box.addWidget(nav); self.nav[page] = nav

        chat_box = panel()
        self.new_chat_button = button("+  New chat", self._new_chat, primary=True); self.new_chat_button.setCheckable(True)
        self.temporary_chat_button = button("Temporary chat", lambda: self._new_chat(temporary=True))
        self.temporary_chat_button.setObjectName("outline"); self.temporary_chat_button.setCheckable(True)
        self.temporary_chat_button.setToolTip("A private chat that is never saved to history")
        self.chat_search = QLineEdit(); self.chat_search.setObjectName("chatSearch"); self.chat_search.setPlaceholderText("Search chats")
        self.chat_search.setClearButtonEnabled(True); self.chat_search.textChanged.connect(self._search_chats)
        self.search_icon = self.chat_search.addAction(sidebar_icon("search"), QLineEdit.ActionPosition.LeadingPosition)
        self.search_icon.setText("Search chats"); self.search_icon.triggered.connect(lambda: self.chat_search.setFocus())
        self.chat_list = ConversationList(); self.chat_list.currentRowChanged.connect(self._row_selected)
        self.chat_list.folder_toggled.connect(self._toggle_folder)
        self.chat_list.chat_dropped.connect(self._chat_dropped); self.chat_list.folder_dropped.connect(self._folder_dropped)
        self.new_folder_button = LineIconButton("new_folder", 32)
        self.new_folder_button.setToolTip("New folder")
        self.new_folder_button.setAccessibleName("New folder")
        self.new_folder_button.clicked.connect(lambda: self._ask_new_folder())
        self.chat_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.chat_list.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.chat_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.chat_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.chat_list.customContextMenuRequested.connect(self._chat_context_menu)
        self.chat_empty = label("No saved chats yet", "muted"); self.chat_empty.setWordWrap(True); self.chat_empty.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        chat_box.addWidget(self.new_chat_button); chat_box.addWidget(self.temporary_chat_button); chat_box.addSpacing(4)
        search_row = QHBoxLayout()
        search_row.setSpacing(4)
        search_row.addWidget(self.chat_search, 1)
        search_row.addWidget(self.new_folder_button)
        chat_box.addLayout(search_row)
        chat_box.addWidget(self.chat_list,1); chat_box.addWidget(self.chat_empty,1,Qt.AlignmentFlag.AlignTop)

        train_box = panel()
        nav_button(train_box,2,"Train"); nav_button(train_box,3,"Configs"); nav_button(train_box,1,"Compare")
        train_box.addSpacing(6); train_box.addWidget(label("RECENT RUNS","eyebrow"))
        self.run_list = QListWidget(); self.run_list.setObjectName("runList")
        self.run_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff); self.run_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.run_list.itemClicked.connect(self._open_run)
        self.run_empty = label("No training runs yet", "muted"); self.run_empty.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        train_box.addWidget(self.run_list,1); train_box.addWidget(self.run_empty,1,Qt.AlignmentFlag.AlignTop)

        more_box = panel()
        nav_button(more_box,5,"Settings"); nav_button(more_box,7,"My models"); nav_button(more_box,8,"Find models"); nav_button(more_box,9,"Downloads"); nav_button(more_box,6,"Runtimes"); nav_button(more_box,4,"Documentation"); more_box.addStretch(1)

        card = QFrame(); card.setObjectName("statusCard")
        card_layout = QHBoxLayout(card); card_layout.setContentsMargins(12,10,12,10); card_layout.setSpacing(10)
        self.status_dot = label("\u25cf", "statusDot"); self.status_dot.setProperty("state", "idle")
        card_layout.addWidget(self.status_dot,0,Qt.AlignmentFlag.AlignTop)
        status_text = QVBoxLayout(); status_text.setSpacing(1)
        self.status_title = label("No model loaded", "statusTitle")
        self.model_status = label("", "statusModel"); self.model_status.setVisible(False)
        self.gpu_status = label("CUDA engine", "muted"); self.gpu_status.setWordWrap(True)
        status_text.addWidget(self.status_title); status_text.addWidget(self.model_status); status_text.addWidget(self.gpu_status); card_layout.addLayout(status_text,1)
        left.addWidget(card)
        layout.addWidget(sidebar)
        self.pages = PageStack(); layout.addWidget(self.pages, 1)
        self._build_chat()
        if not self.home_overlay:
            self._build_pages()
        self._build_generation(layout)

    def _build_generation(self, layout):
        self.settings = SidePanel(GENERATION_WIDTH); self.settings.setObjectName("settings")
        outer = QVBoxLayout(self.settings); outer.setContentsMargins(0,0,0,0); outer.setSpacing(0)
        self.panel_bar, self.panel_tabs = segmented_bar(("Generation", "Tools"), self._select_panel)
        tabs = QHBoxLayout(); tabs.setContentsMargins(12, 18, 12, 0); tabs.addWidget(self.panel_bar)
        outer.addLayout(tabs)
        self.panel_stack = QStackedWidget(); self.panel_stack.setObjectName("generationContent"); outer.addWidget(self.panel_stack, 1)
        self._chat_panel = 0
        self.panel_tabs[0].setChecked(True)
        content = QWidget(); content.setObjectName("generationContent")
        self.tools = shared_context.SharedContext(self._context_preview)
        self.agent_tools = ToolSwitches(self.preferences.get("tool_call_limit", tool_session.DEFAULT_LIMIT))
        self.agent_tools.limit_changed.connect(self._tool_limit_changed)
        self.agent_tools.limit_row.help_changed.connect(self._show_setting_help)
        self.tools.count_changed.connect(self._tool_count_changed)
        self.agent_tools.count_changed.connect(self._tool_count_changed)
        self.agent_tools.workspace_requested.connect(self._choose_workspace)
        tools_page = QWidget(); tools_page.setObjectName("generationContent")
        tools_box = QVBoxLayout(tools_page); tools_box.setContentsMargins(0,0,0,0); tools_box.setSpacing(0)
        tools_box.addWidget(self.tools); tools_box.addWidget(self.agent_tools); tools_box.addStretch()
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
        row("Context", self.context_spin, "How much the model can keep in mind at once, conversation and reply together. Larger windows use more memory. Takes effect when the model reloads.", self.context_slider)
        self.context_note = label("","parameterDescription"); self.context_note.setWordWrap(True); current[0].addWidget(self.context_note)
        self.apply_context = button("Apply and reload", self._apply_context, primary=True); current[0].addWidget(self.apply_context)
        settings.addStretch()
        # The description of whatever setting is hovered or focused lives here, so the rows themselves stay compact and nothing scrolls.
        self.settings_help = label(self.DEFAULT_HELP,"parameterDescription"); self.settings_help.setWordWrap(True); self.settings_help.setAlignment(Qt.AlignmentFlag.AlignTop)
        help_box = QFrame(); help_box.setObjectName("settingsHelp"); help_layout = QVBoxLayout(help_box); help_layout.setContentsMargins(20,12,20,14)
        help_layout.addWidget(self.settings_help); help_box.setFixedHeight(106); outer.addWidget(help_box)
        layout.addWidget(self.settings)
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
    CONTEXT_MIN = 2048

    def _select_panel(self, index):
        if self.pages.currentIndex() == 0:
            self._chat_panel = index
        self.panel_stack.setCurrentIndex(index)
        for i, tab in enumerate(self.panel_tabs):
            tab.setChecked(i == index)
        self._show_setting_help("")

    def _tool_count_changed(self, *_):
        count = len(self.tools.enabled_keys) + len(self.agent_tools.enabled_keys)
        self.panel_tabs[1].setText(f"Tools · {count}" if count else "Tools")

    def _show_setting_help(self, text):
        if self.panel_stack.currentIndex() == 1 and not text:
            text = ("Applies to this chat, from your next message or regenerated reply. "
                    "Switches and the approval choice reset when you close the app.")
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
        if kind == "gguf":
            native = (info or {}).get("context_length") or 0
            high = native or max(self._chosen_context(key, 0), 131072)
            low = min(self.CONTEXT_MIN, high)
            chosen = self.engine_context_for(key) or self._chosen_context(key, native)
            spin.setSpecialValueText(""); spin.setRange(low, max(high, chosen)); spin.setValue(chosen)
            self._native_context = native
            span = math.log(high / low) if high > low else 0
            def to_pos(value): return round(1000 * math.log(max(value, low) / low) / span) if span else 0
            def to_value(pos):
                raw = low * math.exp(span * pos / 1000)
                return int(min(high, max(low, round(raw / 256) * 256 if raw >= 1024 else raw)))
            self.context_slider.retarget(to_pos, to_value, 1000 if span else 1)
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
        changed = bool(running and pending and pending != running)
        idle = not self._busy and not self.training_active
        self.apply_context.setEnabled(changed and idle)
        if changed: note = f"Reload to use {pending:,} tokens (running {running:,})."
        elif gguf: note = f"Up to {self._native_context:,} tokens for this model." if self._native_context else ""
        elif path: note = "Fixed for Trance models."
        else: note = ""
        info = next((m for m in self.models if m["path"] == (str(Path(path).resolve()) if path else "")), None)
        if info:
            need = lambda window: memory_use.rounded(self.memory_estimates.estimate(info, window))
            now = f" (now {need(running)})" if changed else ""
            guess = f"About {need(pending or running)} of memory with this window{now}."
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
        if model not in self._tool_templates:
            try: self._tool_templates[model] = "tools" in read_chat_template(Path(model))
            except (ValueError, OSError): self._tool_templates[model] = True          # unreadable: no grounds to warn
        return self._tool_templates[model]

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

    # ---- pictures and speech ---------------------------------------------------------------------------------------
    # What the loaded model can take in and put out decides which controls work: the attach button needs a model that reads
    # pictures, the Voice switch and row need one that speaks. The answer comes from the running llama.cpp server (see
    # gui/capabilities.py), so these controls follow the model that is actually loaded, not a guess from its file name.

    @property
    def abilities(self) -> dict:
        """What the loaded model can do; a text-only record when none is loaded."""
        return dict(self.engine.capabilities) if self.active_model else dict(capabilities.TEXT_ONLY)

    def _abilities_of(self, info: dict) -> dict:
        """What a listed model can do: the server's answer for the loaded model, the files' hints for the others."""
        if info["path"] == self.active_model: return self.abilities
        return capabilities.file_hints(info)

    def _voice_key(self) -> str:
        return str(Path(self.active_model).resolve()) if self.active_model else ""

    def _update_media_controls(self):
        """Bring the attach button, the Voice switch and the Voice setting in line with the loaded model."""
        caps, model = self.abilities, self.active_model
        reads_files = bool(model and caps["text_out"])           # a speech-only model would only read a file out loud
        sees = bool(model and caps["vision"])
        if not model: tip = "Attach files. Load a model first."
        elif sees and reads_files: tip = "Attach pictures or text files (or paste or drop them into the message box)"
        elif reads_files: tip = "Attach text files (or paste or drop them into the message box). This model can\u2019t read pictures."
        elif sees: tip = "Attach pictures (or paste or drop them into the message box)"
        else: tip = "This model turns messages into speech and can\u2019t read attachments."
        self.attach_button.setEnabled(sees or reads_files); self.attach_button.setToolTip(tip)
        if not sees and self.pending_images: self._clear_pictures()
        if model and not reads_files and self.pending_files: self.pending_files = []; self._refresh_strip()
        # Voice: a model that writes and speaks gets a switch; a speech-only model always speaks; any other has nothing to switch
        self.voice_button.blockSignals(True)
        if not model: on, enabled, tip = False, False, "Have replies read out loud, for models that can speak. Load a model first."
        elif not caps["audio_out"]: on, enabled, tip = False, False, "This model does not produce speech."
        elif not caps["text_out"]: on, enabled, tip = True, False, "This model turns every message you send into speech."
        else: on, enabled, tip = self.preferences.get("voice_reply", True) is not False, True, "Read replies out loud: the reply is written first, then spoken. The audio can be played or downloaded."
        self.voice_button.setChecked(on); self.voice_button.setEnabled(enabled); self.voice_button.setToolTip(tip)
        self.voice_button.setVisible(bool(model and caps["audio_out"]))      # only a model that can speak has anything to switch
        self.voice_button.blockSignals(False)
        self._fill_voices()
        self._fill_speech_controls()
        self._update_composer_hint()
        self._update_settings_enabled()

    def _fill_voices(self):
        caps, combo = self.abilities, self.voice_combo
        combo.blockSignals(True); combo.clear()
        if not self.active_model or not caps["audio_out"]: combo.addItem("N/A", "")
        elif caps["voices"]:
            for voice in caps["voices"]: combo.addItem(voice.replace("_", " ").title(), voice)
            saved = self._model_sampling.get(self._voice_key(), {}).get("voice")
            combo.setCurrentIndex(max(0, combo.findData(saved)))
        else: combo.addItem("Model default", "")
        combo.blockSignals(False)

    def _voice_picked(self, _index):
        key = self._voice_key()
        if key and self.voice_combo.currentData():
            self._model_sampling.setdefault(key, {})["voice"] = self.voice_combo.currentData(); self._save_preferences()

    def _voice_toggled(self, on):
        if self.abilities["audio_out"] and self.abilities["text_out"]:
            self.preferences = {**self.preferences, "voice_reply": bool(on)}; self._save_preferences()

    # -- the speech options of the loaded model
    MAX_REFERENCE_BYTES = 20 << 20

    def _speech_settings(self) -> dict:
        """The speech options saved for the loaded model: ``lang``, ``speed``, ``ref_file`` and ``ref_text`` (any may be missing)."""
        saved = self._model_sampling.get(self._voice_key(), {}).get("speech") if self.active_model else None
        return dict(saved) if isinstance(saved, dict) else {}

    def _store_speech(self, **changes):
        key = self._voice_key()
        if not key: return
        saved = self._speech_settings(); saved.update(changes)
        saved = {k: v for k, v in saved.items() if v not in ("", None) and not (k == "speed" and abs(v - 1.0) < 1e-9)}      # only what differs from the default is kept
        entry = self._model_sampling.setdefault(key, {})
        if saved: entry["speech"] = saved
        else: entry.pop("speech", None)
        self._sampling_save.start(300)

    def _fill_speech_controls(self):
        """Show the saved speech options of the loaded model (or the defaults when none is loaded)."""
        saved = self._speech_settings()
        for widget in (self.reference_text, self.language_combo, self.speed_spin): widget.blockSignals(True)
        self.reference_text.setText(saved.get("ref_text", "")); self.reference_text.setCursorPosition(0)      # show the start of a long transcript, not its end
        index = self.language_combo.findData(saved.get("lang", ""))
        if index >= 0: self.language_combo.setCurrentIndex(index)
        else: self.language_combo.setEditText(saved["lang"])                     # a code that is not in the list is kept as typed
        self.speed_spin.setValue(float(saved.get("speed", 1.0)))
        for widget in (self.reference_text, self.language_combo, self.speed_spin): widget.blockSignals(False)
        ref = saved.get("ref_file", "")
        if not ref: self.reference_button.set_label("None", placeholder=True)
        else: self.reference_button.set_label(Path(ref).name if Path(ref).is_file() else f"{Path(ref).name} (missing)")
        self.reference_button.setToolTip(ref or "Choose a short recording of a voice to copy")

    def _speech_edited(self, *_):
        if not self.active_model or not self.abilities["audio_out"]: return
        text = self.language_combo.currentText().strip()
        self._store_speech(lang="" if text.lower() == "auto" else text, speed=round(self.speed_spin.value(), 2), ref_text=self.reference_text.text().strip())

    def _reference_menu(self):
        if not self.reference_button.isEnabled(): return
        menu = QMenu(self)
        menu.addAction("Choose a clip\u2026", self._choose_reference)
        if self._speech_settings().get("ref_file"): menu.addAction("Remove the reference clip", self._clear_reference)
        menu.exec(self.reference_button.mapToGlobal(self.reference_button.rect().bottomLeft()))

    def _choose_reference(self):
        start = self._speech_settings().get("ref_file") or str(Path.home())
        path, _ = QFileDialog.getOpenFileName(self, "Choose a reference voice clip", start, "Audio (*.wav *.mp3);;All files (*)")
        if not path: return
        try: size = Path(path).stat().st_size
        except OSError as error: self.statusBar().showMessage(f"Could not read that file: {error}"); return
        if size > self.MAX_REFERENCE_BYTES: self.statusBar().showMessage("That clip is too large. Use a recording of 30 seconds or less"); return
        self._store_speech(ref_file=str(Path(path).resolve()))
        self._fill_speech_controls(); self._update_settings_enabled()

    def _clear_reference(self):
        self._store_speech(ref_file="", ref_text="")
        self._fill_speech_controls(); self._update_settings_enabled()

    def _speech_plan(self, caps: dict):
        """How the next reply is spoken, for the backend: None for a plain text reply, else a dict with ``mode`` ("speak" | "reply"),
        ``voice``, and whichever of ``lang``, ``speed``, ``speaker_ref_b64`` and ``speaker_ref_text`` are set for this model.
        Raises ValueError (in words for the status bar) when the reference clip cannot be read."""
        if not caps["audio_out"]: return None
        if not caps["text_out"]: mode = "speak"                    # a speech-only model: the message itself is what it says
        elif self.voice_button.isChecked(): mode = "reply"         # write the reply, then speak it
        else: return None
        saved = self._speech_settings()
        plan = {"mode": mode, "voice": self.voice_combo.currentData() or ""}
        if saved.get("lang"): plan["lang"] = saved["lang"]
        if saved.get("speed"): plan["speed"] = saved["speed"]
        if saved.get("ref_file"):
            try: clip = Path(saved["ref_file"]).read_bytes()
            except OSError as error: raise ValueError(f"Could not read the reference voice clip ({Path(saved['ref_file']).name}): {error.strerror or error}") from error
            plan.update(speaker_ref_b64=base64.b64encode(clip).decode("ascii"), voice="", voice_label="cloned voice")      # a predefined voice cannot go with a reference
            if saved.get("ref_text"): plan["speaker_ref_text"] = saved["ref_text"]
        return plan

    # -- pictures and text files waiting in the message box
    def _choose_files(self):
        pictures = " ".join("*" + e for e in IMAGE_EXTENSIONS)
        filters = ["All files (*)", "Text and data (*.txt *.md *.markdown *.csv *.tsv *.json *.jsonl *.xml *.yaml *.yml *.log)"]
        if self.abilities["vision"]: filters.append(f"Pictures ({pictures})")
        paths, _ = QFileDialog.getOpenFileNames(self, "Attach files", str(Path.home()), ";;".join(filters))
        if paths: self._attach(paths)

    def _attach(self, sources):
        """Add what was chosen, pasted or dropped: pictures for a model that sees, anything else as a text file."""
        if not self.active_model: self.statusBar().showMessage("Load a model first"); return
        pictures = [s for s in sources if not isinstance(s, str) or s.lower().endswith(IMAGE_EXTENSIONS)]
        files = [s for s in sources if isinstance(s, str) and not s.lower().endswith(IMAGE_EXTENSIONS)]
        if pictures: self._attach_pictures(pictures)
        if files: self._attach_files(files)

    def _attach_pictures(self, sources):
        """Add pictures (file paths, or images pasted from the clipboard) to the message being written."""
        caps = self.abilities
        if not self.active_model: self.statusBar().showMessage("Load a model that can read pictures first"); return
        if not caps["vision"]:
            self.statusBar().showMessage(f"{self._model_name(self.active_model)} can\u2019t read pictures. Load a vision model (one with an mmproj file beside it) to attach them"); return
        for source in sources:
            if len(self.pending_images) >= MAX_PICTURES:
                self.statusBar().showMessage(f"At most {MAX_PICTURES} pictures can go with one message"); break
            try:
                picture = load_picture(source)
                name = media.store(self.chat_dir, picture["data"], picture["extension"])
            except (ValueError, OSError) as error:
                self.statusBar().showMessage(str(error)); continue
            self.pending_images.append({"file": name, "name": picture["name"], "width": picture["width"], "height": picture["height"], "thumb": picture["image"]})
        self._refresh_strip()
        self.composer.setFocus()

    def _attach_files(self, sources):
        """Add text files to the message being written. The app keeps its own copy from this moment."""
        if not self.abilities["text_out"]:
            self.statusBar().showMessage("This model turns messages into speech and can\u2019t read attached files"); return
        for source in sources:
            if len(self.pending_files) >= documents.MAX_DOCUMENTS:
                self.statusBar().showMessage(f"At most {documents.MAX_DOCUMENTS} files can go with one message"); break
            try:
                document = documents.load_document(source)
                name = media.store(self.chat_dir, document["data"], "txt")
            except (ValueError, OSError) as error:
                self.statusBar().showMessage(str(error)); continue
            self.pending_files.append({"file": name, "name": document["name"], "chars": document["chars"], "bytes": len(document["data"])})
        self._refresh_strip()
        self.composer.setFocus()

    def _remove_attachment(self, index):
        """The strip shows the pictures first, then the files."""
        if 0 <= index < len(self.pending_images): self.pending_images.pop(index)
        elif 0 <= index - len(self.pending_images) < len(self.pending_files): self.pending_files.pop(index - len(self.pending_images))
        else: return
        self._refresh_strip(); self._collect_media()

    def _clear_pictures(self):
        self.pending_images = []; self._refresh_strip()

    def _refresh_strip(self):
        items = [{"name": i["name"], "thumb": i["thumb"]} for i in self.pending_images]
        items += [{"name": f["name"], "kind": "file", "detail": f"{format_size(f['bytes'])} \u00b7 {documents.tokens(f['chars'])}"} for f in self.pending_files]
        self.attachment_strip.set_items(items)

    # -- attached files: the copies in the chat's workspace, and what the model is sent
    def _save_attachments(self, chat):
        """Copy what was attached into the chat's workspace folder, once. Whatever goes wrong is said, never fatal."""
        for message in chat.get("messages", []):
            waiting = [item for item in [*(message.get("images") or []), *(message.get("files") or [])]
                       if isinstance(item, dict) and "path" not in item]
            for item in waiting:
                source = media.path_of(self.chat_dir, item.get("file"))
                if source is None: continue
                name = str(item.get("name") or "file")
                if source.suffix != ".txt" and not name.lower().endswith(PICTURE_SUFFIXES): name += source.suffix
                elif source.suffix != ".txt" and Path(name).suffix.lower() != source.suffix:
                    name = str(Path(name).with_suffix(source.suffix))          # the picture may have been converted on the way in
                try: item["path"] = self._workspace_of(chat).add_attachment(name, source.read_bytes())
                except (WorkspaceError, OSError) as error:
                    self.statusBar().showMessage(f"Could not copy {name} into the workspace: {error}")
        if any("path" in item for m in chat.get("messages", []) for item in [*(m.get("images") or []), *(m.get("files") or [])] if isinstance(item, dict)):
            self.refresh_workspace_label()

    def _follow_attachment(self, chat, old: str, new: str):
        """The model renamed a file that was attached: later messages are told where it is now."""
        for message in chat.get("messages", []):
            for item in [*(message.get("images") or []), *(message.get("files") or [])]:
                if isinstance(item, dict) and item.get("path") == old: item["path"] = new

    def _read_document(self, entry: dict):
        source = media.path_of(self.chat_dir, entry.get("file"))
        try: return source.read_bytes().decode("utf-8-sig") if source else None
        except (OSError, UnicodeDecodeError): return None

    def _attachment_window(self, model) -> int:
        """The context window a request to ``model`` will have, which decides what counts as a small file."""
        if backend_kind(model) == "gguf":
            key, info = self._gguf_info(model)
            return self._chosen_context(key, (info or {}).get("context_length") or 0)
        info = next((m for m in self.models if m["path"] == model), None)
        return (info or {}).get("context_length") or 1024

    def _prompt_for_reply(self, chat) -> list:
        """The history, then the message the empty reply (the last one) is answering."""
        messages = chat["messages"]; asked = messages[-2]
        pictures = [i for i in asked.get("images") or [] if isinstance(i, dict) and "file" in i]
        return prompt_messages(messages[:-2], asked.get("content", ""), [i["file"] for i in pictures], file_entries(asked),
                               [i["path"] for i in pictures if isinstance(i.get("path"), str)])

    def _expand_pictures(self, prompt: list, vision: bool):
        """Turn the stored picture names in a prompt into what the model reads: ``image_url`` parts with the picture inline.
        A model that cannot see gets the words only (a turn of just pictures reads "[picture]"). Returns (prompt, pictures left out)."""
        out, left_out = [], 0
        for turn in prompt:
            names = turn.get("images")
            if not names: out.append(turn); continue
            if not vision:
                left_out += len(names)
                out.append({"role": turn["role"], "content": turn["content"] or "[picture]"}); continue
            parts = [{"type": "image_url", "image_url": {"url": url}} for url in (media.data_url(self.chat_dir, n) for n in names) if url]
            if turn["content"]: parts.append({"type": "text", "text": turn["content"]})
            out.append({"role": turn["role"], "content": parts or turn["content"]})
        return out, left_out

    def _media_in_use(self):
        keep = {i["file"] for i in [*self.pending_images, *self.pending_files]}
        for waiting in [*self._draft_images.values(), *self._draft_files.values()]: keep |= {i["file"] for i in waiting}
        chats = list(self.chats)
        for extra in (self.current_chat, self.reply_chat):
            if extra is not None and not any(extra is c for c in chats): chats.append(extra)
        return chats, keep

    def _collect_media(self):
        """Delete pictures, attached files and speech that no chat refers to any more (a deleted chat or message, a discarded temporary chat)."""
        if self.chat_store.problems: return  # unreadable chats may still reference files
        chats, keep = self._media_in_use()
        keep.update(self.history.unopened_media())
        media.collect_garbage(self.chat_dir, chats, keep=keep, verify=self.history.saved_media)

    def _engine_state(self, text):
        self.statusBar().showMessage(text)
        if text.startswith("Speaking\u2026") and self.operation == "chat":          # the reply's text is written: its audio is what is still coming
            message = self._active_message()
            if message is not None and not message.get("audio"): message["audio_pending"] = True; self._render_active()

    def _audio_ready(self, payload):
        """A spoken reply arrived: keep it as a file and attach it to the reply that is being written."""
        message = self._active_message() if self.operation == "chat" else None
        if message is None: return
        data = payload.get("data") or b""
        info = media.wav_info(data) or {}
        try: name = media.store(self.chat_dir, data, "wav")
        except OSError as error:
            message["speech_error"] = f"could not save the audio: {error}"; return
        message["audio"] = {"file": name, "seconds": round(info.get("seconds", 0.0), 2), "voice": message.get("speech_voice", "")}
        message.pop("audio_pending", None)

    def _save_audio(self, index):
        """Download: copy a reply's audio file to where the person chooses."""
        chat = self.current_chat
        if not chat or not 0 <= index < len(chat["messages"]): return
        audio = chat["messages"][index].get("audio") or {}
        source = media.path_of(self.chat_dir, audio.get("file"))
        if source is None: self.statusBar().showMessage("That audio file is no longer on disk"); return
        stem = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "-", chat.get("title", "")).strip(" .-") or "speech"
        path, _ = QFileDialog.getSaveFileName(self, "Save audio", f"{stem[:40]}.wav", "WAV audio (*.wav)")
        if not path: return
        try: shutil.copyfile(source, path)
        except OSError as error: self.statusBar().showMessage(f"Could not save the audio: {error}"); return
        self.statusBar().showMessage(f"Saved audio to {path}")

    def _apply_context(self):
        path = self.active_model; size = self.context_spin.value()
        if not path or backend_kind(path) != "gguf" or not size or self.engine.busy or self.flow.waiting or self.training_active: return
        key = str(Path(path).resolve())
        self._model_sampling.setdefault(key, {})["context"] = int(size)
        self._prepare_gguf(path); self._save_preferences()
        self._load_model(path, reload=True)

    def _page(self, title):
        page = QWidget(); box = QVBoxLayout(page); box.setContentsMargins(30,28,30,24); box.setSpacing(16)
        box.addWidget(label(title,"title"))
        return page, box

    def _build_chat(self):
        page = QWidget(); box = QVBoxLayout(page); box.setContentsMargins(30,28,30,24); box.setSpacing(16)
        self.pages.addWidget(page)
        # The heading on the left, the chat actions on the right. (The model button lives beside Send, under the message box.)
        header = self.chat_header = QHBoxLayout(); header.setSpacing(10); header.setContentsMargins(0,0,0,0)
        # The button that hides or shows the sidebar sits to the left of the heading.
        self.sidebar_toggle = PaneToggle("left"); self.sidebar_toggle.clicked.connect(lambda: self._toggle_pane("left"))
        self.chat_title = ShrinkableLabel("New Chat"); self.chat_title.setObjectName("title")     # gives up width before the buttons beside it do
        self.title_cell = QHBoxLayout(); self.title_cell.setSpacing(10); self.title_cell.setContentsMargins(0,0,0,0)
        self.title_cell.addWidget(self.sidebar_toggle); self.title_cell.addWidget(self.chat_title)
        header.addLayout(self.title_cell,1)                     # takes the spare room, so the actions stay at the right edge
        # Chat actions, top right: Save Chat (temporary chats only) and the ⋯ menu (Rename, Export, Delete).
        self.save_chat_button = button("Save Chat",self._save_temporary_chat)
        self.save_chat_button.setToolTip("Keep this temporary chat: it becomes a normal chat in the sidebar"); self.save_chat_button.setVisible(False)
        self.chat_menu_button = button("\u22ef",self._open_chat_menu); self.chat_menu_button.setObjectName("menuButton")
        self.chat_menu_button.setFixedWidth(42); self.chat_menu_button.setToolTip("Chat options"); self.chat_menu_button.setAccessibleName("Chat options")
        self.chat_menu_button.setCursor(Qt.CursorShape.PointingHandCursor); self.chat_menu_button.setVisible(False)
        for widget in (self.save_chat_button,self.chat_menu_button): widget.setFixedHeight(38)
        # The generation panel's button is the last thing on the right, after the ⋯ menu.
        self.settings_toggle = PaneToggle("right"); self.settings_toggle.clicked.connect(lambda: self._toggle_pane("right"))
        self.generation_toggles = [self.settings_toggle]                   # Compare adds its own (see _add_sidebar_toggles)
        self.chat_actions = QHBoxLayout(); self.chat_actions.setSpacing(10); self.chat_actions.setContentsMargins(0,0,0,0)
        self.chat_actions.addWidget(self.save_chat_button); self.chat_actions.addWidget(self.chat_menu_button); self.chat_actions.addWidget(self.settings_toggle)
        header.addLayout(self.chat_actions); box.addLayout(header)
        self.chat_content = QStackedWidget()
        self.transcript = Transcript(actions=True); self.chat_content.addWidget(self.transcript)
        self.ticks = MessageTicks(self.transcript)
        if not self.home_overlay:
            self._build_modals()
            self.transcript.set_media(self.chat_dir, self.audio)
        self.transcript.message_action.connect(self._message_action)
        temporary_empty = QWidget(); center = QVBoxLayout(temporary_empty); center.setContentsMargins(20,20,20,20)
        self.temporary_notice = label("Chat Not Saved to History. Cleared when you switch chats or close the app.","temporaryNotice")
        self.temporary_notice.setWordWrap(True); self.temporary_notice.setMinimumWidth(300); self.temporary_notice.setMaximumWidth(440)
        self.temporary_notice.setMinimumHeight(72)
        self.temporary_notice.setAlignment(Qt.AlignmentFlag.AlignCenter)
        center.addStretch(); center.addWidget(self.temporary_notice,0,Qt.AlignmentFlag.AlignHCenter); center.addStretch()
        self.chat_content.addWidget(temporary_empty)
        welcome = QWidget(); outer = QVBoxLayout(welcome); outer.setContentsMargins(20,20,20,20); outer.setSpacing(10)
        self.welcome_title = label("Welcome","welcomeTitle"); self.welcome_title.setAlignment(Qt.AlignmentFlag.AlignCenter); self.welcome_title.setWordWrap(True)
        self.welcome_hint = label("Choose a model below to get started.","welcomeHint"); self.welcome_hint.setAlignment(Qt.AlignmentFlag.AlignCenter); self.welcome_hint.setWordWrap(True)
        outer.addStretch(5); outer.addWidget(self.welcome_title); outer.addWidget(self.welcome_hint); outer.addStretch(6)
        self._greeting, self._welcome_active, self._shown_suggestions = "", False, 0
        self._suggestions, self._suggestion_offset = list(SUGGESTIONS), 0
        self.chat_content.addWidget(welcome); box.addWidget(self.chat_content,1)
        self.composer_panel = QFrame(); self.composer_panel.setObjectName("composerPanel")
        panel = QVBoxLayout(self.composer_panel); panel.setContentsMargins(12,10,12,10); panel.setSpacing(6)
        self.composer = Composer(auto_size=True); self.composer.setObjectName("messageInput"); self.composer.setPlaceholderText("Enter a Message…")
        self.composer.submitted.connect(self._send_chat)
        self.attachment_strip = AttachmentStrip(); self.attachment_strip.removed.connect(self._remove_attachment)
        self.composer.files_added.connect(self._attach)
        panel.addWidget(self.attachment_strip); panel.addWidget(self.composer)
        self.response_controls = QWidget(); self.response_controls.setObjectName("responseControls")
        actions = QHBoxLayout(self.response_controls); actions.setContentsMargins(0,0,0,0); actions.setSpacing(6)
        self.send_button = SendStopButton(); self.send_button.clicked.connect(self._send_or_stop); actions.addWidget(self.send_button)   # "Send" until a reply is being written, then "Stop"
        self.send_button.setProperty("compact",True)
        # The model picker's button sits just left of Send, the way the Think button sits at the other end of the row: both are choices about the next reply.
        self.model_button = DropdownButton(compact=True); self.model_button.clicked.connect(self._open_model_picker)
        self.model_button.setFixedHeight(self.send_button.sizeHint().height())
        footer = QHBoxLayout(); footer.setSpacing(10)
        self.think_button = ThinkButton(); self.think_button.setChecked(self.preferences.get("thinking",False) is True)
        self.think_button.toggled.connect(lambda _on: self._save_preferences()); self._think_cache = {}
        self.think_button.level_changed.connect(lambda _level: self._save_preferences()); self.think_button.level_changed.connect(lambda _level: self._sync_thinking_combo())
        self.think_button.toggled.connect(lambda _on: self._sync_thinking_combo())      # Medium -> High does not toggle the button
        # Always on screen: the share of the model's context window the chat uses, with the exact count on hover.
        self.context_label = ShrinkableLabel("Context 0% Used"); self.context_label.setObjectName("composerHint"); self._engine_context = {}   # gives up width before the buttons do in a narrow window
        self.attach_button = LineIconButton("plus", 28, circle=True); self.attach_button.setAccessibleName("Attach files"); self.attach_button.clicked.connect(self._choose_files)
        self.voice_button = LineIconButton("speaker", 28); self.voice_button.setCheckable(True); self.voice_button.setAccessibleName("Read replies out loud")
        self.voice_button.toggled.connect(self._voice_toggled)
        # The three choices about the next reply sit together on the left. They cost the message box no minimum width: the buttons are
        # small icons, the speaker is only there for a model that speaks, and the context counter gives way completely in a very narrow window.
        self.context_label.MIN_WIDTH = 0
        choices = QHBoxLayout(); choices.setSpacing(4); choices.setContentsMargins(0,0,0,0)
        choices.addWidget(self.attach_button); choices.addWidget(self.think_button); choices.addWidget(self.voice_button)
        footer.addLayout(choices); footer.addWidget(self.context_label); footer.addStretch(1); footer.addWidget(self.model_button); footer.addWidget(self.response_controls); panel.addLayout(footer)
        self.suggestion_row = QWidget(); self.suggestion_row.setObjectName("sidebarPanel"); self.suggestion_row.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        row = QHBoxLayout(self.suggestion_row); row.setContentsMargins(0,0,0,0); row.setSpacing(8)
        box.addWidget(self.suggestion_row); box.addWidget(self.composer_panel)
        if self.home_overlay: return
        self.suggestion_timer = QTimer(self); self.suggestion_timer.setInterval(8000); self.suggestion_timer.timeout.connect(self._rotate_suggestions); self.suggestion_timer.start()

    def _build_modals(self):
        self.model_picker = ModelPicker(self); self.model_picker.setGeometry(self.rect())
        self.model_picker.picked.connect(self._load_model)
        self.model_picker.eject_requested.connect(self._eject_model)
        self.model_picker.browse_requested.connect(self._browse_model)
        self.model_picker.default_picked.connect(self._set_default_model)
        self.model_picker.browse_default_requested.connect(lambda: self._browse_model(load=False, make_default=True))
        self.model_picker.refresh_requested.connect(self.refresh_models)
        self.model_picker.closed.connect(self._picker_closed)
        self.runtime_prompt = RuntimePrompt(self); self.runtime_prompt.setGeometry(self.rect())
        self.rename_prompt = RenamePrompt(self); self.rename_prompt.setGeometry(self.rect())
        self.rename_prompt.submitted.connect(self._apply_rename)
        self.delete_prompt = DeletePrompt(self); self.delete_prompt.setGeometry(self.rect())
        self.delete_prompt.confirmed.connect(self._delete_model)
        self.edit_prompt = EditPrompt(self); self.edit_prompt.setGeometry(self.rect())
        self.edit_prompt.submitted.connect(self._apply_edit)
        self.edit_prompt.closed.connect(self._picker_closed)
        self.runtime_prompt.install_requested.connect(self._install_runtime_for_model)
        self.runtime_prompt.cancel_install_requested.connect(self.runtimes.cancel_install)
        self.runtime_prompt.runtimes_requested.connect(lambda: self._show_page(6))
        self.runtime_prompt.closed.connect(lambda: setattr(self,"_runtime_model",""))
        self.runtimes.progress.connect(self.runtime_prompt.show_progress)
        self.runtimes.install_failed.connect(self.runtime_prompt.show_error)
        self.runtimes.changed.connect(self._runtimes_changed)
        self.runtimes.changed.connect(self._runtimes_changed_for_downloads)
        self.runtimes.progress.connect(self._runtime_progress)
        self.runtimes.install_failed.connect(self._runtime_failed)
        self.close_prompt = ClosePrompt(self); self.close_prompt.setGeometry(self.rect())
        self.close_prompt.confirmed.connect(self._close_anyway)
        self.approval_prompt = ApprovalPrompt(self); self.approval_prompt.setGeometry(self.rect())
        self.approval_prompt.decided.connect(self.flow.decide)
        self.workspace_prompt = WorkspacePrompt(self); self.workspace_prompt.setGeometry(self.rect())
        self.workspace_prompt.picked.connect(self._workspace_picked)
        self.workspace_prompt.create_requested.connect(self._workspace_created)
        self.workspace_prompt.folder_requested.connect(self._workspace_folder_requested)
        self.workspace_prompt.open_requested.connect(self._workspace_open_requested)
        self.workspace_prompt.export_requested.connect(self._export_workspaces)
        self.workspace_prompt.delete_requested.connect(self._delete_workspaces)
        self.chat_delete_prompt = ChatDeletePrompt(self); self.chat_delete_prompt.setGeometry(self.rect())
        self.chat_delete_prompt.decided.connect(lambda chat_id, too: self._delete_chat(chat_id, files=too))

    def _build_compare(self):
        page, box = self._page("Compare models")
        row = QHBoxLayout(); self.compare_a = NoWheelComboBox(); self.compare_b = NoWheelComboBox()
        for combo in (self.compare_a, self.compare_b): fit_combo(combo)
        row.addWidget(label("Model A")); row.addWidget(self.compare_a,1); row.addWidget(label("Model B")); row.addWidget(self.compare_b,1); box.addLayout(row)
        self.compare_hint = label("Trance 1.2 will appear here once it has been trained.","muted"); self.compare_hint.setWordWrap(True); box.addWidget(self.compare_hint)
        self.compare_prompt = Composer(); self.compare_prompt.setMaximumHeight(105); self.compare_prompt.setPlaceholderText("Enter a prompt to compare both models…"); self.compare_prompt.submitted.connect(self._start_compare); box.addWidget(self.compare_prompt)
        split = QSplitter(); self.compare_views = []
        for name in ("A", "B"):
            container = QWidget(); col = QVBoxLayout(container); col.setContentsMargins(0,0,0,0)
            col.addWidget(label(f"RESPONSE {name}","eyebrow")); view = Transcript(); col.addWidget(view,1); self.compare_views.append(view); split.addWidget(container)
            view.render([],"Awaiting a prompt","Select a model above to begin.")
        box.addWidget(split,1)
        self.export_compare = button("Export comparison…",self._export_compare); self.export_compare.setEnabled(False)
        self.compare_stop = button("Stop",self._stop); self.compare_stop.setEnabled(False)
        self.compare_run = button("Compare responses",self._start_compare,True)
        box.addWidget(ReflowRow([self.export_compare], [self.compare_stop, self.compare_run]))

        self._fill_compare_models()
        self._sync_compare_state()
        return page

    def _sync_compare_state(self):
        enabled = not (self._busy or self.training_active)
        for widget in (self.compare_a, self.compare_b, self.compare_prompt, self.compare_run):
            widget.setEnabled(enabled)
        self.compare_stop.setEnabled(self._busy and self.operation == "compare")

    SECTION_OF_PAGE = {0: 0, 2: 1, 3: 1, 1: 1, 4: 2, 5: 2, 6: 2, 7: 2, 8: 2, 9: 2}  # page index -> sidebar section

    def _open_section(self, section):
        self._show_page(self.section_last[section])

    def _show_page(self,index):
        self.jobs.cancel("workspace-picker")
        self.pages.setCurrentIndex(index)
        self.panel_bar.setVisible(index == 0)
        self._select_panel(self._chat_panel if index == 0 else 0)
        self._apply_panes()
        section = self.SECTION_OF_PAGE[index]; self.section_last[section] = index
        for i, seg in enumerate(self.sections): seg.setChecked(i==section)
        self.section_stack.setCurrentIndex(section)
        if section == 1: self._refresh_runs()
        if index == 5: self._refresh_workspace_summary()
        for i, nav in self.nav.items(): nav.setChecked(i==index)
        temporary = bool(self.current_chat and self.current_chat.get("temporary"))
        new = bool(self.current_chat and not self.current_chat.get("messages"))
        self.temporary_chat_button.setChecked(index==0 and temporary)
        self.new_chat_button.setChecked(index==0 and not temporary and new)
        self.chat_title.setText("Temporary Chat" if temporary else "New Chat" if new else "Chat")
        self._update_chat_actions()

    # ---- side panels -----------------------------------------------------------------------------------------------
    # The sidebar can be hidden on every screen: each one has a button for it to the left of its heading, and that
    # button is also the way back. The generation panel belongs to Chat and Compare; both can hide it, with a button at
    # the right end of their heading row, and the choice is shared between them.

    def _pane_hidden(self, side):
        if self.preferences.get(PANES[side]) is not True: return False
        return side == "left" or self.pages.currentIndex() in GENERATION_PAGES

    def _generation_squeezed(self):
        """True when the window is too narrow to show the generation panel and still give the page its minimum width.

        The window can always be made as narrow as the sidebar plus one page (so it can be snapped to half a screen); the
        generation panel is what gives way. This only looks at the window's width, so it cannot flip back and forth as the
        layout settles, and it leaves the saved choice alone: the panel returns when the window is wide enough again."""
        sidebar = 0 if self._pane_hidden("left") else SIDEBAR_WIDTH
        return self.width() - sidebar - GENERATION_WIDTH < PageStack.MIN_WIDTH

    def _fit_generation_panel(self):
        shown = self.pages.currentIndex() in GENERATION_PAGES and not self._pane_hidden("right") and not self._generation_squeezed()
        if shown != self.settings.isVisibleTo(self): self.settings.setVisible(shown)
        squeezed = self.pages.currentIndex() in GENERATION_PAGES and self.preferences.get(PANES["right"]) is not True and self._generation_squeezed()
        for toggle in self.generation_toggles: toggle.set_open(not squeezed and self.preferences.get(PANES["right"]) is not True)

    def _apply_panes(self):
        self.sidebar.setVisible(not self._pane_hidden("left"))
        self._fit_generation_panel()
        sets = ((("left", "sidebar", toggle) for toggle in (self.sidebar_toggle, *self.page_toggles)),
                (("right", "generation settings", toggle) for toggle in self.generation_toggles))
        for side, name, toggle in (entry for group in sets for entry in group):
            hidden = self.preferences.get(PANES[side]) is True
            if side == "left": toggle.set_open(not hidden)
            keys = {"left": "Ctrl+B", "right": "Ctrl+Shift+B"}[side]
            toggle.setToolTip(f"{'Show' if hidden else 'Hide'} {name} ({keys})"); toggle.setAccessibleName(f"{'Show' if hidden else 'Hide'} {name}")

    def _toggle_pane(self, side):
        if side == "right" and self.pages.currentIndex() not in GENERATION_PAGES: return
        if side == "right" and self._generation_squeezed() and self.preferences.get(PANES[side]) is not True:
            self.statusBar().showMessage("The window is too narrow for the generation settings. Make it wider to show them.", 4000); return
        self.preferences[PANES[side]] = not self.preferences.get(PANES[side])
        self._save_preferences(); self._apply_panes()

    def _update_chat_actions(self):
        """The ⋯ menu and Save Chat only make sense once a chat has messages; Save Chat only for temporary chats."""
        chat = self.current_chat
        has_messages = bool(chat and chat.get("messages"))
        self.chat_menu_button.setVisible(has_messages)
        self.save_chat_button.setVisible(has_messages and bool(chat.get("temporary")))

    def sampling(self):
        return {"temperature":self.temperature.value(),"top_p":self.top_p.value(),"top_k":self.top_k.value(),
                "max_new_tokens":self.max_tokens.value(),"seed":self.seed.value()}

    def refresh_models(self):
        scan = partial(scan_models, list(self.models), list(self.preferences.get("model_folders", [])),
                       list(self.preferences.get("gguf_paths", [])), storage.ROOT / "Models", self.download_folder,
                       discover_models, discover_gguf, friendly)
        self.jobs.cancel("templates")
        self.jobs.submit("models", scan, self._models_found, grace=0.010)

    def _storage_maintenance(self, action):
        card = self.settings_page.storage_card
        if self._downloads_running() or self.updater.busy or self.operation or self._training_running():
            QMessageBox.information(self, "Storage", "Wait for active downloads, updates, replies and training to finish first.")
            return
        if action == "backup":
            if not self._save_chats() or not self._save_preferences():
                QMessageBox.warning(self, "Backup failed", self.statusBar().currentMessage())
                return
            card.backup()
            return
        records = partial_downloads(storage.ROOT, self.downloads_page.records())
        if not records:
            QMessageBox.information(self, "Storage", "No paused or failed model downloads in the home folder.")
            return
        try:
            files = set().union(*records.values())
            size = format_size(sum(path.stat().st_size for path in files))
            answer = QMessageBox.question(self, "Clear partial downloads",
                f"Delete {len(files)} unfinished files ({size}) from Models? "
                "These downloads will need to start again. Completed files will stay in place.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel)
            if answer != QMessageBox.StandardButton.Yes: return
            for path in files: path.unlink(missing_ok=True)
            for key in records: self.downloads_page.remove(key)
            self.find_models_page.files_changed()
            card.refresh_usage()
        except OSError as exc:
            QMessageBox.warning(self, "Could not clear partial downloads", str(exc))

    def _apply_max_tokens(self, kind, maximum):
        """Show the remembered limit for this kind of model without overwriting the other kind's value."""
        self.max_tokens.blockSignals(True)
        self.max_tokens.setMaximum(maximum); self._max_kind = kind
        self.max_tokens.setValue(min(self._max_values[kind], maximum))
        self.max_tokens.blockSignals(False)

    @staticmethod
    def _apply_stylesheet(name):
        sheet = theme.apply_palette(name); app = QApplication.instance(); palette = theme.build_palette()
        if app.palette() != palette: app.setPalette(palette)     # what the style sheet leaves out (text selection, placeholders, dialogs)
        if app.styleSheet() != sheet: app.setStyleSheet(sheet)   # re-polishing every widget is slow; skip no-ops

    def _set_theme(self, name):
        if name not in theme.THEMES or name == self._theme_name: return
        self._theme_name = name
        self._apply_stylesheet(name)
        self.preferences["theme"] = name; self._save_preferences()
        self._restyle()

    def _system_scheme_changed(self, *_args):
        """The operating system switched between light and dark: a window on the System default theme follows it."""
        if self._theme_name != theme.SYSTEM or self._closing: return
        self._apply_stylesheet(self._theme_name)
        self._restyle()

    def _restyle(self):
        """Colors baked into rendered HTML, icons and painted widgets need a nudge after a theme change."""
        for view in (self.transcript, *vars(self).get("compare_views", [])): view.restyle()
        self.search_icon.setIcon(sidebar_icon("search"))
        self.send_button.restyle()
        if "chart" in vars(self):
            self.chart_legend.setText(self._legend_html())
            self.chart.update()
        if "documentation" in vars(self): self.documentation.restyle()
        self._refresh_runs()
        self._update_status()
        self.model_button.update(); self.model_picker.list.viewport().update()

    @staticmethod
    def _legend_html():
        return (f'<span style="color:{C["accent_2"]}">\u25cf</span> Training &nbsp;&nbsp;&nbsp; '
                f'<span style="color:{C["accent"]}">\u25cf</span> Validation')

    def _engine_ready(self, gpu):
        self.gpu_status.setText(gpu.split(" (compute")[0]); self._update_status()

    @staticmethod
    def _repolish(widget):
        widget.style().unpolish(widget); widget.style().polish(widget)

    def _update_status(self):
        if self.training_active: state, title = "busy", f"Training \u00b7 {self.progress.value()//10}%"
        elif self._busy: state, title = "busy", "Loading model\u2026" if self.operation == "load" else "Generating\u2026"
        elif self._engine_error: state, title = "error", "Last request failed"
        elif self.engine.loaded_model: state, title = "ok", "Ready"
        else: state, title = "idle", "No model loaded"
        self.status_title.setText(title)
        loaded = self.engine.loaded_model
        self.model_status.setVisible(bool(loaded))
        if loaded:
            name = self._model_name(loaded)
            self.model_status.setText(self.model_status.fontMetrics().elidedText(name, Qt.TextElideMode.ElideMiddle, 150)); self.model_status.setToolTip(name)
        if self.status_dot.property("state") != state:
            self.status_dot.setProperty("state", state); self._repolish(self.status_dot)
        seg = self.sections[1]; running = bool(self.training_active)
        if bool(seg.property("running")) != running or seg.text() != ("Train \u25cf" if running else "Train"):
            seg.setText("Train \u25cf" if running else "Train"); seg.setProperty("running", running); self._repolish(seg)

    # ---- the context counter -----------------------------------------------------------------------------------------
    # "Context 12% Used" sits under the message box at all times; hovering it gives the exact count.

    def _note_context_window(self, event):
        """Remember the context window a backend reported for the loaded model (a server can run with less than the file allows)."""
        if event.get("context_length") and self.active_model: self._engine_context[self.active_model] = event["context_length"]

    def _context_window(self):
        """The loaded model's context window in tokens, or 0 when no model is loaded."""
        model = self.active_model
        if not model: return 0
        info = next((m for m in self.models if m["path"] == model), None)
        return self._engine_context.get(model) or (info or {}).get("context_length") or 0

    def _context_usage(self, messages=None):
        """What the open chat takes up of the window, as (tokens, is_estimate, older exchanges omitted, window the count was made against).
        The count comes from the last reply that reported one; a chat from before that was recorded is estimated from its text."""
        if messages is None:
            messages = self.current_chat.get("messages", []) if self.current_chat else []
        for message in reversed(messages):
            if message.get("role") == "assistant" and message.get("prompt_tokens") is not None:
                metrics = message.get("metrics") or {}            # with tools, the window already holds all but the last answer
                generated = metrics.get("last_generated_tokens", metrics.get("generated_tokens")) or 0
                return message["prompt_tokens"] + generated, False, (message.get("dropped_messages") or 0) // 2, message.get("context_length") or 0
        context = completed_context(messages)
        return sum(len(str(m.get("content", ""))) for m in context) // 4, bool(context), 0, 0     # about four characters a token

    def _update_context(self):
        used, estimated, omitted, recorded = self._context_usage()
        window = self._context_window() or recorded
        if window:
            percent = min(100, round(100 * used / window))
            self.context_label.setText(f"Context {'<1' if used and not percent else percent}% Used")
            tip = f"{'About ' if estimated else ''}{used:,} / {window:,} tokens" + (" (estimated)" if estimated else "")
        elif used:
            self.context_label.setText(f"Context {used:,} tokens")
            tip = f"About {used:,} tokens (estimated). Load a model to see how much of its context window that is."
        else:
            self.context_label.setText("Context 0% Used")
            tip = "Load a model to see its context window."
        if omitted: tip += f" \u00b7 {omitted} older exchange{'s' if omitted != 1 else ''} left out to make room"
        self.context_label.setToolTip(tip)
        self.tools.refresh()

    def _show_chat_content(self):
        chat = self.current_chat
        if chat and not chat.get("messages"): index = 1 if chat.get("temporary") else 2   # notice / welcome
        else: index = 0
        self.chat_content.setCurrentIndex(index)
        entering = index == 2 and not self._welcome_active
        self._welcome_active = index == 2
        if entering: self._enter_welcome()
        self.suggestion_row.setVisible(self._welcome_active)
        if entering: self._fill_suggestions()
        self._update_welcome()

    def _update_welcome(self):
        hint = getattr(self, "welcome_hint", None)
        if hint is None or not self._welcome_active: return
        model = self.active_model
        if self._loading_model: text = "Loading the model\u2026"
        elif not model: text = "Choose a model below to get started."
        elif backend_kind(model) == "gguf" and self.runtimes.resolve() is None:
            text = "This model needs the llama.cpp runtime. Install it in More \u2192 Runtimes."
        else: text = ""
        hint.setText(text); hint.setVisible(bool(text))

    def _enter_welcome(self):
        choices = [g for g in GREETINGS if g != self._greeting]
        self._greeting = random.choice(choices); self.welcome_title.setText(self._greeting)
        self._suggestions, self._suggestion_offset = random.sample(SUGGESTIONS, len(SUGGESTIONS)), 0

    def _fill_suggestions(self):
        """One row of prompt chips, as many as fit the width, starting at the current rotation offset."""
        row = self.suggestion_row.layout()
        while row.count():
            item = row.takeAt(0)
            if item.widget() is not None: item.widget().setParent(None)   # gone immediately, not just scheduled
        width = self.suggestion_row.width() or 620; metrics = self.fontMetrics(); used, shown = 0, 0
        row.addStretch(1)
        for n in range(len(self._suggestions)):
            text = self._suggestions[(self._suggestion_offset + n) % len(self._suggestions)]
            chip_width = metrics.horizontalAdvance(text) + 44
            if shown >= 4 or (shown and used + chip_width + 8 > width): break
            chip = button(text, lambda checked=False, p=text: self._use_starter(p)); chip.setObjectName("chip")
            chip.setCursor(Qt.CursorShape.PointingHandCursor); row.addWidget(chip); used += chip_width + 8; shown += 1
        row.addStretch(1); self._shown_suggestions = shown

    def _rotate_suggestions(self):
        if (self._welcome_active and self.isVisible() and not self.composer.toPlainText() and not self.suggestion_row.underMouse()
                and self._shown_suggestions):
            self._suggestion_offset = (self._suggestion_offset + self._shown_suggestions) % len(self._suggestions)
            self._fill_suggestions()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "settings"): self._fit_generation_panel()          # the generation panel steps aside when the window is too narrow for it
        for overlay in (self.home_overlay, getattr(self, "model_picker", None), getattr(self, "runtime_prompt", None), getattr(self, "rename_prompt", None), getattr(self, "edit_prompt", None), getattr(self, "delete_prompt", None), getattr(self, "close_prompt", None), getattr(self, "approval_prompt", None), getattr(self, "workspace_prompt", None), getattr(self, "chat_delete_prompt", None)):
            if overlay is not None: overlay.setGeometry(self.rect())
        if hasattr(self, "suggestion_row") and self._welcome_active: self._fill_suggestions()

    def _use_starter(self, prompt):
        self.composer.setPlainText(prompt); self.composer.setFocus()
        cursor = self.composer.textCursor(); cursor.movePosition(cursor.MoveOperation.End); self.composer.setTextCursor(cursor)

    def _save_preferences(self):
        self._max_values[self._max_kind] = self.max_tokens.value()
        seeds = {**self._seed_values, self._sampling_kind: self.seed.value()}
        preferences = {**self.preferences, "home_dir": str(storage.ROOT), **self._current_trance_values(), "seed": seeds["trance"], "seed_gguf": seeds["gguf"], "model_sampling": self._model_sampling,
                       "thinking": self.preferences.get("thinking", False) if self.think_button.has_levels() else self.think_button.isChecked(),
                       "thinking_level": self.think_button.level() or self.preferences.get("thinking_level", ""),   # a level picker keeps its own setting
                       "max_new_tokens": self._max_values["trance"], "max_new_tokens_gguf": self._max_values["gguf"]}   # sampling() only has the current kind's value
        try:
            atomic_json(self.state_dir/"settings.json",preferences)
            self.preferences = preferences
            return True
        except OSError as error:
            self.statusBar().showMessage(f"Could not save settings: {error}")
            return False

    def _inline_documents_toggled(self, on):
        self.preferences = {**self.preferences, "inline_documents": bool(on)}
        self._save_preferences()

    def _tool_limit_changed(self, value):
        self.preferences = {**self.preferences, "tool_call_limit": value}
        self._sampling_save.start(600)

    def _set_busy(self,busy):
        self._busy = busy
        if busy: self._engine_error = False
        enabled = not busy and not self.training_active
        generating = busy and self.operation=="chat"
        self.send_button.set_mode("stop" if generating else "send")      # one button: Stop while a reply is written, Send otherwise
        self.send_button.setEnabled(generating or enabled)
        if not busy and self.operation != "chat": self.reply_chat = None
        locked = self._navigation_locked()
        for widget in (self.new_chat_button,self.temporary_chat_button): widget.setEnabled(not locked)     # other chats can be opened while a reply is written; the search box and each ⋯ menu stay live too
        self.chat_list.set_selection_locked(locked)       # not disabled: each chat's ⋯ menu must keep working while a reply is written
        self.composer.setReadOnly(self.training_active)       # typing ahead is fine while a reply is written or a model loads; sending waits (see _send_chat)
        self._refresh_reply_marks()
        self.model_button.setEnabled(enabled or bool(self._loading_model))       # a loading model can still be cancelled from the picker it opens
        if "compare_run" in vars(self): self._sync_compare_state()
        if "train_start" in vars(self): self.train_start.setEnabled(enabled)
        self._update_eject(); self._update_status(); self._refresh_model_ui(); self._update_apply_state()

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

    def _send_or_stop(self):
        if self.send_button.mode() == "stop": self._stop()
        else: self._send_chat()

    def _send_chat(self):
        if self.training_active: return
        if self.engine.busy or self._busy:           # what was typed stays in the box until the reply is stopped or done
            if self.composer.toPlainText().strip():
                if self.operation == "chat" and self.reply_chat is not None and not self._viewing_reply(): note = f"Stop the response in \u201c{self._reply_title()}\u201d to send a message here"
                else: note = {"chat": "Stop the current response to send a new message", "load": "Wait for the model to finish loading"}.get(self.operation, "Wait for the current task to finish")
                self.statusBar().showMessage(note)
            return
        text = self.composer.toPlainText().strip(); model = self.active_model
        pictures, files = list(self.pending_images), list(self.pending_files)
        if not text and not pictures and not files: return
        if not model: self.statusBar().showMessage("No model is loaded. Pick one with the model button next to Send"); return
        caps = self.abilities
        if pictures and not caps["vision"]:
            self.statusBar().showMessage(f"{self._model_name(model)} can\u2019t read pictures. Remove them or load a vision model"); return
        if not text and not caps["text_out"]:
            self.statusBar().showMessage("Type the text you want this model to speak"); return
        if files and not caps["text_out"]:
            self.statusBar().showMessage("This model can\u2019t read attached files. Remove them or load another model"); return
        self.current_chat["model"]=model
        settings = self._generation_settings(model)
        try: plan = self._speech_plan(caps)
        except ValueError as error: self.statusBar().showMessage(str(error)); self._fill_speech_controls(); return        # the button then shows the clip as missing
        if plan: settings["speech"] = plan
        user = {"role":"user","content":text}
        if pictures: user["images"] = [{k: i[k] for k in ("file", "name", "width", "height")} for i in pictures]
        if files: user["files"] = [dict(f) for f in files]
        reply = self._new_reply(model, settings, plan)
        self.current_chat["messages"].extend([user, reply])
        if self.current_chat["title"]=="New conversation": self.current_chat["title"]=" ".join(text.split())[:45] or ("Picture chat" if pictures else "File chat")
        if not self.current_chat.get("temporary") and not any(c["id"]==self.current_chat["id"] for c in self.chats):
            self.chats.insert(0,self.current_chat)
        self.composer.clear(); self._drafts.pop(self.current_chat["id"], None)
        self.pending_files = []; self._clear_pictures()
        self._run_reply(model, settings)

    def _new_reply(self, model, settings, plan):
        """The empty reply that is written into while the model works."""
        reply = {"role":"assistant","content":"","status":"generating","token_limit":settings["max_new_tokens"],"model_name":self._model_name(model)}
        if plan: reply["speech_mode"], reply["speech_voice"] = plan["mode"], plan.get("voice_label") or plan["voice"]
        return reply

    def _context_preview(self, keys):
        model = self.active_model
        settings = self._generation_settings(model, preview=True) if model and "generation" in keys else None
        return self._shared_values(keys, model, settings, self.current_chat["messages"])

    def _shared_values(self, keys, model, settings, history):
        values = shared_context.clock_values(keys)
        if "usage" in keys:
            used, estimated, omitted, recorded = self._context_usage(history)
            window = self._context_window() or recorded
            text = f"{'About ' if estimated else ''}{used:,} tokens before this turn"
            if window:
                percent = round(100 * used / window)
                text += f" ({'<1' if used and not percent else percent}% of {window:,})"
            if omitted: text += f", {omitted} older exchange{'s' if omitted != 1 else ''} omitted"
            values["usage"] = text
        if "model" in keys and model:
            info = next((m for m in self.models if m["path"] == model), {})
            details = [self._model_name(model)]
            if backend_kind(model) == "gguf":
                details.extend(["GGUF", info.get("architecture"), info.get("quantization")])
            else:
                details.append("native .bin")
                if info.get("parameters"):
                    details.append(f"{info['parameters'] / 1e6:g}M parameters")
            values["model"] = ", ".join(str(part).strip() for part in details if part)
        if "hardware" in keys:
            values["hardware"] = shared_context.hardware_info()
        if "generation" in keys and settings:
            values["generation"] = shared_context.generation_info(settings)
        if "conversation" in keys:
            values["conversation"] = shared_context.conversation_info(len(history), self.current_chat.get("created_at"))
        return values

    def _run_reply(self, model, settings):
        """Start the reply that was just added (as the last, \"generating\" message) to the open chat."""
        chat, caps = self.current_chat, self.abilities
        offered = self.agent_tools.enabled_keys
        if backend_kind(model) != "gguf" or settings.get("speech", {}).get("mode") == "speak": offered = set()
        if any(m.get("images") or m.get("files") for m in chat["messages"]):
            # Save workspace copies before including their paths in the prompt.
            if not chat.get("temporary") or offered & set(agent_tools.WORKSPACE):
                self._save_attachments(chat)
            prompt = self._prompt_for_reply(chat)
            try: present = self._workspace_of(dict(chat)).has_file
            except WorkspaceError: present = lambda _path: False
            prompt, unseen = documents.expand(
                prompt, self._read_document, inline=self.preferences.get("inline_documents", True) is not False,
                window=self._attachment_window(model), can_read="read_file" in offered, present=present,
                pictures_can_be_read=caps["vision"])
            if unseen: chat["messages"][-1]["files_unseen"] = unseen
            prompt, left_out = self._expand_pictures(prompt, caps["vision"])
            if left_out: chat["messages"][-1]["pictures_left_out"] = left_out
        else:
            prompt = self._prompt_for_reply(chat)
        keys = self.tools.enabled_keys
        if keys and settings.get("speech", {}).get("mode") != "speak":
            # The new question and empty reply are already in history. Count the preceding turns only.
            values = self._shared_values(keys, model, settings, self.current_chat["messages"][:-2])
            prompt = shared_context.with_context(prompt, values)
        self.operation="chat"; self.reply_chat=self.current_chat
        prompt = tool_session.expand_history(prompt, replay=bool(offered))     # earlier tool use, as the model can take it
        if offered:
            prompt, settings = self.flow.start(model, prompt, settings, offered)
            if offered & set(agent_tools.WORKSPACE) and not chat.get("workspace_path"): folder_for(chat); self.refresh_workspace_label()
        else: self.flow.end()
        new_chat = not chat.get("temporary") and chat["id"] not in self.chat_store.paths
        self._save_chats(chat)
        self._set_busy(True)
        # Let the engine process the prompt while Qt lays out the new transcript.
        self._last_render = self._render_cost = 0.0
        try:
            self.engine.generate(model, prompt, settings)
        except (OSError, RuntimeError) as error:
            self._failed(str(error))
        if new_chat:
            self._refresh_chats()
        elif self._filter_active:
            self._apply_chat_filter()
        self._show_page(0)
        self._show_chat_content()
        self.transcript.follow_end()
        self.transcript.render(chat["messages"])

    def _generate_reply(self, index):
        """Write the reply to the open chat's last message, which has to be one of yours or the reply to one.

        Generate response: the message has no reply (a branch ends there, or its reply was deleted), so one is added.
        Regenerate: the last reply is thrown away and written again from the same message, with the model that is loaded
        and the generation settings as they are now. Whatever is typed in the message box is left alone either way.
        """
        chat = self.current_chat; messages = chat["messages"] if chat else []
        if self.training_active: return
        if self.engine.busy or self._busy:
            self.statusBar().showMessage({"chat": "Stop the current response first", "load": "Wait for the model to finish loading"}.get(self.operation, "Wait for the current task to finish")); return
        if not messages or index != len(messages) - 1: return                          # only the end of the chat can be answered again
        asked = index - 1 if messages[index].get("role") == "assistant" else index
        if asked < 0 or messages[asked].get("role") != "user" or not (str(messages[asked].get("content", "")).strip() or messages[asked].get("images") or messages[asked].get("files")): return
        model = self.active_model
        if not model: self.statusBar().showMessage("No model is loaded. Pick one with the model button next to Send"); return
        text, caps = messages[asked].get("content", ""), self.abilities
        if not text.strip() and not caps["text_out"]: self.statusBar().showMessage("This model needs text to speak"); return
        chat["model"] = model
        settings = self._generation_settings(model)
        try: plan = self._speech_plan(caps)
        except ValueError as error: self.statusBar().showMessage(str(error)); self._fill_speech_controls(); return        # the button then shows the clip as missing
        if plan: settings["speech"] = plan
        del messages[asked + 1:]                                                       # the reply being replaced, if there is one
        reply = self._new_reply(model, settings, plan)
        messages.append(reply)
        self._run_reply(model, settings)
        self._collect_media()  # the replaced clip is unreferenced only after saving the new reply

    def _start_compare(self):
        if self.engine.busy or self._busy or self.training_active: return
        prompt=self.compare_prompt.toPlainText().strip(); a=self.compare_a.currentData(); b=self.compare_b.currentData()
        if not prompt: return
        if not a or not b: self.statusBar().showMessage("Choose both models before comparing"); return
        self.comparison={"id":uuid.uuid4().hex,"created_at":datetime.now().isoformat(),"prompt":prompt,"settings":self.sampling(),
                         "models":[a,b],"responses":[{"role":"assistant","content":"","status":"generating"},{"role":"assistant","content":"","status":"waiting"}]}
        self.compare_index=0; self.compare_cancelled=False; self.operation="compare"; self.export_compare.setEnabled(False)
        for view in self.compare_views: view.render([],"Waiting for response","The selected model will answer this prompt.")
        self._set_busy(True); self._compare_next()

    def _compare_next(self):
        if self._closing:
            return
        if self.compare_cancelled:
            self.comparison["responses"][self.compare_index].update(status="cancelled",note="Comparison stopped")
            self._save_comparison(); self.operation=None; self._set_busy(False)
            self.statusBar().showMessage("Comparison stopped")
            return
        self.operation="compare"
        model = self.comparison["models"][self.compare_index]
        settings = self._generation_settings(model, self.comparison["settings"])
        self.comparison["responses"][self.compare_index].update(token_limit=settings["max_new_tokens"], model_name=self._model_name(model))
        self.engine.generate(model,[{"role":"user","content":self.comparison["prompt"]}],settings)

    def _active_message(self):
        if self.operation=="chat": return self.reply_chat["messages"][-1] if self.reply_chat is not None else None
        if self.operation=="compare": return self.comparison["responses"][self.compare_index]
        return None

    def _render_active(self):
        self._render_timer.stop(); started = time.monotonic()
        if self.operation=="chat":
            if self._viewing_reply(): self.transcript.render(self.current_chat["messages"], streaming=True)
        elif self.operation=="compare": self.compare_views[self.compare_index].render([self._active_message()])
        self._last_render = time.monotonic(); self._render_cost = self._last_render - started

    def _request_render(self):
        if self._render_timer.isActive(): return                 # the redraw already due will include these tokens
        # At most ~25 redraws a second, and never more than a third of the time spent redrawing, however fast tokens arrive.
        # It is always queued, so tokens already waiting are taken in first: redrawing once for each of them froze the window.
        gap = max(0.04, 2 * self._render_cost)
        wait = max(0.0, gap - (time.monotonic() - self._last_render))
        self._render_timer.start(int(wait * 1000) + 1)

    def _delta(self,text):
        message=self._active_message()
        if message is not None:
            if message.get("thinking") and "thinking_seconds" not in message:
                message["thinking_seconds"] = round(time.monotonic() - self._think_started, 1)   # the answer has started: thinking is over
            if self.operation=="chat": text = self.flow.text_break(message, "content") + text
            message["content"]+=text; self._request_render()

    def _thinking_delta(self,text):
        message=self._active_message()
        if message is not None:
            if not message.get("thinking"): self._think_started = time.monotonic()
            if self.operation=="chat": text = self.flow.text_break(message, "thinking") + text
            message["thinking"] = message.get("thinking","") + text; self._request_render()

    def _generation_started(self,event):
        message=self._active_message()
        if "prompt_tokens" not in event: return      # other backends report context use when the reply finishes
        if message is not None:
            message["prompt_tokens"]=event["prompt_tokens"]; message["dropped_messages"]=event["dropped_messages"]
            if event.get("context_length"): message["context_length"]=event["context_length"]
        self._note_context_window(event)
        if self.operation=="chat": self._update_context()

    def _finished(self,event):
        if self.operation=="load":                   # the only way a load finishes without `loaded` is that it was cancelled
            self.operation=None; self._loading_model=""; self._set_busy(False)
            self.statusBar().showMessage("Model load cancelled"); return
        if self.operation=="chat":
            event = self.flow.finished(event)          # an answer that asks for tools is not the end of the reply
            if event is None: return
        message=self._active_message()
        if message is None: return
        reason=event.get("reason"); message["status"]="cancelled" if reason=="cancelled" else "complete"
        tokens=event.get("generated_tokens",0); elapsed=event.get("elapsed_seconds",0)
        speed=event.get("tokens_per_second") or (tokens/elapsed if elapsed>0 and tokens>0 else None)
        message["metrics"]={"generated_tokens":tokens,"elapsed_seconds":elapsed,"reason":reason,"tokens_per_second":speed}
        for key in tool_session.START_TIMINGS:
            if key in event: message["metrics"][key] = event[key]
        if "last_generated_tokens" in event: message["metrics"]["last_generated_tokens"]=event["last_generated_tokens"]
        if message.get("thinking") and "thinking_seconds" not in message: message["thinking_seconds"]=round(time.monotonic()-self._think_started,1)
        if event.get("prompt_tokens") is not None and event.get("context_length"):
            message["prompt_tokens"]=event["prompt_tokens"]; message["context_length"]=event["context_length"]
            self._note_context_window(event)
            if self.operation=="chat": self._update_context()
        message["note"]=(f"{speed:,.1f} tok/s · " if speed else "")+f"{tokens:,} tokens · {elapsed:.1f}s" + (" · stopped" if reason=="cancelled" else (" · response limit reached" if message.get("token_limit") else " · context window full") if reason=="length" else "")
        message.pop("audio_pending", None)
        if message.get("speech_mode")=="speak":                 # a speech-only model: there are no tokens to count, only audio
            audio=message.get("audio")
            message["note"]=(f"{audio['seconds']:.1f}s of audio · generated in {event.get('speech_seconds',0):.1f}s" if audio else "") + (" · stopped" if reason=="cancelled" else "")
            message["note"]=message["note"].lstrip(" ·")
        elif message.get("audio"): message["note"]+=f" · {message['audio']['seconds']:.1f}s of audio"
        if message.get("pictures_left_out"):
            n=message["pictures_left_out"]; message["note"]+=f" · {n} picture{'s' if n!=1 else ''} left out (this model can\u2019t read pictures)"
        speech_error=event.get("speech_error") or message.get("speech_error")
        if speech_error: message["speech_error"]=speech_error; message["note"]+=f" · could not speak this reply: {speech_error}"
        self._render_active()
        away = self.reply_chat if self.operation=="chat" and not self._viewing_reply() else None      # the reply was for a chat that is not the open one
        if self.operation=="chat":
            self._save_chats(self.reply_chat)
            if self._filter_active: self._apply_chat_filter()
        elif self.compare_index==0 and not self.compare_cancelled and reason!="cancelled":
            self.compare_index=1; self.comparison["responses"][1]["status"]="generating"
            QTimer.singleShot(0,self._compare_next); return
        elif self.operation=="compare":
            self._save_comparison()
        self.operation=None; self._set_busy(False)
        unseen = message.get("files_unseen") if message is not None else None
        if unseen:
            names = ", ".join(unseen[:3]) + ("\u2026" if len(unseen) > 3 else "")
            self.statusBar().showMessage(f"The model did not see {names}. Turn on Read files in Tools so it can open attached files")
        else: self.statusBar().showMessage("Response stopped" if reason=="cancelled" else "Ready")
        if away is not None: self.statusBar().showMessage(f"{'Stopped replying' if reason=='cancelled' else 'Finished replying'} in \u201c{away.get('title') or 'Conversation'}\u201d")

    def _failed(self,error):
        self.flow.end()
        message=self._active_message()
        if message is not None:
            message.pop("audio_pending", None); message.update(status="failed",note=error); self._render_active()
            if self.operation=="chat": self._save_chats(self.reply_chat)
            else: self._save_comparison()
        self.operation=None; self._loading_model=""; self._set_busy(False); self._engine_error=True; self._update_status(); self.statusBar().showMessage(error)

    def _stop(self):
        self.compare_cancelled=True
        if self.flow.waiting: self.flow.abort()            # nothing is generating: the reply is waiting on a popup
        else: self.engine.cancel()

    def _save_comparison(self):
        self.export_compare.setEnabled(True)
        try: atomic_json(self.chat_dir/"comparisons"/(self.comparison["id"]+".json"),self.comparison)
        except OSError as error: self.statusBar().showMessage(f"Could not save comparison: {error}")

    def _export_compare(self):
        if not self.comparison: return
        path,_=QFileDialog.getSaveFileName(self,"Export comparison","trance-comparison.json","JSON (*.json)")
        if path:
            try: atomic_json(Path(path),self.comparison)
            except OSError as error: self.statusBar().showMessage(str(error))

    def _start_training(self):
        if self.engine.busy: self.train_message.setText("Stop generation before starting training."); return
        try:
            config=validate_config(json.loads(self.config_editor.toPlainText()))
            def launch():
                self._set_busy(False)
                try:
                    self._attach_training(launch_training(config))
                    self.train_message.setText("Training continues if you close this window. Stop & save checkpoint ends the run safely.")
                except (ValueError, OSError, RuntimeError) as error:
                    self.train_message.setText(str(error))
            self._set_busy(True)
            self.engine.release(after=launch)
        except (ValueError,OSError,RuntimeError) as error: self.train_message.setText(str(error))

    def _attach_training(self,directory):
        self.training_dir = directory
        self.tail = EventTail(directory)
        self.training_base_step = 0
        if "chart" in vars(self):
            self.chart.clear()
            self.train_log.clear()
            self.progress.setValue(0)
        self._poll_training()
        self._refresh_runs()

    def _poll_training(self):
        if self._closing: return
        if not self.training_dir:
            directory=latest_run()
            if directory: self._attach_training(directory)
            return
        try:
            status=read_json(self.training_dir/"status.json",{})
            active=run_alive(status)
            if active != self.training_active:
                self.training_active=active; self._set_busy(self.engine.busy or self.flow.waiting)
                if not active: self.refresh_models()
                self._refresh_runs()
            if "chart" in vars(self):
                self._render_training(status, active)
            self._update_status()
        except (ValueError, OSError, KeyError) as error:
            if "train_message" in vars(self): self.train_message.setText(str(error))
            else: self.statusBar().showMessage(str(error))

    # ---- downloads ---------------------------------------------------------------------------------------------------

    def _save_downloads(self):
        self.preferences["downloads"] = self.downloads_page.records(); self._save_preferences()

    def _resume_download(self, record):
        if not self.find_models_page.resume_download(record): self.statusBar().showMessage("That download cannot be resumed from here. Open Find models to start it again.")

    def _cancel_download(self, record_id):
        if record_id.startswith("runtime:"): self.runtimes.cancel_install()
        else: self.find_models_page.cancel_download(record_id)

    def _downloads_running(self) -> bool:
        return ("find_models_page" in vars(self) and self.find_models_page.downloading()) or self.runtimes.installing

    def _training_running(self) -> bool:
        return any(run_alive(read_json(path, {})) for path in (storage.TRAINING / "runs").glob("*/status.json"))

    def _update_blocker(self) -> str:
        """Why the app cannot close to install an update right now, or an empty string."""
        if self._downloads_running(): return "Wait for the downloads to finish, or cancel them, before updating."
        if self.operation: return "Wait for the current reply, comparison or model load to finish before updating."
        if self._training_running(): return "A training run is in progress. Wait for it to finish, or stop it, before updating."
        return self.updater.restart_problem()

    def _restart_to_update(self):
        """Restart to update: close the app, and as it quits hand the downloaded update to the helper that installs it and starts the app again."""
        card = self.settings_page.update_card
        reason = self._update_blocker()
        if reason: card.show_notice(reason); return
        app = QApplication.instance()
        def finish():
            try: self.updater.apply(sys.argv[1:])
            except Exception as error: print(f"Update was not started: {error}", file=sys.stderr)
        app.aboutToQuit.connect(finish)
        self.close()
        if self.isVisible():                                      # closing was cancelled, so nothing is replaced under a running app
            app.aboutToQuit.disconnect(finish); card.show_notice("The update was not started because the app was not closed.")

    def _runtime_progress(self, done, total, *_text):
        if self._runtime_record is not None: self.downloads_page.progress(self._runtime_record["id"], done, total, 0.0)

    def _runtimes_changed_for_downloads(self):
        """Keep a Downloads record for the llama.cpp runtime being installed: one is added when the install starts and
        settled when it ends (installed if its folder is there, otherwise failed or cancelled)."""
        if self.runtimes.installing and self._runtime_record is None:
            flavor_id = self.runtimes.installing_flavor
            flavor = next((f for f in self.runtimes.flavors if f.id == flavor_id), None)
            self._runtime_record = {"id": f"runtime:{flavor_id}", "kind": "runtime", "title": "llama.cpp runtime", "detail": flavor.label if flavor else flavor_id,
                                    "state": "downloading", "done": 0, "total": 0, "message": "", "flavor": flavor_id}
            self.downloads_page.upsert(self._runtime_record)
        elif not self.runtimes.installing and self._runtime_record is not None:
            record, self._runtime_record = self._runtime_record, None
            installed = bool(self.runtimes.last_install_key)
            self.downloads_page.upsert({**record, "state": "done" if installed else "failed", "message": "" if installed else "Cancelled."})

    def _runtime_failed(self, message):
        """install_failed arrives just after the install has ended, with the reason (empty when it was cancelled)."""
        if message: self.downloads_page.update_message(self._last_runtime_id(), message)

    def _last_runtime_id(self) -> str:
        return next((r["id"] for r in self.downloads_page.records() if r["kind"] == "runtime"), "")

    def closeEvent(self,event):
        if self.home_overlay:
            if self.home_overlay.form.isVisible():
                self.home_overlay.form.reject()
            event.accept()
            return
        if not self._close_confirmed and self._downloads_running():
            event.ignore(); self.close_prompt.ask(self.downloads_page.active()); return    # closing would stop them: ask first
        self._closing=True
        self.timer.stop()
        self.jobs.close()
        self.search_index.close()
        self.updater.shutdown()
        if "downloads_page" in vars(self):
            self.downloads_page.pause_active("Stopped when the app closed. Resume continues from where it left off.")
        self._close_confirmed = False
        self.flow.end()
        if self.operation:
            message=self._active_message()
            if message is not None: message.update(status="cancelled",note="Stopped when the application closed")
            if self.operation=="compare": self._save_comparison()
            if self.operation=="chat": self._save_chats(self.reply_chat)
        if "find_models_page" in vars(self): self.find_models_page.shutdown()
        self.engine.close(); self.runtimes.close(); self._save_chats()
        self._save_preferences()
        event.accept()


def main(*, home_override=False, setup_error=None):
    parser=argparse.ArgumentParser(description="Trance LLM desktop GUI")
    parser.add_argument("--screenshot",type=Path,help="Render the app to a PNG and exit; no model computation")
    parser.add_argument("--page",choices=("chat","compare","training","configs","docs","settings","runtimes","models","find","downloads"),default="chat")
    args=parser.parse_args()
    app=QApplication.instance() or QApplication([]); app.setApplicationName(APP_NAME); app.setStyle("Fusion"); app.setStyleSheet(STYLE)
    window = None
    if setup_error is not None:
        window = MainWindow(setup_error=setup_error)
        chosen = window.choose_home()
        if not chosen: return 0
        storage.set_home(chosen)
    lock=None
    if not args.screenshot:
        storage.STATE.mkdir(parents=True,exist_ok=True)
        lock=QLockFile(str(storage.STATE/"studio.lock")); lock.setStaleLockTime(0)
        if not lock.tryLock(0):
            QMessageBox.information(None,APP_NAME,f"{APP_NAME} is already open. Use the existing window.")
            return 0
    # Layout captures never overwrite live conversation history or preferences.
    capture_state=tempfile.TemporaryDirectory(prefix="trance-layout-") if args.screenshot else None
    if window:
        window._initialize()
    else:
        window=MainWindow(state_dir=Path(capture_state.name) if capture_state else None)
    if home_override: window.settings_page.storage_card.set_override()
    window.show(); window._show_page(("chat","compare","training","configs","docs","settings","runtimes","models","find","downloads").index(args.page))
    if args.screenshot:
        def capture():
            args.screenshot.parent.mkdir(parents=True,exist_ok=True)
            window.grab().save(str(args.screenshot)); window.close(); app.quit()
        QTimer.singleShot(350,capture)
    result=app.exec()
    if lock: lock.unlock()
    if capture_state: capture_state.cleanup()
    return result
