"""Trance LLM: chat, comparison and training around the native CUDA engine."""
from __future__ import annotations

import argparse
from datetime import datetime
import copy
import json
import math
import os
import sys
import random
import re
from pathlib import Path
import time
import uuid
import tempfile

from PySide6.QtCore import Qt, QTimer, QLockFile, QPoint, QEventLoop
from PySide6.QtGui import QFont, QDesktopServices, QGuiApplication, QIcon, QImage, QKeySequence, QShortcut, QTextCursor
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QFrame,
    QLabel, QPushButton, QComboBox, QListWidgetItem, QStackedWidget, QDoubleSpinBox,
    QSpinBox, QScrollArea, QFileDialog, QPlainTextEdit, QProgressBar, QSplitter, QMessageBox,
    QMenu, QLineEdit, QListWidget, QGridLayout, QSizePolicy, QLayout)

import base64
import shutil

from . import agent_tools, capabilities, chat_order, documents, media, shared_context, tool_session
from .chat_store import ChatStore
from .home_ui import HomeOverlay
from .home import partial_downloads, relocate_preferences
from .attachments import MAX_PICTURES, load_picture
from . import memory_use
from .audio import AudioPlayback
from .backends.llama_server import NO_RUNTIME
from .backends.router import BackendRouter, backend_kind
from .gguf import (GENERIC_SAMPLING, default_context, default_model_folders, discover_gguf, model_sampling_defaults, read_chat_template, read_gguf_info,
                   supports_thinking, thinking_can_turn_off, thinking_levels)
from .library import delete_files, deletion_plan, format_size, record as library_record
from .runtime import FROZEN
from .edit_prompt import EditPrompt
from .rename_prompt import RenamePrompt
from .close_prompt import ClosePrompt
from .delete_prompt import DeletePrompt
from .downloads import DownloadsPage
from .export import chat_markdown
from .runtime_prompt import RuntimePrompt
from .runtimes import RuntimeManager, discover as discover_release
from . import APP_NAME, hardware
from . import storage
from .storage import atomic_json, atomic_text, read_json, new_chat, completed_context, prompt_messages, discover_models, file_entries, model_info, validate_config
from .training import EventTail, latest_run, launch_training, stop_training, run_alive, recent_runs
from .update_controller import UpdateController
from .approval_prompt import ApprovalPrompt
from .tool_flow import ToolFlow
from .ticks import MessageTicks
from .tool_panel import ToolSwitches
from .workspace import (PICTURE_SUFFIXES, Workspace, WorkspaceError, create_workspace, delete_workspace, export_workspaces, folder_for,
                        folder_problem, list_workspaces, measure, own_folder, rename_folder)
from .workspace_prompt import ChatDeletePrompt, WorkspacePrompt
from .widgets import (AttachmentStrip, CollapsibleSection, DEPTH_ROLE, IMAGE_EXTENSIONS, KIND_ROLE, LineIconButton, OPEN_ROLE, sidebar_icon, rounded_thumbnail, Composer, Transcript, LossChart, ConversationList, DropdownButton, NoWheelComboBox, NoWheelDoubleSpinBox, NoWheelSpinBox, PageStack, PaneToggle,
                      LinkedSlider, ReflowRow, REPLYING_ROLE, SendStopButton, SettingRow, ShrinkableLabel, SidePanel, ThinkButton, dot_icon, round_popup, style_combo_popup, STYLE)
from .model_picker import ModelPicker
from . import theme
from .config_builder import ConfigBuilder, parameter_count
from .find_models import FindModelsPage
from .models_pages import MyModelsPage
from .settings import RuntimesPage, SettingsPage
from .documentation import Documentation
from .theme import COLORS as C


def fit_combo(combo):
    """Let a drop-down in a stretching row get narrower than its longest entry (long names are cut with an ellipsis)."""
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(4)


def label(text, name=None):
    widget = QLabel(text)
    if name: widget.setObjectName(name)
    return widget


SIDEBAR_WIDTH, GENERATION_WIDTH = 230, 280           # the two side panels
# Side panels the person can hide: side -> the saved preference that says it is hidden. The sidebar can be hidden on any
# screen; the generation panel only exists on Chat and Compare, and its button is on Chat.
PANES = {"left": "hide_sidebar", "right": "hide_generation"}
GENERATION_PAGES = (0, 1)                             # the screens that use the generation settings: Chat and Compare
GREETINGS = ("Welcome", "What\u2019s up next?", "What are we making today?", "Ready when you are", "What\u2019s on your mind?",
             "Let\u2019s get started", "What shall we explore?", "Good to see you")
SUGGESTIONS = ("Write a fantasy story", "Explain how black holes work", "Make me an email template", "Plan a trip to Rome",
               "Teach me a card trick", "Brainstorm names for a caf\u00e9", "Give me a beginner workout", "Explain recursion simply",
               "Write a poem about the sea", "Summarize the plot of Hamlet", "Help me learn some Spanish", "Suggest a quick dinner",
               "Draft a polite apology", "Tell me a fun space fact", "Describe a futuristic city", "Explain how vaccines work")


def human_size(size):
    if size >= 1e9: return f"{size/1e9:.1f} GB"
    if size >= 1e7: return f"{size/1e6:.0f} MB"
    if size >= 1e6: return f"{size/1e6:.1f} MB"
    return f"{max(1, round(size/1e3))} KB"


def model_label(info):
    if info.get("kind") == "gguf":
        quant = f" {info['quantization']}" if info.get("quantization") else ""
        return f"{info['title']}  \u00b7  GGUF{quant}  \u00b7  {human_size(info['size_bytes'])}"
    return f"{friendly(info['path'])}  \u00b7  {info['parameters']/1e6:.1f}M"


def button(text, callback, primary=False):
    widget = QPushButton(text)
    if primary: widget.setObjectName("primary")
    widget.clicked.connect(callback)
    return widget


def segmented_bar(names, select):
    bar = QFrame(); bar.setObjectName("segBar")
    layout = QHBoxLayout(bar); layout.setContentsMargins(3,3,3,3); layout.setSpacing(2)
    tabs = []
    for i, name in enumerate(names):
        tab = button(name, lambda checked=False, index=i: select(index))
        tab.setObjectName("seg"); tab.setCheckable(True); tab.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(tab, 1); tabs.append(tab)
    return bar, tabs


def friendly(path):
    name = Path(path).stem
    for suffix in ("_21m", "_30m"):
        if name.endswith(suffix): name = name[:-len(suffix)]
    return name.replace("trance", "Trance ", 1)


def duration(seconds):
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600); mins, secs = divmod(rem, 60)
    return f"{hours}h {mins:02d}m" if hours else f"{mins}m {secs:02d}s"


class MainWindow(QMainWindow):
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
        self.chat_store = ChatStore(self.chat_dir)
        self.chats, self.folders = self.chat_store.load()
        self._unsaved = set()
        self.preferences = self._read_state(self.state_dir / "settings.json", {})
        if not isinstance(self.preferences, dict): self.preferences = {}
        relocate_preferences(self.preferences, storage.ROOT)
        self._theme_name = self.preferences.get("theme") if self.preferences.get("theme") in theme.THEMES else theme.DEFAULT_PALETTE
        self._apply_stylesheet(self._theme_name)
        QGuiApplication.styleHints().colorSchemeChanged.connect(self._system_scheme_changed)
        for chat in self.chats:
            for message in chat.get("messages", []):
                if message.get("status") == "generating":
                    self._unsaved.add(chat["id"])
                    message.update(status="cancelled", note="Interrupted when the application closed")
                    for record in message.get("tools") or []:
                        if record.get("status") == "pending": record["status"] = "cancelled"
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
        else:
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
        if self.preferences.get("default_model"): QTimer.singleShot(0, self._load_default_model)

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
        self.new_folder_button = button("New folder", lambda: self._ask_new_folder())
        self.new_folder_button.setIcon(sidebar_icon("new_folder"))
        self.new_folder_button.setProperty("compact", True)
        self.chat_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.chat_list.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.chat_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.chat_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.chat_list.customContextMenuRequested.connect(self._chat_context_menu)
        self.chat_empty = label("No saved chats yet", "muted"); self.chat_empty.setWordWrap(True); self.chat_empty.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        chat_box.addWidget(self.new_chat_button); chat_box.addWidget(self.temporary_chat_button); chat_box.addSpacing(4)
        chat_box.addWidget(self.chat_search); chat_box.addWidget(self.new_folder_button)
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

    def _build_pages(self):
        self._build_compare(); self._build_training()
        self.config_builder=ConfigBuilder(root=storage.ROOT);self.pages.addWidget(self.config_builder)
        self.config_builder.saved.connect(lambda path:self._use_saved_config(path,show=False))
        self.config_builder.open_training.connect(self._use_saved_config)
        self.documentation=Documentation();self.pages.addWidget(self.documentation)
        self.settings_page = SettingsPage(self._theme_name); self.pages.addWidget(self.settings_page)
        storage_card = self.settings_page.storage_card
        storage_card.set_search_paths(self.preferences.get("model_folders", []))
        storage_card.paths_changed.connect(self._set_model_folders)
        storage_card.maintenance_requested.connect(self._storage_maintenance)
        self.settings_page.theme_selected.connect(self._set_theme)
        self.settings_page.default_model_requested.connect(self._choose_default_model)
        attachments_card = self.settings_page.attachments_card
        attachments_card.inline.setChecked(self.preferences.get("inline_documents", True) is not False)
        attachments_card.inline_toggled.connect(self._inline_documents_toggled)
        self.settings_page.workspaces_card.manage_requested.connect(self._manage_workspaces)
        self.updater = UpdateController(self.state_dir, self)               # looks for updates only when Check for updates is pressed
        self.settings_page.update_card.bind(self.updater)
        self.settings_page.update_card.restart_requested.connect(self._restart_to_update)
        self.runtimes_page = RuntimesPage(self.runtimes, self.engine.trance.binary, engine_bundled=FROZEN); self.pages.addWidget(self.runtimes_page)
        self.engine.trance.ready.connect(self.runtimes_page.engine_card.set_gpu)
        self.my_models_page = MyModelsPage(); self.pages.addWidget(self.my_models_page)                       # page 7
        self.my_models_page.load_requested.connect(self._load_model)
        self.my_models_page.add_requested.connect(lambda: self._browse_model(load=False))
        self.my_models_page.refresh_requested.connect(self.refresh_models)
        self.my_models_page.find_requested.connect(lambda: self._show_page(8))
        self.my_models_page.delete_requested.connect(self._ask_delete_model)
        self.my_models_page.remove_requested.connect(self._remove_model)
        self.find_models_page = FindModelsPage(self.download_folder); self.pages.addWidget(self.find_models_page)  # page 8
        self.find_models_page.downloaded.connect(self._models_downloaded)
        self.find_models_page.load_requested.connect(self._load_model)
        self.find_models_page.folder_changed.connect(self._set_download_folder)
        self.downloads_page = DownloadsPage(); self.pages.addWidget(self.downloads_page)   # page 9
        self.downloads_page.set_records(self.preferences.get("downloads"))
        self.find_models_page.download_changed.connect(self.downloads_page.upsert)
        self.find_models_page.download_progress.connect(self.downloads_page.progress)
        self.find_models_page.downloads_requested.connect(lambda: self._show_page(9))
        self.downloads_page.resume_requested.connect(self._resume_download)
        self.downloads_page.cancel_requested.connect(self._cancel_download)
        self.downloads_page.load_requested.connect(self._load_model)
        self.downloads_page.find_requested.connect(lambda: self._show_page(8))
        self.downloads_page.runtimes_requested.connect(lambda: self._show_page(6))
        self.downloads_page.changed.connect(self._save_downloads)
        self._runtime_record = None                                   # the Downloads page record of the runtime being installed
        self._close_confirmed = False
        self._add_sidebar_toggles()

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

    def _gguf_info(self, path):
        key = str(Path(path).resolve())
        return key, next((m for m in self.models if m["path"] == key), None)

    def _chosen_context(self, key, native):
        saved = self._model_sampling.get(key, {}).get("context")
        if isinstance(saved, int) and saved > 0 and (not native or saved <= native): return saved
        return default_context(native, self._thinking_info(key)[0])

    def _prepare_gguf(self, path):
        """Tell the llama.cpp backend which context window to start this model with."""
        key, info = self._gguf_info(path)
        llama = getattr(self.engine, "llama", None)
        if llama is not None:
            llama.contexts[key] = self._chosen_context(key, (info or {}).get("context_length") or 0)
            llama.projectors[key] = (info or {}).get("projector", "")          # the file that lets the model see pictures or speak, if one sits beside it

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
            need = lambda window: memory_use.rounded(memory_use.estimate(info, window))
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

    # ---- workspaces: which folder each chat works in ---------------------------------------------------------------
    def _protected_folders(self) -> list[Path]:
        """What may never be handed to a model as a workspace: the app's settings, home and program folders."""
        return [self.state_dir, storage.ROOT, Path(__file__).resolve().parents[1]]

    def _workspace_of(self, chat) -> Workspace:
        """The chat's workspace. Raises WorkspaceError when a folder chosen elsewhere cannot (or may no longer) be used."""
        external = chat.get("workspace_path")
        if external:
            problem = folder_problem(str(external), self._protected_folders())
            if problem: raise WorkspaceError(problem)
            return Workspace.at(str(external))
        return Workspace(self.workspace_dir, folder_for(chat))

    def _workspace_name(self, chat) -> tuple[str, str]:
        """(what to call the chat's workspace, where it is)."""
        external = chat.get("workspace_path")
        if external: return str(external), str(external)
        folder = folder_for(chat)
        return f"Workspace/{folder}", str(self.workspace_dir / folder)

    def refresh_workspace_label(self):
        chat = self.current_chat
        if chat and (chat.get("workspace") or chat.get("workspace_path")):
            name, path = self._workspace_name(chat)
            self.agent_tools.set_folder(name.removeprefix("Workspace/"), path)        # the caption above it already says so
        else: self.agent_tools.set_folder("")

    def _open_folder(self, folder: Path):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _open_workspace(self, chat=None):
        chat = chat or self.current_chat
        if not chat: return
        try:
            workspace = self._workspace_of(chat)
            if not workspace.external: workspace.root.mkdir(parents=True, exist_ok=True)
        except (WorkspaceError, OSError) as error:
            self.statusBar().showMessage(f"Could not open the folder: {error}"); return
        self._open_folder(workspace.root)
        self.refresh_workspace_label()

    def _workspace_users(self, folder: str, excluding=None) -> list[dict]:
        """The chats, other than ``excluding``, that work in Workspace/``folder``."""
        chats, _keep = self._media_in_use()
        # Ignoring case, as Windows and macOS do: "Proj" and "proj" are one folder there, and nothing shared may be deleted.
        return [c for c in chats if c is not excluding and str(c.get("workspace") or "").casefold() == folder.casefold() and not c.get("workspace_path")]

    def _folder_details(self, files: int, size: int) -> str:
        return f"{files:,} file{'s' if files != 1 else ''}, {format_size(size)}" if files else "empty"

    def _workspace_rows(self, chat=None) -> list[dict]:
        current = chat.get("workspace") if chat and not chat.get("workspace_path") else None
        rows = []
        for found in list_workspaces(self.workspace_dir):
            titles = [c.get("title") or "Conversation" for c in self._workspace_users(found["name"])]
            used = ""
            if titles: used = f" \u00b7 used by \u201c{titles[0]}\u201d" + (f" and {len(titles) - 1} more" if len(titles) > 1 else "")
            else: used = " \u00b7 no chat uses it"
            rows.append({"name": found["name"], "title": found["name"], "detail": self._folder_details(found["files"], found["bytes"]) + used,
                         "used": bool(titles), "current": found["name"] == current})
        if chat is not None:
            if chat.get("workspace_path"):
                rows.insert(0, {"name": "/", "title": str(chat["workspace_path"]), "detail": "a folder on your computer", "used": True, "current": True})
            if not any(own_folder(chat, row["name"]) for row in rows):
                rows.insert(1 if chat.get("workspace_path") else 0,
                            {"name": "", "title": "This chat\u2019s own folder", "detail": "made when it is first needed", "used": False,
                             "current": not chat.get("workspace_path") and not chat.get("workspace_chosen")})
        return rows

    def _workspace_locked(self, chat) -> bool:
        """A folder is not swapped under a reply that is being written."""
        if chat is not None and chat is self.reply_chat and (self.engine.busy or self._busy):
            self.statusBar().showMessage("Wait for the reply to finish before changing its workspace"); return True
        return False

    def _choose_workspace(self):
        chat = self.current_chat
        if not chat or self._workspace_locked(chat): return
        self.workspace_prompt.ask(chat["id"], chat.get("title") or "Conversation", self._workspace_rows(chat))

    def _set_workspace(self, chat, *, name: str = "", path: str = ""):
        """Point a chat at another folder: ``path`` elsewhere, ``name`` inside Workspace, or neither for its own."""
        previous = {key: chat[key] for key in ("workspace", "workspace_chosen", "workspace_path") if key in chat}
        for key in previous: chat.pop(key)
        if path: chat["workspace_path"] = path
        elif name:
            chat["workspace"] = name
            if not own_folder(chat, name): chat["workspace_chosen"] = True
        if any(c is chat for c in self.chats) and not self._save_chats(chat):
            for key in ("workspace", "workspace_chosen", "workspace_path"): chat.pop(key, None)
            chat.update(previous); return
        self.agent_tools.reset_approval(chat["id"])
        self.refresh_workspace_label()
        shown = self._workspace_name(chat)[0] if path or name else "its own folder"
        self.statusBar().showMessage(f"This chat now works in {shown}. File changes will ask for approval")

    def _workspace_picked(self, chat_id, name):
        chat = self._chat_by_id(chat_id)
        if chat is None or self._workspace_locked(chat): return
        rows = {row["name"] for row in self._workspace_rows(chat) if row["current"]}
        if name in rows: return                                   # already there ("/" stands for the chosen folder itself)
        if name and not (self.workspace_dir / name).is_dir():
            self.statusBar().showMessage("That folder is no longer there"); return
        self._set_workspace(chat, name=name)

    def _workspace_created(self, chat_id, wanted):
        chat = self._chat_by_id(chat_id)
        if chat is None or self._workspace_locked(chat): return
        try: name = create_workspace(self.workspace_dir, wanted)
        except (WorkspaceError, OSError) as error: self.statusBar().showMessage(str(error)); return
        self._set_workspace(chat, name=name)

    def _workspace_folder_requested(self, chat_id):
        chat = self._chat_by_id(chat_id)
        if chat is None or self._workspace_locked(chat): return
        path = QFileDialog.getExistingDirectory(self, "Choose a folder for this chat to work in", str(chat.get("workspace_path") or Path.home()))
        if path: self._use_external_folder(chat, path)

    def _use_external_folder(self, chat, path):
        real = Path(path).resolve()
        if real.parent == self.workspace_dir.resolve():           # one of ours, picked through the file dialog
            self._set_workspace(chat, name=real.name); return
        problem = folder_problem(path, self._protected_folders())
        if problem: self.statusBar().showMessage(problem); return
        self._set_workspace(chat, path=str(real))

    def _workspace_open_requested(self, chat_id, name):
        if name and name != "/": self._open_folder(self.workspace_dir / name); return
        chat = self._chat_by_id(chat_id) if chat_id else None
        if chat: self._open_workspace(chat)
        else: self._open_folder(self.workspace_dir)

    # -- the folders as a whole (Settings)
    def _refresh_workspace_summary(self):
        found = list_workspaces(self.workspace_dir)
        files, size = sum(f["files"] for f in found), sum(f["bytes"] for f in found)
        self.settings_page.workspaces_card.set_summary(
            f"{len(found)} folder{'s' if len(found) != 1 else ''} holding {self._folder_details(files, size) if files else 'no files'}." if found else "")

    def _manage_workspaces(self):
        self.workspace_prompt.manage(self._workspace_rows())

    def _export_workspaces(self, names):
        if not names: return
        suggested = Path.home() / (f"{names[0]}.zip" if len(names) == 1 else "workspaces.zip")
        target, _ = QFileDialog.getSaveFileName(self, "Export workspaces", str(suggested), "Zip archive (*.zip)")
        if not target: return
        if not target.lower().endswith(".zip"): target += ".zip"
        try: count = export_workspaces(self.workspace_dir, names, Path(target))
        except WorkspaceError as error: self.statusBar().showMessage(str(error)); return
        self.statusBar().showMessage(f"Exported {count:,} file{'s' if count != 1 else ''} to {target}")

    def _delete_workspaces(self, names):
        replying = str(self.reply_chat.get("workspace") or "").casefold() if self.reply_chat is not None and (self.engine.busy or self._busy) else ""
        deleted, problem = 0, ""
        for name in names:
            if name.casefold() == replying: problem = f"{name} is in use by the reply being written."; continue
            try: delete_workspace(self.workspace_dir, name); deleted += 1
            except WorkspaceError as error: problem = str(error)
        self.statusBar().showMessage(problem or f"Deleted {deleted} workspace folder{'s' if deleted != 1 else ''}")
        self.workspace_prompt.manage(self._workspace_rows())
        self._refresh_workspace_summary()

    def _copy_workspace(self, source, target):
        """A branched or duplicated chat gets its own folder, holding a copy of the files as they are now. A chat that
        works in a folder the person picked keeps working there, and so does its copy."""
        for key in ("workspace", "workspace_chosen", "workspace_path"): target.pop(key, None)
        if source.get("workspace_path"): target["workspace_path"] = source["workspace_path"]; return
        if not source.get("workspace"): return
        name = folder_for(source)
        if source.get("workspace_chosen"): target.update(workspace=name, workspace_chosen=True); return
        try:
            old = Workspace(self.workspace_dir, name)
            if old.list_files()[0]:
                old.copy_to(Workspace(self.workspace_dir, folder_for(target)))
        except (WorkspaceError, OSError) as error:
            self.statusBar().showMessage(f"The new chat starts with an empty workspace: {error}")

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
        media.collect_garbage(self.chat_dir, chats, keep=keep)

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
        box.addWidget(label(title,"title")); self.pages.addWidget(page)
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
        _, box = self._page("Compare models")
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

    def _build_training(self):
        _, box = self._page("Train Trance")
        row = QHBoxLayout(); self.config_combo = NoWheelComboBox(); fit_combo(self.config_combo)
        for path in sorted((storage.ROOT/"Configs").glob("*.json")):
            self.config_combo.addItem(path.name,str(path))
        row.addWidget(self.config_combo,1); row.addWidget(button("Browse config…",self._browse_config)); row.addWidget(button("Reload",self._load_config)); box.addLayout(row)
        self.config_combo.currentIndexChanged.connect(self._load_config)
        split = QSplitter(); editor_panel = QWidget(); left = QVBoxLayout(editor_panel); left.setContentsMargins(0,0,8,0)
        left.addWidget(label("RUN SUMMARY", "eyebrow")); self._left_layout = left
        self.summary_tiles = {}
        grid = QGridLayout(); grid.setSpacing(8)
        for n, (key, caption) in enumerate((("params","Parameters"),("weights","FP32 weights"),("shape","Layers \u00d7 width"),("context","Token context"),("steps","Steps"),("lr","Learning rate"))):
            tile = QFrame(); tile.setObjectName("statTile"); tile_box = QVBoxLayout(tile); tile_box.setContentsMargins(12,10,12,10); tile_box.setSpacing(2)
            value = label("\u2013","statValue"); name = label(caption,"statLabel"); name.setWordWrap(True)
            tile_box.addWidget(value); tile_box.addWidget(name); grid.addWidget(tile, n // 2, n % 2); self.summary_tiles[key] = (value, name)
        left.addLayout(grid)
        self.config_hint = label("", "configHint"); self.config_hint.setWordWrap(True); left.addWidget(self.config_hint)
        self.config_output = label("", "muted"); self.config_output.setWordWrap(True); left.addWidget(self.config_output)
        self.json_toggle = button("Edit JSON \u25b8", self._toggle_json); self.json_toggle.setObjectName("link"); self.json_toggle.setCheckable(True)
        self.json_toggle.setCursor(Qt.CursorShape.PointingHandCursor); left.addWidget(self.json_toggle)
        self.config_editor = QPlainTextEdit(); self.config_editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap); self.config_editor.setFont(QFont("DejaVu Sans Mono",10)); self.config_editor.setVisible(False); left.addWidget(self.config_editor,1)
        self.json_note = label("Edits are saved as a run snapshot when training starts.","muted"); self.json_note.setVisible(False); left.addWidget(self.json_note)
        self._left_spacer = left.count(); left.addStretch(1); split.addWidget(editor_panel)
        metrics = QWidget(); right = QVBoxLayout(metrics); right.setContentsMargins(12,0,0,0)
        right.addWidget(label("TRAINING / VALIDATION LOSS", "eyebrow")); self.chart_legend = label(self._legend_html(), "muted")
        self.chart_legend.setTextFormat(Qt.TextFormat.RichText); right.addWidget(self.chart_legend)
        self.chart = LossChart(); right.addWidget(self.chart,1)
        self.progress = QProgressBar(); self.progress.setRange(0,1000); self.progress.setValue(0); right.addWidget(self.progress)
        self.train_metrics = label("No training run yet", "muted"); self.train_metrics.setWordWrap(True); right.addWidget(self.train_metrics)
        self.train_log = QPlainTextEdit(); self.train_log.setReadOnly(True); self.train_log.setMaximumBlockCount(500); self.train_log.setMaximumHeight(160); self.train_log.setPlaceholderText("Progress and checkpoint locations appear here."); right.addWidget(self.train_log)
        split.addWidget(metrics); split.setSizes([390,600]); box.addWidget(split,1)
        self.train_message = label("Training only starts when you click Start training.","muted"); self.train_message.setWordWrap(True); box.addWidget(self.train_message)
        self.resume_button = button("Resume checkpoint",self._resume_training); self.resume_button.setEnabled(False)
        self.train_stop = button("Stop && save checkpoint", self._stop_training); self.train_stop.setEnabled(False)
        self.train_start = button("Start training",self._start_training,True)
        box.addWidget(ReflowRow([button("Open run folder", self._open_run_folder), self.resume_button], [self.train_stop, self.train_start]))
        self.config_editor.textChanged.connect(self._validate_editor)
        self._load_config()

    SECTION_OF_PAGE = {0: 0, 2: 1, 3: 1, 1: 1, 4: 2, 5: 2, 6: 2, 7: 2, 8: 2, 9: 2}  # page index -> sidebar section

    def _open_section(self, section):
        self._show_page(self.section_last[section])

    def _show_page(self,index):
        self.pages.setCurrentIndex(index)
        self.panel_bar.setVisible(index == 0)
        self._select_panel(self._chat_panel if index == 0 else 0)
        self._apply_panes()
        section = self.SECTION_OF_PAGE[index]; self.section_last[section] = index
        for i, seg in enumerate(self.sections): seg.setChecked(i==section)
        self.section_stack.setCurrentIndex(section)
        if section == 1: self._refresh_runs()
        if self.pages.currentWidget() is getattr(self, "settings_page", None): self._refresh_workspace_summary()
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

    def _add_sidebar_toggles(self):
        """Give every page except Chat (which has its own button in its header) a sidebar button before its heading."""
        self.page_toggles = []
        for number in range(1, self.pages.count()):
            page = self.pages.widget(number)
            heading = page.findChild(QLabel, "title")
            owner = next((box for box in page.findChildren(QLayout) if heading is not None and box.indexOf(heading) >= 0), None)
            if owner is None: continue
            toggle = PaneToggle("left"); toggle.clicked.connect(lambda: self._toggle_pane("left"))
            if isinstance(owner, QHBoxLayout):                                    # the heading already shares a row with something
                owner.insertWidget(0, toggle, 0, Qt.AlignmentFlag.AlignVCenter)
            else:                                                                 # the heading has a row to itself: give it a new one
                place = owner.indexOf(heading); owner.removeWidget(heading)
                row = QHBoxLayout(); row.setSpacing(10); row.setContentsMargins(0,0,0,0)
                row.addWidget(toggle, 0, Qt.AlignmentFlag.AlignVCenter); row.addWidget(heading, 1)
                owner.insertLayout(place, row)
            self.page_toggles.append(toggle)
            if number in GENERATION_PAGES and number != 0:                        # Compare: the generation panel's button ends the heading row
                holder = next((box for box in page.findChildren(QLayout) if isinstance(box, QHBoxLayout) and box.indexOf(heading) >= 0), None)
                if holder is not None:
                    self.compare_settings_toggle = PaneToggle("right"); self.compare_settings_toggle.clicked.connect(lambda: self._toggle_pane("right"))
                    holder.addWidget(self.compare_settings_toggle, 0, Qt.AlignmentFlag.AlignVCenter); self.generation_toggles.append(self.compare_settings_toggle)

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
        existing = {m["path"]:m for m in self.models}
        existing.update({m["path"]:m for m in discover_models()})
        folders = [Path(folder) for folder in self.settings_page.storage_card.paths]
        discovered = discover_gguf(default_model_folders() + folders) if folders else discover_gguf()
        existing.update({m["path"]:m for m in discovered})
        for saved in self.preferences.get("gguf_paths", []):
            try: info = read_gguf_info(Path(saved))
            except (OSError, ValueError): continue
            found = existing.get(info["path"], {})
            kept = {k: found[k] for k in ("listed_path", "folder") if k in found}
            if "listed_path" in kept and not os.path.lexists(kept["listed_path"]): del kept["listed_path"]      # the link it was listed by is gone
            if "listed_path" not in kept and Path(saved) != Path(info["path"]): kept["listed_path"] = saved   # added through a link: the link is what is listed
            existing[info["path"]] = {**kept, **info}
        self.models = [m for m in existing.values() if Path(m["path"]).is_file()]
        for info in self.models:
            if info.get("kind") == "gguf":                     # the projector beside a model is what lets it see pictures or speak
                found = capabilities.find_projector(info.get("listed_path") or info["path"])
                info["projector"] = str(found) if found else ""
        for combo in (self.compare_a,self.compare_b):
            previous = combo.currentData(); combo.blockSignals(True); combo.clear(); combo.addItem("Choose a model…","")
            for info in self.models:
                combo.addItem(model_label(info),info["path"])
            index = combo.findData(previous)
            if index < 1 and combo is not self.compare_b and self.models: index = 1
            combo.setCurrentIndex(max(0,index)); combo.blockSignals(False)
            combo.view().setMinimumWidth(combo.view().sizeHintForColumn(0) + 84)   # the closed box is narrow; the list shows full names
        self._refresh_default_card()
        self._active_model_changed()

    @property
    def download_folder(self):
        """Where Find models saves downloads. Defaults to the Models folder in this home."""
        return Path(self.preferences.get("download_dir") or storage.ROOT / "Models")

    def _set_model_folders(self, paths):
        self.preferences["model_folders"] = paths
        self._save_preferences()
        self.models = [m for m in self.models if not m.get("folder") or m["path"] == self.active_model]
        self.refresh_models()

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

    def _set_download_folder(self, folder):
        self.preferences["download_dir"] = folder; self._save_preferences()
        self.refresh_models()

    def _refresh_library(self):
        """Rebuild the My models page from the models found (and mark the one that is loaded)."""
        records, saved = [], self.preferences.get("gguf_paths", [])
        for info in self.models:
            try:
                title = None if info.get("kind") == "gguf" else friendly(info["path"])
                entry = library_record(info, project_models=storage.ROOT / "Models", download_folder=self.download_folder, saved=saved, title=title)
                context = self._chosen_context(info["path"], info["context_length"]) if info.get("kind") == "gguf" else info["context_length"]
                memory = memory_use.short(info, context)
                entry["summary"] = [memory, *entry["summary"]]
                entry["facts"].append(("Memory when loaded", f"{memory[0].upper()}{memory[1:]}, with a {context:,} token context (an estimate)"))
                records.append(entry)
            except OSError: continue
        self.my_models_page.set_models(records, self.active_model)

    def _models_downloaded(self, paths):
        """A download finished: make sure it is found even if it went somewhere the app does not normally scan."""
        first = str(Path(paths[0]).resolve())
        scanned = [Path(f).resolve() for f in default_model_folders()]
        if not any(Path(first).is_relative_to(folder) for folder in scanned):
            saved = [p for p in self.preferences.get("gguf_paths", []) if p != first]
            self.preferences["gguf_paths"] = saved + [first]; self._save_preferences()
        self.refresh_models()

    @property
    def active_model(self):
        """Path of the model that is loaded right now, or "" when there is none."""
        return self.engine.loaded_model or ""

    def _model_entries(self, *, estimate=True):
        """The picker's rows. ``estimate`` adds the memory guess, which reads file sizes and asks about this computer's
        memory: it is left out while the picker is closed, since these are rebuilt every time a reply starts or ends."""
        entries = []
        missing = self.runtimes.resolve() is None                     # no llama.cpp runtime: GGUF rows say so
        for info in self.models:
            if info.get("kind") == "gguf":
                quant = f" {info['quantization']}" if info.get("quantization") else ""
                memory = f"  \u00b7  {memory_use.short(info, self._chosen_context(info['path'], info['context_length']))}" if estimate else ""
                details = f"GGUF{quant}  \u00b7  {human_size(info['size_bytes'])}{memory}  \u00b7  {info['context_length']:,} token context"
                words = capabilities.describe(self._abilities_of(info))
                if words: details += "  \u00b7  " + ", ".join(words)
                entries.append({"path":info["path"],"title":info["title"],"details":details,"needs_runtime":missing})
            else:
                memory = f"  \u00b7  {memory_use.short(info)}" if estimate else ""
                details = f"Trance  \u00b7  {info['parameters']/1e6:.1f}M parameters{memory}  \u00b7  {info['context_length']:,} token context"
                entries.append({"path":info["path"],"title":friendly(info["path"]),"details":details})
        return entries

    def _refresh_model_ui(self, *, opening=False):
        """Bring the model button and the picker's list in line with what is loaded or loading."""
        loaded, loading = self.active_model, self._loading_model
        if loading: self.model_button.set_label(f"Loading {self._model_name(loading)}\u2026")
        elif loaded: self.model_button.set_label(self._model_name(loaded))
        else: self.model_button.set_label("Select a model", placeholder=True)
        self.model_picker.set_models(self._model_entries(estimate=opening or self.model_picker.isVisible()), loaded, can_eject=self._can_eject(), loading=bool(loading))
        self._update_welcome()

    def _can_eject(self):
        return bool(self.engine.loaded_model) and not (self._busy or self.engine.busy) and not self.training_active

    def _open_model_picker(self):
        if (self._busy and not self._loading_model) or self.training_active: return      # while a model loads the picker opens to offer Cancel
        self._refresh_model_ui(opening=True)
        self.model_picker.open()

    def _picker_closed(self):
        if self.pages.currentIndex() == 0: self.composer.setFocus()

    def _load_model(self, path, *, offer_runtime=True, reload=False):
        """Load a model now, unloading the one in memory. Returns False when nothing was started.

        A GGUF model with no llama.cpp runtime installed opens the install popup (unless `offer_runtime` is False, as
        for the launch default, which must not greet the person with a dialog)."""
        if not path or self.engine.busy or self.flow.waiting or self.training_active: return False
        if str(Path(path).resolve()) == self.engine.loaded_model and not reload: return True      # already loaded
        if backend_kind(path) == "gguf" and self.runtimes.resolve() is None:
            self.statusBar().showMessage(NO_RUNTIME)
            if offer_runtime: self._offer_runtime(path)
            return False
        if backend_kind(path) == "gguf": self._prepare_gguf(path)
        self._loading_model, self.operation, self._engine_error = path, "load", False
        self._set_busy(True)
        try: self.engine.load(path, force=True) if reload else self.engine.load(path)
        except RuntimeError as error:
            self._loading_model, self.operation = "", None
            self._set_busy(False); self.statusBar().showMessage(str(error)); return False
        return True

    def _offer_runtime(self, path):
        """Tell the person a runtime is needed and offer the recommended one, remembering which model to load afterwards."""
        if self._closing: return
        self._runtime_model = path
        name = self._model_name(path)
        flavor = next((f for f in self.runtimes.flavors if f.id == self.runtimes.recommended()), None)
        if flavor is None and self.runtimes.flavors: flavor = self.runtimes.flavors[0]
        self.runtime_prompt.offer(name, flavor=flavor.label if flavor else "", size_mb=flavor.approx_mb if flavor else 0)
        if self.runtimes.installing: self.runtime_prompt.set_installing()      # already downloading (started in Settings): just wait for it
        self.runtime_prompt.open()

    def _install_runtime_for_model(self):
        self.runtime_prompt.set_installing()
        self.runtimes.start_install(self.runtimes.recommended())

    def _close_anyway(self):
        self._close_confirmed = True; self.close()

    def _runtimes_changed(self):
        self._refresh_model_ui()                                                # the "Needs runtime" tags follow what is installed
        prompt = self.runtime_prompt
        if prompt.installing and not self.runtimes.installing and self.runtimes.resolve() is not None:
            path = self._runtime_model
            prompt.finish()                                                     # installed: close, then load what was picked
            if path: self._load_model(path)

    def _load_default_model(self):
        path = self.preferences.get("default_model","")
        if not path or self.engine.loaded_model or self.engine.busy or self.training_active: return
        if not any(m["path"] == path for m in self.models):
            self.statusBar().showMessage(f"Default model not found: {Path(path).name}"); return
        self._load_model(path, offer_runtime=False)

    def _refresh_default_card(self):
        self.settings_page.set_models([(m["path"],model_label(m)) for m in self.models], self.preferences.get("default_model",""))

    def _choose_default_model(self):
        """Settings asked to choose the launch default: show the model picker in its "choose a default" form."""
        self._refresh_model_ui(opening=True)
        self.model_picker.open(mode="default", default=self.preferences.get("default_model",""))

    def _set_default_model(self, path):
        self.preferences["default_model"] = path
        self._save_preferences()
        self._refresh_default_card()
        self.statusBar().showMessage(f"Default model: {self._model_name(path)}" if path else "No default model: the app will start with nothing loaded")

    def _browse_model(self, load=True, make_default=False):
        path, _ = QFileDialog.getOpenFileName(self,"Choose a model",str(storage.ROOT/"Models"),"Models (*.bin *.gguf);;Trance models (*.bin);;GGUF models (*.gguf)")
        if not path: return
        try:
            if backend_kind(path) == "gguf":
                info = read_gguf_info(Path(path))
                self._forget_added(info["path"], keep_default=True)       # adding it again must not change which model starts up
                self.preferences["gguf_paths"] = self.preferences.get("gguf_paths", []) + [str(Path(path).absolute())]   # as picked: a link stays a link
                self._save_preferences()
            else: info = model_info(Path(path))
            self.models.append(info); self.refresh_models()
            if make_default: self._set_default_model(info["path"])      # choosing a file while picking the launch default makes it the default
            if load: self._load_model(info["path"])         # choosing a file in the picker loads it, like choosing from the list
        except (OSError,ValueError) as error: self.statusBar().showMessage(str(error))

    def _forget_added(self, path, listed=None, *, keep_default=False):
        """Drop a model from the list of files the person added (by whichever spelling was saved), and from being the default.
        `listed` is the link the model was added by, which no longer resolves to `path` once the link itself has been deleted."""
        def same(saved):
            if listed and saved == listed: return True
            try: return str(Path(saved).resolve()) == path
            except OSError: return saved == path
        self.preferences["gguf_paths"] = [p for p in self.preferences.get("gguf_paths", []) if not same(p)]
        if not keep_default and self.preferences.get("default_model") == path: self.preferences["default_model"] = ""

    def _remove_model(self, path):
        """Take an added model off the list. The file is not touched."""
        info = next((m for m in self.models if m["path"] == path), None)
        if info is None: return
        if path == self.active_model: self.statusBar().showMessage("Eject this model before removing it from the list"); return
        if self._loading_model and str(Path(self._loading_model).resolve()) == path:
            self.statusBar().showMessage("Wait for this model to finish loading, or cancel it, before removing it from the list"); return
        self._forget_added(path, info.get("listed_path")); self._save_preferences()
        self.models.remove(info); self.refresh_models()
        self.statusBar().showMessage(f"Removed {self._model_name(path)} from the list. The file was not touched.")

    def _delete_blocked(self, info, plan):
        """Why this model cannot be deleted right now, or "" when it can."""
        path = info["path"]
        if path == self.active_model: return "Eject this model before deleting it"
        if self._loading_model and str(Path(self._loading_model).resolve()) == path: return "Wait for this model to finish loading, or cancel it, before deleting it"
        if self.operation == "compare": return "Wait for the comparison to finish before deleting a model"
        if self.training_active and info.get("kind") != "gguf": return "Stop training before deleting a Trance model"
        if self.find_models_page.is_downloading_into(plan["files"]): return "Wait for the download from this model's repository to finish"
        return ""

    def _ask_delete_model(self, path):
        info = next((m for m in self.models if m["path"] == path), None)
        if info is None: return
        try: plan = deletion_plan(info)
        except OSError as error:
            self.statusBar().showMessage(f"Could not read the model's files: {error}"); return
        if not plan["files"]:                        # already gone: just bring the list up to date
            self.models.remove(info); self.refresh_models(); return
        blocked = self._delete_blocked(info, plan)
        if blocked: self.statusBar().showMessage(blocked); return
        source = library_record(info, project_models=storage.ROOT / "Models", download_folder=self.download_folder,
                                saved=self.preferences.get("gguf_paths", []))["source"]
        if source in ("LM Studio", "Hugging Face cache"):
            owner = "LM Studio" if source == "LM Studio" else "the Hugging Face cache"
            plan["notes"].insert(0, f"These files belong to {owner}, so other programs that use them will lose this model too.")
        if info.get("kind") != "gguf" and self._is_resume_checkpoint(path):
            plan["notes"].insert(0, "This is the saved checkpoint from your last stopped training run. If you delete it, that run can no longer be resumed.")
        self.delete_prompt.ask(path, self._model_name(path), plan)

    def _is_resume_checkpoint(self, path):
        status = read_json(self.training_dir/"status.json", {}) if self.training_dir else {}
        checkpoint = status.get("checkpoint")
        try: return status.get("status") == "stopped" and bool(checkpoint) and str((storage.ROOT/checkpoint).resolve()) == path
        except OSError: return False

    def _delete_model(self, path, plan):
        info = next((m for m in self.models if m["path"] == path), None)
        if info is None: return
        blocked = self._delete_blocked(info, plan)   # things may have changed while the question was open
        if blocked: self.statusBar().showMessage(blocked); return
        name = self._model_name(path)
        error = delete_files(plan["files"], tidy=[storage.ROOT / "Models", self.download_folder], keep=default_model_folders())
        if not error:
            self.models.remove(info)
            self._forget_added(path, info.get("listed_path")); self._save_preferences()
        self.refresh_models(); self.find_models_page.files_changed(); self.downloads_page.files_changed()
        self.statusBar().showMessage(error or f"Deleted {name} and freed {format_size(plan['size'])}")

    def _model_name(self, path):
        info = next((m for m in self.models if m["path"] == path), None)
        if info and info.get("kind") == "gguf": return info["title"]
        return friendly(path) if backend_kind(path) == "trance" else Path(path).stem

    def _eject_model(self):
        if self._loading_model:                      # while a model is loading the picker's button reads Cancel loading
            self.engine.cancel(); return
        if not self._can_eject(): return
        name = self._model_name(self.engine.loaded_model)
        self.engine.release()
        self.statusBar().showMessage(f"Ejected {name}; its memory is free")

    def _update_eject(self):
        self.model_picker.eject_button.setEnabled(bool(self._loading_model) or self._can_eject())

    def _model_unloaded(self):
        self._update_eject(); self._update_status(); self._active_model_changed()

    def _model_loaded(self, info):
        name = friendly(info["model"]) if backend_kind(info["model"]) == "trance" else Path(info["model"]).stem
        size = f" \u00b7 {info['parameters']/1e6:.2f}M parameters" if info.get("parameters") else ""
        if backend_kind(info["model"]) == "gguf" and info.get("context_length"): self._engine_context[info["model"]] = info["context_length"]
        if self.operation == "load":                 # a model picked on purpose is now ready
            self.operation, self._loading_model = None, ""
            self._set_busy(False)
        self.statusBar().showMessage(f"Loaded {name}{size}")
        self._update_eject(); self._update_status(); self._active_model_changed()

    def _set_llama_path(self, value):
        self.preferences["llama_server_path"] = value; self._save_preferences()

    def _set_llama_runtime(self, value):
        self.preferences["llama_runtime"] = value; self._save_preferences()

    def _set_runtime_latest(self, value):
        """Keep the newest build a check found (or forget it), so the Runtimes page still knows it after a restart."""
        if value: self.preferences["runtime_latest"] = value
        else: self.preferences.pop("runtime_latest", None)
        self._save_preferences()

    def _set_runtime_channel(self, value):
        self.preferences["runtime_channel"] = value; self._save_preferences()

    def _active_model_changed(self):
        """The loaded model changed (or there is none): refresh everything that depends on it."""
        path = self.active_model
        self._update_welcome()
        info = next((m for m in self.models if m["path"]==path),None)
        kind = backend_kind(path) if path else "trance"
        if info and info.get("kind") == "gguf":
            quant = f" \u00b7 {info['quantization']}" if info.get("quantization") else ""
            self.model_button.setToolTip(f"GGUF ({info['architecture']}) \u00b7 {info['context_length']:,} token context{quant} \u00b7 {human_size(info['size_bytes'])}")
        elif info:
            self.model_button.setToolTip(f"{info['parameters']/1e6:.2f}M parameters · {info['context_length']:,} token context · Step {info['step']:,}")
        elif path: self.model_button.setToolTip(path)
        else: self.model_button.setToolTip("Choose a model to load. Only one model is loaded at a time.")
        if hasattr(self,"setting_rows"): self._show_model_settings()
        if hasattr(self,"max_tokens"):
            context = (self._engine_context.get(path) if kind == "gguf" else 0) or (info["context_length"] if info else 0)
            self._apply_max_tokens(kind, context-1 if context else (131071 if kind=="gguf" else 1023))
        if hasattr(self,"think_button"): self._update_think_button()
        if hasattr(self,"attach_button"): self._update_media_controls()
        if hasattr(self,"context_label"): self._update_context()
        self._refresh_model_ui()
        if hasattr(self,"my_models_page"): self._refresh_library()

    def _thinking_info(self, model):
        """(has a thinking mode, its levels, can be switched off) for a GGUF model's chat template, read once per file then remembered."""
        if backend_kind(model) != "gguf": return False, (), False
        try: stamp = Path(model).stat().st_mtime
        except OSError: return False, (), False
        cached = self._think_cache.get(model)
        if cached is None or cached[0] != stamp:
            try: template = read_chat_template(Path(model))
            except ValueError: template = ""
            cached = self._think_cache[model] = (stamp, supports_thinking(template), thinking_levels(template), thinking_can_turn_off(template))
        return cached[1:]

    def _thinking_support(self, model):
        """Whether a GGUF model's chat template has a thinking mode."""
        return self._thinking_info(model)[0]

    def _chosen_thinking_level(self, levels, can_off):
        """The level to use with a model that has these levels: the one picked on the button, or the remembered one."""
        choices = levels + (ThinkButton.OFF,) if can_off else levels
        for level in (self.think_button.level(), self.preferences.get("thinking_level")):
            if level in choices: return level
        return "medium" if "medium" in levels else levels[len(levels) // 2]

    def _update_think_button(self):
        model = self.active_model
        supported, levels, can_off = self._thinking_info(model) if model else (False, (), False)
        if not model: enabled, tip = False, "Thinking mode, for models that support it. Load a model first."
        elif backend_kind(model) == "trance": enabled, tip = False, "Trance models do not have a thinking mode."
        elif levels: enabled, tip = True, "Choose how much this model thinks before it answers. The reasoning is shown in a fold above the reply."
        elif supported: enabled, tip = True, "Let the model think before it answers. The reasoning is shown in a fold above the reply."
        else: enabled, tip = False, "This model does not have a thinking mode."
        self.think_button.blockSignals(True)                      # picking a model is not the person changing a setting
        if levels and enabled: self.think_button.set_levels(levels, self._chosen_thinking_level(levels, can_off), can_off)   # reads "Think: Medium" and so on
        elif self.think_button.has_levels():                      # back to a plain toggle: it shows the person's own on/off choice again
            self.think_button.set_levels(()); self.think_button.setChecked(self.preferences.get("thinking", False) is True)
        self.think_button.blockSignals(False)
        self.think_button.setEnabled(enabled); self.think_button.setToolTip(tip)
        if hasattr(self,"think_combo"): self._sync_thinking_combo()

    def _apply_max_tokens(self, kind, maximum):
        """Show the remembered limit for this kind of model without overwriting the other kind's value."""
        self.max_tokens.blockSignals(True)
        self.max_tokens.setMaximum(maximum); self._max_kind = kind
        self.max_tokens.setValue(min(self._max_values[kind], maximum))
        self.max_tokens.blockSignals(False)

    def _refresh_chats(self):
        scroll = self.chat_list.verticalScrollBar().value()
        searching = bool(self.chat_search.text().strip())
        self.chat_list.draggable = not searching
        self._filter_active = False
        self.chat_list.blockSignals(True); self.chat_list.clear()
        self._chat_items, self._folder_items, self._reply_item = {}, {}, None
        for kind, thing, extra in chat_order.rows(self.chats, self.folders, expand_all=searching):
            if kind == "section":
                item = QListWidgetItem(extra); key = thing
                item.setFlags(Qt.ItemFlag.NoItemFlags)
            elif kind == "folder":
                item = QListWidgetItem(thing["name"]); key = thing["id"]
                item.setToolTip(str(self.chat_store.dirs[key]))
                item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                item.setData(OPEN_ROLE, thing["open"] or searching)
                item.setData(DEPTH_ROLE, extra)
                self._folder_items[key] = item
            else:
                title = thing.get("title", "Conversation")
                item = QListWidgetItem(title); item.setToolTip(title); key = thing["id"]
                item.setData(DEPTH_ROLE, extra)
                self._chat_items[key] = item
            item.setData(Qt.ItemDataRole.UserRole, key); item.setData(KIND_ROLE, kind)
            item.setData(REPLYING_ROLE, False)
            self.chat_list.addItem(item)
        self.chat_list.blockSignals(False)
        self._sync_chat_selection()
        self._mark_replying(self._replying_chat_id())
        self.chat_list.verticalScrollBar().setValue(scroll)
        self._apply_chat_filter()
        self.chat_list.sync_hover()

    def _sync_chat_selection(self):
        active = self.current_chat["id"] if self.current_chat else None
        self.chat_list.blockSignals(True)
        self.chat_list.setCurrentItem(self._chat_items.get(active))
        self.chat_list.blockSignals(False)

    def _mark_replying(self, replying):
        """Show the reply indicator on the chat or the first visible ancestor."""
        item = self._chat_items.get(replying)
        if replying and item is None:
            chat = self._chat_by_id(replying)
            parent = chat.get("sidebar_folder") if chat else None
            parents = {f["id"]: f["parent"] for f in self.folders}
            while parent and item is None:
                item = self._folder_items.get(parent)
                parent = parents.get(parent)
        if self._reply_item is not item:
            if self._reply_item: self._reply_item.setData(REPLYING_ROLE, False)
            if item: item.setData(REPLYING_ROLE, True)
            self._reply_item = item

    def _search_chats(self, text):
        # Rebuild only when entering or leaving a search that expands closed folders.
        searching = bool(text.strip())
        if searching != self._filter_active and any(not f["open"] for f in self.folders):
            self._refresh_chats()
        else:
            self.chat_list.draggable = not searching
            self._apply_chat_filter()

    def _apply_chat_filter(self):
        query = self.chat_search.text().strip().casefold()
        if not query and not self._filter_active:
            visible = bool(self.chat_list.count())
        else:
            chats = {chat["id"]: chat for chat in self.chats}
            visible = False
            ancestors = []
            for row in range(self.chat_list.count()):
                item = self.chat_list.item(row)
                kind = item.data(KIND_ROLE)
                if kind != "chat":
                    item.setHidden(bool(query))
                    ancestors = ancestors[:item.data(DEPTH_ROLE)] if kind == "folder" else []
                    ancestors.append(item)
                    continue
                chat = chats[item.data(Qt.ItemDataRole.UserRole)]
                match = not query or query in chat.get("title", "").casefold() or any(
                    query in str(m.get("content", "")).casefold() for m in chat["messages"])
                item.setHidden(not match)
                if match:
                    visible = True
                    depth = item.data(DEPTH_ROLE)
                    for parent in ancestors[:depth or 1]:
                        parent.setHidden(False)
            if not query: visible = bool(self.chat_list.count())
        self._filter_active = bool(query)
        self.chat_empty.setText("No chats match your search" if query else "No saved chats yet")
        self.chat_list.setVisible(visible); self.chat_empty.setVisible(not visible)

    # ---- sidebar folders and dragging -------------------------------------------------------------------------------

    def _row_selected(self, row):
        item = self.chat_list.item(row)
        if item is None or item.data(KIND_ROLE) != "chat": return
        index = next((i for i, c in enumerate(self.chats) if c["id"] == item.data(Qt.ItemDataRole.UserRole)), None)
        if index is not None: self._select_chat(index)

    def _organise(self, change):
        chats, folders = list(self.chats), [dict(f) for f in self.folders]
        parents = {c["id"]: c.get("sidebar_folder") for c in chats}
        try:
            change()
            self.chat_store.organise(self.chats, self.folders)
        except (OSError, ValueError) as exc:
            self.chats[:], self.folders[:] = chats, folders
            for chat in chats: chat_order.place(chat, parents[chat["id"]])
            self.statusBar().showMessage(f"Could not update folders: {exc}")
            return False
        self._refresh_chats()
        return True

    def _toggle_folder(self, folder_id):
        folder = next((f for f in self.folders if f["id"] == folder_id), None)
        if folder is None: return
        folder["open"] = not folder["open"]
        try:
            self.chat_store.save_order(self.chats, self.folders)
        except OSError as exc:
            folder["open"] = not folder["open"]
            self.statusBar().showMessage(f"Could not save folder state: {exc}")
            return
        self._refresh_chats()

    def _chat_dropped(self, chat_id, kind, key, below):
        folder, beside, after = "", "", kind == "end"
        if kind == "folder":
            folder = key
        elif kind == "chat":
            target = self._chat_by_id(key)
            if not target: return
            folder, beside, after = target.get("sidebar_folder", ""), key, below
        self._organise(lambda: chat_order.move_chat(self.chats, chat_id, folder, beside, after))

    def _folder_dropped(self, folder_id, beside, after):
        self._organise(lambda: chat_order.move_folder(self.folders, folder_id, beside, after))

    def _ask_new_folder(self, parent=""):
        self.rename_prompt.ask(f"newfolder:{parent}", "", heading="New subfolder" if parent else "New folder",
                               placeholder="Folder name", save="Create")

    def _show_folder_menu(self, folder_id, position):
        folder = next((f for f in self.folders if f["id"] == folder_id), None)
        if folder is None: return
        menu = QMenu(self); round_popup(menu)
        create = menu.addAction("New subfolder")
        rename = menu.addAction("Rename folder")
        remove = menu.addAction("Delete folder"); remove.setToolTip("Move its chats and subfolders up one level")
        menu.setToolTipsVisible(True)
        action = menu.exec(position)
        menu.deleteLater()
        if action == create: self._ask_new_folder(folder_id)
        elif action == rename:
            self.rename_prompt.ask(f"folder:{folder_id}", folder["name"], heading="Rename folder", placeholder="Folder name")
        elif action == remove: self._delete_folder(folder_id)

    def _delete_folder(self, folder_id):
        def change():
            parent = next(f["parent"] for f in self.folders if f["id"] == folder_id)
            for chat in self.chats:
                if chat.get("sidebar_folder") == folder_id: chat_order.place(chat, parent)
            for folder in self.folders:
                if folder["parent"] == folder_id: folder["parent"] = parent
            self.folders[:] = [f for f in self.folders if f["id"] != folder_id]
        if self._organise(change): self.statusBar().showMessage("Folder deleted. Its contents moved up one level.")

    def _name_folder(self, request, name):
        kind, key = request.split(":", 1)
        folder = next((f for f in self.folders if f["id"] == key), None)
        if key and not folder: return
        def change():
            if kind == "folder":
                folder["name"] = name
            else:
                self.folders.append(chat_order.new_folder(name, key))
                if folder: folder["open"] = True
        self._organise(change)

    def _refresh_runs(self):
        self.run_list.blockSignals(True); self.run_list.clear()
        colors = {"running": C["accent"], "complete": C["accent_2"], "stopped": C["text_muted"], "failed": C["danger"], "unknown": C["text_disabled"]}
        words = {"running": "running", "complete": "done", "stopped": "stopped", "failed": "failed", "unknown": "unknown"}
        runs = recent_runs()
        for run in runs:
            name = friendly(run["model"]) if run["model"] else run["dir"].name
            item = QListWidgetItem(dot_icon(colors[run["state"]]), f"{name}  \u00b7  {words[run['state']]}")
            item.setData(Qt.ItemDataRole.UserRole, str(run["dir"])); item.setToolTip(str(run["dir"])); self.run_list.addItem(item)
            if self.training_dir and run["dir"] == self.training_dir: self.run_list.setCurrentItem(item)
        self.run_list.blockSignals(False)
        self.run_list.setVisible(bool(runs)); self.run_empty.setVisible(not runs)

    def _open_run(self, item):
        directory = Path(item.data(Qt.ItemDataRole.UserRole))
        if directory != self.training_dir:
            if self.training_active:
                self.train_message.setText("A training run is active. Stop it before opening an earlier run.")
                self._show_page(2); return
            self._attach_training(directory)
        self._show_page(2)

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
        for view in (self.transcript, *self.compare_views): view.restyle()
        self.search_icon.setIcon(sidebar_icon("search"))
        self.new_folder_button.setIcon(sidebar_icon("new_folder"))
        self.send_button.restyle()
        self.chart_legend.setText(self._legend_html()); self.chart.update()
        self._refresh_runs(); self.documentation.restyle(); self._update_status()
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

    def _navigation_locked(self):
        """Whether opening another chat has to wait. A reply being written into a saved chat does not stop you looking at
        other chats: it carries on where it is. (A temporary chat is only in memory, so leaving it would lose the reply.)
        Loading a model or running a comparison still keep the open chat as it is."""
        if not (self.engine.busy or self._busy): return False
        return not (self.operation == "chat" and self.reply_chat is not None and not self.reply_chat.get("temporary"))

    def _viewing_reply(self):
        """Whether the open chat is the one a reply is being written into."""
        return self.reply_chat is not None and self.current_chat is self.reply_chat

    def _actions_locked(self):
        """Edit, Branch and Delete on messages wait only while the reply they could disturb is being written: other chats are free."""
        if not (self.engine.busy or self._busy): return False
        return not (self.operation == "chat" and self.reply_chat is not None and not self._viewing_reply())

    def _new_chat(self, *, temporary=False, force=False):
        if self._navigation_locked() and not force:
            self.statusBar().showMessage("Stop the current response before starting a new conversation"); return
        chat = new_chat(self.active_model)
        if temporary: chat.update(temporary=True,title="Temporary chat")
        self.current_chat=chat
        self._display_chat()

    def _swap_draft(self):
        """Put away what was typed in the chat that was open and bring back what was typed in the one that is open now."""
        previous, text = self._draft_chat_id, self.composer.toPlainText()
        if previous is not None:
            if text.strip(): self._drafts[previous] = text
            else: self._drafts.pop(previous, None)
            if self.pending_images: self._draft_images[previous] = self.pending_images
            else: self._draft_images.pop(previous, None)
            if self.pending_files: self._draft_files[previous] = self.pending_files
            else: self._draft_files.pop(previous, None)
        self._draft_chat_id = self.current_chat["id"] if self.current_chat else None
        self.pending_images = self._draft_images.pop(self._draft_chat_id, []) if self._draft_chat_id else []
        self.pending_files = self._draft_files.pop(self._draft_chat_id, []) if self._draft_chat_id else []
        self._refresh_strip()
        self.composer.setPlainText(self._drafts.pop(self._draft_chat_id, "") if self._draft_chat_id else "")
        self.composer.moveCursor(QTextCursor.MoveOperation.End)

    def _generation_block_reason(self):
        """Why Regenerate and Generate response cannot be used right now (they need the engine to themselves), or \"\"."""
        if self.training_active: return "wait for training to finish"
        if not (self.engine.busy or self._busy): return ""
        return {"chat": "available when the current reply has finished", "load": "wait for the model to finish loading"}.get(self.operation, "wait for the current task to finish")

    def _update_composer_hint(self):
        generating = self._busy and self.operation == "chat" and self.reply_chat is not None
        caps = self.abilities
        if not generating: text = "Enter the text to be spoken\u2026" if self.active_model and caps["audio_out"] and not caps["text_out"] else "Enter a Message\u2026"
        elif self._viewing_reply(): text = "Stop the response to send a message\u2026"
        else: text = f"Stop the response in \u201c{self._reply_title()}\u201d to send a message\u2026"
        self.composer.setPlaceholderText(text)

    def _reply_title(self):
        title = (self.reply_chat or {}).get("title") or "Conversation"
        return title if len(title) <= 28 else title[:27] + "\u2026"

    def _refresh_reply_marks(self):
        """Everything that depends on which chat is open while a reply is being written into one of them."""
        self.transcript.set_actions_locked(self._actions_locked())
        self.transcript.set_generation_blocked(self._generation_block_reason())
        self._update_composer_hint()
        self._mark_replying(self._replying_chat_id())
        self.chat_list.viewport().update()

    def _display_chat(self):
        self.tools.select_chat(self.current_chat["id"])
        self.agent_tools.select_chat(self.current_chat["id"])
        self._tool_count_changed()
        self.refresh_workspace_label()
        previous = self._temporary_id
        self._temporary_id = self.current_chat["id"] if self.current_chat.get("temporary") else None
        self._sync_chat_selection(); self._swap_draft()
        if previous and previous != self._temporary_id:
            self._drafts.pop(previous, None)
            self._draft_images.pop(previous, None)
            self._draft_files.pop(previous, None)
            self._collect_media()
        self._refresh_reply_marks()
        self.transcript.follow_end()                  # opening a chat shows its latest messages
        self.transcript.render(self.current_chat.get("messages",[]))
        self._show_chat_content()
        self._update_context()
        self._show_page(0)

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
        if hint is None: return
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

    def _chat_context_menu(self, position):
        item = self.chat_list.itemAt(position)
        if item is None or item.data(KIND_ROLE) == "section": return
        show = self._show_folder_menu if item.data(KIND_ROLE) == "folder" else self._show_chat_menu
        show(item.data(Qt.ItemDataRole.UserRole), self.chat_list.viewport().mapToGlobal(position))

    def _open_chat_menu(self):
        if self.current_chat: self._show_chat_menu(self.current_chat["id"], anchor=self.chat_menu_button)

    def _show_chat_menu(self, chat_id, position=None, *, anchor=None):
        """The one chat menu, shared by the sidebar's right-click and ⋯ and the header's ⋯."""
        menu = QMenu(self); round_popup(menu)
        chat = next((c for c in self.chats if c["id"] == chat_id), None)          # None: a temporary chat
        show = menu.addAction("Show in folder")
        rename = menu.addAction("Rename")
        duplicate = menu.addAction("Duplicate")
        export_menu = menu.addMenu("Export"); round_popup(export_menu)        # the two formats open to the side
        export_markdown = export_menu.addAction("Export as Markdown")
        export_json = export_menu.addAction("Export as JSON")
        delete = menu.addAction("Delete")
        menu.setToolTipsVisible(True)
        if chat is None:                               # a temporary chat is never saved, so it has nothing to copy into history
            for entry in (duplicate, show):
                entry.setEnabled(False); entry.setToolTip("Temporary chats are not saved. Use Save Chat first")
        if chat_id == self._replying_chat_id():       # the chat a reply is being written into can still be renamed and copied, but not deleted
            delete.setEnabled(False); delete.setToolTip("Stop the response before deleting this chat")
        if anchor is not None:                       # drop down under the button, right edges aligned
            position = anchor.mapToGlobal(QPoint(anchor.width() - menu.sizeHint().width(), anchor.height() + 4))
        export_menu.setToolTipsVisible(True)
        action = menu.exec(position)
        menu.deleteLater()
        if action is None: return
        if action == show:
            path = self.chat_store.paths.get(chat_id)
            if not path or not path.is_file() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent))):
                self.statusBar().showMessage("Could not open the folder for this chat.")
        elif action == rename: self._rename_chat(chat_id)
        elif action == duplicate: self._duplicate_chat(chat_id)
        elif action == export_markdown: self._export_chat(chat_id, "markdown")
        elif action == export_json: self._export_chat(chat_id)
        elif action == delete: self._delete_chat(chat_id)

    def _replying_chat_id(self):
        """The id of the chat a reply is being written into right now, or None. That chat cannot be deleted until the reply is done."""
        if self._busy and self.operation == "chat" and self.reply_chat is not None: return self.reply_chat["id"]
        return None

    def _chat_by_id(self, chat_id):
        """A saved chat, or the open chat when it is a temporary one (those never enter self.chats)."""
        chat = next((chat for chat in self.chats if chat["id"] == chat_id),None)
        if chat is None and self.current_chat and self.current_chat["id"] == chat_id: chat = self.current_chat
        return chat

    def _rename_chat(self, chat_id):
        chat = self._chat_by_id(chat_id)
        if chat is None: return
        self.rename_prompt.ask(chat_id, chat.get("title","Conversation"))        # an in-app popup; _apply_rename finishes the job

    def _apply_rename(self, chat_id, title):
        if chat_id.startswith(("folder:", "newfolder:")): self._name_folder(chat_id, title); return
        chat = self._chat_by_id(chat_id)           # looked up again: the popup does not block, so the chat may have changed meanwhile
        if chat is None: return
        problem = self._set_chat_title(chat, title)
        if problem: self.statusBar().showMessage(problem)

    def _set_chat_title(self, chat, title) -> str:
        """Name a chat, moving its workspace folder to match. Returns what went wrong, or "" when nothing did."""
        previous = {key: chat[key] for key in ("title", "named", "workspace") if key in chat}
        problem, folder = "", None
        chosen = chat.get("workspace_path") or chat.get("workspace_chosen")
        if not chosen and (chat.get("workspace") or (self.workspace_dir / folder_for(dict(chat))).is_dir()) \
                and not self._workspace_users(folder_for(dict(chat)), excluding=chat):
            folder = folder_for(chat)
            try: rename_folder(self.workspace_dir, chat, title)
            except WorkspaceError as error: problem = f"The workspace folder kept its old name. {error}"
        chat["title"], chat["named"] = title, True
        # A temporary chat has no history entry yet; it keeps the new name for when it is saved.
        if any(c is chat for c in self.chats) and not self._save_chats(chat):
            moved = chat.get("workspace")
            if folder and moved != folder and (self.workspace_dir / moved).is_dir():
                try: (self.workspace_dir / moved).rename(self.workspace_dir / folder)
                except OSError: previous["workspace"] = moved             # it stays where it went, so the chat must follow it
            for key in ("title", "named", "workspace"): chat.pop(key, None)
            chat.update(previous)
            problem = "The new name could not be saved."
        self._refresh_chats(); self.refresh_workspace_label()
        return problem

    def _inline_documents_toggled(self, on):
        self.preferences = {**self.preferences, "inline_documents": bool(on)}
        self._save_preferences()

    def _tool_limit_changed(self, value):
        self.preferences = {**self.preferences, "tool_call_limit": value}
        self._sampling_save.start(600)

    def _delete_chat(self, chat_id, *, files=None):
        """Delete a chat. ``files`` says whether its workspace folder goes too; None asks first if there is anything in it."""
        if chat_id == self._replying_chat_id():
            self.statusBar().showMessage("Stop the current response before deleting this chat"); return
        index = next((i for i,chat in enumerate(self.chats) if chat["id"] == chat_id),None)
        doomed = self._chat_by_id(chat_id)
        if doomed is None: return
        folder = self._removable_folder(doomed)
        if folder and files is None:
            count, size, _newest = measure(self.workspace_dir / folder)
            if count:
                self.chat_delete_prompt.ask(chat_id, doomed.get("title") or "Conversation", folder, self._folder_details(count, size)); return
        if index is None:
            if self.current_chat and self.current_chat["id"] == chat_id and self.current_chat.get("temporary"):
                self._new_chat(force=True)           # a temporary chat is only in memory: deleting it discards it
                if files and folder: self._delete_chat_folder(folder)
            return
        neighbor = self._neighbor_of(chat_id)
        deleted = self.chats.pop(index)
        if not self._save_chats(deleted=chat_id):
            self.chats.insert(index,deleted)
            return
        self._refresh_chats()
        self._drafts.pop(chat_id, None); self._draft_images.pop(chat_id, None); self._draft_files.pop(chat_id, None)
        if self._draft_chat_id == chat_id: self._draft_chat_id = None
        if self.current_chat and self.current_chat["id"] == chat_id:
            if self.chats: self._select_chat(next((i for i, c in enumerate(self.chats) if c["id"] == neighbor), min(index,len(self.chats)-1)), force=True)
            else: self._new_chat(force=True)
        self._collect_media()
        if files and folder: self._delete_chat_folder(folder)
        elif deleted.get("workspace") and not deleted.get("workspace_path") and (self.workspace_dir / folder_for(deleted)).is_dir():
            self.statusBar().showMessage(f"Chat deleted. Its files are still in Workspace/{folder_for(deleted)}")

    def _neighbor_of(self, chat_id):
        """The chat listed just after this one in the sidebar, or just before it: what to open once it is gone."""
        listed = [self.chat_list.item(row).data(Qt.ItemDataRole.UserRole) for row in range(self.chat_list.count())
                  if self.chat_list.item(row).data(KIND_ROLE) == "chat" and not self.chat_list.item(row).isHidden()]
        if chat_id not in listed: return None
        at = listed.index(chat_id)
        return listed[at + 1] if at + 1 < len(listed) else listed[at - 1] if at else None

    def _removable_folder(self, chat) -> str:
        """The folder in Workspace that could go with this chat: one it uses that no other chat does, else ""."""
        if chat.get("workspace_path") or not chat.get("workspace"): return ""
        folder = folder_for(chat)
        if self._workspace_users(folder, excluding=chat) or not (self.workspace_dir / folder).is_dir(): return ""
        return folder

    def _delete_chat_folder(self, folder):
        try: delete_workspace(self.workspace_dir, folder)
        except WorkspaceError as error: self.statusBar().showMessage(f"Chat deleted, but not all of its files: {error}"); return
        self.statusBar().showMessage(f"Chat deleted, along with Workspace/{folder}")

    # ---- the buttons under a message: Edit, Branch, Delete, Regenerate and Generate response (Copy is handled by the transcript itself) --

    def _message_action(self, action, index):
        chat = self.current_chat
        if action == "save_audio": self._save_audio(index); return           # copying a file out changes nothing, so it works while a reply is written
        if not chat or self._actions_locked(): return                   # in the chat a reply is being written into, these wait until it has finished
        messages = chat["messages"]
        if not 0 <= index < len(messages) or messages[index].get("role") not in ("user", "assistant"): return
        if action in ("regenerate", "respond"): self._generate_reply(index); return
        if action == "edit": self.edit_prompt.ask(chat["id"], index, messages[index].get("content",""), yours=messages[index]["role"] == "user")
        elif action == "branch": self._branch_chat(index)
        elif action == "delete": self._delete_message(index)

    def _apply_edit(self, chat_id, index, text):
        chat = self._chat_by_id(chat_id)           # looked up again: the popup does not block, so the chat may have changed meanwhile
        if chat is None or not 0 <= index < len(chat["messages"]): return
        message = chat["messages"][index]
        if message.get("role") not in ("user", "assistant") or message.get("status") == "generating": return
        previous = (message.get("content",""), message.get("edited"))
        message["content"], message["edited"] = text, True
        for record in message.get("tools") or []: record["at"] = 0          # the places they happened are gone with the old words
        if any(c is chat for c in self.chats) and not self._save_chats(chat):
            message["content"] = previous[0]
            if previous[1] is None: message.pop("edited", None)
            else: message["edited"] = previous[1]
            return
        if chat is self.current_chat: self.transcript.render(chat["messages"])

    def _suffixed_title(self, title, word):
        """\"Title (word)\", or \"Title (word 2)\" and so on when that name is taken; doing it to a copy does not stack suffixes."""
        base = re.sub(rf" \({word}(?: \d+)?\)$", "", title) or "Conversation"
        taken = {chat.get("title") for chat in self.chats}
        name, number = f"{base} ({word})", 1
        while name in taken:
            number += 1; name = f"{base} ({word} {number})"
        return name

    def _branch_title(self, title):
        return self._suffixed_title(title, "branch")

    def _duplicate_chat(self, chat_id):
        """Copy a saved chat, whole, to the top of the history as "Title (copy)". The open chat stays open.
        A reply that is still being written is not copied: it is not finished, and the original goes on filling it in."""
        source = next((chat for chat in self.chats if chat["id"] == chat_id), None)
        if source is None: return
        duplicate = copy.deepcopy({**source, "messages": [m for m in source["messages"] if m.get("status") != "generating"]})
        duplicate["id"] = uuid.uuid4().hex
        duplicate["created_at"] = time.time()
        duplicate["title"] = self._suffixed_title(source.get("title", "Conversation"), "copy")
        self._copy_workspace(source, duplicate)
        self.chats.insert(0, duplicate)
        if not self._save_chats(duplicate):
            self.chats.pop(0); return
        self._refresh_chats()
        self.statusBar().showMessage(f"Duplicated as \u201c{duplicate['title']}\u201d")

    def _branch_chat(self, index):
        """Copy the open chat, up to and including the message at `index`, into a new chat and open it."""
        source = self.current_chat
        branch = new_chat(source.get("model",""))
        branch["messages"] = copy.deepcopy(source["messages"][:index + 1])
        if source.get("sidebar_folder"): branch["sidebar_folder"] = source["sidebar_folder"]
        if source.get("temporary"):                  # a private chat stays private: its branch is temporary too and never enters history
            branch.update(temporary=True, title="Temporary chat")
        else:
            branch["title"] = self._branch_title(source.get("title","Conversation"))
            if source.get("named"): branch["named"] = True
        self._copy_workspace(source, branch)
        if not branch.get("temporary"):
            self.chats.insert(0, branch)
            if not self._save_chats(branch):
                self.chats.pop(0); return
            self._refresh_chats()
        self.current_chat = branch
        self._display_chat()

    def _delete_message(self, index):
        """Delete the message at `index` and nothing else: the reply it answered, or the message it was a reply to, stays."""
        chat = self.current_chat; messages = chat["messages"]
        if len(messages) == 1 and not chat.get("temporary"):
            self._delete_chat(chat["id"]); return    # nothing else would be left, so the whole chat goes
        removed = messages.pop(index)
        if any(c is chat for c in self.chats) and not self._save_chats(chat):
            messages.insert(index, removed); return
        self._update_context()
        self.transcript.render(messages); self._show_chat_content(); self._update_chat_actions()
        self._collect_media()

    def _save_temporary_chat(self):
        """Turn the open temporary chat into a normal chat: it joins the history and the sidebar."""
        chat = self.current_chat
        if not chat or not chat.get("temporary") or not chat.get("messages"): return
        previous = chat.get("title","")
        chat.pop("temporary", None)
        if previous in ("", "Temporary chat", "New conversation"):       # not renamed: name it from the first message, like any chat
            first = next((m.get("content","") for m in chat["messages"] if m.get("role") == "user"), "")
            chat["title"] = " ".join(first.split())[:45] or "Conversation"
        self.chats.insert(0, chat)
        if not self._save_chats(chat):               # could not write the history: stay temporary
            self.chats.pop(0); chat["temporary"] = True; chat["title"] = previous
            return
        self._temporary_id = None
        if not (self._busy and self.reply_chat is chat) and any(m.get("images") or m.get("files") for m in chat["messages"]):
            self._save_attachments(chat); self._save_chats(chat)
        self._refresh_chats(); self._show_page(0)

    def _select_chat(self,index,*,force=False):
        if index < 0 or index >= len(self.chats): return
        if self._navigation_locked() and not force:
            self._refresh_chats(); return
        self.current_chat = self.chats[index]       # opening a chat never swaps the loaded model; it keeps chatting with it
        self._display_chat()

    def _save_chats(self, chat=None, *, deleted=None):
        """Persist just the edited conversation. Retry failed saves on backup and close."""
        try:
            if deleted is not None:
                self.chat_store.delete(deleted, self.chats, self.folders)
                self._unsaved.discard(deleted)
            elif chat is not None:
                if not chat.get("temporary") and chat.get("messages"):
                    self._unsaved.add(chat["id"])
                    self.chat_store.save(chat, self.chats, self.folders)
                    self._unsaved.discard(chat["id"])
            else:
                for item in self.chats:
                    if item["id"] in self._unsaved or item["id"] not in self.chat_store.paths:
                        if not self._save_chats(item): return False
            return True
        except (OSError, ValueError) as error:
            self.statusBar().showMessage(f"Could not save history: {error}")
            return False

    def _set_busy(self,busy):
        self._busy = busy
        if busy: self._engine_error = False
        enabled = not busy and not self.training_active
        generating = busy and self.operation=="chat"
        self.send_button.set_mode("stop" if generating else "send")      # one button: Stop while a reply is written, Send otherwise
        self.send_button.setEnabled(generating or enabled); self.compare_run.setEnabled(enabled)
        self.compare_stop.setEnabled(busy and self.operation=="compare")
        if not busy and self.operation != "chat": self.reply_chat = None
        locked = self._navigation_locked()
        for widget in (self.new_chat_button,self.temporary_chat_button): widget.setEnabled(not locked)     # other chats can be opened while a reply is written; the search box and each ⋯ menu stay live too
        self.chat_list.set_selection_locked(locked)       # not disabled: each chat's ⋯ menu must keep working while a reply is written
        self.composer.setReadOnly(self.training_active)       # typing ahead is fine while a reply is written or a model loads; sending waits (see _send_chat)
        self._refresh_reply_marks()
        self.model_button.setEnabled(enabled or bool(self._loading_model))       # a loading model can still be cancelled from the picker it opens
        for widget in (self.compare_a,self.compare_b,self.compare_prompt):
            widget.setEnabled(enabled)
        self.train_start.setEnabled(not busy and not self.training_active)
        self._update_eject(); self._update_status(); self._refresh_model_ui(); self._update_apply_state()

    def _generation_settings(self, model, base=None, *, preview=False):
        """Sampling settings for one request, adapted to the kind of model."""
        settings = dict(self.sampling() if base is None else base)
        if not preview and backend_kind(model) == "gguf": self._prepare_gguf(model)          # a server started for this request uses the chosen window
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
        # A temporary chat leaves no files behind unless it has been given the workspace tools.
        if not chat.get("temporary") or offered & set(agent_tools.WORKSPACE): self._save_attachments(chat)
        try: present = self._workspace_of(dict(chat)).has_file     # a copy: looking must not give the chat a folder
        except WorkspaceError: present = lambda _path: False
        prompt, unseen = documents.expand(
            self._prompt_for_reply(chat), self._read_document, inline=self.preferences.get("inline_documents", True) is not False,
            window=self._attachment_window(model), can_read="read_file" in offered, present=present,
            pictures_can_be_read=caps["vision"])
        chat["messages"][-1].pop("files_unseen", None)
        if unseen: chat["messages"][-1]["files_unseen"] = unseen
        prompt, left_out = self._expand_pictures(prompt, caps["vision"])
        if left_out: chat["messages"][-1]["pictures_left_out"] = left_out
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
        if not chat.get("temporary") and chat["id"] not in self.chat_store.paths:
            self._refresh_chats()
        elif self._filter_active:
            self._apply_chat_filter()
        self._save_chats(chat)
        self._show_page(0)
        self._show_chat_content()
        self.transcript.follow_end(); self.transcript.render(self.current_chat["messages"]); self._set_busy(True)   # sending jumps to the reply
        self.engine.generate(model,prompt,settings)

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
        self._collect_media()                                                          # the audio of the reply that was thrown away
        self._run_reply(model, settings)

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
            if self._viewing_reply(): self.transcript.render(self.current_chat["messages"])     # another chat is open: it is drawn when this one is opened again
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

    def _export_chat(self, chat_id=None, kind="json"):
        chat = self._chat_by_id(chat_id) if chat_id else self.current_chat
        if not chat: return
        name = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "-", chat.get("title","")).strip(" .-") or "conversation"
        suffix, types = (".md", "Markdown (*.md)") if kind == "markdown" else (".json", "JSON (*.json)")
        path,_=QFileDialog.getSaveFileName(self,"Export conversation",name+suffix,types)
        if path:
            try:
                if kind == "markdown": atomic_text(Path(path),chat_markdown(chat))
                else: atomic_json(Path(path),chat)
            except OSError as error: self.statusBar().showMessage(str(error))

    def _export_compare(self):
        if not self.comparison: return
        path,_=QFileDialog.getSaveFileName(self,"Export comparison","trance-comparison.json","JSON (*.json)")
        if path:
            try: atomic_json(Path(path),self.comparison)
            except OSError as error: self.statusBar().showMessage(str(error))

    def _browse_config(self):
        path,_=QFileDialog.getOpenFileName(self,"Select training config",str(storage.ROOT/"Configs"),"JSON (*.json)")
        if path:
            index=self.config_combo.findData(path)
            if index<0: self.config_combo.addItem(Path(path).name,path); index=self.config_combo.count()-1
            self.config_combo.setCurrentIndex(index)

    def _use_saved_config(self,path,*,show=True):
        index=self.config_combo.findData(path)
        if index<0:self.config_combo.addItem(Path(path).name,path);index=self.config_combo.count()-1
        if show:
            self.config_combo.setCurrentIndex(index);self._load_config();self._show_page(2)

    def _load_config(self):
        path=self.config_combo.currentData()
        if not path: return
        try: self.config_editor.setPlainText(Path(path).read_text())
        except OSError as error: self.config_hint.setText(str(error))

    def _toggle_json(self, on=False):
        self.config_editor.setVisible(on); self.json_note.setVisible(on)
        self.json_toggle.setText("Edit JSON \u25be" if on else "Edit JSON \u25b8")
        self._left_layout.setStretch(self._left_spacer, 0 if on else 1)

    def _validate_editor(self):
        """Update the summary card; the tiles still show when only data/output checks fail."""
        try: config = validate_config(json.loads(self.config_editor.toPlainText()), check_output=False, check_files=False)
        except (ValueError, OSError) as error: self._show_summary(None, f"Not a valid configuration: {error}"); return
        try: validate_config(config); problem = ""
        except (ValueError, OSError) as error: problem = str(error)
        self._show_summary(config, problem)

    def _show_summary(self, config, problem):
        values = {key: ("\u2013", default) for key, default in (("params","Parameters"),("weights","FP32 weights"),("shape","Layers \u00d7 width"),("context","Token context"),("steps","Steps"),("lr","Learning rate"))}
        if config:
            count = parameter_count(config)
            values = {"params": (f"{count/1e6:.1f}M", "Parameters"), "weights": (f"{count*4/1048576:,.0f} MiB", "FP32 weights"),
                      "shape": (f"{config['layers']} \u00d7 {config['embedding_dim']}", f"Layers \u00d7 width \u00b7 {config['attention_heads']} heads"),
                      "context": (f"{config['context_length']:,}", f"Token context \u00b7 vocab {config['vocab_size']:,}"),
                      "steps": (f"{config['training_steps']:,}", f"Steps \u00b7 batch {config['batch_size']}"),
                      "lr": (f"{config['learning_rate']:g}", f"Learning rate \u00b7 clip {config['gradient_clip']:g}")}
        for key, (value, caption) in values.items():
            self.summary_tiles[key][0].setText(value); self.summary_tiles[key][1].setText(caption)
        self.config_hint.setText(problem or "Ready to train: data files found.")
        self.config_hint.setProperty("bad", bool(problem)); self._repolish(self.config_hint)
        self.config_output.setText(f"Output: {config['output_model']}" if config else "")

    def _start_training(self):
        if self.engine.busy: self.train_message.setText("Stop generation before starting training."); return
        try:
            config=validate_config(json.loads(self.config_editor.toPlainText()))
            self.engine.release(); directory=launch_training(config)
            self._attach_training(directory)
            self.train_message.setText("Training continues if you close this window. Stop & save checkpoint ends the run safely.")
        except (ValueError,OSError,RuntimeError) as error: self.train_message.setText(str(error))

    def _attach_training(self,directory):
        self.training_dir=directory; self.tail=EventTail(directory); self.chart.clear(); self.train_log.clear()
        self.progress.setValue(0); self.training_base_step=0; self._poll_training(); self._refresh_runs()

    def _poll_training(self):
        if not self.training_dir:
            directory=latest_run()
            if directory: self._attach_training(directory)
            return
        try:
            for event in self.tail.read():
                kind=event.get("event")
                if kind=="training_started": self.training_base_step=event.get("step",0)
                elif kind=="stage": self.train_metrics.setText(event["stage"]); self.train_log.appendPlainText(event["stage"])
                elif kind=="progress":
                    self.chart.add(event); step=event["step"]; end=event["end_step"]; elapsed=event.get("elapsed_seconds",0)
                    completed=max(0,step-self.training_base_step); total=max(1,end-self.training_base_step)
                    self.progress.setValue(int(1000*completed/total))
                    eta=(end-step)*elapsed/completed if completed else 0
                    remaining="~"+duration(eta) if completed>=25 else "estimating…"
                    text=f"Step {step:,} / {end:,} · elapsed {duration(elapsed)} · remaining {remaining}"
                    self.train_metrics.setText(text)
                    if event.get("valid_loss") is not None: self.train_log.appendPlainText(f"Step {step:,}: train {event['train_loss']:.4f} · validation {event['valid_loss']:.4f}")
                elif kind in ("checkpoint","stopped","complete"):
                    self.train_log.appendPlainText(f"{kind.capitalize()} · step {event.get('step',0):,}\n{event.get('path','')}")
                elif kind=="log": self.train_log.appendPlainText(event.get("message",""))
            status=read_json(self.training_dir/"status.json",{})
            active=run_alive(status)
            checkpoint_exists=bool(status.get("checkpoint")) and (storage.ROOT/status["checkpoint"]).is_file()
            if status.get("status") in ("starting","running") and not active:
                self.train_message.setText("The training supervisor is no longer running. Check the run folder for logs and saved checkpoints.")
            elif status.get("status")=="failed": self.train_message.setText("Training failed. " + status.get("error","See the log and run folder for details."))
            elif status.get("status")=="stopped":
                self.train_message.setText("Stopped safely. The saved optimizer checkpoint can be resumed." if checkpoint_exists else
                                           "Stopped, but its saved checkpoint is gone, so this run cannot be resumed.")
            elif status.get("status")=="complete": self.train_message.setText("Training complete. Refresh the model list to chat with the saved model.")
            if active != self.training_active:
                self.training_active=active; self._set_busy(self.engine.busy or self.flow.waiting)
                if not active: self.refresh_models()
                self._refresh_runs()
            self.train_stop.setEnabled(active and not (self.training_dir/"stop.request").exists())
            self.resume_button.setEnabled(not active and status.get("status")=="stopped" and checkpoint_exists)
            self._update_status()
        except (ValueError,OSError) as error: self.train_message.setText(str(error))

    def _stop_training(self):
        if not self.training_dir: return
        try:
            stop_training(self.training_dir); self.train_message.setText("Stop requested. Waiting for the current step and checkpoint save…"); self.train_stop.setEnabled(False)
        except (ValueError,OSError) as error: self.train_message.setText(str(error))

    def _resume_training(self):
        try:
            status=read_json(self.training_dir/"status.json",{}); config=read_json(self.training_dir/"config.json")
            # Interrupted checkpoints are replaced on each subsequent stop.
            # Read the immutable run target, not the current contents of the
            # original resume file, to preserve the total budget after multiple stops.
            remaining=status["end_step"]-status["step"]
            if remaining<=0: raise ValueError("The configured step budget is already complete")
            checkpoint=model_info(storage.ROOT/status["checkpoint"])
            config.update(resume_model=str(storage.ROOT/status["checkpoint"]),training_steps=remaining,vocab_size=checkpoint["vocab_size"])
            self.config_editor.setPlainText(json.dumps(config,indent=2))
            self.train_message.setText(f"Resume configuration prepared with {remaining:,} remaining steps. Click Start training to resume.")
        except (ValueError,OSError,KeyError) as error: self.train_message.setText(str(error))

    def _open_run_folder(self):
        directory=self.training_dir or storage.TRAINING
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory)))

    # ---- downloads ---------------------------------------------------------------------------------------------------

    def _save_downloads(self):
        self.preferences["downloads"] = self.downloads_page.records(); self._save_preferences()

    def _resume_download(self, record):
        if not self.find_models_page.resume_download(record): self.statusBar().showMessage("That download cannot be resumed from here. Open Find models to start it again.")

    def _cancel_download(self, record_id):
        if record_id.startswith("runtime:"): self.runtimes.cancel_install()
        else: self.find_models_page.cancel_download(record_id)

    def _downloads_running(self) -> bool:
        return self.find_models_page.downloading() or self.runtimes.installing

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
        self.updater.shutdown()
        self.downloads_page.pause_active("Stopped when the app closed. Resume continues from where it left off.")
        self._close_confirmed = False
        self.flow.end()
        if self.operation:
            message=self._active_message()
            if message is not None: message.update(status="cancelled",note="Stopped when the application closed")
            if self.operation=="compare": self._save_comparison()
            if self.operation=="chat": self._save_chats(self.reply_chat)
        self.find_models_page.shutdown(); self.engine.close(); self.runtimes.close(); self._save_chats()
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
