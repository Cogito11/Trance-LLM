"""Trance LLM: chat, comparison and training around the native CUDA engine."""
from __future__ import annotations
import argparse
from functools import partial
import sys
import random
from pathlib import Path
import time
import tempfile
from PySide6.QtCore import Qt, QTimer, QLockFile, QEventLoop, QFileSystemWatcher
from PySide6.QtGui import QGuiApplication, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QFrame, QComboBox, QStackedWidget,
    QFileDialog, QProgressBar, QSplitter, QMessageBox, QMenu, QLineEdit, QListWidget, QSizePolicy, QPushButton
)
from . import agent_tools, context_usage, documents, shared_context, tool_session
from .background import BackgroundJobs
from .model_catalog import scan_models
from .chat_history import ChatHistory
from .chat_search import ChatSearch
from .chat_sidebar import ChatSidebarMixin
from .comparisons import ComparisonMixin
from .chat_controls import ChatControls, FindBar, SuggestionRow
from .chat_actions import ChatActionsMixin
from .home_ui import HomeOverlay
from .home import partial_downloads, relocate_preferences
from . import memory_use
from .audio import AudioPlayback
from .speech_controller import SpeechController
from .speech_packages import SpeechPackages
from .backends.router import BackendRouter, backend_kind
from .gguf import discover_gguf
from .library import format_size
from .edit_prompt import EditPrompt
from .rename_prompt import RenamePrompt
from .close_prompt import ClosePrompt
from .delete_prompt import DeletePrompt
from .runtime_prompt import RuntimePrompt
from .runtimes import RuntimeManager, discover as discover_release
from . import APP_NAME, hardware, terminal
from . import storage
from .storage import atomic_json, read_json, discover_models, validate_config
from .training import EventTail, latest_run, launch_training, run_alive
from .approval_prompt import ApprovalPrompt, TerminalConsent
from .question_prompt import QuestionPrompt
from .tool_flow import ToolFlow
from .timer_panel import TimerPanel
from .ticks import MessageTicks
from .workspace import WorkspaceError, folder_for
from .workspace_prompt import ChatDeletePrompt, WorkspacePrompt
from .composer import AttachmentStrip, Composer
from .conversation_list import ConversationList
from .icons import LineIconButton, sidebar_icon
from .transcript import Transcript
from .widgets import (
    COMPOSER_CONTROL_SIZE, ContextRing, DropdownButton, NoWheelComboBox, PageStack, PaneToggle, ReflowRow, SendStopButton, ShrinkableLabel,
    SlidingPane, ThinkButton, round_popup, style_combo_popup, STYLE
)
from .modal import ModalOverlay
from .model_picker import ModelPicker
from .loading_prompt import LoadingPrompt
from . import theme
from .theme import COLORS as C
from .ui_helpers import fit_combo, label, button, segmented_bar, friendly
from .secondary_pages import GENERATION_PAGES, SecondaryPagesMixin
from .workspace_management import WorkspaceManagementMixin
from .training_ui import TrainingMixin
from .model_management import ModelManagementMixin
from .generation_panel import GENERATION_WIDTH, GenerationPanelMixin
from .chat_media import ChatMediaMixin


SIDEBAR_WIDTH = GENERATION_WIDTH
COMPACT_SIDEBAR = 230
# Side panels the person can hide: side -> the saved preference that says it is hidden. The sidebar can be hidden on any
# screen; the generation panel only exists on Chat and Compare, and its button is on Chat.
PANES = {"left": "hide_sidebar", "right": "hide_generation"}
GREETINGS = ("Welcome", "What\u2019s up next?", "What are we making today?", "Ready when you are", "What\u2019s on your mind?",
             "Let\u2019s get started", "What shall we explore?", "Good to see you")
SUGGESTIONS = ("Write a fantasy story", "Explain how black holes work", "Make me an email template", "Plan a trip to Rome",
               "Teach me a card trick", "Brainstorm names for a caf\u00e9", "Give me a beginner workout", "Explain recursion simply",
               "Write a poem about the sea", "Summarize the plot of Hamlet", "Help me learn some Spanish", "Suggest a quick dinner",
               "Draft a polite apology", "Tell me a fun space fact", "Describe a futuristic city", "Explain how vaccines work",
               "Run a locked-room mystery", "Design a floating city", "Play a text adventure with me", "Teach me SQL with a café",
               "Build a tiny browser game", "Invent a board game for two", "Turn my notes into flashcards", "Give me a mock interview",
               "Explain DNS as a detective story", "Challenge me to debug Python", "Plan a zero-waste week", "Draw a pixel art spaceship",
               "Plan a weekend maker project", "Simulate a Mars rescue mission", "Tell a story through receipts", "Make a three-clue puzzle",
               "Help me outline a podcast", "Quiz me on world flags", "Pack for a winter in Iceland", "Give me a quick sketch challenge",
               "Create a haunted house tour", "Coach me through a debate", "Design an escape room", "Teach me to read a star chart",
               "Build a budget spreadsheet", "Find patterns in my CSV", "Turn a recipe into a shopping list", "Plan a photo scavenger hunt",
               "Write a time-loop radio drama", "Invent a language for robots", "Explain music theory with pizza", "Show me a Git rescue drill")


class MainSidebar(QFrame):
    def sizeHint(self):
        hint = super().sizeHint()
        hint.setWidth(SIDEBAR_WIDTH)
        return hint


class ChatPage(QWidget):
    """Route wheel input in the empty chat margins through the ordinary transcript scrolling path."""
    def wheelEvent(self, event):
        view = self.transcript
        if view.isVisibleTo(self):
            pos = view.mapFromGlobal(event.globalPosition())
            if pos.x() < 0 or pos.x() >= view.width() or self.childAt(event.position().toPoint()) is None:
                view.wheelEvent(event)
                return
        super().wheelEvent(event)


class MainWindow(ComparisonMixin, ChatControls, ChatSidebarMixin, ChatActionsMixin, WorkspaceManagementMixin, ModelManagementMixin,
                 GenerationPanelMixin, ChatMediaMixin, TrainingMixin, SecondaryPagesMixin, QMainWindow):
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
        self.statusBar().messageChanged.connect(self._status_visibility)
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
        overlay.focus_page()
        loop.exec()
        if not overlay.form.result():
            self.close()
            return None
        return overlay.form.path

    def _initialize(self, state_dir=None, binary=None):
        setup, self.home_overlay = self.home_overlay, None
        if setup and not setup.pending:
            setup.hide()
            setup.deleteLater()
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
        self.preferences.pop("live_tool_previews", None)
        self.preferences.pop("ctrl_enter", None)
        for key in ("default_tools", "hidden_tools"):
            tools = self.preferences.get(key)
            if isinstance(tools, list): self.preferences[key] = agent_tools.migrated_keys(tools)
        terminal.migrate_preferences(self.preferences)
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
        self.pending_memos = []                 # unsent WAV bytes stay in memory
        self._draft_memos = {}
        self.runtimes = RuntimeManager(self.state_dir, lambda: self.preferences.get("llama_server_path", ""), self._set_llama_path, self,
                                       runtime_dir=None if state_dir else storage.ROOT / "Runtimes",
                                       get_active=lambda: self.preferences.get("llama_runtime", ""), set_active=self._set_llama_runtime,
                                       discover=discover_release, get_latest=lambda: self.preferences.get("runtime_latest"), set_latest=self._set_runtime_latest,
                                       get_channel=lambda: self.preferences.get("runtime_channel", "release"), set_channel=self._set_runtime_channel)
        self.engine = BackendRouter(self, binary=binary, resolver=self.runtimes.resolve)
        self.speech_packages = SpeechPackages(Path(state_dir) if state_dir else storage.ROOT, self)
        self.speech_packages.changed.connect(self._refresh_speech_card)
        self.speech_packages.record.connect(lambda record: self.downloads_page.upsert(record))
        self.speech_packages.progress.connect(lambda key, done, total: self.downloads_page.progress(key, done, total))
        self.flow = ToolFlow(self)                   # runs the tools a reply asks for
        self.engine.delta.connect(self._delta)
        self.engine.started.connect(self._generation_started)
        self.engine.finished.connect(self._finished)
        self.engine.failed.connect(self._failed)
        self.prompt_bar = QProgressBar()
        self.prompt_bar.setFixedSize(132, 12)
        self.prompt_bar.setTextVisible(False)
        self.prompt_bar.setAccessibleName("Prompt processing")
        self.statusBar().addPermanentWidget(self.prompt_bar)
        self.prompt_bar.hide()
        self.load_timer = QTimer(self, interval=500)
        self.load_timer.timeout.connect(self._update_loading_feedback)
        self.load_cancel = button("Cancel loading", self._eject_model)
        self.load_cancel.setProperty("compact", True)
        self.load_meter = QProgressBar()
        self.load_meter.setRange(0, 0)
        self.load_meter.setFixedSize(132, 12)
        self.load_meter.setTextVisible(False)
        self.load_meter.setAccessibleName("Model loading progress")
        self.engine.load_progress.connect(self._model_load_progress)
        for control in (self.load_meter, self.load_cancel):
            self.statusBar().addPermanentWidget(control)
            control.hide()
        self.engine.prompt_progress.connect(self._prompt_progress)
        self.engine.token_progress.connect(self._token_progress)
        self.engine.state_changed.connect(self._engine_state)
        self.engine.audio.connect(self._audio_ready)
        self.engine.ready.connect(self._engine_ready)
        self.engine.loaded.connect(self._model_loaded)
        self.engine.thinking.connect(self._thinking_delta)
        self.engine.tool_delta.connect(self.flow.tool_delta)
        self.engine.unloaded.connect(self._model_unloaded)
        self.runtimes.changed.connect(self._update_welcome)
        self._build()
        self.clocks = TimerPanel(self)
        self._pane_shortcuts = [QShortcut(QKeySequence(keys), self, activated=lambda side=side: self._toggle_pane(side))
                                for side, keys in (("left", "Ctrl+B"), ("right", "Ctrl+Shift+B"))]
        self._install_commands()
        self.clocks.restore()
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
        if setup and setup.pending: setup.activate_downloads()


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
        sidebar = self.sidebar = MainSidebar()
        sidebar.setObjectName("sidebar")
        sidebar.setMinimumWidth(COMPACT_SIDEBAR)
        sidebar.setMaximumWidth(SIDEBAR_WIDTH)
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
        self.search_progress = label("Searching saved chats…", "muted")
        self.search_progress.hide()
        chat_box.addWidget(self.search_progress)
        self.chat_list.itemClicked.connect(self._jump_search_result)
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
        for number, title in ((5, "Settings"), (7, "My models"), (8, "Find models"), (9, "Downloads"),
                              (6, "Runtimes"), (10, "Tools"), (4, "Documentation")):
            nav_button(more_box, number, title)
        more_box.addStretch(1)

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
        self.left_pane = SlidingPane(sidebar, left=True)
        layout.addWidget(self.left_pane)
        self.pages = PageStack(); layout.addWidget(self.pages, 1)
        self._build_chat()
        if not self.home_overlay:
            self._build_pages()
        self._build_generation(layout)

    def _prompt_progress(self, processed, total, cached):
        if self.operation not in ("compare", "chat") or not 0 <= processed <= total or total <= 0: return
        if self.operation == "chat" and not self.flow.chats.active and self._live_prompt != total:
            self._live_prompt = total
            self._live_generated = 0
            self._live_offset = self._reply_length()
            if self._viewing_reply(): self._update_context(live=True)
        self.prompt_bar.setRange(0, total)
        self.prompt_bar.setValue(processed)
        self.prompt_bar.show()
        cache = f" · {cached:,} cached" if cached else ""
        self.statusBar().showMessage(f"Processing prompt · {processed * 100 // total}% · {processed:,} / {total:,} tokens{cache}")

    def _engine_state(self, text):
        self.prompt_bar.hide()
        if self.operation == "load":
            self.load_stage = text
            self._update_loading_feedback()
        else: self.statusBar().showMessage(text)
        if text.startswith("Speaking\u2026") and self.operation == "chat":          # the reply's text is written: its audio is what is still coming
            message = self._active_message()
            if message is not None and not message.get("audio"): message["audio_pending"] = True; self._render_active()

    def _page(self, title):
        page = QWidget(); box = QVBoxLayout(page); box.setContentsMargins(30,28,30,24); box.setSpacing(16)
        box.addWidget(label(title,"title"))
        return page, box

    def _build_chat(self):
        page = ChatPage(); box = QVBoxLayout(page); box.setContentsMargins(30,28,30,24); box.setSpacing(16)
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
        def center_column(widget, stretch=0, layout=box):
            row = QHBoxLayout()
            row.addWidget(widget)
            layout.addLayout(row, stretch)

        self.chat_content = QStackedWidget()
        page.transcript = self.transcript = Transcript(actions=True); self.chat_content.addWidget(self.transcript)
        column_width = 1080
        self.chat_content.setMaximumWidth(column_width)
        self.ticks = MessageTicks(self.transcript)
        self.find_bar = FindBar(self.transcript)
        self.chat_actions.insertWidget(1, self.find_bar)
        if not self.home_overlay:
            self._build_modals()
            self.transcript.set_media(self.chat_dir, self.audio)
        self.transcript.save_clip.connect(self._save_audio)
        self.transcript.presented_action.connect(self._presented_action)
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
        self._greeting, self._welcome_active = "", False
        self.chat_content.addWidget(welcome); center_column(self.chat_content, 1)
        self.composer_panel = QFrame(); self.composer_panel.setObjectName("composerPanel")
        panel = QVBoxLayout(self.composer_panel); panel.setContentsMargins(12,10,12,10); panel.setSpacing(6)
        self.composer = Composer(auto_size=True); self.composer.setObjectName("messageInput"); self.composer.setPlaceholderText("Enter a Message…")
        self.composer.submitted.connect(self._send_chat)
        self.attachment_strip = AttachmentStrip(); self.attachment_strip.removed.connect(self._remove_attachment)
        self.composer.files_added.connect(self._attach)
        self.speech_status = ShrinkableLabel("")
        self.speech_status.setObjectName("composerHint")
        self.speech_cancel = LineIconButton("close", 24)
        self.speech_cancel.setToolTip("Cancel speech")
        self.speech_cancel.setAccessibleName("Cancel speech")
        speech_row = QHBoxLayout()
        speech_row.addWidget(self.speech_status, 1)
        self.read_back = QPushButton("−10 s")
        self.read_pause = LineIconButton("pause", 28, circle=True)
        self.read_forward = QPushButton("+10 s")
        for control, tip in ((self.read_back, "Go back 10 seconds"), (self.read_pause, "Pause reading"),
                              (self.read_forward, "Go forward 10 seconds")):
            if control is not self.read_pause:
                control.setObjectName("readingSkip")
                control.setFocusPolicy(Qt.FocusPolicy.TabFocus)
                control.setFixedSize(62, 28)
            control.setAccessibleName(tip)
            control.setToolTip(tip)
            control.setCursor(Qt.CursorShape.PointingHandCursor)
            control.hide()
            speech_row.addWidget(control)
        self.memo_finish = QPushButton("Finish recording")
        self.memo_finish.setProperty("compact", True)
        self.memo_finish.hide()
        speech_row.addWidget(self.memo_finish)
        speech_row.addWidget(self.speech_cancel)
        panel.addLayout(speech_row)
        panel.addWidget(self.attachment_strip); panel.addWidget(self.composer)
        self.response_controls = QWidget(); self.response_controls.setObjectName("responseControls")
        actions = QHBoxLayout(self.response_controls); actions.setContentsMargins(0,0,0,0); actions.setSpacing(6)
        self.send_button = SendStopButton(); self.send_button.clicked.connect(self._send_or_stop); actions.addWidget(self.send_button)   # "Send" until a reply is being written, then "Stop"
        self.send_button.setProperty("compact",True)
        # The model picker's button sits just left of Send, the way the Think button sits at the other end of the row: both are choices about the next reply.
        self.model_button = DropdownButton(compact=True); self.model_button.clicked.connect(self._open_model_picker)
        self.model_button.setFixedHeight(self.send_button.sizeHint().height())
        self.think_button = ThinkButton(); self.think_button.setChecked(self.preferences.get("thinking",False) is True)
        self.think_button.toggled.connect(lambda _on: self._save_preferences()); self._think_cache = {}
        self.think_button.level_changed.connect(lambda _level: self._save_preferences()); self.think_button.level_changed.connect(lambda _level: self._sync_thinking_combo())
        self.think_button.toggled.connect(lambda _on: self._sync_thinking_combo())      # Medium -> High does not toggle the button
        # Always on screen: the share of the model's context window the chat uses, with the exact count on hover.
        self.context_label = ContextRing()
        self._engine_context = {}
        self._live_prompt = self._live_generated = None
        self._live_offset = self._prompt_estimate = 0
        self.attach_button = LineIconButton("plus", COMPOSER_CONTROL_SIZE, circle=True)
        self.attach_button.setAccessibleName("Add attachment")
        self.attach_button.clicked.connect(self._attachment_menu)
        self.voice_button = LineIconButton("speaker", COMPOSER_CONTROL_SIZE, circle=True)
        self.voice_button.setCheckable(True)
        self.voice_button.setAccessibleName("Read replies out loud")
        self.voice_button.toggled.connect(self._voice_toggled)
        self.mic_button = LineIconButton("microphone", 36, circle=True)
        for widget in (self.mic_button, self.speech_status, self.speech_cancel): widget.hide()
        if not self.home_overlay: self.speech = SpeechController(self)
        footer = ReflowRow([self.attach_button, self.think_button, self.voice_button, self.context_label],
                           [self.model_button, self.mic_button, self.response_controls], spacing=10, allow_elision=True)
        footer.start.setSpacing(5)
        footer.setObjectName("responseControls")
        panel.addWidget(footer)
        # The gap below the buttons belongs to their viewport so they slide flush to the next row.
        footer_stack = QVBoxLayout()
        footer_stack.setSpacing(0)
        box.addLayout(footer_stack)
        self.suggestion_row = SuggestionRow(box.spacing())
        self.suggestion_row.picked.connect(self._use_starter)
        self.suggestion_row.setMaximumWidth(column_width)
        self.suggestion_row.hide()
        center_column(self.suggestion_row, layout=footer_stack)
        controls = QVBoxLayout()
        controls.setSpacing(box.spacing())
        footer_stack.addLayout(controls)
        self.composer_panel.setMaximumWidth(column_width)
        if not self.home_overlay:
            self._build_turn_controls()
            self.turn_bar.setMaximumWidth(column_width)
            center_column(self.turn_bar, layout=controls)
            self.question_prompt = QuestionPrompt()
            self.question_prompt.setMaximumWidth(column_width)
            self.question_prompt.answered.connect(self.flow.answer)
            center_column(self.question_prompt, layout=controls)
        center_column(self.composer_panel, layout=controls)
        if self.home_overlay: return
        self.suggestion_timer = QTimer(self); self.suggestion_timer.setInterval(8000); self.suggestion_timer.timeout.connect(self._rotate_suggestions)

    def _build_modals(self):
        self.model_picker = ModelPicker(self); self.model_picker.setGeometry(self.rect())
        self.loading_prompt = LoadingPrompt(self)
        self.loading_prompt.setGeometry(self.rect())
        self.loading_prompt.confirmed.connect(self._load_with_options)
        self.loading_prompt.closed.connect(self._picker_closed)
        self.model_picker.loading_settings.setChecked(self.preferences.get("show_loading_settings") is True)
        self.model_picker.loading_settings.toggled.connect(self._toggle_loading_prompt)
        for key, attr in (("favorite_models", "favorites"), ("recent_models", "recent")):
            paths = self.preferences.get(key)
            if isinstance(paths, list): setattr(self.model_picker, attr, [p for p in paths if isinstance(p, str)])
        self.model_picker.favorites_changed.connect(self._save_favorites)
        self.model_picker.find_requested.connect(lambda: self._show_page(8))
        style_combo_popup(self.model_picker.filter)
        self.model_picker.picked.connect(self._select_model)
        self.model_picker.eject_requested.connect(self._eject_model)
        self.model_picker.settings_requested.connect(self._edit_loaded_model)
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
        self.runtime_prompt.runtimes_requested.connect(self._show_chat_runtimes)
        self.runtime_prompt.closed.connect(lambda: setattr(self,"_runtime_model",""))
        self.runtimes.progress.connect(self.runtime_prompt.show_progress)
        self.runtimes.install_failed.connect(self.runtime_prompt.show_error)
        self.runtimes.changed.connect(self._runtimes_changed)
        self.runtimes.changed.connect(self._runtimes_changed_for_downloads)
        self.runtimes.progress.connect(self._runtime_progress)
        self.runtimes.install_failed.connect(self._runtime_failed)
        self.close_prompt = ClosePrompt(self); self.close_prompt.setGeometry(self.rect())
        self.close_prompt.confirmed.connect(self._close_anyway)
        self.history_prompt = ClosePrompt(self)
        self.history_prompt.confirmed.connect(self._discard_and_close)
        self._discard_unsaved = False
        self.terminal_consent = TerminalConsent(self)
        self.terminal_consent.setGeometry(self.rect())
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
        self.swap_models = button("⇄", self._swap_models)
        self.swap_models.setAccessibleName("Swap models")
        self.swap_models.setToolTip("Swap models")
        self.swap_models.setFixedWidth(40)
        row.addWidget(label("Model A")); row.addWidget(self.compare_a,1)
        row.addWidget(self.swap_models)
        row.addWidget(label("Model B")); row.addWidget(self.compare_b,1); box.addLayout(row)
        self._comparison_toolbar(box)
        self.compare_hint = label("Both models answer the same prompt, one at a time, using the same generation settings.","muted"); self.compare_hint.setWordWrap(True); box.addWidget(self.compare_hint)
        self.compare_prompt = Composer(); self.compare_prompt.setMaximumHeight(105); self.compare_prompt.setPlaceholderText("Enter a prompt to compare both models…"); self.compare_prompt.submitted.connect(self._start_compare); box.addWidget(self.compare_prompt)
        split = QSplitter(); self.compare_views = []
        for name in ("A", "B"):
            container = QWidget(); col = QVBoxLayout(container); col.setContentsMargins(8 if name == "B" else 0, 0, 8 if name == "A" else 0, 0)
            self._result_controls(col, len(self.compare_views))
            view = Transcript(); col.addWidget(view,1); self.compare_views.append(view); split.addWidget(container)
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
        self._comparison_state(enabled)

    SECTION_OF_PAGE = {0: 0, 2: 1, 3: 1, 1: 1, 4: 2, 5: 2, 6: 2, 7: 2, 8: 2, 9: 2, 10: 2}  # page index -> sidebar section

    def _open_section(self, section):
        self._show_page(self.section_last[section])

    def _show_page(self,index):
        self.jobs.cancel("workspace-picker")
        if index != 0: self.speech.cancel()
        self.pages.setCurrentIndex(index)
        self.panel_bar.setVisible(index == 0)
        self._select_panel(self._chat_panel if index == 0 else 0)
        self._apply_panes()
        section = self.SECTION_OF_PAGE[index]; self.section_last[section] = index
        for i, seg in enumerate(self.sections): seg.setChecked(i==section)
        self.section_stack.setCurrentIndex(section)
        if section == 1: self._refresh_runs()
        if index == 5:
            self._refresh_workspace_summary()
        if index == 6: self._refresh_speech_card()
        if index == 7: self._refresh_library()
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
        sidebar = 0 if self._pane_hidden("left") else COMPACT_SIDEBAR
        return self.width() - sidebar - GENERATION_WIDTH < PageStack.MIN_WIDTH

    def _fit_panes(self, *, animate=False):
        # Keep the original compact layout on half-width screens.
        available = self.width() - GENERATION_WIDTH - PageStack.MIN_WIDTH
        width = max(COMPACT_SIDEBAR, min(SIDEBAR_WIDTH, available))
        self.left_pane.reveal(not self._pane_hidden("left"), width, animate=animate)
        shown = self.pages.currentIndex() in GENERATION_PAGES and not self._pane_hidden("right") and not self._generation_squeezed()
        self.right_pane.reveal(shown, GENERATION_WIDTH, animate=animate)
        squeezed = self.pages.currentIndex() in GENERATION_PAGES and self.preferences.get(PANES["right"]) is not True and self._generation_squeezed()
        for toggle in self.generation_toggles: toggle.set_open(not squeezed and self.preferences.get(PANES["right"]) is not True)

    def _apply_panes(self, *, animate=False):
        self._fit_panes(animate=animate)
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
        self._save_preferences()
        self._apply_panes(animate=self._motion_allowed())

    def _motion_allowed(self):
        hints = QGuiApplication.styleHints()
        reduced = hasattr(hints, "accessibility") and hints.accessibility().motionPreference() == Qt.MotionPreference.ReducedMotion
        return self.isVisible() and not reduced

    def _update_chat_actions(self):
        """The ⋯ menu and Save Chat only make sense once a chat has messages; Save Chat only for temporary chats."""
        chat = self.current_chat
        has_messages = bool(chat and chat.get("messages"))
        self.chat_menu_button.setVisible(has_messages)
        self.save_chat_button.setVisible(has_messages and bool(chat.get("temporary")))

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
        if "my_models_page" in vars(self): self.my_models_page.search_icon.setIcon(sidebar_icon("search"))
        self.send_button.restyle()
        if "settings_page" in vars(self):
            self.settings_page.about_card.refresh_icons()
            self.settings_page.storage_card.refresh_icons()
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

    def _status_visibility(self):
        bar = self.statusBar()
        visible = bar.currentMessage() not in ("", "Ready") or bool(getattr(self, "clocks", None) and (self.clocks.items or self.clocks.unread))
        bar.setVisible(visible)

    def _update_status(self):
        if self.training_active: state, title = "busy", f"Training \u00b7 {self.progress.value()//10}%"
        elif self._busy and self.flow.asking: state, title = "busy", "Awaiting answer"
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
        model = self.active_model
        replay = bool(model and backend_kind(model) == "gguf" and self.agent_tools.enabled_keys)
        return context_usage.retained_usage(messages, model, self._model_name(model) if model else "",
                                            self._context_window(), replay, self.preferences.get("inline_documents", True))

    def _begin_context(self, prompt, settings):
        # Each tool continuation has a new prompt, even if the server skips progress.
        self._live_prompt = self._live_generated = None
        self._live_offset = self._reply_length()
        self._prompt_estimate = context_usage.request_estimate(prompt, settings)

    def _reply_length(self):
        message = self._active_message() or {}
        return len(message.get("content", "")) + len(message.get("thinking", "")) + self.flow.draft_chars()

    def _token_progress(self, count):
        if self.flow.chats.active: return
        if self.operation != "chat": return
        self._live_generated = count
        if self._viewing_reply(): self._update_context(live=True)

    def _current_context_usage(self):
        message = self._active_message() if self.operation == "chat" and self._viewing_reply() else None
        if message and message.get("status") == "generating":
            # Older engines may only report exact completion counts at the end.
            # Keep live estimates out of history and tool inputs.
            generated = self._live_generated
            if generated is None:
                generated = max(0, self._reply_length() - self._live_offset + 3) // 4
            estimated = self._live_prompt is None or (self._live_generated is None and generated > 0)
            used = (self._live_prompt if self._live_prompt is not None else self._prompt_estimate) + generated
            omitted = message.get("dropped_messages", 0) // 2
            recorded = message.get("context_length", 0)
        else:
            used, estimated, omitted, recorded = self._context_usage()
        return used, estimated, omitted, self._context_window() or recorded

    def _update_context(self, *, live=False):
        used, estimated, omitted, window = self._current_context_usage()
        if window:
            tip = f"{'About ' if estimated else ''}{used:,} / {window:,} tokens" + (" (estimated)" if estimated else "")
        elif used:
            tip = f"About {used:,} tokens (estimated). Load a model to see how much of its context window that is."
        else:
            tip = "Load a model to see its context window."
        if omitted: tip += f" \u00b7 {omitted} older exchange{'s' if omitted != 1 else ''} left out to make room"
        self.context_label.set_usage(used, window, tip)
        self._omitted = omitted
        if hasattr(self, "context_popup") and self.context_popup.isVisible():
            self.context_popup.refresh_current(used, estimated, omitted, window)
            if not self.context_popup.refresh.isActive(): self.context_popup.refresh.start()
        if not live:
            self.tools.refresh()
            self._refresh_turn()

    def _show_chat_content(self):
        chat = self.current_chat
        if chat and not chat.get("messages") and not self.transcript.task_messages and not self.transcript.queued_messages: index = 1 if chat.get("temporary") else 2   # notice / welcome
        else: index = 0
        self.chat_content.setCurrentIndex(index)
        entering = index == 2 and not self._welcome_active
        self._welcome_active = index == 2
        if entering: self._enter_welcome()
        self.suggestion_row.setVisible(self._welcome_active)
        if entering: self.suggestion_timer.start()
        elif not self._welcome_active: self.suggestion_timer.stop()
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
        self.suggestion_row.reset(random.sample(SUGGESTIONS, len(SUGGESTIONS)))

    def _rotate_suggestions(self):
        if self._welcome_active and not self.composer.toPlainText() and not self.composer.live_dictation:
            self.suggestion_row.advance(animate=self._motion_allowed())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "right_pane") and event.size().width() != event.oldSize().width():
            self._fit_panes()
        for overlay in self.findChildren(ModalOverlay, options=Qt.FindChildOption.FindDirectChildrenOnly):
            overlay.setGeometry(self.rect())
        if hasattr(self, "instance_notice"):
            self.instance_notice.move((self.width() - self.instance_notice.width()) // 2, 80)

    def watch_launches(self):
        """Only the window holding this home's lock handles requests to bring it forward."""
        self.instance_notice = label(f"{APP_NAME} is already open.", "instanceNotice")
        self.instance_notice.setParent(self)
        self.instance_notice.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.instance_timer = QTimer(self, singleShot=True, interval=4500)
        self.instance_timer.timeout.connect(self.instance_notice.hide)
        self.launch_request = _launch_request(self.state_dir, QApplication.applicationPid())
        self.launch_watcher = QFileSystemWatcher(self)
        self.launch_watcher.directoryChanged.connect(self._check_launch)
        self.launch_watcher.addPath(str(self.state_dir))
        self._check_launch()  # A second launch may have arrived during startup.

    def _check_launch(self):
        try:
            self.launch_request.rmdir()
        except OSError:
            return
        if self.isMinimized():
            self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
        self.raise_()
        self.activateWindow()
        QApplication.alert(self)
        self.instance_notice.adjustSize()
        self.instance_notice.move((self.width() - self.instance_notice.width()) // 2, 80)
        self.instance_notice.show()
        self.instance_notice.raise_()
        self.instance_timer.start()

    def _use_starter(self, prompt):
        if self.composer.live_dictation: return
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
        if "tools_page" in vars(self): self.tools_page.limit_spin.setValue(value)
        self._sampling_save.start(600)

    def _set_busy(self,busy):
        self._busy = busy
        self._update_loading_feedback()
        if busy: self._engine_error = False
        enabled = not busy and not self.training_active
        generating = busy and self.operation=="chat"
        self.send_button.set_mode("stop" if generating else "send")      # one button: Stop while a reply is written, Send otherwise
        self.send_button.setEnabled(generating or enabled)
        if not busy and self.operation != "chat" and self.reply_chat is not None:
            self.reply_chat = None
            self._update_context()
        locked = self._navigation_locked()
        for widget in (self.new_chat_button,self.temporary_chat_button): widget.setEnabled(not locked)     # other chats can be opened while a reply is written; the search box and each ⋯ menu stay live too
        self.chat_list.set_selection_locked(locked)       # not disabled: each chat's ⋯ menu must keep working while a reply is written
        self.speech.refresh()
        self.composer.setReadOnly(self.training_active or self.composer.live_dictation)       # typing ahead is fine while a reply is written or a model loads; sending waits (see _send_chat)
        self._refresh_reply_marks()
        self.model_button.setEnabled(enabled or bool(self._loading_model))       # a loading model can still be cancelled from the picker it opens
        if "compare_run" in vars(self): self._sync_compare_state()
        if "train_start" in vars(self): self.train_start.setEnabled(enabled)
        self._update_eject(); self._update_status(); self._refresh_model_ui(); self._update_apply_state()

    def _send_or_stop(self):
        if self.send_button.mode() == "stop": self._stop()
        else: self._send_chat()

    def _send_chat(self, *, queued_id=None):
        if self.training_active: return
        if self.speech.recording_memo:
            self.statusBar().showMessage("Finish or discard the voice memo before sending.", 3000)
            return
        if self.speech.dictating:
            self.statusBar().showMessage("Finish or cancel dictation before sending.", 3000)
            return
        if self.engine.busy or self._busy:           # what was typed stays in the box until the reply is stopped or done
            if self.composer.toPlainText().strip() or self.pending_memos:
                if self.operation == "chat" and self.reply_chat is not None and not self._viewing_reply(): note = f"Stop the response in \u201c{self._reply_title()}\u201d to send a message here"
                else: note = {"chat": "Stop the current response to send a new message", "load": "Wait for the model to finish loading"}.get(self.operation, "Wait for the current task to finish")
                self.statusBar().showMessage(note)
            return
        model = self.active_model
        if queued_id is None:
            text = self.composer.toPlainText().strip()
            pictures, files, memos = list(self.pending_images), list(self.pending_files), self.pending_memos
        else:
            queue = self._queues[self.current_chat["id"]]
            text = queue[queued_id]
            pictures, files, memos = [], [], []
        if any(item.get("loading") for item in files):
            self.statusBar().showMessage("Wait for the documents to finish loading or remove them before sending.", 3000)
            return
        if not text and not pictures and not files and not memos: return
        if not model: self.statusBar().showMessage("No model is loaded. Pick one with the model button next to Send"); return
        caps = self.abilities
        if memos and not self._can_send_memo():
            self.statusBar().showMessage("Load a model that hears speech or remove the voice memo before sending.")
            return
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
        if memos:
            try: user["audio"] = self._save_memos()
            except OSError as error:
                self.statusBar().showMessage(f"Could not save the voice memo. {error}")
                return
        if pictures: user["images"] = [{k: i[k] for k in ("file", "name", "width", "height")} for i in pictures]
        if files: user["files"] = [dict(f) for f in files]
        reply = self._new_reply(model, settings, plan)
        self.current_chat["messages"].extend([user, reply])
        if self.current_chat["title"]=="New conversation":
            fallback = "Voice memo" if user.get("audio") else "Picture chat" if pictures else "File chat"
            self.current_chat["title"]=" ".join(text.split())[:45] or fallback
        if not self.current_chat.get("temporary") and not any(c["id"]==self.current_chat["id"] for c in self.chats):
            self.chats.insert(0,self.current_chat)
        if queued_id is None:
            self.composer.clear(); self._drafts.pop(self.current_chat["id"], None)
            self.pending_files = []; self._clear_pictures()
        else:
            del queue[queued_id]
            if not queue:
                del self._queues[self.current_chat["id"]]
                self._queue_scope = None
            self._sync_queue(render=False)
        self._run_reply(model, settings)

    def _new_reply(self, model, settings, plan):
        """The empty reply that is written into while the model works."""
        reply = {"role":"assistant","content":"","status":"generating","token_limit":settings["max_new_tokens"],"model_name":self._model_name(model), "context_model":model}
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
        skipped = self._expand_memos(prompt)
        if skipped: chat["messages"][-1]["memos_left_out"] = skipped
        keys = self.tools.enabled_keys
        if keys and settings.get("speech", {}).get("mode") != "speak":
            # The new question and empty reply are already in history. Count the preceding turns only.
            values = self._shared_values(keys, model, settings, self.current_chat["messages"][:-2])
            prompt = shared_context.with_context(prompt, values)
        self._dispatch_reply(chat, model, settings, prompt, offered)

    def _scheduled_reply(self, chat, item):
        """One approved text turn. Never send the open composer's draft or grant new tools."""
        model = item.model
        settings = self._generation_settings(model, base=self._sampling_for(model))
        text = item.request.prompt
        prompt = [{"role": turn["role"], "content": turn.get("content", "")}
                  for turn in storage.prompt_messages(chat["messages"], text)]
        offered = self.agent_tools.configured(chat["id"]) & item.tools & agent_tools.TASK_TOOLS
        chat["model"] = model
        reply = self._new_reply(model, settings, None)
        reply["scheduled_task"] = True
        chat["messages"].extend([{"role": "user", "content": text, "note":"Scheduled task"}, reply])
        self._dispatch_reply(chat, model, settings, prompt, offered, scheduled=True)

    def _dispatch_reply(self, chat, model, settings, prompt, offered, *, scheduled=False):
        self.operation="chat"; self.reply_chat=chat
        prompt = tool_session.expand_history(prompt, replay=bool(offered))     # earlier tool use, as the model can take it
        if offered:
            prompt, settings = self.flow.start(model, prompt, settings, offered)
            if offered & set(agent_tools.WORKSPACE) and not chat.get("workspace_path"): folder_for(chat); self.refresh_workspace_label()
        else: self.flow.end()
        self._begin_context(prompt, settings)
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
        if scheduled:
            self._refresh_reply_marks()
            self._render_active()
            return
        self._show_page(0)
        self._show_chat_content()
        self.transcript.follow_end()
        self.transcript.render(chat["messages"])

    def _generate_reply(self, index):
        """Write the reply to the open chat's last message, which has to be one of yours or the reply to one.

        Generate response: the message has no reply (a branch ends there, or its reply was deleted), so one is added.
        Regenerate: keep the last reply as an alternative and answer the same message with the loaded model
        and the generation settings as they are now. Whatever is typed in the message box is left alone either way.
        """
        chat = self.current_chat; messages = chat["messages"] if chat else []
        if self.training_active: return
        if self.engine.busy or self._busy:
            self.statusBar().showMessage({"chat": "Stop the current response first", "load": "Wait for the model to finish loading"}.get(self.operation, "Wait for the current task to finish")); return
        if not messages or index != len(messages) - 1: return                          # only the end of the chat can be answered again
        asked = index - 1 if messages[index].get("role") == "assistant" else index
        if asked < 0 or messages[asked].get("role") != "user" or not storage.has_user_input(messages[asked]): return
        model = self.active_model
        if not model: self.statusBar().showMessage("No model is loaded. Pick one with the model button next to Send"); return
        text, caps = messages[asked].get("content", ""), self.abilities
        if storage.memo_names(messages[asked]):
            if not self._can_send_memo():
                self.statusBar().showMessage("Load a model that hears speech to answer this voice memo.")
                return
            if any(not self._read_memo(name) for name in storage.memo_names(messages[asked])):
                self.statusBar().showMessage("The voice memo is no longer available.")
                return
        if not text.strip() and not caps["text_out"]: self.statusBar().showMessage("This model needs text to speak"); return
        chat["model"] = model
        settings = self._generation_settings(model)
        try: plan = self._speech_plan(caps)
        except ValueError as error: self.statusBar().showMessage(str(error)); self._fill_speech_controls(); return        # the button then shows the clip as missing
        if plan: settings["speech"] = plan
        reply = self._new_reply(model, settings, plan)
        if asked != index:
            self.speech.message_changed(messages[index])
            choices = self._response_choices(messages[index])
            reply.update(alternatives=choices, version_index=len(choices))
        messages[asked + 1:] = [reply]
        self._run_reply(model, settings)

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
        self._comparison_state(False)
        try: self.engine.generate(model,[{"role":"user","content":self.comparison["prompt"]}],settings)
        except (OSError, RuntimeError) as error: self._failed(str(error))

    def _active_message(self):
        if self.operation=="chat": return self.reply_chat["messages"][-1] if self.reply_chat is not None else None
        if self.operation=="compare": return self.comparison["responses"][self.compare_index]
        return None

    def _render_active(self):
        self._render_timer.stop(); started = time.monotonic()
        if self.operation=="chat":
            if self._viewing_reply():
                self.transcript.render(self.current_chat["messages"], streaming=True)
                if self._live_generated is None: self._update_context(live=True)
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
        if self.flow.chats.active:
            self.flow.chats.active.answer.append(text)
            return
        message=self._active_message()
        if message is not None:
            if message.get("thinking") and "thinking_seconds" not in message:
                message["thinking_seconds"] = round(time.monotonic() - self._think_started, 1)   # the answer has started: thinking is over
            if self.operation=="chat": text = self.flow.text_break(message, "content") + text
            message["content"]+=text; self._request_render()

    def _thinking_delta(self,text):
        if self.flow.chats.active: return
        message=self._active_message()
        if message is not None:
            if not message.get("thinking"): self._think_started = time.monotonic()
            if self.operation=="chat": text = self.flow.text_break(message, "thinking") + text
            message["thinking"] = message.get("thinking","") + text; self._request_render()

    def _generation_started(self,event):
        if self.flow.chats.active: return
        message=self._active_message()
        if self.operation == "chat":
            self._live_generated = None
            self._live_offset = self._reply_length()
            if event.get("prompt_tokens") is not None: self._live_prompt = event["prompt_tokens"]
        if "prompt_tokens" not in event: return      # other backends report context use when the reply finishes
        if message is not None:
            message["prompt_tokens"]=event["prompt_tokens"]; message["dropped_messages"]=event.get("dropped_messages", 0)
            if event.get("context_length"): message["context_length"]=event["context_length"]
        self._note_context_window(event)
        if self.operation=="chat": self._update_context()

    def _finished(self,event):
        self.prompt_bar.hide()
        if self.flow.chats.active:
            self.flow.chats.finish(event=event)
            return
        if self.operation=="load":                   # the only way a load finishes without `loaded` is that it was cancelled
            self.operation=None; self._loading_model=""; self._set_busy(False)
            self.statusBar().showMessage("Model load cancelled"); return
        if self.operation=="chat":
            if event.get("tool_calls"):
                # Preserve this round's final usage while the user reviews a call.
                if event.get("prompt_tokens") is not None: self._live_prompt = event["prompt_tokens"]
                if event.get("generated_tokens") is not None: self._live_generated = event["generated_tokens"]
                if self._viewing_reply(): self._update_context(live=True)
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
        if message.get("memos_left_out"):
            n = message["memos_left_out"]
            message["note"] += f" · {n} voice memo{'s' if n != 1 else ''} left out"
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
            if not self._save_comparison():
                self._batch.clear()
                self.operation = None
                self._set_busy(False)
                return
            if self._batch and not self.compare_cancelled and reason != "cancelled":
                QTimer.singleShot(0, self, self._advance_batch)
                return
        task_chat = self.reply_chat if message.get("scheduled_task") else None
        self._finish_queue(reason not in ("cancelled", "length") and not self._closing)
        self.operation=None; self._set_busy(False)
        unseen = message.get("files_unseen") if message is not None else None
        if unseen:
            names = ", ".join(unseen[:3]) + ("\u2026" if len(unseen) > 3 else "")
            self.statusBar().showMessage(f"The model did not see {names}. Turn on Read files in Tools so it can open attached files")
        else: self.statusBar().showMessage("Response stopped" if reason=="cancelled" else "Ready")
        if away is not None: self.statusBar().showMessage(f"{'Stopped replying' if reason=='cancelled' else 'Finished replying'} in \u201c{away.get('title') or 'Conversation'}\u201d")
        if task_chat is not None:
            self.clocks.completed(task_chat, message["status"])

    def _failed(self,error):
        self.prompt_bar.hide()
        if self.flow.chats.active:
            self.flow.chats.finish(error=error)
            return
        self._finish_queue(False)
        self.flow.end()
        message=self._active_message()
        if message is not None:
            message.pop("audio_pending", None); message.update(status="failed",note=error); self._render_active()
            if self.operation=="chat":
                self._save_chats(self.reply_chat)
                if message.get("scheduled_task"): self.clocks.completed(self.reply_chat, "failed")
            else: self._save_comparison()
        self.operation=None; self._loading_model=""; self._set_busy(False); self._engine_error=True; self._update_status(); self.statusBar().showMessage(error)

    def _stop(self):
        self._finish_queue(False)
        self.compare_cancelled=True
        if self.operation == "compare" and self._batch and not self.engine.busy and self.compare_index == 1 and self._active_message().get("status") == "complete":
            self._batch.clear()
            self.operation = None
            self._set_busy(False)
            self.statusBar().showMessage("Batch stopped")
            return
        if self.flow.active: self.flow.abort()
        else:
            if self.flow.chats.active: self.flow.chats.cancel_requested = True
            self.engine.cancel()

    def _save_comparison(self):
        self.export_compare.setEnabled(True)
        try:
            atomic_json(self.chat_dir/"comparisons"/(self.comparison["id"]+".json"),self.comparison)
            return True
        except OSError as error:
            self.statusBar().showMessage(f"Could not save comparison: {error}")
            return False

    def _export_compare(self):
        if not self.comparison: return
        path,_=QFileDialog.getSaveFileName(self,"Export comparison","trance-comparison.json","JSON (*.json)")
        if path:
            try: atomic_json(Path(path),self.comparison)
            except OSError as error: self.statusBar().showMessage(str(error))

    def _start_training(self):
        self._review_training(start=True)

    def _launch_checked_training(self, config):
        if self.engine.busy or self.flow.active: self.train_message.setText("Stop generation before starting training."); return
        try:
            validate_config(config)
            def launch():
                self._set_busy(False)
                try:
                    self._attach_training(launch_training(config))
                    self.train_message.setText("Training continues if you close this window. Stop & save checkpoint ends the run safely.")
                except (ValueError, OSError, RuntimeError) as error:
                    self.train_message.setText(str(error))
            self._set_busy(True)
            self.speech.release()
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
            if not isinstance(status, dict): raise ValueError("Invalid training status file")
            active=run_alive(status)
            if active != self.training_active:
                self.training_active=active; self._set_busy(self.engine.busy or self.flow.active)
                if not active:
                    self.refresh_models()
                    self._notify_training(status)
                self._refresh_runs()
            if "chart" in vars(self):
                self._render_training(status, active)
            self._update_status()
        except (ValueError, OSError, KeyError, TypeError, OverflowError, RecursionError) as error:
            if "train_message" in vars(self): self.train_message.setText(str(error))
            else: self.statusBar().showMessage(str(error))

    # ---- downloads ---------------------------------------------------------------------------------------------------

    def _save_downloads(self):
        self.preferences["downloads"] = self.downloads_page.records(); self._save_preferences()

    def _resume_download(self, record):
        if not self.find_models_page.resume_download(record): self.statusBar().showMessage("That download cannot be resumed from here. Open Find models to start it again.")

    def _cancel_download(self, record_id):
        if record_id.startswith("speech:"): self.speech_packages.cancel(record_id)
        elif record_id.startswith("runtime:"): self.runtimes.cancel_install()
        else: self.find_models_page.cancel_download(record_id)

    def _downloads_running(self) -> bool:
        return (("find_models_page" in vars(self) and self.find_models_page.downloading())
                or self.runtimes.installing or self.speech_packages.worker is not None)

    def _training_running(self) -> bool:
        for path in (storage.TRAINING / "runs").glob("*/status.json"):
            try:
                if run_alive(read_json(path, {})): return True
            except (OSError, ValueError, RecursionError):
                continue
        return False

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
        return next((r["id"] for r in self.downloads_page.records() if r["id"].startswith("runtime:")), "")

    def _discard_and_close(self):
        self._discard_unsaved = True
        try:
            self.close()
        finally:
            self._discard_unsaved = False

    def closeEvent(self,event):
        if self.home_overlay:
            if self.home_overlay.isVisible(): self.home_overlay.form.reject()
            event.accept()
            return
        if not self._discard_unsaved:
            # Verify pending changes before stopping workers. An active reply may have grown
            # since its initial save, even when no earlier write has failed.
            saved = self.operation != "chat" or self._save_chats(self.reply_chat)
            if not saved or not self._save_chats():
                self._close_confirmed = False
                event.ignore()
                self.history_prompt.setGeometry(self.rect())
                self.history_prompt.unsaved(self.statusBar().currentMessage(), self._downloads_running())
                return
            if not self._close_confirmed and self._downloads_running():
                event.ignore(); self.close_prompt.ask(self.downloads_page.active()); return
        self._close_confirmed = False
        if not self.flow.shutdown():
            event.ignore()
            return
        self._closing=True
        self.clocks.shutdown()
        self.speech.close()
        self.speech_packages.close()
        self.timer.stop()
        self.jobs.close()
        self.search_index.close()
        self.updater.shutdown()
        if "downloads_page" in vars(self):
            self.downloads_page.pause_active("Stopped when the app closed. Resume continues from where it left off.")
        if self.operation:
            message=self._active_message()
            if message is not None: message.update(status="cancelled",note="Stopped when the application closed")
            if self.operation=="compare": self._save_comparison()
            if self.operation=="chat": self._save_chats(self.reply_chat)
        if "find_models_page" in vars(self): self.find_models_page.shutdown()
        self.engine.close(); self.runtimes.close(); self._save_chats()
        self._save_preferences()
        event.accept()


# An empty directory is an atomic, per-home signal. It carries no commands or user data.
def _launch_request(state, pid):
    return state / f".studio-activate-{pid}"


def _request_activation(state, lock):
    owner = lock.getLockInfo()
    if not owner or owner[0] <= 0: return False
    request = _launch_request(state, owner[0])
    try:
        request.mkdir(exist_ok=True)
        # Older builds do not acknowledge requests. Keep their original fallback message.
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            if not request.exists(): return True
            time.sleep(0.03)
        request.rmdir()
    except FileNotFoundError:
        return True
    except OSError:
        pass
    return False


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
            if lock.error() != QLockFile.LockError.LockFailedError or not _request_activation(storage.STATE, lock):
                QMessageBox.information(None, APP_NAME, f"{APP_NAME} is already open. Use the existing window.")
            return 0
    # Layout captures never overwrite live conversation history or preferences.
    capture_state=tempfile.TemporaryDirectory(prefix="trance-layout-") if args.screenshot else None
    if window:
        # The first download commits the home just like Finish. Keep setup
        # over the same window while the ordinary download managers take over.
        window._initialize()
    else:
        window=MainWindow(state_dir=Path(capture_state.name) if capture_state else None)
    if home_override: window.settings_page.storage_card.set_override()
    window.show(); window._show_page(("chat","compare","training","configs","docs","settings","runtimes","models","find","downloads").index(args.page))
    if lock: window.watch_launches()
    if args.screenshot:
        def capture():
            args.screenshot.parent.mkdir(parents=True,exist_ok=True)
            window.grab().save(str(args.screenshot)); window.close(); app.quit()
        QTimer.singleShot(350,capture)
    result=app.exec()
    if lock: lock.unlock()
    if capture_state: capture_state.cleanup()
    return result
