"""Lazy creation of secondary pages and their navigation controls."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QHBoxLayout, QLabel, QComboBox, QLayout
from .runtime import FROZEN
from .downloads import DownloadsPage
from . import storage
from .update_controller import UpdateController
from .widgets import PaneToggle, style_combo_popup
from .config_builder import ConfigBuilder
from .find_models import FindModelsPage
from .models_pages import MyModelsPage
from .settings import RuntimesPage, SettingsPage, ToolsPage
from .documentation import Documentation


GENERATION_PAGES = (0, 1)                             # the screens that use the generation settings: Chat and Compare


class SecondaryPagesMixin:
    # A control can also be requested by a shortcut, a restored run or a
    # programmatic action before its screen is shown. Build its owner once.
    _page_controls = {
        **dict.fromkeys("compare_a compare_b compare_hint compare_prompt compare_views compare_stop compare_run export_compare compare_settings_toggle".split(), 1),
        **dict.fromkeys("config_combo summary_tiles config_hint config_output json_toggle json_note config_editor chart chart_legend progress train_metrics train_log train_message resume_button train_stop train_start".split(), 2),
        "config_builder": 3, "documentation": 4, "settings_page": 5, "runtimes_page": 6,
        "my_models_page": 7, "find_models_page": 8, "downloads_page": 9, "tools_page": 10,
    }

    def __getattr__(self, name):
        number = self._page_controls.get(name)
        if number and "pages" in vars(self):
            self.pages.widget(number)
            if name in vars(self):
                return vars(self)[name]
        raise AttributeError(name)

    def _build_pages(self):
        self.updater = UpdateController(self.state_dir, self)
        self._runtime_record = None
        self._close_confirmed = False
        self._native_gpu = ""
        self.engine.trance.ready.connect(self._remember_gpu)
        self.page_toggles = []
        factories = (self._build_compare, self._build_training, self._build_config_page,
                     self._build_docs_page, self._build_settings_page, self._build_runtimes_page,
                     self._build_models_page, self._build_find_page, self._build_downloads_page, self._build_tools_page)
        for number, factory in enumerate(factories, 1):
            toggle = PaneToggle("left")
            toggle.setParent(self.pages)
            toggle.hide()
            toggle.clicked.connect(lambda: self._toggle_pane("left"))
            self.page_toggles.append(toggle)
            self.pages.defer(lambda n=number, f=factory: self._finish_page(n, f()))

    def _build_config_page(self):
        self.config_builder=ConfigBuilder(root=storage.ROOT)
        self.config_builder.saved.connect(lambda path:self._use_saved_config(path,show=False))
        self.config_builder.open_training.connect(self._use_saved_config)
        return self.config_builder

    def _build_docs_page(self):
        self.documentation = Documentation()
        return self.documentation

    def _build_settings_page(self):
        self.settings_page = SettingsPage(self._theme_name)
        self.settings_page.ctrl_enter.setChecked(self.composer.ctrl_enter)
        def change_send_key(on):
            self.preferences["ctrl_enter"] = self.composer.ctrl_enter = on
            self._save_preferences()
            self._refresh_send_hint()
        self.settings_page.ctrl_enter.toggled.connect(change_send_key)
        storage_card = self.settings_page.storage_card
        storage_card.set_search_paths(self.preferences.get("model_folders", []))
        storage_card.paths_changed.connect(self._set_model_folders)
        storage_card.maintenance_requested.connect(self._storage_maintenance)
        self.settings_page.theme_selected.connect(self._set_theme)
        self.settings_page.default_model_requested.connect(self._choose_default_model)
        self.settings_page.manage_speech.clicked.connect(self._show_speech_card)
        attachments_card = self.settings_page.attachments_card
        attachments_card.inline.setChecked(self.preferences.get("inline_documents", True) is not False)
        attachments_card.inline_toggled.connect(self._inline_documents_toggled)
        self.settings_page.workspaces_card.manage_requested.connect(self._manage_workspaces)
        self.settings_page.update_card.bind(self.updater)
        self.settings_page.update_card.restart_requested.connect(self._restart_to_update)
        self._refresh_default_card()
        return self.settings_page

    def _remember_gpu(self, gpu):
        self._native_gpu = gpu
        if "runtimes_page" in vars(self): self.runtimes_page.engine_card.set_gpu(gpu)

    def _show_chat_runtimes(self):
        self._show_page(6)
        page = self.runtimes_page
        QTimer.singleShot(0, page, lambda: page.scroll_to(page.runtime_card))

    def _show_speech_card(self):
        self._show_page(6)
        page = self.runtimes_page
        QTimer.singleShot(0, page, lambda: page.scroll_to(page.speech_heading))

    def _build_runtimes_page(self):
        self.runtimes_page = RuntimesPage(self.runtimes, self.engine.trance.binary, engine_bundled=FROZEN,
                                          speech=self.speech_packages)
        self.runtimes_page.speech_card.changed.connect(self.speech.configure)
        self._refresh_speech_card()
        if self._native_gpu: self.runtimes_page.engine_card.set_gpu(self._native_gpu)
        return self.runtimes_page

    def _build_models_page(self):
        self.my_models_page = MyModelsPage()
        self.my_models_page.load_requested.connect(self._load_model)
        self.my_models_page.speech_requested.connect(self._select_speech_model)
        self.speech_packages.changed.connect(self._refresh_library)
        self.my_models_page.add_requested.connect(lambda: self._browse_model(load=False))
        self.my_models_page.refresh_requested.connect(self.refresh_models)
        self.my_models_page.find_requested.connect(lambda: self._show_page(8))
        self.my_models_page.delete_requested.connect(self._ask_delete_model)
        self._refresh_library()
        return self.my_models_page

    def _build_find_page(self):
        self.find_models_page = FindModelsPage(self.download_folder)
        self.find_models_page.downloaded.connect(self._models_downloaded)
        self.find_models_page.load_requested.connect(self._load_model)
        self.find_models_page.folder_changed.connect(self._set_download_folder)
        self.find_models_page.download_changed.connect(lambda item: self.downloads_page.upsert(item))
        self.find_models_page.download_progress.connect(lambda *args: self.downloads_page.progress(*args))
        self.find_models_page.downloads_requested.connect(lambda: self._show_page(9))
        return self.find_models_page

    def _build_tools_page(self):
        self.tools_page = ToolsPage(self.preferences)
        def live_previews(on):
            self.preferences["live_tool_previews"] = on
            self.flow.update_previews()
            self._save_preferences()
        self.tools_page.live_previews.toggled.connect(live_previews)
        self.tools_page.changed.connect(self._save_tool_preferences)
        self.tools_page.confirm_terminal.connect(self.terminal_consent.ask)
        self.tools_page.behavior_changed.connect(self._save_tool_behavior)
        self.tools_page.limit_spin.setValue(self.agent_tools.limit)
        self.tools_page.limit_spin.valueChanged.connect(self.agent_tools.limit_spin.setValue)
        return self.tools_page

    def _save_tool_behavior(self, behavior):
        self.preferences.pop("auto_approve_files", None)
        self.preferences.update(behavior)
        self.agent_tools.apply_behavior(self.preferences)
        self._save_preferences()

    def _save_tool_preferences(self, defaults, hidden):
        self.preferences.update(default_tools=defaults, hidden_tools=hidden, terminal_confirmed="terminal_command" in defaults)
        self._apply_tool_preferences()
        self._save_preferences()

    def _build_downloads_page(self):
        self.downloads_page = DownloadsPage()
        self.downloads_page.set_records(self.preferences.get("downloads"))
        self.downloads_page.resume_requested.connect(self._resume_download)
        self.downloads_page.cancel_requested.connect(self._cancel_download)
        self.downloads_page.load_requested.connect(self._load_model)
        self.downloads_page.find_requested.connect(lambda: self._show_page(8))
        self.downloads_page.runtimes_requested.connect(self._show_chat_runtimes)
        self.downloads_page.speech_requested.connect(self._show_speech_card)
        self.downloads_page.changed.connect(self._save_downloads)
        return self.downloads_page

    def _finish_page(self, number, page):
        heading = page.findChild(QLabel, "title")
        owner = next((box for box in page.findChildren(QLayout) if heading is not None and box.indexOf(heading) >= 0), None)
        if owner is None: raise RuntimeError("Missing page heading")
        toggle = self.page_toggles[number-1]
        if isinstance(owner, QHBoxLayout):                                    # the heading already shares a row with something
            owner.insertWidget(0, toggle, 0, Qt.AlignmentFlag.AlignVCenter)
        else:                                                                 # the heading has a row to itself: give it a new one
            place = owner.indexOf(heading); owner.removeWidget(heading)
            row = QHBoxLayout(); row.setSpacing(10); row.setContentsMargins(0,0,0,0)
            row.addWidget(toggle, 0, Qt.AlignmentFlag.AlignVCenter); row.addWidget(heading, 1)
            owner.insertLayout(place, row)
        toggle.show()
        if number in GENERATION_PAGES and number != 0:                        # Compare: the generation panel's button ends the heading row
            holder = next((box for box in page.findChildren(QLayout) if isinstance(box, QHBoxLayout) and box.indexOf(heading) >= 0), None)
            if holder is not None:
                self.compare_settings_toggle = PaneToggle("right"); self.compare_settings_toggle.clicked.connect(lambda: self._toggle_pane("right"))
                holder.addWidget(self.compare_settings_toggle, 0, Qt.AlignmentFlag.AlignVCenter); self.generation_toggles.append(self.compare_settings_toggle)

        for combo in page.findChildren(QComboBox):
            style_combo_popup(combo)
        return page
