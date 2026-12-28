"""The My models page (More > My models): every model the app has found, with its size, format, location and details.

Finding and downloading new ones is the Find models page, in find_models.py.
"""
from __future__ import annotations

from PySide6.QtCore import QPoint, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMenu, QPushButton, QVBoxLayout, QWidget

from .icons import sidebar_icon
from .library import format_size
from .settings import _scrolling_page
from .widgets import NoWheelComboBox, round_popup, style_combo_popup


SPEECH_ACTIONS = {"dictation": "Use for dictation", "read_aloud": "Use for read aloud"}


def _compact(button: QPushButton, object_name: str | None = None) -> QPushButton:
    button.setProperty("compact", True)
    if object_name: button.setObjectName(object_name)
    return button


class ModelRow(QFrame):
    """One model: its name and format, size and where it lives, with the full details one click away."""
    load_requested = Signal(str)
    speech_requested = Signal(str, str)
    folder_requested = Signal(str)
    delete_requested = Signal(str)
    remove_requested = Signal(str)

    def __init__(self, rec: dict, loaded: bool, parent=None):
        super().__init__(parent)
        self.rec = rec
        self.setObjectName("runtimeRow")
        box = QVBoxLayout(self); box.setContentsMargins(14, 12, 12, 12); box.setSpacing(8)
        top = QHBoxLayout(); top.setSpacing(10)
        text = QVBoxLayout(); text.setSpacing(3)
        line = QHBoxLayout(); line.setSpacing(8)
        self.name_label = QLabel(rec["title"])
        self.name_label.setObjectName("rowName")
        self.name_label.setWordWrap(len(rec["title"]) > 32)
        line.addWidget(self.name_label)
        self.format_badge = QLabel(rec["format"]); self.format_badge.setObjectName("badge"); line.addWidget(self.format_badge)
        self.loaded_badge = QLabel("Loaded"); self.loaded_badge.setObjectName("badge"); self.loaded_badge.setVisible(loaded); line.addWidget(self.loaded_badge)
        line.addStretch(1); text.addLayout(line)
        summary = "  \u00b7  ".join([format_size(rec["size"]), *rec["summary"], rec["source"]])
        self.summary_label = QLabel(summary); self.summary_label.setObjectName("muted"); text.addWidget(self.summary_label)
        self.summary_label.setWordWrap(True)
        self.location_label = QLabel(rec["location"]); self.location_label.setObjectName("muted"); self.location_label.setWordWrap(True)
        self.location_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse); self.location_label.setToolTip(rec["location"])
        text.addWidget(self.location_label)
        top.addLayout(text, 1)
        self.load_button = _compact(QPushButton("Loaded" if loaded else "Load"), "primary"); self.load_button.setEnabled(not loaded)
        self.details_button = _compact(QPushButton("Details")); self.details_button.setCheckable(True)
        self.more_button = _compact(QPushButton("\u22ef")); self.more_button.setFixedWidth(40)
        self.more_button.setToolTip("More: show the folder, remove from the list, delete"); self.more_button.setAccessibleName(f"More actions for {rec['title']}")
        for b in (self.load_button, self.details_button, self.more_button): top.addWidget(b, 0, Qt.AlignmentFlag.AlignTop)
        box.addLayout(top)
        self.details = QWidget(); self.details.setStyleSheet("background: transparent;")
        self.details.setVisible(False); box.addWidget(self.details)
        self.details_button.toggled.connect(self._toggle_details)
        if rec.get("engine") in ("piper", "whisper", "moonshine"):
            feature = rec["speech"][0]
            selected = feature in rec["selected"]
            self.load_button.setText("Selected" if selected else SPEECH_ACTIONS[feature])
            self.load_button.setEnabled(not selected and not rec.get("incomplete"))
            self.load_button.clicked.connect(lambda: self.speech_requested.emit(rec["path"], feature))
        else:
            self.load_button.clicked.connect(lambda: self.load_requested.emit(rec["path"]))
        self.more_button.clicked.connect(self._open_menu)
        self.loaded = loaded

    def set_loaded(self, loaded):
        if self.loaded != loaded:
            self.loaded = loaded
            self.loaded_badge.setVisible(loaded)
            self.load_button.setEnabled(not loaded)
            self.load_button.setText("Loaded" if loaded else "Load")

    def _open_menu(self):
        menu = QMenu(self); round_popup(menu); menu.setToolTipsVisible(True)
        folder = menu.addAction("Show folder")
        choices = {}
        if self.rec.get("engine") == "llama":
            for key in self.rec["speech"]:
                action = menu.addAction(SPEECH_ACTIONS[key])
                action.setEnabled(key not in self.rec["selected"])
                choices[action] = key
        remove = menu.addAction("Remove from list") if self.rec.get("removable") else None     # only for files the person added themselves
        if remove:
            remove.setEnabled(not self.loaded)
            remove.setToolTip("Eject this model before removing it" if self.loaded else "Forget this model. Its file is not touched")
        delete = menu.addAction("Delete\u2026")
        delete.setEnabled(not self.loaded)
        delete.setToolTip("Eject this model before deleting it" if self.loaded else "Delete this model's files from this computer")
        action = menu.exec(self.more_button.mapToGlobal(QPoint(self.more_button.width() - menu.sizeHint().width(), self.more_button.height() + 4)))
        if action == folder: self.folder_requested.emit(self.rec["folder"])
        elif action in choices: self.speech_requested.emit(self.rec["path"], choices[action])
        elif remove and action == remove: self.remove_requested.emit(self.rec["path"])
        elif action == delete: self.delete_requested.emit(self.rec["path"])

    def _build_details(self):
        grid = QGridLayout(self.details); grid.setContentsMargins(0, 4, 0, 0); grid.setHorizontalSpacing(18); grid.setVerticalSpacing(5)
        for row, (name, value) in enumerate(self.rec["facts"]):
            key = QLabel(name); key.setObjectName("muted"); val = QLabel(value); val.setWordWrap(True)
            val.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            grid.addWidget(key, row, 0, Qt.AlignmentFlag.AlignTop); grid.addWidget(val, row, 1)
        grid.setColumnStretch(1, 1); grid.setColumnMinimumWidth(0, 130)

    def _toggle_details(self, shown: bool):
        if shown and self.details.layout() is None: self._build_details()
        self.details.setVisible(shown); self.details_button.setText("Hide details" if shown else "Details")


class MyModelsPage(QWidget):
    """Everything the app has detected, with size, location, format and the rest of what the file says about itself."""
    load_requested = Signal(str)
    speech_requested = Signal(str, str)
    speech_settings = Signal()
    add_requested = Signal()
    refresh_requested = Signal()
    find_requested = Signal()
    delete_requested = Signal(str)
    remove_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.summary_badge = QLabel(); self.summary_badge.setObjectName("badge")      # "2 models · 4.0 GB on disk", top right like Settings' version badge
        self.summary_badge.setToolTip("Matching models and voices, and the disk space they use together.")
        layout = _scrolling_page(self, "My models", self.summary_badge)
        self.intro = QLabel(); self.intro.setObjectName("muted"); self.intro.setWordWrap(True); layout.addWidget(self.intro)    # only for the empty list
        actions = QHBoxLayout(); actions.setSpacing(8)
        self.find_button = _compact(QPushButton("Find models"), "primary"); self.add_button = _compact(QPushButton("Add a model file\u2026"))
        self.refresh_button = _compact(QPushButton("Refresh"))
        self.speech_button = _compact(QPushButton("Speech settings"))
        self.speech_button.clicked.connect(self.speech_settings)
        for b in (self.find_button, self.add_button, self.speech_button, self.refresh_button): actions.addWidget(b)
        actions.addStretch(1); layout.addLayout(actions)
        filters = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search models and voices…")
        self.search.setAccessibleName("Search models and voices")
        self.search.setClearButtonEnabled(True)
        self.search_icon = self.search.addAction(sidebar_icon("search"), QLineEdit.ActionPosition.LeadingPosition)
        self.search_icon.triggered.connect(lambda: self.search.setFocus())
        self.filter = NoWheelComboBox()
        self.filter.setAccessibleName("Model type")
        for label, key in (("All", ""), ("Trance", "trance"), ("GGUF", "gguf"),
                           ("Speech to text (STT)", "dictation"), ("Text to speech (TTS)", "read_aloud")):
            self.filter.addItem(label, key)
        style_combo_popup(self.filter)
        filters.addWidget(self.search, 1)
        filters.addWidget(self.filter)
        layout.addLayout(filters)
        self.rows = QVBoxLayout(); self.rows.setSpacing(10); layout.addLayout(self.rows)
        layout.addStretch(1)
        self.find_button.clicked.connect(self.find_requested); self.add_button.clicked.connect(self.add_requested)
        self.refresh_button.clicked.connect(self.refresh_requested)
        self._by_path = {}
        self._batch = QTimer(self)
        self._batch.setSingleShot(True)
        self._batch.timeout.connect(self._add_rows)
        self._records = None
        self.set_models([], "")
        self.search.textChanged.connect(self._filter_rows)
        self.filter.currentIndexChanged.connect(self._filter_rows)

    def set_models(self, records: list[dict], loaded: str):
        """Show these display records (see library.record); ``loaded`` is the path of the model in memory, if any."""
        self._loaded = loaded
        if self._records == records:
            for path, row in self._by_path.items():
                row.set_loaded(path == loaded)
            return
        self._records = records
        self._index = {}
        for r in records:
            values = [r["title"], r["format"], r["location"], r["source"], *r["summary"]]
            values.extend(value for _, value in r["facts"])
            if "dictation" in r.get("speech", ()): values.append("dictation STT speech to text")
            if "read_aloud" in r.get("speech", ()): values.append("read aloud TTS text to speech")
            self._index[r["path"]] = " ".join(values).casefold()
        self._filter_rows()

    def _filter_rows(self):
        self._batch.stop()
        kind = self.filter.currentData()
        words = self.search.text().casefold().split()
        records = [r for r in self._records
                   if (not kind or r["kind"] == kind or kind in r.get("speech", ()))
                   and all(word in self._index[r["path"]] for word in words)]
        by_path = {r["path"]: r for r in self._records}
        while self.rows.count():
            widget = self.rows.takeAt(0).widget()
            widget.hide()
            if not isinstance(widget, ModelRow):
                widget.deleteLater()
        for path, row in list(self._by_path.items()):
            if row.rec != by_path.get(path):
                del self._by_path[path]
                row.hide()
                row.deleteLater()
        total = sum(r["size"] for r in records)
        self.summary_badge.setText(f"{len(records)} model{'s' if len(records) != 1 else ''}  \u00b7  {format_size(total)} on disk")
        self.summary_badge.setVisible(bool(records))
        self.intro.setText("No matches. Try another search or select All." if self._records else
                           "No models found yet. Use Find models to download one, or add a model file you already have.")
        self.intro.setVisible(not records)
        self._queue = []
        groups = {"trance": [], "gguf": [], "dictation": [], "read_aloud": [], "both": []}
        for rec in records:
            speech = rec.get("speech", ())
            group = "both" if len(speech) > 1 else speech[0] if speech else rec["kind"]
            groups[group].append(rec)
        for heading, key in (("TRANCE MODELS", "trance"), ("GGUF MODELS", "gguf"),
                             ("SPEECH TO TEXT (STT)", "dictation"), ("TEXT TO SPEECH (TTS)", "read_aloud"),
                             ("SPEECH INPUT AND OUTPUT", "both")):
            group = sorted(groups[key], key=lambda r: r["title"].casefold())
            if group:
                self._queue.append(heading)
                self._queue.extend(group)
        self._queue.reverse()
        self._add_rows()

    def _add_rows(self):
        """Yield to Qt between batches of new widgets. Reusing a row costs very little."""
        remaining = 16
        while self._queue and remaining:
            rec = self._queue.pop()
            if isinstance(rec, str):
                label = QLabel(rec)
                label.setObjectName("eyebrow")
                self.rows.addWidget(label)
                continue
            path = rec["path"]
            row = self._by_path.get(path)
            if row is None:
                remaining -= 1
                row = self._by_path[path] = ModelRow(rec, path == self._loaded)
                row.load_requested.connect(self.load_requested)
                row.speech_requested.connect(self.speech_requested)
                row.delete_requested.connect(self.delete_requested)
                row.remove_requested.connect(self.remove_requested)
                row.folder_requested.connect(lambda folder: QDesktopServices.openUrl(QUrl.fromLocalFile(folder)))
            else:
                row.set_loaded(path == self._loaded)
            self.rows.addWidget(row)
            row.show()
        if self._queue:
            self._batch.start(1)
