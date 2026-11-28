"""The My models and Find models pages (More > My models, More > Find models).

My models lists every model the app has found with its size, format, location and details. Find models searches
Hugging Face for GGUF models and downloads them, much like LM Studio does. Nothing here touches the network until the
person searches or presses Download; the page opens empty.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QProgressBar, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget)

from . import hardware, huggingface as hub
from .library import format_size
from .settings import _scrolling_page
from .theme import COLORS as C
from .widgets import NoWheelComboBox


def _compact(button: QPushButton, object_name: str | None = None) -> QPushButton:
    button.setProperty("compact", True)
    if object_name: button.setObjectName(object_name)
    return button


def _clear(layout):
    while layout.count():
        item = layout.takeAt(0)
        if item.widget(): item.widget().deleteLater()
        elif item.layout(): _clear(item.layout())


# =====================================================================================================================
# My models
# =====================================================================================================================

class ModelRow(QFrame):
    """One model: its name and format, size and where it lives, with the full details one click away."""
    load_requested = Signal(str)
    folder_requested = Signal(str)

    def __init__(self, rec: dict, loaded: bool, parent=None):
        super().__init__(parent)
        self.rec = rec
        self.setObjectName("runtimeRow")
        box = QVBoxLayout(self); box.setContentsMargins(14, 12, 12, 12); box.setSpacing(8)
        top = QHBoxLayout(); top.setSpacing(10)
        text = QVBoxLayout(); text.setSpacing(3)
        line = QHBoxLayout(); line.setSpacing(8)
        self.name_label = QLabel(rec["title"]); self.name_label.setObjectName("rowName"); line.addWidget(self.name_label)
        self.format_badge = QLabel(rec["format"]); self.format_badge.setObjectName("badge"); line.addWidget(self.format_badge)
        self.loaded_badge = QLabel("Loaded"); self.loaded_badge.setObjectName("badge"); self.loaded_badge.setVisible(loaded); line.addWidget(self.loaded_badge)
        line.addStretch(1); text.addLayout(line)
        summary = "  \u00b7  ".join([format_size(rec["size"]), *rec["summary"], rec["source"]])
        self.summary_label = QLabel(summary); self.summary_label.setObjectName("muted"); text.addWidget(self.summary_label)
        self.location_label = QLabel(rec["location"]); self.location_label.setObjectName("muted"); self.location_label.setWordWrap(True)
        self.location_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse); self.location_label.setToolTip(rec["location"])
        text.addWidget(self.location_label)
        top.addLayout(text, 1)
        self.load_button = _compact(QPushButton("Loaded" if loaded else "Load"), "primary"); self.load_button.setEnabled(not loaded)
        self.folder_button = _compact(QPushButton("Show folder"))
        self.details_button = _compact(QPushButton("Details")); self.details_button.setCheckable(True)
        for b in (self.load_button, self.folder_button, self.details_button): top.addWidget(b, 0, Qt.AlignmentFlag.AlignTop)
        box.addLayout(top)
        self.details = QWidget(); self.details.setStyleSheet("background: transparent;"); grid = QGridLayout(self.details); grid.setContentsMargins(0, 4, 0, 0); grid.setHorizontalSpacing(18); grid.setVerticalSpacing(5)
        for row, (name, value) in enumerate(rec["facts"]):
            key = QLabel(name); key.setObjectName("muted"); val = QLabel(value); val.setWordWrap(True)
            val.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            grid.addWidget(key, row, 0, Qt.AlignmentFlag.AlignTop); grid.addWidget(val, row, 1)
        grid.setColumnStretch(1, 1); grid.setColumnMinimumWidth(0, 130)
        self.details.setVisible(False); box.addWidget(self.details)
        self.details_button.toggled.connect(self._toggle_details)
        self.load_button.clicked.connect(lambda: self.load_requested.emit(rec["path"]))
        self.folder_button.clicked.connect(lambda: self.folder_requested.emit(rec["folder"]))

    def _toggle_details(self, shown: bool):
        self.details.setVisible(shown); self.details_button.setText("Hide details" if shown else "Details")


class MyModelsPage(QWidget):
    """Everything the app has detected, with size, location, format and the rest of what the file says about itself."""
    load_requested = Signal(str)
    add_requested = Signal()
    refresh_requested = Signal()
    find_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = _scrolling_page(self, "My models")
        self.intro = QLabel(); self.intro.setObjectName("muted"); self.intro.setWordWrap(True); layout.addWidget(self.intro)
        actions = QHBoxLayout(); actions.setSpacing(8)
        self.find_button = _compact(QPushButton("Find models"), "primary"); self.add_button = _compact(QPushButton("Add a model file\u2026"))
        self.refresh_button = _compact(QPushButton("Refresh"))
        for b in (self.find_button, self.add_button, self.refresh_button): actions.addWidget(b)
        actions.addStretch(1); layout.addLayout(actions)
        self.rows = QVBoxLayout(); self.rows.setSpacing(10); layout.addLayout(self.rows)
        layout.addStretch(1)
        self.find_button.clicked.connect(self.find_requested); self.add_button.clicked.connect(self.add_requested)
        self.refresh_button.clicked.connect(self.refresh_requested)
        self.set_models([], "")

    def set_models(self, records: list[dict], loaded: str):
        """Show these display records (see library.record); ``loaded`` is the path of the model in memory, if any."""
        _clear(self.rows)
        self.record_count = len(records)
        total = sum(r["size"] for r in records)
        self.intro.setText(f"{len(records)} model{'s' if len(records) != 1 else ''}  \u00b7  {format_size(total)} on disk" if records else
                           "No models found yet. Use Find models to download one, or add a model file you already have.")
        for heading, kind in (("TRANCE MODELS", "trance"), ("GGUF MODELS", "gguf")):
            group = sorted((r for r in records if r["kind"] == kind), key=lambda r: r["title"].lower())
            if not group: continue
            label = QLabel(heading); label.setObjectName("eyebrow"); self.rows.addWidget(label)
            for rec in group:
                row = ModelRow(rec, rec["path"] == loaded)
                row.load_requested.connect(self.load_requested)
                row.folder_requested.connect(lambda folder: QDesktopServices.openUrl(QUrl.fromLocalFile(folder)))
                self.rows.addWidget(row)


# =====================================================================================================================
# Find models
# =====================================================================================================================

class _Worker(QThread):
    """Runs one blocking call off the UI thread and reports its result or the error text."""
    done = Signal(object, object)        # (tag, result)
    failed = Signal(object, str)         # (tag, message)

    def __init__(self, call, tag, parent=None):
        super().__init__(parent); self.call, self.tag = call, tag

    def run(self):
        try: self.done.emit(self.tag, self.call())
        except hub.HubError as error: self.failed.emit(self.tag, str(error))
        except Exception as error:                                   # a bug must not freeze the page on "Searching..."
            self.failed.emit(self.tag, f"Something went wrong: {error}")


class _DownloadWorker(QThread):
    progress = Signal(int, int)
    finished_ok = Signal(object)
    failed = Signal(str)
    stopped = Signal()

    def __init__(self, repo_id, variant, root, base, parent=None):
        super().__init__(parent)
        self.repo_id, self.variant, self.root, self.base = repo_id, variant, root, base
        self._stop = threading.Event(); self._last = 0.0

    def cancel(self): self._stop.set()

    def _report(self, done, total):
        now = time.monotonic()
        if now - self._last >= 0.2 or done >= total:                 # at most a few updates a second
            self._last = now; self.progress.emit(done, total)

    def run(self):
        try:
            paths = hub.download(self.repo_id, self.variant, self.root, self._report, self._stop.is_set, base=self.base)
            self.finished_ok.emit([str(p) for p in paths])
        except hub.DownloadCancelled: self.stopped.emit()
        except hub.HubError as error: self.failed.emit(str(error))
        except OSError as error: self.failed.emit(f"Could not save the file: {error}")


def _fit_color(kind: str) -> str:
    return {"gpu": C["success"], "ram": C["warning"], "no": C["danger"]}.get(kind, C["text_muted"])


class VariantRow(QFrame):
    """One downloadable choice (a quantization) of a model."""
    clicked = Signal(object)            # the Variant

    def __init__(self, repo_id: str, variant: hub.Variant, state: str, have: int, *, busy: bool, active: bool, parent=None):
        super().__init__(parent)
        self.variant = variant
        self.setObjectName("runtimeRow")
        box = QHBoxLayout(self); box.setContentsMargins(14, 10, 12, 10); box.setSpacing(10)
        text = QVBoxLayout(); text.setSpacing(3)
        top = QHBoxLayout(); top.setSpacing(8)
        name = QLabel(variant.label); name.setObjectName("rowName"); top.addWidget(name)
        if state == "done":
            done = QLabel("Downloaded"); done.setObjectName("badge"); top.addWidget(done)
        elif variant.label.startswith("Q4_K_M"):
            tip = QLabel("Recommended"); tip.setObjectName("badge"); tip.setToolTip("A common balance of file size, speed and quality"); top.addWidget(tip)
        top.addStretch(1); text.addLayout(top)
        facts = [format_size(variant.size)]
        if len(variant.files) > 1: facts.append(f"{len(variant.files)} parts")
        self.detail = QLabel("  \u00b7  ".join(facts)); self.detail.setObjectName("muted"); text.addWidget(self.detail)
        kind, phrase = hardware.fit(variant.size)
        if phrase:
            self.fit_label = QLabel(phrase); self.fit_label.setStyleSheet(f"color:{_fit_color(kind)};font-size:12px;")
            self.fit_label.setToolTip("An estimate from this computer's memory and the file size. It is a guide, not a limit."); text.addWidget(self.fit_label)
        self.progress = QProgressBar(); self.progress.setVisible(active); text.addWidget(self.progress)
        self.progress_text = QLabel(""); self.progress_text.setObjectName("muted"); self.progress_text.setVisible(active); text.addWidget(self.progress_text)
        box.addLayout(text, 1)
        label = "Cancel" if active else "Load" if state == "done" else f"Resume ({100 * have // max(1, variant.size)}%)" if state == "partial" else "Download"
        self.button = _compact(QPushButton(label), None if state == "done" and not active else "primary")
        self.button.setEnabled(active or not busy or state == "done")
        self.button.clicked.connect(lambda: self.clicked.emit(variant))
        box.addWidget(self.button, 0, Qt.AlignmentFlag.AlignTop)

    def set_progress(self, done: int, total: int, speed: float):
        self.progress.setRange(0, 1000); self.progress.setValue(int(1000 * done / max(1, total)))
        left = (total - done) / speed if speed > 0 else 0
        eta = f"  \u00b7  {int(left // 60)} min {int(left % 60):02d} s left" if speed > 0 and left >= 1 else ""
        rate = f"  \u00b7  {speed / 1e6:.1f} MB/s" if speed > 0 else ""
        self.progress_text.setText(f"{format_size(done)} of {format_size(total)}{rate}{eta}")


class FindModelsPage(QWidget):
    """Search Hugging Face for GGUF models and download them into the models folder."""
    downloaded = Signal(object)         # the list of paths written; the first is the one to load
    load_requested = Signal(str)
    folder_changed = Signal(str)

    def __init__(self, download_folder: Path, parent=None, *, base: str = hub.HUB):
        super().__init__(parent)
        self.base, self.download_folder = base, Path(download_folder)
        self.repo_id, self.variants, self.threads = "", [], []
        self.worker: _DownloadWorker | None = None
        self.active_key, self._speed_mark, self._last_progress = "", (0.0, 0), (0, 0, 0.0)
        self.active_repo, self.active_variant = "", None
        layout = _scrolling_page(self, "Find models")
        intro = QLabel("Search Hugging Face for GGUF models and download them to this computer. This page only contacts Hugging Face "
                       "when you search or press Download.")
        intro.setObjectName("muted"); intro.setWordWrap(True); layout.addWidget(intro)

        search = QHBoxLayout(); search.setSpacing(8)
        self.query = QLineEdit(); self.query.setPlaceholderText("Search models, for example qwen, llama or gemma"); self.query.setClearButtonEnabled(True)
        self.sort = NoWheelComboBox(); [self.sort.addItem(name, key) for name, key in hub.SORTS.items()]
        self.search_button = QPushButton("Search"); self.search_button.setObjectName("primary")
        search.addWidget(self.query, 1); search.addWidget(self.sort); search.addWidget(self.search_button); layout.addLayout(search)
        self.query.returnPressed.connect(self.run_search); self.search_button.clicked.connect(self.run_search)

        folder = QHBoxLayout(); folder.setSpacing(8)
        self.folder_label = QLabel(); self.folder_label.setObjectName("muted"); self.folder_label.setWordWrap(True)
        self.folder_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.change_button = _compact(QPushButton("Change folder\u2026")); self.change_button.clicked.connect(self._choose_folder)
        folder.addWidget(self.folder_label, 1); folder.addWidget(self.change_button); layout.addLayout(folder)
        self._show_folder()

        self.status = QLabel("Search for a model, or show the most popular ones."); self.status.setObjectName("muted"); self.status.setWordWrap(True)
        self.popular_button = _compact(QPushButton("Show popular models")); self.popular_button.clicked.connect(lambda: self.run_search(popular=True))
        row = QHBoxLayout(); row.addWidget(self.status, 1); row.addWidget(self.popular_button); layout.addLayout(row)

        body = QHBoxLayout(); body.setSpacing(14)
        self.results = QListWidget(); self.results.setObjectName("runList"); self.results.setMinimumWidth(300); self.results.setMaximumWidth(360)
        self.results.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff); self.results.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.results.setMinimumHeight(420); self.results.currentItemChanged.connect(self._repo_selected)
        body.addWidget(self.results, 0)
        right = QVBoxLayout(); right.setSpacing(8)
        head = QHBoxLayout(); self.repo_title = QLabel(""); self.repo_title.setObjectName("rowName"); head.addWidget(self.repo_title, 1)
        self.open_button = _compact(QPushButton("Open on Hugging Face")); self.open_button.setVisible(False)
        self.open_button.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(f"{self.base}/{self.repo_id}")))
        head.addWidget(self.open_button); right.addLayout(head)
        self.repo_note = QLabel("Choose a model on the left to see its files."); self.repo_note.setObjectName("muted"); self.repo_note.setWordWrap(True)
        self.repo_note.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop); right.addWidget(self.repo_note)
        self.variant_box = QVBoxLayout(); self.variant_box.setSpacing(8); right.addLayout(self.variant_box); right.addStretch(1)
        body.addLayout(right, 1); layout.addLayout(body, 1)
        self.message = QLabel(""); self.message.setWordWrap(True); self.message.setVisible(False); layout.addWidget(self.message)
        layout.addStretch(1)

    # -- plumbing -------------------------------------------------------------------------------------------------
    def _run(self, call, tag):
        """Run ``call`` on a thread. The result comes back to _worker_done / _worker_failed with ``tag``. Those are
        bound slots on this widget, so Qt delivers them on the UI thread (a lambda could run on the worker's thread)."""
        worker = _Worker(call, tag, self); self.threads.append(worker)
        worker.done.connect(self._worker_done); worker.failed.connect(self._worker_failed)
        worker.finished.connect(lambda: self.threads.remove(worker) if worker in self.threads else None)
        worker.finished.connect(worker.deleteLater); worker.start(); return worker

    def _say(self, text: str, *, error: bool = False):
        self.message.setText(text); self.message.setVisible(bool(text))
        self.message.setStyleSheet(f"color:{C['danger'] if error else C['text_subtle']};")

    def _show_folder(self):
        self.folder_label.setText(f"Downloads go to  {self.download_folder}"); self.folder_label.setToolTip(str(self.download_folder))

    def _choose_folder(self):
        if self.worker: return self._say("Wait for the current download to finish before changing the folder.")
        chosen = QFileDialog.getExistingDirectory(self, "Choose where downloaded models are saved", str(self.download_folder))
        if chosen: self.set_download_folder(Path(chosen)); self.folder_changed.emit(chosen)

    def set_download_folder(self, folder: Path):
        self.download_folder = Path(folder); self._show_folder(); self._render_variants()

    def _worker_done(self, tag, result):
        kind = tag[0]
        if kind == "search": self._searched(result, tag[1])
        elif kind == "files": self._files_loaded(tag[1], result)

    def _worker_failed(self, tag, text):
        if tag[0] == "search": self._search_failed(text)
        elif tag[0] == "files": self._files_failed(tag[1], text)

    # -- search ---------------------------------------------------------------------------------------------------
    def run_search(self, popular: bool = False):
        query = "" if popular is True else self.query.text()
        self.search_button.setEnabled(False); self._say(""); self.status.setText("Searching Hugging Face\u2026")
        sort = self.sort.currentData()
        self._run(lambda: hub.search(query, sort, base=self.base), ("search", query))

    def _searched(self, repos, query):
        self.search_button.setEnabled(True); self.results.clear()
        self.status.setText(f"{len(repos)} result{'s' if len(repos) != 1 else ''}" + (f" for \u201c{query.strip()}\u201d" if query.strip() else " (most popular GGUF models)")
                            if repos else "No GGUF models matched that search.")
        for repo in repos:
            line2 = f"\u2193 {hub.format_count(repo.downloads)}   \u2665 {hub.format_count(repo.likes)}" + (f"   {repo.updated}" if repo.updated else "")
            item = QListWidgetItem(f"{repo.id}\n{line2}"); item.setData(Qt.ItemDataRole.UserRole, repo.id); item.setToolTip(repo.id)
            self.results.addItem(item)

    def _search_failed(self, text):
        self.search_button.setEnabled(True); self.status.setText("Search failed."); self._say(text, error=True)

    # -- one repository -------------------------------------------------------------------------------------------
    def _repo_selected(self, item, _previous=None):
        if item is None: return
        self.repo_id = item.data(Qt.ItemDataRole.UserRole); repo = self.repo_id
        self.repo_title.setText(repo); self.open_button.setVisible(True); self.variants = []
        self.repo_note.setText("Loading files\u2026"); self._render_variants(); self._say("")
        self._run(lambda: hub.variants(hub.list_files(repo, base=self.base)), ("files", repo))

    def _files_loaded(self, repo, variants):
        if repo != self.repo_id: return                               # the person moved on to another model
        self.variants = variants
        self.repo_note.setText(f"{len(variants)} downloadable file{'s' if len(variants) != 1 else ''}. Smaller files use less memory and run faster; "
                               "larger ones are more accurate." if variants else "This repository has no GGUF text models to download.")
        self._render_variants()

    def _files_failed(self, repo, text):
        if repo != self.repo_id: return
        self.repo_note.setText(""); self._say(text, error=True)

    def _render_variants(self):
        _clear(self.variant_box); self.rows = {}
        for variant in self.variants:
            state, have = hub.local_state(self.repo_id, variant, self.download_folder)
            active = self.active_key == f"{self.repo_id}:{variant.key}"
            row = VariantRow(self.repo_id, variant, state, have, busy=self.worker is not None, active=active)
            row.clicked.connect(self._variant_clicked); self.variant_box.addWidget(row); self.rows[variant.key] = row
            if active: row.set_progress(*self._last_progress)

    # -- downloads ------------------------------------------------------------------------------------------------
    def _variant_clicked(self, variant: hub.Variant):
        key = f"{self.repo_id}:{variant.key}"
        if self.worker and self.active_key == key: return self.worker.cancel()
        state, _ = hub.local_state(self.repo_id, variant, self.download_folder)
        if state == "done": return self.load_requested.emit(str(hub.destination(self.download_folder, self.repo_id, variant.files[0])))
        if self.worker: return
        self._say(""); self.active_key = key; self._speed_mark = (time.monotonic(), 0)
        worker = _DownloadWorker(self.repo_id, variant, self.download_folder, self.base, self); self.worker = worker; self.threads.append(worker)
        worker.finished.connect(lambda: self.threads.remove(worker) if worker in self.threads else None)
        self.active_repo, self.active_variant = self.repo_id, variant
        worker.progress.connect(self._progress); worker.finished_ok.connect(self._download_done)
        worker.failed.connect(self._download_failed); worker.stopped.connect(self._download_stopped)
        worker.finished.connect(worker.deleteLater); worker.start(); self._render_variants()

    def _progress(self, done, total):
        now = time.monotonic(); mark_time, mark_done = self._speed_mark
        speed = (done - mark_done) / (now - mark_time) if now - mark_time > 0.01 else 0
        if now - mark_time > 2: self._speed_mark = (now, done)                  # a short rolling window
        self._last_progress = (done, total, speed)
        row = self.rows.get(self.active_variant.key) if self.active_repo == self.repo_id else None
        if row: row.set_progress(done, total, speed)

    def _download_done(self, paths):
        repo, label = self.active_repo, self.active_variant.label
        self.worker, self.active_key = None, ""; self._render_variants()
        self._say(f"Downloaded {repo} ({label}). It is now in My models.")
        self.downloaded.emit(paths)

    def _download_failed(self, text):
        self.worker, self.active_key = None, ""; self._render_variants(); self._say(text, error=True)

    def _download_stopped(self):
        self.worker, self.active_key = None, ""; self._render_variants(); self._say("Download stopped. Press Resume to continue it later.")

    def shutdown(self):
        """Stop a running download and wait for the background threads (called when the window closes)."""
        if self.worker: self.worker.cancel(); self.worker.wait(3000)
        for thread in list(self.threads): thread.wait(2000)
