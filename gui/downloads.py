"""The Downloads page (More > Downloads): every model and runtime download in one place, kept between launches.

A download used to exist only as a bar on the Find models page. Switching pages hid it, and closing the window
threw it away without a word. This page keeps a record of each one:

    downloading   running now: a progress bar and Cancel
    paused        stopped by the person, or interrupted by the app closing: what was fetched is kept, Resume continues
    failed        stopped by an error: the message, and Resume for a model (a runtime has to be started again)
    done          finished: Load now for a model

The page only shows and remembers records. Starting, stopping and resuming are done by whoever owns the download
(FindModelsPage for models, RuntimeManager for runtimes); the window connects the two. A record is a plain dict, so it
is saved in the settings file as it is (see `records`). Model records carry the file list and sizes, which is all
FindModelsPage.resume_download needs to continue after a restart.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout, QWidget

from .library import format_size
from .settings import _scrolling_page
from .widgets import ShrinkableLabel

KEPT = 25                         # records kept: the oldest finished ones are dropped past this
STATES = ("downloading", "paused", "failed", "done")
STATE_WORDS = {"downloading": "Downloading", "paused": "Paused", "failed": "Failed", "done": "Finished"}
INTERRUPTED = "Interrupted when the app closed. Resume continues from where it left off."


def progress_text(done: int, total: int, speed: float = 0.0) -> str:
    """"1.2 GB of 4.6 GB  ·  18.2 MB/s  ·  3 min 02 s left" (the speed and time left only while it is moving)."""
    text = f"{format_size(done)} of {format_size(total)}" if total else format_size(done)
    if speed > 0:
        text += f"  \u00b7  {speed / 1e6:.1f} MB/s"
        left = (total - done) / speed if total else 0
        if left >= 1: text += f"  \u00b7  {int(left // 60)} min {int(left % 60):02d} s left"
    return text


class DownloadRow(QFrame):
    """One record: its name, state, progress and the buttons that make sense for that state."""
    resume = Signal(dict)
    cancel = Signal(str)
    load = Signal(dict)
    remove = Signal(str)
    runtimes = Signal()

    def __init__(self, record: dict, parent=None):
        super().__init__(parent)
        self.record = record
        self.setObjectName("runtimeRow")
        state, kind = record["state"], record["kind"]
        box = QHBoxLayout(self); box.setContentsMargins(14, 10, 12, 10); box.setSpacing(10)
        text = QVBoxLayout(); text.setSpacing(2)
        top = QHBoxLayout(); top.setSpacing(8)
        name = ShrinkableLabel(record["title"]); name.setObjectName("rowName"); top.addWidget(name)
        if record.get("detail"):
            detail = QLabel(record["detail"]); detail.setObjectName("versionTag"); top.addWidget(detail)
        self.badge = QLabel(STATE_WORDS[state]); self.badge.setObjectName("badge"); top.addWidget(self.badge)
        top.addStretch(1); text.addLayout(top)
        self.status = QLabel(); self.status.setObjectName("muted"); self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse); text.addWidget(self.status)
        self.progress = QProgressBar(); self.progress.setRange(0, 1000); self.progress.setTextVisible(False)
        self.progress.setMaximumHeight(6); self.progress.setMinimumHeight(6)
        self.progress.setVisible(state in ("downloading", "paused") and bool(record.get("total")))
        text.addWidget(self.progress); box.addLayout(text, 1)
        actions = QHBoxLayout(); actions.setSpacing(8); box.addLayout(actions)
        self.primary = QPushButton(); self.primary.setProperty("compact", True)
        self.secondary = QPushButton(); self.secondary.setProperty("compact", True)
        actions.addWidget(self.primary, 0, Qt.AlignmentFlag.AlignTop); actions.addWidget(self.secondary, 0, Qt.AlignmentFlag.AlignTop)
        self.set_progress(record.get("done", 0), record.get("total", 0), 0.0)
        id_ = record["id"]
        if state == "downloading":
            self.primary.setText("Cancel"); self.primary.clicked.connect(lambda: self.cancel.emit(id_))
            self.secondary.setVisible(False)
        elif kind == "runtime":                                                     # a runtime cannot be resumed: it starts again from Runtimes
            self.primary.setText("Open Runtimes"); self.primary.clicked.connect(self.runtimes)
            self.secondary.setText("Remove"); self.secondary.clicked.connect(lambda: self.remove.emit(id_))
            if state == "done": self.primary.setVisible(True)
        elif state in ("paused", "failed"):
            self.primary.setText("Resume"); self.primary.setObjectName("primary"); self.primary.clicked.connect(lambda: self.resume.emit(dict(record)))
            self.secondary.setText("Remove"); self.secondary.clicked.connect(lambda: self.remove.emit(id_))
            self.secondary.setToolTip("Takes this entry off the list. Files already on disk stay where they are.")
        else:                                                                         # a model that finished
            self.primary.setText("Load now"); self.primary.setObjectName("primary"); self.primary.clicked.connect(lambda: self.load.emit(dict(record)))
            self.secondary.setText("Remove"); self.secondary.clicked.connect(lambda: self.remove.emit(id_))
            self.secondary.setToolTip("Takes this entry off the list. The model stays in My models.")

    def set_progress(self, done: int, total: int, speed: float = 0.0):
        """Update the bar and the line under the name. The record's own message is shown for the states without a live rate."""
        record = self.record; state = record["state"]
        if total: self.progress.setValue(int(1000 * done / max(1, total)))
        if state == "downloading": line = record.get("message") or progress_text(done, total, speed)
        elif state == "done": line = f"Downloaded  \u00b7  {format_size(record.get('total', 0))}" if record["kind"] == "model" else "Installed."
        else:
            kept = f"{format_size(done)} of {format_size(total)} kept" if done and total and record["kind"] == "model" else ""
            line = "  \u00b7  ".join(x for x in (kept, record.get("message", "")) if x)
        self.status.setText(line); self.status.setVisible(bool(line))


class DownloadsPage(QWidget):
    """The list of downloads, newest first with the running ones on top. See the module docstring."""
    resume_requested = Signal(dict)        # a model record to start again
    cancel_requested = Signal(str)         # the id of a running download
    load_requested = Signal(str)           # the path of a downloaded model
    find_requested = Signal()
    speech_requested = Signal()
    runtimes_requested = Signal()
    changed = Signal()                     # the list changed in a way worth saving (not every progress tick)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._records: list[dict] = []
        self._rows: dict[str, DownloadRow] = {}
        self.clear_button = QPushButton("Clear finished"); self.clear_button.setProperty("compact", True)
        self.clear_button.clicked.connect(self.clear_finished)
        layout = _scrolling_page(self, "Downloads", self.clear_button)
        intro = QLabel("Resume interrupted downloads from Find models here. Restart runtime and speech downloads from Runtimes.")
        intro.setObjectName("muted"); intro.setWordWrap(True); layout.addWidget(intro)
        self.list_layout = QVBoxLayout(); self.list_layout.setSpacing(8); layout.addLayout(self.list_layout)
        self.empty = QFrame(); self.empty.setObjectName("runtimeRow")
        empty_box = QVBoxLayout(self.empty); empty_box.setContentsMargins(16, 16, 16, 16); empty_box.setSpacing(10)
        message = QLabel("No downloads yet. Models you download from Find models appear here while they download and after.")
        message.setObjectName("muted"); message.setWordWrap(True); empty_box.addWidget(message)
        self.find_button = QPushButton("Find models"); self.find_button.setObjectName("primary"); self.find_button.setProperty("compact", True)
        self.find_button.clicked.connect(self.find_requested); empty_box.addWidget(self.find_button, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.empty); layout.addStretch(1)
        self._render()

    # ---- the records -----------------------------------------------------------------------------------------------

    def records(self) -> list[dict]:
        """The records to save: plain dicts, newest first."""
        return [dict(r) for r in self._records]

    def set_records(self, saved) -> None:
        """Load the saved records. Nothing is running yet, so a record still marked as downloading was cut off by the app
        closing (or crashing): it becomes paused. A finished model whose files are gone is dropped."""
        clean = []
        for record in saved if isinstance(saved, list) else []:
            if not isinstance(record, dict) or record.get("state") not in STATES or not isinstance(record.get("id"), str): continue
            if record.get("kind") not in ("model", "runtime") or not isinstance(record.get("title"), str): continue
            record = dict(record)
            if record["state"] == "downloading":
                if record["kind"] == "runtime": record.update(state="failed", message="Interrupted when the app closed. Start it again from Runtimes.")
                else: record.update(state="paused", message=INTERRUPTED)
            if record["state"] == "done" and record["kind"] == "model" and not all(Path(p).is_file() for p in record.get("paths", [])): continue
            if record["kind"] == "model" and record["state"] in ("paused", "failed") and not record.get("files"): continue   # nothing to resume from
            clean.append(record)
        self._records = clean[:KEPT]
        self._render()

    def upsert(self, record: dict) -> None:
        """Add a record, or replace the one with the same id and move it to the top."""
        self._records = [r for r in self._records if r["id"] != record["id"]]
        self._records.insert(0, dict(record))
        del self._records[KEPT:]
        self._render(); self.changed.emit()

    def progress(self, record_id: str, done: int, total: int, speed: float = 0.0) -> None:
        """A running download moved: update its row in place."""
        record = next((r for r in self._records if r["id"] == record_id), None)
        if record is None: return
        record["done"], record["total"] = int(done), int(total)
        row = self._rows.get(record_id)
        if row is not None:
            row.record = record; row.progress.setVisible(bool(total)); row.set_progress(int(done), int(total), speed)

    def update_message(self, record_id: str, message: str) -> None:
        for record in self._records:
            if record["id"] == record_id and record.get("message") != message:
                record["message"] = message; self._render(); self.changed.emit()

    def active(self) -> list[dict]:
        return [dict(r) for r in self._records if r["state"] == "downloading"]

    def pause_active(self, message: str) -> None:
        """The app is closing with downloads still running: mark them so the next launch offers to continue them."""
        changed = False
        for record in self._records:
            if record["state"] != "downloading": continue
            if record["kind"] == "runtime": record.update(state="failed", message="Stopped when the app closed. Start it again from Runtimes.")
            else: record.update(state="paused", message=message)
            changed = True
        if changed: self._render(); self.changed.emit()

    def remove(self, record_id: str) -> None:
        self._records = [r for r in self._records if not (r["id"] == record_id and r["state"] != "downloading")]
        self._render(); self.changed.emit()

    def clear_finished(self) -> None:
        self._records = [r for r in self._records if r["state"] != "done"]
        self._render(); self.changed.emit()

    def files_changed(self) -> None:
        """Models were added or deleted: drop finished records whose files are gone."""
        kept = [r for r in self._records if not (r["state"] == "done" and r["kind"] == "model" and not all(Path(p).is_file() for p in r.get("paths", [])))]
        if len(kept) != len(self._records): self._records = kept; self._render(); self.changed.emit()

    # ---- drawing ---------------------------------------------------------------------------------------------------

    def _render(self) -> None:
        while self.list_layout.count():
            item = self.list_layout.takeAt(0)
            if item.widget() is not None: item.widget().deleteLater()
        self._rows = {}
        running = [r for r in self._records if r["state"] == "downloading"]
        earlier = [r for r in self._records if r["state"] != "downloading"]
        for heading, group in (("IN PROGRESS", running), ("EARLIER", earlier)):
            if not group: continue
            eyebrow = QLabel(heading); eyebrow.setObjectName("eyebrow"); self.list_layout.addWidget(eyebrow)
            for record in group:
                row = DownloadRow(record)
                row.resume.connect(self.resume_requested); row.cancel.connect(self.cancel_requested)
                row.load.connect(lambda r: self.load_requested.emit((r.get("paths") or [""])[0]))
                row.remove.connect(self.remove); row.runtimes.connect(self.speech_requested if record["id"].startswith("speech:") else self.runtimes_requested)
                self._rows[record["id"]] = row; self.list_layout.addWidget(row)
        self.empty.setVisible(not self._records)
        self.clear_button.setVisible(any(r["state"] == "done" for r in self._records))
