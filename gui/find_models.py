"""The Find models page (More > Find models): search Hugging Face for GGUF models and download them.

The page is laid out the way the choice is made:

1. narrow the list (search words, task, publisher, size, sort order),
2. compare the results, each saying who published it, how big the model is and whether it should run here,
3. read about one and take the file picked for this computer, or any other from the full list.

A download is followed in a bar at the bottom, so it stays in view while browsing elsewhere. Nothing here touches
the network until the person searches, picks a model or presses Download; the page opens empty.
"""
from __future__ import annotations

import os
import threading
import time
from datetime import date
from pathlib import Path

from PySide6.QtCore import QRectF, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLayout, QLineEdit,
                               QListWidget, QListWidgetItem, QProgressBar, QPushButton, QScrollArea, QSplitter,
                               QStackedWidget, QStyle, QStyledItemDelegate, QVBoxLayout, QWidget)

from . import hardware, huggingface as hub
from .gguf import SPLIT_PART, helper_kind
from .library import format_count as format_params, format_size
from .theme import COLORS as C
from .widgets import NoWheelComboBox, ReflowGrid, ReflowRow, ShrinkableLabel

Q4_BYTES_PER_PARAM = 0.6            # what a 4-bit (Q4_K_M) file weighs, for judging a model before its files are listed
NARROW = 700                        # below this page width the list and the details take turns instead of sharing
FAMILIES = ("Qwen", "Llama", "Gemma", "Mistral", "Phi", "DeepSeek", "SmolLM")
PUBLISHERS = ("Qwen", "meta-llama", "google", "mistralai", "microsoft", "ggml-org", "unsloth", "bartowski", "lmstudio-community")
SIZES = (("Any size", "any", 0, 0), ("Fits this computer", "fits", 0, 0), ("Under 5B", "small", 0, 5_000_000_000),
         ("5B to 10B", "medium", 5_000_000_000, 10_000_000_000), ("10B to 35B", "large", 10_000_000_000, 35_000_000_000),
         ("Over 35B", "huge", 35_000_000_000, 0))
_NOT_CHAT = {"feature-extraction", "sentence-similarity", "text-ranking", "text-classification", "text-to-image",
             "text-to-video", "image-to-video", "text-to-audio"}
_SPEECH = {hub.STT: "Dictation", hub.TTS: "Read aloud"}


# ---- what to say about a model or a file -----------------------------------------------------------------------------

def context_text(tokens: int) -> str:
    return f"{tokens // 1024}K" if tokens >= 1024 else str(tokens)


def date_text(iso: str) -> str:
    try: when = date.fromisoformat(iso[:10])
    except ValueError: return ""
    return f"{when.day} {when.strftime('%b %Y')}"


def not_for_chat(repo: hub.Repo) -> bool:
    return repo.pipeline in _NOT_CHAT or (not repo.pipeline and "embed" in repo.name.lower())


def list_fit(repo: hub.Repo) -> tuple[str, str]:
    """An early answer to "will it run here?", from the parameter count alone."""
    if not repo.params: return "", ""
    kind, _ = hardware.fit(int(repo.params * Q4_BYTES_PER_PARAM))
    return kind, {"gpu": "Fits GPU", "ram": "Fits RAM", "no": "Too large"}.get(kind, "")


def largest_that_fits() -> int:
    """The biggest parameter count whose 4-bit file should still load here; 0 when memory is unknown."""
    gpu, ram = hardware.memory()
    return int(max(gpu, ram * 0.85) / (Q4_BYTES_PER_PARAM * hardware.OVERHEAD))


def memory_text() -> str:
    """"8 GB GPU  ·  16 GB RAM": the memory this computer has, for the badge at the right of the page title."""
    gpu, ram = hardware.memory()
    parts = [f"{n / (1 << 30):.0f} GB {what}" for n, what in ((gpu, "GPU"), (ram, "RAM")) if n]
    return "  \u00b7  ".join(parts)


def bits(label: str) -> int:
    """The number in a quantization name (4 for Q4_K_M, 16 for F16); 0 when there is none to read."""
    name = label.upper().removeprefix("UD-")
    for prefix in ("IQ", "BF", "MXFP", "Q", "F"):
        if name.startswith(prefix):
            digits = name[len(prefix):].split("_")[0]
            if digits.isdigit(): return int(digits)
    return 0


def quality_hint(label: str) -> str:
    n = bits(label)
    if not n: return ""
    if n <= 2: return "Smallest, noticeably weaker"
    return {3: "Small, some quality lost", 4: "Good balance", 5: "Better quality", 6: "Very high quality",
            8: "Near original quality"}.get(n, "Full precision, very large")


def recommend(variants: list[hub.Variant], gpu: int | None = None, ram: int | None = None) -> tuple[hub.Variant | None, str]:
    """The file to suggest for this computer and why, in one sentence. (None, why not) when nothing should be."""
    if not variants: return None, ""
    if gpu is None or ram is None: gpu, ram = hardware.memory()
    fits = lambda v: hardware.fit(v.size, gpu, ram)[0]
    order = ("Q4_K_M", "Q4_K_S", "Q4_0", "Q4", "IQ4")
    usual = next((v for want in order for v in variants if v.label.upper().removeprefix("UD-").startswith(want)), None)
    if not gpu and not ram:
        return (usual, "A common balance of size and quality.") if usual else (None, "")
    def slower(v):
        return " It runs from RAM, so replies will be slower." if gpu and fits(v) == "ram" else ""
    if gpu:
        if usual and fits(usual) == "gpu": return usual, "The usual balance of size and quality, and it fits in your GPU memory."
        # Anything but the very smallest formats; a file whose format cannot be read gets the benefit of the doubt.
        smaller = [v for v in variants if fits(v) == "gpu" and (not 0 < bits(v.label) < 3 or len(variants) == 1)]
        if smaller:
            why = "The largest file here that fits in your GPU memory." if usual else "It fits in your GPU memory."
            return max(smaller, key=lambda v: v.size), why
    if usual and fits(usual) != "no": return usual, "The usual balance of size and quality for this computer." + slower(usual)
    runnable = [v for v in variants if fits(v) != "no"]
    if runnable:
        modest = [v for v in runnable if bits(v.label) <= 4] or runnable
        chosen = max(modest, key=lambda v: v.size)
        return chosen, "A file that fits in this computer's memory." + slower(chosen)
    return None, "Every file here is larger than this computer can comfortably run. Try a smaller model."


# ---- small helpers ----------------------------------------------------------------------------------------------------

def _button(text: str, object_name: str = "", *, compact: bool = True) -> QPushButton:
    button = QPushButton(text)
    if compact: button.setProperty("compact", True)
    if object_name: button.setObjectName(object_name)
    return button


def _label(text: str = "", object_name: str = "", *, wrap: bool = False) -> QLabel:
    label = QLabel(text)
    if object_name: label.setObjectName(object_name)
    label.setWordWrap(wrap)
    return label


def _clear(layout: QLayout):
    while layout.count():
        item = layout.takeAt(0)
        if item.widget(): item.widget().hide(); item.widget().deleteLater()
        elif item.layout(): _clear(item.layout())


def _set_kind(widget: QWidget, kind: str):
    """Colour a label by meaning through the style sheet, so it follows the theme."""
    widget.setProperty("kind", kind); widget.style().unpolish(widget); widget.style().polish(widget)


def _shrinking(combo: QComboBox, characters: int) -> QComboBox:
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(characters)
    combo.setMinimumWidth(96)               # lets a narrow window squeeze the row instead of scrolling sideways
    return combo


# ---- background work ---------------------------------------------------------------------------------------------------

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
    progress = Signal(object, object)    # byte counts; "object" because models pass the 2 GB limit of a C++ int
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


# ---- the result list -----------------------------------------------------------------------------------------------------

ENTRY = Qt.ItemDataRole.UserRole + 1        # (Repo, already downloaded)


class ResultDelegate(QStyledItemDelegate):
    """One search result as a card: name, who made it and how big it is, popularity, and whether it should run here."""
    HEIGHT = 82

    def sizeHint(self, option, index) -> QSize:
        return QSize(0, self.HEIGHT)

    def paint(self, painter: QPainter, option, index):
        entry = index.data(ENTRY)
        if entry is None: return super().paint(painter, option, index)
        repo, downloaded = entry
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        painter.save(); painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        card = QRectF(option.rect).adjusted(0.5, 3.5, -4.5, -3.5)
        painter.setPen(QPen(QColor(C["accent"] if selected else C["border"]), 1))
        painter.setBrush(QColor(C["selected_bg"] if selected else C["hover"] if hovered else C["control"]))
        painter.drawRoundedRect(card, 9, 9)
        inner = card.adjusted(12, 8, -12, -8)

        def font(pixels, bold=False):
            made = QFont(option.font); made.setPixelSize(pixels); made.setBold(bold); return made

        def line(top, height, left_text, left_font, left_color, right_text="", right_color=""):
            """Text at the left, cut short with an ellipsis so it never runs into the text at the right."""
            taken = 0
            if right_text:
                painter.setFont(font(11, True)); painter.setPen(QColor(right_color))
                taken = QFontMetrics(painter.font()).horizontalAdvance(right_text) + 10
                painter.drawText(QRectF(inner.left(), top, inner.width(), height), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, right_text)
            painter.setFont(left_font); painter.setPen(QColor(left_color))
            room = max(0, int(inner.width() - taken))
            text = QFontMetrics(left_font).elidedText(left_text, Qt.TextElideMode.ElideRight, room)
            painter.drawText(QRectF(inner.left(), top, room, height), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)

        tag, tag_color = (("Downloaded", C["accent"]) if downloaded else ("Needs login", C["warning"]) if repo.gated
                          else ("Moonshine", C["accent"]) if repo.moonshine
                          else ("Whisper", C["accent"]) if repo.whisper
                          else ("Other runtime", C["warning"]) if repo.runtime_notice
                          else (_SPEECH[repo.pipeline], C["accent"]) if repo.pipeline in _SPEECH
                          else ("Not for chat", C["warning"]) if not_for_chat(repo) else ("", ""))
        line(inner.top(), 20, repo.name, font(13, True), C["text"], tag, tag_color)
        roomy = inner.width() >= 300                # a narrow list keeps the numbers and drops the words
        facts = [repo.author]
        if repo.params: facts.append(format_params(repo.params) + (" parameters" if roomy else ""))
        if repo.context: facts.append(f"{context_text(repo.context)} context")
        line(inner.top() + 22, 18, "  \u00b7  ".join(facts), font(12), C["text_subtle"])
        popularity = [f"\u2193 {hub.format_count(repo.downloads)}", f"\u2665 {hub.format_count(repo.likes)}"]
        if roomy and date_text(repo.updated): popularity.append(date_text(repo.updated))
        kind, phrase = list_fit(repo)
        color = {"gpu": C["success"], "ram": C["warning"], "no": C["danger"]}.get(kind, C["text_muted"])
        line(inner.top() + 43, 17, "   ".join(popularity), font(11), C["text_muted"], phrase, color)
        painter.restore()


# ---- one file of a model -------------------------------------------------------------------------------------------------

class VariantRow(QFrame):
    """One downloadable choice (a quantization) of a model."""
    clicked = Signal(object)            # the Variant

    def __init__(self, variant: hub.Variant, state: str, have: int, *, busy: bool, active: bool, tag: str = "",
                 blocked: bool = False, show_file: bool = False, parent=None):
        super().__init__(parent)
        self.variant = variant
        self.setObjectName("fileRow")
        box = QVBoxLayout(self); box.setContentsMargins(12, 8, 8, 8); box.setSpacing(6)
        top = QHBoxLayout(); top.setSpacing(10); box.addLayout(top)

        text = QVBoxLayout(); text.setSpacing(2)
        self.name_label = ShrinkableLabel(variant.label); self.name_label.setObjectName("rowName"); text.addWidget(self.name_label)
        about = QHBoxLayout(); about.setSpacing(8)
        if state == "done": about.addWidget(_label("Downloaded", "badge"))
        elif tag: about.addWidget(_label(tag, "badge"))
        self.setToolTip("\n".join(f.path for f in variant.all_files))
        facts = [quality_hint(variant.label)] if quality_hint(variant.label) else []
        if show_file: facts = [variant.key]                      # another file has the same format: tell them apart
        if len(variant.files) > 1: facts.append(f"{len(variant.files)} parts")
        if variant.companions: facts.append("with projector")          # the mmproj file the model needs to see pictures or speak
        self.detail = ShrinkableLabel("  \u00b7  ".join(facts)); self.detail.setObjectName("muted")
        self.detail.setMinimumWidth(1); about.addWidget(self.detail, 1); text.addLayout(about)      # the hint gives way first
        top.addLayout(text, 1)

        numbers = QVBoxLayout(); numbers.setSpacing(2)
        size = _label(format_size(variant.size), "rowName"); size.setAlignment(Qt.AlignmentFlag.AlignRight); numbers.addWidget(size)
        kind, phrase = hardware.fit(variant.size)
        if phrase:
            self.fit_label = _label({"gpu": "Fits GPU", "ram": "Fits RAM", "no": "Too large"}[kind], "fit")
            self.fit_label.setProperty("kind", kind); self.fit_label.setAlignment(Qt.AlignmentFlag.AlignRight)
            self.fit_label.setToolTip(f"{phrase}. An estimate from this computer's memory and the file size; a guide, not a limit.")
            numbers.addWidget(self.fit_label)
        top.addLayout(numbers)

        label = ("Cancel" if active else "Load" if state == "done" else
                 f"Resume ({100 * have // max(1, variant.size)}%)" if state == "partial" else "Download")
        self.button = _button(label); self.button.setMinimumWidth(88)
        self.button.setEnabled(active or state == "done" or not (busy or blocked))
        if busy and not active and state != "done": self.button.setToolTip("Wait for the current download to finish")
        self.button.clicked.connect(lambda: self.clicked.emit(variant))
        top.addWidget(self.button)
        self.progress = QProgressBar(); self.progress.setTextVisible(False); self.progress.setVisible(active); box.addWidget(self.progress)

    def set_progress(self, done: int, total: int):
        self.progress.setRange(0, 1000); self.progress.setValue(int(1000 * done / max(1, total)))


# ---- the page ----------------------------------------------------------------------------------------------------------------

class FindModelsPage(QWidget):
    """Search Hugging Face for GGUF models and download them into the models folder."""
    downloaded = Signal(object)         # the list of paths written; the first is the one to load
    load_requested = Signal(str)
    folder_changed = Signal(str)
    download_changed = Signal(object)   # a download started, finished, stopped or failed: its record, as the Downloads page keeps it
    download_progress = Signal(str, object, object, float)    # the record's id, bytes done, bytes in all, bytes a second
    downloads_requested = Signal()      # the bar's "All downloads" link

    def __init__(self, download_folder: Path, parent=None, *, base: str = hub.HUB):
        super().__init__(parent)
        self.base, self.download_folder = base, Path(download_folder)
        self.repo_id, self.variants, self.rows, self.threads = "", [], {}, []
        self.repo: hub.Repo | None = None
        self.worker: _DownloadWorker | None = None
        self.active_key, self._speed_mark, self._last_progress = "", (0.0, 0), (0, 0, 0.0)
        self.active_repo, self.active_variant, self.active_root = "", None, None
        self._searched_for: str | None = None            # the words of the last search; None before the first one
        self._search_number, self._next_url, self._search_args = 0, "", {}
        self._narrow, self._showing_details, self._bar_action = False, False, ""
        self._memory_read, self._memory_text = False, ""
        self._build()
        self._show_folder(); self._show_welcome(); self._show_placeholder()

    # -- layout ---------------------------------------------------------------------------------------------------
    def _build(self):
        layout = QVBoxLayout(self); layout.setContentsMargins(30, 28, 30, 18); layout.setSpacing(10)
        self.memory_label = QLabel(""); self.memory_label.setObjectName("badge"); self.memory_label.setVisible(False)    # like Settings' version badge
        self.memory_label.setToolTip("The memory on this computer. It decides which models and files are suggested as a fit.")
        self.memory_label.setAccessibleName("Memory on this computer")
        heading = QHBoxLayout(); heading.setSpacing(12)
        heading.addWidget(_label("Find models", "title"), 1); heading.addWidget(self.memory_label, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(heading)

        search = QHBoxLayout(); search.setSpacing(8)
        self.query = QLineEdit(); self.query.setObjectName("findSearch"); self.query.setClearButtonEnabled(True)
        self.query.setPlaceholderText("Search by name (qwen 7b instruct), or paste a Hugging Face link")
        self.query.setAccessibleName("Search models")
        self.search_button = _button("Search", "primary", compact=False)
        self.task_filter = _shrinking(NoWheelComboBox(), 13)
        self.task_filter.addItem("Any task", "")
        for task, label in hub.SPEECH_TASKS.items(): self.task_filter.addItem(label, task)
        self.task_filter.setToolTip("Find GGUF models by speech task. Local compatibility depends on llama.cpp and the model files.")
        search.addWidget(self.query, 1); search.addWidget(self.search_button)
        layout.addLayout(search)

        self.publisher = _shrinking(NoWheelComboBox(), 12); self.publisher.addItem("Any publisher", "")
        for name in PUBLISHERS: self.publisher.addItem(name, name)
        self.size_filter = _shrinking(NoWheelComboBox(), 12)
        for text, key, _low, _high in SIZES: self.size_filter.addItem(text, key)
        self.size_filter.setToolTip("Size is the model's parameter count. Bigger models are more capable and need more memory.")
        self.sort = _shrinking(NoWheelComboBox(), 12)
        for name, key in hub.SORTS.items(): self.sort.addItem(name, key)
        for combo, name in ((self.publisher, "Publisher"), (self.task_filter, "Model task"), (self.size_filter, "Model size"), (self.sort, "Sort order")):
            combo.setAccessibleName(name)
        self.hide_gated = QCheckBox("Hide models that need a login"); self.hide_gated.setObjectName("filterCheck")
        self.reset_button = _button("Reset filters", "link"); self.reset_button.setVisible(False)
        filters = QWidget()
        self._filter_grid = ReflowGrid(lambda: 2 * self.task_filter.minimumWidth() + 8, filters)
        self._filter_grid.setContentsMargins(0, 0, 0, 0)
        self._filter_grid.setSpacing(8)
        self._filter_combos = (self.task_filter, self.publisher, self.size_filter, self.sort)
        self._place_filters()
        layout.addWidget(ReflowRow([filters], [self.hide_gated, self.reset_button], spacing=8))

        line = QHBoxLayout(); line.setSpacing(12)
        self.status = ShrinkableLabel(""); self.status.setObjectName("muted"); self.status.setVisible(False); line.addWidget(self.status, 1)
        layout.addLayout(line)                       # (a line with nothing to say takes no room)

        self.body = QStackedWidget(); self.body.setMinimumSize(320, 220); layout.addWidget(self.body, 1)
        self.body.addWidget(self._build_welcome())
        self.splitter = QSplitter(Qt.Orientation.Horizontal); self.splitter.setChildrenCollapsible(False); self.splitter.setHandleWidth(13)
        self.splitter.setObjectName("findSplit")
        self.list_panel = QWidget(); left = QVBoxLayout(self.list_panel); left.setContentsMargins(0, 0, 0, 0); left.setSpacing(8)
        self.results = QListWidget(); self.results.setObjectName("resultList"); self.results.setItemDelegate(ResultDelegate(self.results))
        self.results.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.results.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel); self.results.setMouseTracking(True)
        self.results.setAccessibleName("Search results")
        left.addWidget(self.results, 1)
        self.more_button = _button("Load more results"); self.more_button.setVisible(False); left.addWidget(self.more_button)
        self.splitter.addWidget(self.list_panel)
        self.detail_panel = self._build_details(); self.splitter.addWidget(self.detail_panel)
        self.list_panel.setMinimumWidth(250); self.detail_panel.setMinimumWidth(320)
        self.splitter.setStretchFactor(0, 2); self.splitter.setStretchFactor(1, 3); self.splitter.setSizes([400, 600])
        self.body.addWidget(self.splitter)

        self.message = _label("", wrap=True); self.message.setObjectName("findMessage"); self.message.setVisible(False)
        layout.addWidget(self.message)
        layout.addWidget(self._build_download_bar())

        folder = QHBoxLayout(); folder.setSpacing(8)
        self.folder_label = ShrinkableLabel(""); self.folder_label.setObjectName("muted")
        self.folder_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.change_button = _button("Change folder\u2026", "link")
        folder.addWidget(self.folder_label); folder.addWidget(self.change_button); folder.addStretch(1); layout.addLayout(folder)

        self.query.returnPressed.connect(lambda: self.run_search()); self.search_button.clicked.connect(lambda: self.run_search())
        for combo in self._filter_combos: combo.currentIndexChanged.connect(self._filters_changed)
        self.hide_gated.toggled.connect(self._filters_changed)
        self.reset_button.clicked.connect(self._reset_filters)
        self.more_button.clicked.connect(self._load_more)
        self.results.currentItemChanged.connect(self._repo_selected)
        self.results.itemClicked.connect(lambda _item: self._open_details())
        self.results.itemActivated.connect(lambda _item: self._open_details())          # Enter, in a narrow window
        self.change_button.clicked.connect(self._choose_folder)

    def _build_welcome(self) -> QWidget:
        """What fills the page when there is no list to show: before the first search, no matches, or a failure."""
        panel = QFrame(); panel.setObjectName("findWelcome")
        box = QVBoxLayout(panel); box.setContentsMargins(24, 20, 24, 20); box.setSpacing(12); box.addStretch(1)
        self.welcome_title = _label("", "findHeading", wrap=True); self.welcome_text = _label("", "muted", wrap=True)
        for w in (self.welcome_title, self.welcome_text): w.setAlignment(Qt.AlignmentFlag.AlignHCenter); box.addWidget(w)
        self.family_row = QWidget(); self.family_row.setObjectName("plain"); families = QVBoxLayout(self.family_row); families.setContentsMargins(0, 0, 0, 0); families.setSpacing(8)
        self.family_buttons = []
        for group in (FAMILIES[:4], FAMILIES[4:]):
            row = QHBoxLayout(); row.setSpacing(8); row.addStretch(1)
            for name in group:
                chip = _button(name, "familyChip")
                chip.clicked.connect(lambda _checked=False, n=name: self._search_family(n))
                row.addWidget(chip); self.family_buttons.append(chip)
            row.addStretch(1); families.addLayout(row)
        box.addWidget(self.family_row)
        actions = QHBoxLayout(); actions.setSpacing(8); actions.addStretch(1)
        self.popular_button = _button("Show popular models", "primary")
        self.clear_button = _button("Clear search and filters"); self.retry_button = _button("Try again", "primary")
        self.further_button = _button("Search further", "primary")
        for b in (self.popular_button, self.further_button, self.clear_button, self.retry_button): actions.addWidget(b)
        actions.addStretch(1); box.addLayout(actions); box.addStretch(1)
        self.popular_button.clicked.connect(lambda: self.run_search(popular=True))
        self.clear_button.clicked.connect(self._clear_all)
        self.further_button.clicked.connect(self._load_more)
        self.retry_button.clicked.connect(lambda: self._search(self._searched_for or ""))
        return panel

    def _build_details(self) -> QWidget:
        scroll = QScrollArea(); scroll.setObjectName("detailScroll"); scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget(); content.setObjectName("detailContent"); scroll.setWidget(content)
        box = QVBoxLayout(content); box.setContentsMargins(16, 14, 16, 16); box.setSpacing(10)
        self.back_button = _button("\u2190 Back to results", "link"); self.back_button.setVisible(False)
        self.back_button.clicked.connect(self._close_details)
        box.addWidget(self.back_button, 0, Qt.AlignmentFlag.AlignLeft)

        self.placeholder = _label("Choose a model to see what it is and which file to download.", "muted", wrap=True)
        self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter); box.addWidget(self.placeholder, 1)

        self.info = QWidget(); self.info.setObjectName("plain"); info = QVBoxLayout(self.info); info.setContentsMargins(0, 0, 0, 0); info.setSpacing(10)
        head = QHBoxLayout(); head.setSpacing(8)
        self.repo_title = ShrinkableLabel(""); self.repo_title.setObjectName("findHeading")
        self.repo_title.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.open_button = _button("Open on Hugging Face")
        self.open_button.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(f"{self.base}/{self.repo_id}")))
        head.addWidget(self.repo_title, 1); head.addWidget(self.open_button); info.addLayout(head)
        by = QHBoxLayout(); by.setSpacing(10)
        self.repo_path = ShrinkableLabel(""); self.repo_path.setObjectName("muted")
        self.repo_path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.author_button = _button("", "link"); self.author_button.clicked.connect(self._more_from_author)
        by.addWidget(self.repo_path); by.addWidget(self.author_button); by.addStretch(1); info.addLayout(by)

        tiles = QHBoxLayout(); tiles.setSpacing(8); self.tiles = {}
        for key, name in (("params", "Parameters"), ("context", "Context"), ("architecture", "Architecture"), ("license", "License")):
            tile = QFrame(); tile.setObjectName("statTile"); inside = QVBoxLayout(tile); inside.setContentsMargins(10, 7, 10, 7); inside.setSpacing(1)
            value = ShrinkableLabel("\u2014"); value.setObjectName("rowName"); value.setMinimumWidth(1)
            caption = ShrinkableLabel(name); caption.setObjectName("statLabel"); caption.setMinimumWidth(1)
            inside.addWidget(value); inside.addWidget(caption); tiles.addWidget(tile, 1); self.tiles[key] = (tile, value)
        info.addLayout(tiles)
        self.popularity = _label("", "muted", wrap=True); info.addWidget(self.popularity)
        self.notice = _label("", "findNotice", wrap=True); info.addWidget(self.notice)

        self.best = QFrame(); self.best.setObjectName("bestPick")
        best = QVBoxLayout(self.best); best.setContentsMargins(14, 12, 14, 12); best.setSpacing(5)
        self.best_eyebrow = _label("", "eyebrow"); best.addWidget(self.best_eyebrow)
        row = QHBoxLayout(); row.setSpacing(10); words = QVBoxLayout(); words.setSpacing(2)
        self.best_name = ShrinkableLabel(""); self.best_name.setObjectName("findHeading")
        self.best_facts = _label("", "muted", wrap=True); words.addWidget(self.best_name); words.addWidget(self.best_facts)
        self.best_button = _button("Download", "primary", compact=False); self.best_button.setMinimumWidth(120)
        self.best_button.clicked.connect(lambda: self._variant_clicked(self._best_variant) if self._best_variant else None)
        row.addLayout(words, 1); row.addWidget(self.best_button, 0, Qt.AlignmentFlag.AlignVCenter); best.addLayout(row)
        self.best_why = _label("", "muted", wrap=True); best.addWidget(self.best_why)
        info.addWidget(self.best); self._best_variant = None

        self.files_heading = _label("ALL FILES", "eyebrow"); info.addWidget(self.files_heading)
        self.repo_note = _label("", "muted", wrap=True); info.addWidget(self.repo_note)
        self.files_retry = _button("Try again"); self.files_retry.clicked.connect(self._load_files); info.addWidget(self.files_retry, 0, Qt.AlignmentFlag.AlignLeft)
        self.find_gguf_button = _button("", "primary"); self.find_gguf_button.clicked.connect(self._search_gguf_versions)
        info.addWidget(self.find_gguf_button, 0, Qt.AlignmentFlag.AlignLeft)
        self.variant_box = QVBoxLayout(); self.variant_box.setSpacing(6); info.addLayout(self.variant_box)
        info.addStretch(1)
        box.addWidget(self.info)
        return scroll

    def _build_download_bar(self) -> QWidget:
        self.download_bar = QFrame(); self.download_bar.setObjectName("downloadBar"); self.download_bar.setVisible(False)
        row = QHBoxLayout(self.download_bar); row.setContentsMargins(14, 8, 8, 8); row.setSpacing(10)
        text = QVBoxLayout(); text.setSpacing(3)
        self.bar_title = ShrinkableLabel(""); self.bar_title.setObjectName("rowName")
        self.bar_progress = QProgressBar(); self.bar_progress.setTextVisible(False); self.bar_progress.setRange(0, 1000)
        self.progress_text = ShrinkableLabel(""); self.progress_text.setObjectName("muted")
        for w in (self.bar_title, self.bar_progress, self.progress_text): text.addWidget(w)
        row.addLayout(text, 1)
        self.bar_button = _button(""); self.bar_button.clicked.connect(self._bar_clicked)
        self.bar_close = _button("Dismiss", "link"); self.bar_close.clicked.connect(lambda: self.download_bar.setVisible(False))
        self.bar_all = _button("All downloads", "link"); self.bar_all.clicked.connect(self.downloads_requested)
        row.addWidget(self.bar_button); row.addWidget(self.bar_close); row.addWidget(self.bar_all)
        return self.download_bar

    def showEvent(self, event):
        super().showEvent(event)
        if self._memory_read: return
        self._memory_read = True
        if hardware.ready(): self._memory_known(); return
        hardware.start()                    # asking the GPU can take seconds: the page opens now and fills this in when it is known
        self._show_memory("Checking this computer\u2026")
        self._memory_timer = QTimer(self); self._memory_timer.setInterval(150)
        self._memory_timer.timeout.connect(self._memory_poll); self._memory_timer.start()

    def _set_status(self, text: str):
        """The line under the filters: what a search is doing or found. It is hidden when empty, so it leaves no gap."""
        self.status.setText(text); self.status.setVisible(bool(text))

    def _show_memory(self, text: str):
        """The memory badge in the title row. Hidden when there is nothing to show, and in a narrow window where the title needs the room."""
        self._memory_text = text
        self.memory_label.setText(text); self.memory_label.setVisible(bool(text) and not self._narrow)

    def _memory_poll(self):
        if not hardware.ready(): return
        self._memory_timer.stop(); self._memory_known()

    def _memory_known(self):
        self._show_memory(memory_text())
        if not largest_that_fits():
            self.size_filter.removeItem(self.size_filter.findData("fits"))       # (if it was chosen, the list falls back and searches again)
        self._refresh_results(); self._render_variants()

    def _place_filters(self):
        columns = 2 if self._narrow else 4
        for index, label in enumerate(hub.SPEECH_TASKS.values(), 1):
            self.task_filter.setItemText(index, label.partition(" (")[0] if self._narrow else label)
            self.task_filter.setItemData(index, label, Qt.ItemDataRole.ToolTipRole)
        for i, combo in enumerate(self._filter_combos):
            self._filter_grid.addWidget(combo, i // columns, i % columns)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        narrow = self.width() < NARROW
        if narrow != self._narrow:
            self._narrow = narrow
            self._place_filters()
            self._arrange()
        self.memory_label.setVisible(bool(self._memory_text) and not narrow)

    def _arrange(self):
        """Side by side when there is room; otherwise the list, then the chosen model with a way back."""
        self.list_panel.setVisible(not self._narrow or not self._showing_details)
        self.detail_panel.setVisible(not self._narrow or self._showing_details)
        self.back_button.setVisible(self._narrow)

    def _open_details(self):
        self._showing_details = True; self._arrange()

    def _close_details(self):
        self._showing_details = False; self._arrange()

    # -- plumbing -------------------------------------------------------------------------------------------------
    def _run(self, call, tag):
        """Run ``call`` on a thread. The result comes back to _worker_done / _worker_failed with ``tag``. Those are
        bound slots on this widget, so Qt delivers them on the UI thread (a lambda could run on the worker's thread)."""
        worker = _Worker(call, tag, self); self.threads.append(worker)
        worker.done.connect(self._worker_done); worker.failed.connect(self._worker_failed)
        worker.finished.connect(lambda: self.threads.remove(worker) if worker in self.threads else None)
        worker.finished.connect(worker.deleteLater); worker.start(); return worker

    def _say(self, text: str, *, error: bool = False):
        self.message.setText(text); self.message.setVisible(bool(text)); _set_kind(self.message, "no" if error else "")

    def _show_folder(self):
        self.folder_label.setText(f"Downloads go to  {self.download_folder}"); self.folder_label.setToolTip(str(self.download_folder))

    def _choose_folder(self):
        if self.worker: return self._say("Wait for the current download to finish before changing the folder.")
        chosen = QFileDialog.getExistingDirectory(self, "Choose where downloaded models are saved", str(self.download_folder))
        if chosen: self.set_download_folder(Path(chosen)); self.folder_changed.emit(chosen)

    def set_download_folder(self, folder: Path):
        self.download_folder = Path(folder); self._show_folder()
        if not self.worker: self.download_bar.setVisible(False)             # it described a file in the old folder
        self._render_variants(); self._refresh_results()

    def _worker_done(self, tag, result):
        if tag[0] == "search" and tag[1] == self._search_number: self._searched(*result, append=tag[2])
        elif tag[0] == "files": self._files_loaded(tag[1], result)

    def _worker_failed(self, tag, text):
        if tag[0] == "search" and tag[1] == self._search_number: self._search_failed(text, append=tag[2])
        elif tag[0] == "files": self._files_failed(tag[1], text)

    # -- the empty states -----------------------------------------------------------------------------------------
    def _show_state(self, title: str, text: str, *, families=False, popular=False, clear=False, retry=False, further=False):
        self.welcome_title.setText(title); self.welcome_text.setText(text)
        for widget, shown in ((self.family_row, families), (self.popular_button, popular), (self.clear_button, clear),
                              (self.retry_button, retry), (self.further_button, further)):
            widget.setVisible(shown)
        self.body.setCurrentIndex(0)

    def _show_welcome(self):
        self._set_status("")
        self._show_state("What would you like to run?", "Pick a model family, search by name, or start with what others download most.",
                         families=True, popular=True)

    # -- search and filters ---------------------------------------------------------------------------------------
    def run_search(self, popular: bool = False):
        if popular: self.query.clear()
        self._search(self.query.text())

    def _search_family(self, name: str):
        self.query.setText(name.lower()); self.run_search()

    def _filters(self) -> dict:
        key = self.size_filter.currentData()
        low, high = next((low, high) for _text, k, low, high in SIZES if k == key)
        if key == "fits": high = largest_that_fits()
        return {"author": self.publisher.currentData(), "task": self.task_filter.currentData(), "min_params": low, "max_params": high, "hide_gated": self.hide_gated.isChecked()}

    def _filtering(self) -> bool:
        return bool(self.publisher.currentData() or self.task_filter.currentData() or self.size_filter.currentData() != "any" or self.hide_gated.isChecked())

    def _filters_changed(self, *_):
        self.reset_button.setVisible(self._filtering())
        if self._searched_for is not None: self._search(self._searched_for)          # before the first search, just remember them

    def _set_filters(self, publisher: str = "", size: str = "any", gated: bool = False, task: str = ""):
        """Change the filters without each change starting its own search."""
        widgets = (self.publisher, self.task_filter, self.size_filter, self.hide_gated)
        for w in widgets: w.blockSignals(True)
        if publisher and self.publisher.findData(publisher) < 0: self.publisher.addItem(publisher, publisher)
        self.publisher.setCurrentIndex(max(0, self.publisher.findData(publisher)))
        self.task_filter.setCurrentIndex(max(0, self.task_filter.findData(task)))
        self.size_filter.setCurrentIndex(max(0, self.size_filter.findData(size))); self.hide_gated.setChecked(gated)
        for w in widgets: w.blockSignals(False)
        self.reset_button.setVisible(self._filtering())

    def _reset_filters(self):
        self._set_filters()
        if self._searched_for is not None: self._search(self._searched_for)

    def _clear_all(self):
        self.query.clear(); self._set_filters(); self._search("")

    def _more_from_author(self):
        author = self.repo.author if self.repo else ""
        if not author: return
        self.query.clear(); self._set_filters(publisher=author, task=self.task_filter.currentData()); self._close_details(); self._search("")

    def _search_gguf_versions(self):
        if not self.repo: return
        self.query.setText(self.repo.name); self._set_filters(task=self.task_filter.currentData()); self._close_details(); self.run_search()

    def _search(self, text: str):
        self._searched_for = text
        self._search_args = dict(query=text, sort=self.sort.currentData(), base=self.base, **self._filters())
        self._next_url = ""; self.more_button.setVisible(False)
        self.results.clear(); self._show_placeholder(); self._close_details()
        self._say(""); self._set_status("Searching Hugging Face\u2026")
        self._show_state("Searching\u2026", "Asking Hugging Face for matching models.")
        args = dict(self._search_args)

        def call():
            wanted = hub.parse_query(text)
            if wanted.repo_id:                              # a link or owner/name: go straight to that model
                try:
                    repo = hub.get_repo(wanted.repo_id, base=args["base"])
                    return hub.Page([repo] if hub.matches_task(repo, args["task"]) else []), True
                except hub.HubError as error:
                    if error.code not in (401, 404): raise  # the Hub answers 401 for names that do not exist
            return hub.search_page(**args), False
        self._start_search(call, append=False)

    def _start_search(self, call, *, append: bool):
        self._search_number += 1                            # replies to earlier searches are now ignored
        self.search_button.setEnabled(False)
        self._run(call, ("search", self._search_number, append))

    def _load_more(self):
        if not self._next_url: return
        args = dict(self._search_args, after=self._next_url)
        self.more_button.setEnabled(False); self.more_button.setText("Loading\u2026")
        self.further_button.setEnabled(False); self._say("")
        self._start_search(lambda: (hub.search_page(**args), False), append=True)

    def _searched(self, page: hub.Page, exact: bool, *, append: bool):
        self.search_button.setEnabled(True); self.further_button.setEnabled(True)
        before = self.results.count()
        shown = {self.results.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.results.count())}
        for repo in page.repos:
            if repo.id not in shown: self._add_result(repo)
        self._next_url = page.next_url
        self.more_button.setText("Load more results"); self.more_button.setEnabled(True); self.more_button.setVisible(bool(page.next_url))
        count = self.results.count()
        if not count:
            self._set_status("No GGUF models matched.")
            if page.next_url:
                self._show_state("Nothing found yet", "No match among the results checked so far. There are more to look through.",
                                 further=True, clear=True)
            else:
                self._show_state("No models match", "Try fewer words, or loosen the filters.", clear=True)
            return
        self._set_status("Exact match. A link or full name skips the publisher, size and login filters." if exact else "")      # otherwise the list speaks for itself
        self.body.setCurrentIndex(1); self._arrange()
        if append and count == before and before:
            self._say("No new matches in that batch." + (" Load more to keep looking." if page.next_url else ""))
        if exact: self.results.setCurrentRow(0); self._open_details()

    def _search_failed(self, text: str, *, append: bool):
        self.search_button.setEnabled(True); self.further_button.setEnabled(True)
        self._set_status("Search failed."); self._say(text, error=True)
        if append: self.more_button.setText("Load more results"); self.more_button.setEnabled(True)
        else: self._show_state("Search failed", "Check the message below, then try again.", retry=True)

    def _has_files(self, repo_id: str) -> bool:
        """Whether a whole model from this repository is here; a split model needs every one of its parts."""
        try: files = [p for p in (self.download_folder / repo_id).rglob("*.gguf") if not helper_kind(p)]
        except OSError: return False
        parts: dict[tuple[Path, str, int], int] = {}
        for path in files:
            split = SPLIT_PART.match(path.name)
            if not split: return True
            key = (path.parent, split["stem"], int(split["count"]))
            parts[key] = parts.get(key, 0) + 1
        return any(have >= key[2] for key, have in parts.items())

    def _add_result(self, repo: hub.Repo):
        # The delegate draws the card from ENTRY; the text is what screen readers and type-to-find use.
        item = QListWidgetItem(f"{repo.id}\n\u2193 {hub.format_count(repo.downloads)}   \u2665 {hub.format_count(repo.likes)}")
        item.setData(Qt.ItemDataRole.UserRole, repo.id); item.setData(ENTRY, (repo, self._has_files(repo.id))); item.setToolTip(repo.id)
        self.results.addItem(item)

    def _refresh_results(self):
        for i in range(self.results.count()):
            item = self.results.item(i); repo = item.data(ENTRY)[0]
            item.setData(ENTRY, (repo, self._has_files(repo.id)))

    # -- one repository -------------------------------------------------------------------------------------------
    def _show_placeholder(self):
        self.repo_id, self.repo, self.variants = "", None, []
        self._render_variants(); self.info.setVisible(False); self.placeholder.setVisible(True)

    def _repo_selected(self, item, _previous=None):
        if item is None: return
        repo = item.data(ENTRY)[0]
        self.repo, self.repo_id, self.variants = repo, repo.id, []
        self.placeholder.setVisible(False); self.info.setVisible(True)
        self.repo_title.setText(repo.name); self.repo_path.setText(repo.id)
        self.author_button.setText(f"More from {repo.author}")
        values = {"params": format_params(repo.params) if repo.params else "", "context": context_text(repo.context) if repo.context else "",
                  "architecture": repo.architecture, "license": repo.license}
        for key, (tile, value) in self.tiles.items():
            value.setText(values[key]); tile.setVisible(bool(values[key]))
        facts = [f"\u2193 {hub.format_count(repo.downloads)} downloads", f"\u2665 {hub.format_count(repo.likes)} likes"]
        if date_text(repo.updated): facts.append(f"Updated {date_text(repo.updated)}")
        self.popularity.setText("  \u00b7  ".join(facts))
        notice = ("This model needs a Hugging Face login, which this app cannot do yet. Accept its terms on huggingface.co "
                  "and download it there, or search for another copy." if repo.gated else
                  repo.runtime_notice if repo.moonshine else
                  "For dictation, install Whisper and select this model in More → Runtimes → Speech." if repo.whisper else
                  repo.runtime_notice if repo.runtime_notice else
                  f"For {_SPEECH[repo.pipeline]}, choose a llama.cpp-compatible GGUF in Runtimes → Speech after downloading it." if repo.pipeline in _SPEECH else
                  "This model is not built for chat (it makes embeddings, images or audio)." if not_for_chat(repo) else
                  "This model can read images elsewhere; Trance LLM chats with it in text only." if repo.pipeline == "image-text-to-text" else "")
        self.notice.setText(notice); self.notice.setVisible(bool(notice))
        self.detail_panel.verticalScrollBar().setValue(0)
        self._say("")
        self._load_files()

    def _load_files(self):
        repo = self.repo_id
        if not repo: return
        self.files_retry.setVisible(False); self.find_gguf_button.setVisible(False)
        self._render_variants(); self.repo_note.setText("Loading files\u2026"); self.repo_note.setVisible(True)
        base = self.base
        self._run(lambda: hub.variants(hub.list_files(repo, base=base)), ("files", repo))

    def _files_loaded(self, repo, variants):
        if repo != self.repo_id: return                               # the person moved on to another model
        self.variants = variants
        self._render_variants()
        if not variants:
            self.repo_note.setText("This repository has no GGUF models to download."); self.repo_note.setVisible(True)
            if self.repo and not self.repo.id.lower().endswith("gguf"):        # an original model: others publish GGUF copies
                self.find_gguf_button.setText(f"Search for GGUF versions of {self.repo.name}"); self.find_gguf_button.setVisible(True)

    def _files_failed(self, repo, text):
        if repo != self.repo_id: return
        self.repo_note.setText(""); self.repo_note.setVisible(False); self.files_retry.setVisible(True); self._say(text, error=True)

    def _render_variants(self):
        _clear(self.variant_box); self.rows = {}
        asked = hub.parse_query(self._searched_for or "").quant
        pick, why = recommend(self.variants)
        recommended = pick
        eyebrow = "BEST FOR THIS COMPUTER" if self.variants and any(hardware.memory()) else "SUGGESTED FILE"
        missing = ""
        if asked and self.variants:
            plain = lambda label: label.upper().removeprefix("UD-")
            found = next((v for v in self.variants if plain(v.label) == plain(asked)), None) or next(
                (v for v in self.variants if plain(v.label).startswith(plain(asked))), None)
            if found:
                pick, eyebrow, why = found, "THE FILE YOU SEARCHED FOR", f"It matches \u201c{asked}\u201d in your search."
            else: missing = f"There is no {asked} file here. "
        blocked = bool(self.repo and self.repo.gated)
        suggest = not blocked and not (self.repo and self.repo.runtime_notice)
        states = {}
        for variant in self.variants:
            try: states[variant.key] = hub.local_state(self.repo_id, variant, self.download_folder)
            except (hub.HubError, OSError): states[variant.key] = ("none", 0)
        for variant in self.variants:
            state, have = states[variant.key]
            active = self.active_key == f"{self.repo_id}:{variant.key}"
            tag = "" if not suggest else "Recommended" if variant is recommended else "Your search" if variant is pick else ""
            twin = sum(v.label == variant.label for v in self.variants) > 1
            row = VariantRow(variant, state, have, busy=self.worker is not None, active=active, tag=tag, blocked=blocked,
                             show_file=twin)
            row.clicked.connect(self._variant_clicked); self.variant_box.addWidget(row); self.rows[variant.key] = row
            if active: row.set_progress(*self._last_progress[:2])

        self._best_variant = pick
        self.best.setVisible(bool(pick) and suggest)
        if pick:
            button = self.rows[pick.key].button
            twin = sum(v.label == pick.label for v in self.variants) > 1
            self.best_eyebrow.setText(eyebrow); self.best_name.setText(Path(pick.key).stem if twin else pick.label)
            facts = [format_size(pick.size), hardware.fit(pick.size)[1], quality_hint(pick.label)]
            self.best_facts.setText("  \u00b7  ".join(f for f in facts if f))
            waiting = " Wait for the current download to finish first." if self.worker and not button.isEnabled() else ""
            self.best_why.setText(why + waiting)
            self.best_button.setText(button.text()); self.best_button.setEnabled(button.isEnabled()); self.best_button.setToolTip(button.toolTip())
        if self.variants:
            note = missing + (why if not pick and why else "Smaller files need less memory and run faster; larger ones answer more accurately.")
            self.repo_note.setText(note); self.repo_note.setVisible(True)
        self.files_heading.setVisible(bool(self.variants))
        self.files_heading.setText(f"ALL FILES ({len(self.variants)})")

    # -- downloads ------------------------------------------------------------------------------------------------
    def _variant_clicked(self, variant: hub.Variant):
        key = f"{self.repo_id}:{variant.key}"
        if self.worker and self.active_key == key: return self.worker.cancel()
        state, _ = hub.local_state(self.repo_id, variant, self.download_folder)
        if state == "done": return self.load_requested.emit(str(hub.destination(self.download_folder, self.repo_id, variant.files[0])))
        if self.worker: return
        self._start_download(self.repo_id, variant, self.download_folder)

    def download_variant(self, repo_id: str, variant: hub.Variant):
        """Start a catalog selection without navigating to a repository first."""
        if self.worker: return False
        self._start_download(repo_id, variant, self.download_folder)
        return True

    def _start_download(self, repo_id: str, variant: hub.Variant, root: Path):
        self._say("")
        self.active_repo, self.active_variant, self.active_root = repo_id, variant, root
        self.active_key = f"{repo_id}:{variant.key}"
        try: _state, have = hub.local_state(repo_id, variant, root)
        except (hub.HubError, OSError): have = 0
        self._speed_mark, self._last_progress = (time.monotonic(), have), (have, variant.size, 0.0)
        worker = _DownloadWorker(repo_id, variant, root, self.base, self); self.worker = worker; self.threads.append(worker)
        worker.finished.connect(lambda: self.threads.remove(worker) if worker in self.threads else None)
        worker.progress.connect(self._progress); worker.finished_ok.connect(self._download_done)
        worker.failed.connect(self._download_failed); worker.stopped.connect(self._download_stopped)
        worker.finished.connect(worker.deleteLater); worker.start()
        self._show_bar("Downloading", "Cancel", "cancel")
        self._show_progress(have, variant.size, 0.0); self._render_variants()
        self.download_changed.emit(self._record("downloading", done=have))

    def _record(self, state: str, *, done: int = 0, message: str = "", paths=()) -> dict:
        """The active download as the Downloads page keeps it: enough to show it, and to start it again after a restart
        (the files and their sizes, so no network request is needed to know what Resume has to fetch)."""
        variant = self.active_variant
        return {"id": f"{self.active_repo}:{variant.key}", "kind": "model", "title": hub.Repo(self.active_repo).name,
                "detail": variant.label, "repo_id": self.active_repo, "root": str(self.active_root), "state": state,
                "files": [{"path": f.path, "size": f.size, "sha256": f.sha256} for f in variant.files],
                "companions": [{"path": f.path, "size": f.size, "sha256": f.sha256} for f in variant.companions],
                "done": done, "total": variant.size, "message": message, "paths": [str(p) for p in paths]}

    def resume_download(self, record: dict) -> bool:
        """Start (or continue) the download a Downloads page record describes. False when another one is running."""
        if self.worker: self._say("Wait for the current download to finish first.", error=True); return False
        try:
            variant = hub.Variant(record["detail"], [hub.RepoFile(f["path"], int(f["size"]), f.get("sha256", "")) for f in record["files"]],
                                  [hub.RepoFile(f["path"], int(f["size"]), f.get("sha256", "")) for f in record.get("companions", [])])
            if not variant.files or not hub.valid_repo_id(record["repo_id"]): return False
        except (KeyError, TypeError, ValueError): return False
        self._start_download(record["repo_id"], variant, Path(record["root"]))
        return True

    def cancel_download(self, record_id: str):
        """Stop the running download if it is this one; what was fetched is kept."""
        if self.worker and self.active_key == record_id: self.worker.cancel()

    def downloading(self) -> bool:
        return self.worker is not None

    def _download_name(self) -> str:
        return f"{hub.Repo(self.active_repo).name}  \u00b7  {self.active_variant.label}"

    def _show_bar(self, verb: str, button: str, action: str, detail: str = ""):
        self._bar_action = action
        self.bar_title.setText(f"{verb}  {self._download_name()}")
        self.bar_button.setText(button)
        self.bar_button.setObjectName("primary" if action == "load" else ""); _set_kind(self.bar_button, "")
        running = action == "cancel"
        self.bar_progress.setVisible(running); self.bar_close.setVisible(not running)
        if not running: self.progress_text.setText(detail)
        self.progress_text.setVisible(running or bool(detail))
        self.download_bar.setVisible(True)

    def _bar_clicked(self):
        if self._bar_action == "cancel":
            if self.worker: self.worker.cancel()
        elif self._bar_action == "load":
            self.load_requested.emit(str(hub.destination(self.active_root, self.active_repo, self.active_variant.files[0])))
        elif self._bar_action == "resume" and not self.worker:
            self._start_download(self.active_repo, self.active_variant, self.active_root)

    def _show_progress(self, done: int, total: int, speed: float):
        self.bar_progress.setValue(int(1000 * done / max(1, total)))
        left = (total - done) / speed if speed > 0 else 0
        eta = f"  \u00b7  {int(left // 60)} min {int(left % 60):02d} s left" if speed > 0 and left >= 1 else ""
        rate = f"  \u00b7  {speed / 1e6:.1f} MB/s" if speed > 0 else ""
        self.progress_text.setText(f"{format_size(done)} of {format_size(total)}{rate}{eta}")

    def _progress(self, done, total):
        now = time.monotonic(); mark_time, mark_done = self._speed_mark
        speed = (done - mark_done) / (now - mark_time) if now - mark_time > 0.01 else 0
        if now - mark_time > 2: self._speed_mark = (now, done)                  # a short rolling window
        self._last_progress = (done, total, speed)
        self._show_progress(done, total, speed)
        self.download_progress.emit(self.active_key, done, total, speed)
        row = self.rows.get(self.active_variant.key) if self.active_repo == self.repo_id else None
        if row: row.set_progress(done, total)

    def _download_finished(self):
        self.worker, self.active_key = None, ""; self._render_variants(); self._refresh_results()

    def _download_done(self, paths):
        self._download_finished()
        self._show_bar("Downloaded", "Load now", "load", "It is now in My models.")
        self.download_changed.emit(self._record("done", done=self.active_variant.size, paths=paths))
        self.downloaded.emit(paths)

    def _download_failed(self, text):
        self._download_finished()
        self._show_bar("Could not download", "Resume", "resume", "The part already fetched is kept."
                       if self._partial() else "")
        self._say(text, error=True)
        self.download_changed.emit(self._record("failed", done=self._have(), message=text))

    def _download_stopped(self):
        self._download_finished()
        self._show_bar("Stopped", "Resume", "resume", "Resume continues from where it left off.")
        self.download_changed.emit(self._record("paused", done=self._have(), message="Stopped. Resume continues from where it left off."))

    def _have(self) -> int:
        """Bytes of the active download already on disk, finished files and partial ones alike."""
        try: return hub.local_state(self.active_repo, self.active_variant, self.active_root)[1]
        except (hub.HubError, OSError): return 0

    def _partial(self) -> bool:
        try: return hub.local_state(self.active_repo, self.active_variant, self.active_root)[0] == "partial"
        except (hub.HubError, OSError): return False

    def is_downloading_into(self, files: list[Path]) -> bool:
        """Whether a download is writing to the folder that holds any of these files."""
        if not self.worker: return False
        folder = self.active_root / self.active_repo
        spellings = lambda p: (Path(os.path.abspath(p)), Path(os.path.realpath(p)))           # a link inside the folder counts as inside
        return any(a.is_relative_to(b) for path in files for a, b in zip(spellings(path), spellings(folder)))

    def files_changed(self):
        """Models were deleted elsewhere: bring Download buttons, Downloaded marks and the download bar up to date."""
        if self.download_bar.isVisible() and not self.worker and self._bar_action == "load":
            first = self.active_variant.files[0]
            if not hub.destination(self.active_root, self.active_repo, first).is_file(): self.download_bar.setVisible(False)
        self._render_variants(); self._refresh_results()

    def shutdown(self):
        """Stop a running download and wait for the background threads (called when the window closes)."""
        if self.worker: self.worker.cancel(); self.worker.wait(3000)
        for thread in list(self.threads): thread.wait(2000)
