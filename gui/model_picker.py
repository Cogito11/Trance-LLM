"""The model picker: a modal card over the window with a searchable list of models.

It is drawn inside the main window (a dimmed backdrop and a centered card) rather than as a separate operating
system dialog. The window owns the model list and does the loading; this widget only shows the choices and reports
what was chosen.

The same card is used twice. Opened from the message box it loads the model you pick ("load" mode). Opened from Settings
it only chooses the model that loads at launch ("default" mode): there is a "None" row, the chosen model carries a
"Default" badge instead of "Loaded", Eject is hidden (nothing is loaded or unloaded by choosing a default) and the list
stays usable while a model is loading.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QFrame, QGraphicsOpacityEffect, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QPushButton, QStyle, QStyledItemDelegate, QStyleOptionViewItem, QVBoxLayout)

from .modal import ModalOverlay
from .widgets import NoWheelComboBox
from .theme import COLORS as C

PATH_ROLE = Qt.ItemDataRole.UserRole
DETAIL_ROLE = Qt.ItemDataRole.UserRole + 1
LOADED_ROLE = Qt.ItemDataRole.UserRole + 2
NEEDS_ROLE = Qt.ItemDataRole.UserRole + 3
BADGE_ROLE = Qt.ItemDataRole.UserRole + 4          # the word on a badge other than "Loaded" ("Default" while choosing the default model)
TAGS_ROLE = Qt.ItemDataRole.UserRole + 5
NONE_ENTRY = {"path": "", "title": "None", "details": "Start with no model loaded"}


class ModelRowDelegate(QStyledItemDelegate):
    """A two-line row: the model name, a quieter line of details beneath it, and a badge on the loaded model."""
    HEIGHT = 79

    def sizeHint(self, option, index):
        return QSize(option.rect.width(), self.HEIGHT)

    def paint(self, painter, option, index):
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.text = ""                                           # the style draws the hover/selected background; the text is ours
        style = opt.widget.style() if opt.widget is not None else QApplication.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, opt.widget)
        rect = opt.rect.adjusted(14, 0, -14, 0)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        right = rect.right()
        badge_text = "Loaded" if index.data(LOADED_ROLE) else (index.data(BADGE_ROLE) or "")
        if badge_text:
            font = QFont(opt.font); font.setPixelSize(11); font.setWeight(QFont.Weight.DemiBold)
            width = QFontMetrics(font).horizontalAdvance(badge_text) + 20
            badge = QRect(rect.right() - width + 1, rect.center().y() - 10, width, 20)
            wash = QColor(C["accent"]); wash.setAlphaF(0.16)
            painter.setPen(Qt.PenStyle.NoPen); painter.setBrush(wash); painter.drawRoundedRect(badge, 10, 10)
            painter.setFont(font); painter.setPen(QColor(C["accent"]))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, badge_text)
            right = badge.left() - 12
        elif index.data(NEEDS_ROLE):                            # a GGUF model while no llama.cpp runtime is installed
            font = QFont(opt.font); font.setPixelSize(11); font.setWeight(QFont.Weight.DemiBold)
            width = QFontMetrics(font).horizontalAdvance("Needs runtime") + 20
            chip = QRect(rect.right() - width + 1, rect.center().y() - 10, width, 20)
            painter.setPen(QPen(QColor(C["warning"]), 1)); painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(chip.adjusted(0, 0, -1, -1), 10, 10)
            painter.setFont(font); painter.drawText(chip, Qt.AlignmentFlag.AlignCenter, "Needs runtime")
            right = chip.left() - 12
        room = max(40, right - rect.left())
        title_font = QFont(opt.font); title_font.setPixelSize(13); title_font.setWeight(QFont.Weight.DemiBold)
        detail_font = QFont(opt.font); detail_font.setPixelSize(11)
        painter.setFont(title_font); painter.setPen(QColor(C["text"]))
        title = QFontMetrics(title_font).elidedText(str(index.data(Qt.ItemDataRole.DisplayRole) or ""), Qt.TextElideMode.ElideRight, room)
        painter.drawText(QRect(rect.left(), rect.top() + 9, room, 20), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, title)
        painter.setFont(detail_font); painter.setPen(QColor(C["text_muted"]))
        detail = QFontMetrics(detail_font).elidedText(str(index.data(DETAIL_ROLE) or ""), Qt.TextElideMode.ElideRight, room)
        painter.drawText(QRect(rect.left(), rect.top() + 29, room, 18), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, detail)
        left = rect.left()
        for tag in index.data(TAGS_ROLE) or []:
            width = QFontMetrics(detail_font).horizontalAdvance(tag) + 14
            if left + width > rect.right(): break
            chip = QRect(left, rect.top() + 51, width, 19)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(C["control"]))
            painter.drawRoundedRect(chip, 6, 6)
            painter.setPen(QColor(C["accent"]))
            painter.drawText(chip, Qt.AlignmentFlag.AlignCenter, tag)
            left += width + 5
        painter.restore()


class _SearchField(QLineEdit):
    """A search box whose arrow keys move through the list below it, so a model can be chosen without the mouse."""
    step = Signal(int)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Down, Qt.Key.Key_Up):
            self.step.emit(1 if event.key() == Qt.Key.Key_Down else -1)
            event.accept()
        else:
            super().keyPressEvent(event)


class ModelPicker(ModalOverlay):
    picked = Signal(str)             # the path of the chosen model (load mode)
    default_picked = Signal(str)     # the path of the model chosen to load at launch, "" for none (default mode)
    settings_requested = Signal()
    eject_requested = Signal()
    browse_requested = Signal()
    browse_default_requested = Signal()
    refresh_requested = Signal()
    find_requested = Signal()
    favorites_changed = Signal(list)
    CARD_WIDTH = 600                 # a row's details include the memory estimate and have to fit beside its badge

    def __init__(self, parent):
        super().__init__(parent)
        self._entries: list[dict] = []
        self._loaded = ""
        self._mode, self._default = "load", ""
        self._can_eject, self._loading = False, False
        box = QVBoxLayout(self.card); box.setContentsMargins(22, 18, 22, 18); box.setSpacing(12)
        head = QHBoxLayout(); head.setSpacing(8)
        self.title = QLabel("Select a model"); self.title.setObjectName("modalTitle"); head.addWidget(self.title); head.addStretch(1)
        self.subtitle = QLabel("Loaded by itself each time the app starts, so it is ready to chat straight away.")
        self.subtitle.setObjectName("muted"); self.subtitle.setWordWrap(True); self.subtitle.hide()
        self.close_button = QPushButton("\u2715"); self.close_button.setObjectName("iconButton")
        self.close_button.setFixedSize(30, 30); self.close_button.setToolTip("Close"); self.close_button.setAccessibleName("Close")
        self.close_button.setCursor(Qt.CursorShape.PointingHandCursor); self.close_button.clicked.connect(self.dismiss)
        head.addWidget(self.close_button); box.addLayout(head); box.addWidget(self.subtitle)
        self.search = _SearchField(); self.search.setPlaceholderText("Search models"); self.search.setClearButtonEnabled(True)
        self.search.setAccessibleName("Search models")
        self.search.textChanged.connect(lambda _text: self._populate())
        self.search.returnPressed.connect(self._pick_current); self.search.step.connect(self._step)
        box.addWidget(self.search)
        filters = QHBoxLayout()
        self.favorites = []
        self.recent = []
        self.filter = NoWheelComboBox()
        self.filter.addItems(["All models", "Favorites", "Recent", "Runtime installed", "Fits memory", "Vision", "Speech input",
                              "Speech output", "Reasoning", "Tools", "GGUF", "Trance"])
        self.filter.setAccessibleName("Filter models")
        self.filter.currentIndexChanged.connect(self._populate)
        self.favorite = QPushButton("☆ Favorite")
        self.favorite.setProperty("compact", True)
        self.favorite.setToolTip("Favorite the highlighted model, or right-click any model to toggle its star.")
        self.favorite.clicked.connect(self._favorite)
        self.find = QPushButton("Find models")
        self.find.setProperty("compact", True)
        self.find.clicked.connect(self.dismiss)
        self.find.clicked.connect(self.find_requested)
        filters.addWidget(self.filter, 1)
        filters.addWidget(self.favorite)
        filters.addWidget(self.find)
        box.addLayout(filters)
        self.list = QListWidget(); self.list.setObjectName("modelList"); self.list.setItemDelegate(ModelRowDelegate(self.list))
        self.list.setMouseTracking(True); self.list.setSpacing(2); self.list.setUniformItemSizes(True)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._favorite_at)
        self.list.currentRowChanged.connect(self._favorite_label)
        self.list.itemClicked.connect(self._pick); self.list.itemActivated.connect(self._pick)
        self.empty = QLabel(); self.empty.setObjectName("muted"); self.empty.setWordWrap(True); self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        box.addWidget(self.list, 1); box.addWidget(self.empty, 1)
        rule = QFrame(); rule.setObjectName("sidebarRule"); rule.setFixedHeight(1); box.addWidget(rule)
        foot = QHBoxLayout(); foot.setSpacing(6)
        self.browse_button = QPushButton("Browse\u2026"); self.browse_button.setToolTip("Add a model file from anywhere on this computer")
        self.refresh_button = QPushButton("\u21bb  Refresh list"); self.refresh_button.setToolTip("Look for newly added or newly trained models")
        self.settings_button = QPushButton("Model settings")
        self.settings_button.setToolTip("Review context, GPU layers and KV cache for the loaded model")
        self.settings_button.clicked.connect(self.settings_requested)
        self.eject_button = QPushButton("Eject"); self.eject_button.setToolTip("Unload the loaded model and free its memory")
        self.eject_button.setEnabled(False)
        for b in (self.browse_button, self.refresh_button, self.settings_button, self.eject_button):
            b.setProperty("compact", True); b.setCursor(Qt.CursorShape.PointingHandCursor)
        self.browse_button.clicked.connect(self._browse)
        self.refresh_button.clicked.connect(self.refresh_requested)
        self.eject_button.clicked.connect(self.eject_requested)
        foot.addWidget(self.browse_button); foot.addWidget(self.refresh_button); foot.addStretch(1); foot.addWidget(self.settings_button); foot.addWidget(self.eject_button)
        box.addLayout(foot)
        self.loading_settings = QCheckBox("Open Loading Settings Upon Selection")
        self.loading_settings.setToolTip("Review context, GPU layers and KV cache before loading a GGUF model.")
        self.loading_settings.setObjectName("filterCheck")
        box.addWidget(self.loading_settings)

    # ---- content
    def set_models(self, entries: list[dict], loaded: str = "", *, can_eject: bool = False, loading: bool = False):
        """`entries` are dicts with `path`, `title`, `details` and optionally `needs_runtime`; the loaded model is listed first.

        While a model is `loading` the list waits and the footer button offers to cancel the load instead of ejecting."""
        self._entries, self._loaded = list(entries), loaded
        self._can_eject, self._loading = can_eject, loading
        self._sync_state()

    def set_eject_state(self, can_eject: bool, loading: bool):
        self.eject_button.setText("Cancel loading" if loading else "Eject")
        self.eject_button.setToolTip("Stop loading this model" if loading else "Unload the loaded model and free its memory")
        self.settings_button.setEnabled(can_eject and not loading)
        self.settings_button.setVisible(self._mode != "default" and not loading and self._loaded.lower().endswith(".gguf"))
        self.eject_button.setEnabled(loading or can_eject)

    def _sync_state(self):
        """Draw the card for the current mode and the last state it was given (what is loaded, whether a load is running)."""
        default = self._mode == "default"
        loading = self._loading and not default      # choosing the launch default has nothing to do with the model that is loading
        self.set_eject_state(self._can_eject and bool(self._loaded), self._loading)
        self.eject_button.setVisible(not default)                # there is nothing to eject while choosing a default
        self.loading_settings.setVisible(not default and not loading)
        self.subtitle.setVisible(default)
        self.list.setEnabled(not loading); self.search.setEnabled(not loading)
        if loading:                                  # the rows are custom-painted, so they would not look unavailable by themselves
            dim = QGraphicsOpacityEffect(self.list); dim.setOpacity(0.4); self.list.setGraphicsEffect(dim)
        else: self.list.setGraphicsEffect(None)
        self.title.setText("Choose a default model" if default else "Loading a model\u2026" if loading else "Select a model")
        self._populate()

    def _favorite_at(self, point):
        item = self.list.itemAt(point)
        if item and item.data(PATH_ROLE):
            self.list.setCurrentItem(item)
            self._favorite()

    def _favorite_label(self):
        item = self.list.currentItem()
        path = item.data(PATH_ROLE) if item else ""
        self.favorite.setEnabled(bool(path))
        self.favorite.setText("★ Unfavorite" if path in self.favorites else "☆ Favorite")

    def _favorite(self):
        item = self.list.currentItem()
        if not item: return
        path = item.data(PATH_ROLE)
        if not path: return
        if path in self.favorites: self.favorites.remove(path)
        else: self.favorites.append(path)
        self.favorites_changed.emit(self.favorites)
        self._populate()
        if path in self.visible_paths(): self.list.setCurrentRow(self.visible_paths().index(path))

    def _populate(self):
        terms = self.search.text().casefold().split()
        self.list.clear()
        default = self._mode == "default"
        # Loading: the loaded model first. Choosing a default: "None", then the current default, then the rest.
        first = self._default if default else self._loaded
        entries = list(self._entries)
        if default and self._default and not any(e["path"] == self._default for e in entries):      # a default whose file has gone stays visible, and replaceable
            entries.append({"path": self._default, "title": Path(self._default).name, "details": "File not found. Choose another model, or None."})
        category = self.filter.currentText()
        recency = {p: i for i, p in enumerate(self.recent)}
        def rank(e):
            path = e["path"]
            if category == "Recent": return recency.get(path, len(recency))
            return (path != first, path not in self.favorites)
        rows = ([NONE_ENTRY] if default else []) + sorted(entries, key=rank)
        for entry in rows:
            haystack = f"{entry['title']} {entry['details']} {Path(entry['path']).name}".casefold()
            tags = entry.get("tags", [])
            if entry is not NONE_ENTRY:
                if category == "Favorites" and entry["path"] not in self.favorites: continue
                if category == "Recent" and entry["path"] not in recency: continue
                if category == "Runtime installed" and not entry.get("runtime_installed"): continue
                if category == "Fits memory" and not entry.get("fits"): continue
                if self.filter.currentIndex() >= 5 and category not in tags: continue
            haystack += " " + " ".join(tag for tag in tags if tag != "llama.cpp").casefold()
            if entry is NONE_ENTRY: haystack += " no model empty nothing"
            if not all(term in haystack for term in terms): continue
            item = QListWidgetItem(("★  " if entry["path"] in self.favorites else "") + entry["title"])
            item.setData(TAGS_ROLE, tags)
            item.setData(PATH_ROLE, entry["path"]); item.setData(DETAIL_ROLE, entry["details"])
            item.setData(LOADED_ROLE, not default and entry["path"] == self._loaded); item.setToolTip((entry["path"] + "\n" + entry["details"] + "\nRight-click to toggle favorite") if entry["path"] else "Start the app with no model loaded")
            item.setData(BADGE_ROLE, "Default" if default and entry["path"] == self._default else "")
            item.setData(NEEDS_ROLE, bool(entry.get("needs_runtime")) and not (default and entry["path"] == self._default))
            self.list.addItem(item)
        if self.list.count(): self.list.setCurrentRow(0)
        self._favorite_label()
        shown = self.list.count() > 0
        self.list.setVisible(shown); self.empty.setVisible(not shown)
        self.empty.setText("No models match your search." if self._entries else
                           "No models found yet. Use Browse\u2026 to add a model file, or Refresh list after training one.")

    def visible_paths(self) -> list[str]:
        return [self.list.item(i).data(PATH_ROLE) for i in range(self.list.count())]

    # ---- choosing
    def _step(self, delta: int):
        if self.list.count():
            self.list.setCurrentRow(max(0, min(self.list.count() - 1, self.list.currentRow() + delta)))

    def _pick_current(self):
        item = self.list.currentItem()
        if item is not None: self._pick(item)

    def _pick(self, item):
        path = item.data(PATH_ROLE)
        default = self._mode == "default"
        self.dismiss()
        (self.default_picked if default else self.picked).emit(path)

    def _browse(self):
        default = self._mode == "default"
        self.dismiss()
        (self.browse_default_requested if default else self.browse_requested).emit()

    # ---- showing and hiding
    def open(self, mode: str = "load", default: str = ""):
        """Show the card. ``mode="default"`` is for choosing the model that loads at launch; ``default`` is the current choice."""
        assert mode in ("load", "default")
        self._mode, self._default = mode, default
        self.filter.setCurrentIndex(0)
        self.search.clear()
        self._sync_state()
        super().open()
        self.search.setFocus()
