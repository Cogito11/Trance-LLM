"""The Settings page (About, the color theme and the model loaded at launch) and the Runtimes page (the Trance engine and llama.cpp)."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRectF, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QProgressBar,
                               QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget)

from . import APP_DEVELOPER, APP_DEVELOPER_HANDLE, APP_NAME, APP_REPO_URL, APP_VERSION
from .theme import DEFAULT_PALETTE, PALETTES, SYSTEM, THEMES, THEME_INFO
from .update_card import UpdateCard
from .home_ui import StorageCard
from . import capabilities, storage
from .speech_packages import engine_for, model_key, MODELS
from .version import install_format, system_description
from .widgets import NoWheelComboBox, style_combo_popup, DropdownButton, ShrinkableLabel, discard


class ThemePreview(QWidget):
    """A miniature of the app painted in one palette's own colors (not the current theme's), so a dark theme and a
    light one can be told apart, and judged, before either is picked."""

    def __init__(self, name: str, parent=None):
        super().__init__(parent)
        self.name = name
        self.setFixedHeight(58)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        frame = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        shape = QPainterPath(); shape.addRoundedRect(frame, 8, 8)
        if self.name == SYSTEM:                                   # both modes at once: Black on the left, White on the right
            half = frame.width() / 2
            for colors, part in ((PALETTES["black"], QRectF(frame.left(), frame.top(), half, frame.height())),
                                 (PALETTES["white"], QRectF(frame.left() + half, frame.top(), half, frame.height()))):
                painter.save(); painter.setClipRect(part); self._miniature(painter, frame, shape, colors); painter.restore()
            painter.setPen(QPen(QColor(PALETTES["black"]["border_strong"]), 1)); painter.setBrush(Qt.BrushStyle.NoBrush)
        else:
            colors = PALETTES[self.name]
            self._miniature(painter, frame, shape, colors)
            painter.setPen(QPen(QColor(colors["border_strong"]), 1)); painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(shape)

    @staticmethod
    def _miniature(painter, frame, shape, colors):
        painter.fillPath(shape, QColor(colors["base"]))
        painter.save(); painter.setClipPath(shape, Qt.ClipOperation.IntersectClip)
        side = QRectF(frame.left(), frame.top(), frame.width() * 0.27, frame.height())
        painter.fillRect(side, QColor(colors["surface"]))
        painter.fillRect(QRectF(side.right(), frame.top(), 1, frame.height()), QColor(colors["border"]))
        bar = lambda x, y, w, h, token, r=2.0: (painter.setPen(Qt.PenStyle.NoPen), painter.setBrush(QColor(colors[token])),
                                                painter.drawRoundedRect(QRectF(x, y, w, h), r, r))
        x, y = side.left() + 8, frame.top() + 9
        bar(x, y, side.width() - 16, 7, "accent", 3)                             # the selected sidebar entry
        bar(x, y + 12, side.width() - 22, 4, "text_muted"); bar(x, y + 21, side.width() - 18, 4, "text_muted")
        content = side.right() + 12
        bar(content, y, frame.width() * 0.30, 6, "text", 3)                      # a heading
        bar(content, y + 14, frame.width() * 0.5, 4, "text_muted"); bar(content, y + 22, frame.width() * 0.4, 4, "text_muted")
        bar(frame.right() - 44, frame.bottom() - 19, 34, 11, "accent", 5)         # a primary button
        bar(frame.right() - 55, frame.bottom() - 17, 7, 7, "accent_2", 3.5)        # the secondary accent
        painter.restore()


class ThemeCard(QPushButton):
    """A selectable card previewing a palette."""

    def __init__(self, name: str, parent=None):
        super().__init__(parent)
        title, blurb = THEME_INFO[name]
        self.setObjectName("themeCard"); self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor); self.setMinimumSize(190, 160)
        self.setAccessibleName(f"{title} theme")
        box = QVBoxLayout(self); box.setContentsMargins(14, 14, 14, 14); box.setSpacing(8)
        box.addWidget(ThemePreview(name))
        name_label = QLabel(title); name_label.setObjectName("themeName"); box.addWidget(name_label)
        blurb_label = QLabel(blurb); blurb_label.setObjectName("muted"); blurb_label.setWordWrap(True); box.addWidget(blurb_label)
        box.addStretch(1)
        for child in self.findChildren(QWidget):  # clicks anywhere on the card select it
            child.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)


class ThemeGrid(QWidget):
    """Theme cards in as many columns as fit (three at most), reflowing as the window is resized."""
    GAP = 12

    def __init__(self, cards, parent=None):
        super().__init__(parent)
        self.cards, self._columns = list(cards), 0
        self.grid = QGridLayout(self); self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(self.GAP); self.grid.setVerticalSpacing(self.GAP)
        self._flow(3)

    def columns(self) -> int:
        return self._columns

    def minimumSizeHint(self):
        # One card is all it needs: it reflows into fewer columns instead of asking its page for three cards of width.
        hint = super().minimumSizeHint()
        hint.setWidth(self.cards[0].minimumWidth() if self.cards else hint.width())
        return hint

    def _flow(self, columns: int):
        if columns == self._columns: return
        self._columns = columns
        while self.grid.count(): self.grid.takeAt(0)
        for column in range(3): self.grid.setColumnStretch(column, 1 if column < columns else 0)
        for n, card in enumerate(self.cards): self.grid.addWidget(card, n // columns, n % columns)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        card = self.cards[0].minimumWidth() if self.cards else 190
        self._flow(max(1, min(3, (self.width() + self.GAP) // (card + self.GAP))))


class RuntimeRow(QFrame):
    """One llama.cpp runtime. Installed, it shows where it lives and offers Use / Open folder / Remove (and Update when
    the app has a newer build of it); not installed yet, it shows what it is and offers only Download (there is no
    folder to open and nothing to remove)."""
    open_requested = Signal(str)
    use_requested = Signal(str)
    remove_requested = Signal(str)
    download_requested = Signal(str)            # a flavor id
    update_requested = Signal(str)              # the key of an installed download
    cancel_requested = Signal()

    def __init__(self, name, *, entry=None, flavor=None, recommended=False, version="", update_tip="", parent=None):
        """`entry` is the InstalledRuntime when it is on disk; `flavor` is the downloadable catalog entry, if any.
        `version` is the build to show beside the name: the installed one for a runtime that is on disk, otherwise the
        newest one the Download button would fetch."""
        super().__init__(parent)
        self.entry, self.flavor = entry, flavor
        self.installed = entry is not None
        self.setObjectName("runtimeRow")
        box = self.grid = QGridLayout(self); box.setContentsMargins(14, 10, 12, 10); box.setHorizontalSpacing(10); box.setVerticalSpacing(8)
        box.setColumnStretch(0, 1)
        text = QVBoxLayout(); text.setSpacing(2)
        self._top = top = QHBoxLayout(); top.setSpacing(8)
        self.name_label = ShrinkableLabel(self._without_version(name, version)); self.name_label.setObjectName("rowName"); top.addWidget(self.name_label)
        self.version_tag = QLabel(version); self.version_tag.setObjectName("versionTag"); self.version_tag.setVisible(bool(version))
        self.version_tag.setToolTip(f"Installed version: llama.cpp {version}" if self.installed else f"Latest version available to download: llama.cpp {version}")
        top.addWidget(self.version_tag)
        self.badge = QLabel("In use"); self.badge.setObjectName("badge"); self.badge.setVisible(bool(entry and entry.active)); top.addWidget(self.badge)
        self.recommended_badge = QLabel("Recommended"); self.recommended_badge.setObjectName("badge"); self.recommended_badge.setVisible(recommended)
        top.addWidget(self.recommended_badge)
        self.update_badge = QLabel("Update available"); self.update_badge.setObjectName("badge")
        self.update_badge.setVisible(bool(entry and entry.update_tag)); top.addWidget(self.update_badge)
        top.addStretch(1); text.addLayout(top)
        if entry is not None:
            size = f"  \u00b7  {entry.size_bytes / 1e6:,.0f} MB" if entry.size_bytes else ""
            detail, tip = str(entry.path) + size, str(entry.path)
        else:
            detail = f"{flavor.detail}  \u00b7  ~{flavor.approx_mb} MB download"; tip = detail
        self.path_label = QLabel(detail); self.path_label.setObjectName("muted"); self.path_label.setWordWrap(True)
        self.path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse); self.path_label.setToolTip(tip)
        text.addWidget(self.path_label)
        self.progress = QProgressBar(); self.progress.setVisible(False); text.addWidget(self.progress)
        box.addLayout(text, 0, 0)
        self.actions = QHBoxLayout(); self.actions.setSpacing(10); self._buttons_below = False
        box.addLayout(self.actions, 0, 1, Qt.AlignmentFlag.AlignTop)
        self.download_button = QPushButton("Download"); self.download_button.setObjectName("primary")
        self.update_button = QPushButton("Update"); self.update_button.setObjectName("primary")
        if entry is not None and entry.update_tag:
            self.update_badge.setToolTip(f"llama.cpp {entry.update_tag} is newer than this runtime.")
            self.update_button.setToolTip(update_tip or f"Install llama.cpp {entry.update_tag} in place of this build. This runtime is kept until the new one is ready.")
        self.use_button = QPushButton("Use"); self.open_button = QPushButton("Open folder")
        self.remove_button = QPushButton("Remove" if entry and entry.removable else "Stop using")
        for b in (self.download_button, self.update_button, self.use_button, self.open_button, self.remove_button):
            b.setProperty("compact", True); self.actions.addWidget(b, 0, Qt.AlignmentFlag.AlignTop)
        self.download_button.setVisible(not self.installed)
        self.update_button.setVisible(bool(entry and entry.update_tag))
        self.use_button.setVisible(bool(entry and entry.source == "managed" and not entry.active))
        self.open_button.setVisible(self.installed)
        self.remove_button.setVisible(bool(entry and (entry.removable or entry.source == "custom")))
        if entry is not None:
            self.update_button.clicked.connect(self._update_clicked)
            self.use_button.clicked.connect(lambda: self.use_requested.emit(entry.key))
            self.open_button.clicked.connect(lambda: self.open_requested.emit(str(entry.folder)))
            self.remove_button.clicked.connect(lambda: self.remove_requested.emit(entry.key))
        else:
            self.download_button.clicked.connect(self._download_clicked)
        self._downloading = False
        self._updating = False

    def _fit_buttons(self):
        """The buttons sit beside the text while the whole name fits next to them, and drop to a row of their own below it
        when it does not, so a narrow window never makes the row wider than the page."""
        margins = self.grid.contentsMargins()
        needed = self._top.sizeHint().width() + self.actions.sizeHint().width() + self.grid.horizontalSpacing() + margins.left() + margins.right()
        below = self._buttons_below
        if not below and self.width() < needed: below = True
        elif below and self.width() > needed + 24: below = False
        if below == self._buttons_below: return
        self._buttons_below = below
        self.grid.removeItem(self.actions)
        if below: self.grid.addLayout(self.actions, 1, 0, 1, 2, Qt.AlignmentFlag.AlignRight)
        else: self.grid.addLayout(self.actions, 0, 1, Qt.AlignmentFlag.AlignTop)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_buttons()

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        return hint.boundedTo(hint.__class__(max(self._top.minimumSize().width(), self.actions.minimumSize().width()) + 40, hint.height())) \
            if self._buttons_below else hint

    @staticmethod
    def _without_version(name: str, version: str) -> str:
        """The row's name minus the build number, which the version tag beside it now says on its own."""
        if version:
            for part in (f"llama.cpp {version} \u00b7 ", f" \u00b7 {version}"):
                name = name.replace(part, "")
        return name

    def _update_clicked(self):
        if self._updating: self.cancel_requested.emit()
        else: self.update_requested.emit(self.entry.key)

    def set_update_state(self, *, updating: bool, locked: bool):
        """`updating`: this row is being replaced right now (its Update button becomes Cancel and a progress bar shows).
        `locked`: another download is running, so the row waits."""
        self._updating = updating
        self.update_button.setText("Cancel" if updating else "Update")
        self.progress.setVisible(updating)
        for button in (self.use_button, self.open_button, self.remove_button): button.setEnabled(not updating)
        self.setEnabled(updating or not locked)

    def _download_clicked(self):
        if self._downloading: self.cancel_requested.emit()
        else: self.download_requested.emit(self.flavor.id)

    def set_download_state(self, *, downloading: bool, locked: bool):
        """`downloading`: this row is the one being fetched (its button becomes Cancel). `locked`: another download is
        running, so everything else waits."""
        self._downloading = downloading
        self.download_button.setText("Cancel" if downloading else "Download")
        self.progress.setVisible(downloading)
        self.setEnabled(downloading or not locked)

    def set_progress(self, done: int, total: int, text: str):
        if total > 0:
            self.progress.setRange(0, total); self.progress.setValue(done)
            self.progress.setFormat(f"{text}  \u00b7  {done/1e6:.0f} / {total/1e6:.0f} MB")
        else:
            self.progress.setRange(0, 0); self.progress.setFormat(text)


class ElidedLabel(QLabel):
    """A one-line label that cuts long text (a file path) with an ellipsis instead of widening the page."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._full = ""
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

    def set_full_text(self, text: str, tooltip: str = ""):
        self._full = text; self.setToolTip(tooltip or text); self._elide()

    def full_text(self) -> str:
        return self._full

    def _elide(self):
        self.setText(self.fontMetrics().elidedText(self._full, Qt.TextElideMode.ElideMiddle, max(20, self.width())))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._elide()


class EngineCard(QFrame):
    """The built-in Trance CUDA engine. Read-only: it ships with the app, so there is nothing to install or choose."""
    GPU_UNKNOWN = "Detected the first time a Trance model loads"

    def __init__(self, binary: Path, bundled: bool = False, parent=None):
        super().__init__(parent)
        self.binary, self.bundled, self._gpu = Path(binary), bundled, ""
        self.setObjectName("settingsCard")
        box = QVBoxLayout(self); box.setContentsMargins(18, 16, 18, 16); box.setSpacing(10)
        head = QHBoxLayout(); head.setSpacing(10)
        title = QLabel("Trance engine"); title.setObjectName("themeName"); head.addWidget(title)
        badge = QLabel("Built in"); badge.setObjectName("badge"); head.addWidget(badge); head.addStretch(1); box.addLayout(head)
        blurb = QLabel("Runs models trained with Trance")
        blurb.setObjectName("muted"); blurb.setWordWrap(True); box.addWidget(blurb)
        grid = QGridLayout(); grid.setHorizontalSpacing(16); grid.setVerticalSpacing(6); grid.setColumnStretch(1, 1)
        self.status = QLabel(); self.status.setWordWrap(True); self.location = ElidedLabel(); self.gpu = QLabel(); self.gpu.setWordWrap(True)
        for row, (name, widget) in enumerate((("Status", self.status), ("Location", self.location), ("GPU", self.gpu))):
            caption = QLabel(name); caption.setObjectName("muted"); grid.addWidget(caption, row, 0, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(widget, row, 1)
        box.addLayout(grid)
        self.refresh()

    def set_gpu(self, text: str):
        """The engine reports its GPU when it starts, e.g. `NVIDIA GeForce RTX 4060 (compute capability 8.9)`."""
        self._gpu = text.split(" (compute")[0].strip()
        self.refresh()

    def refresh(self):
        found = self.binary.is_file()
        self.status.setText("Ready to use" if found else "Not found. Build it first: nvcc -O3 -o trance trance.cu -lcublas (see the README).")
        self.status.setObjectName("" if found else "configHint"); self.status.setProperty("bad", not found)
        self.status.style().unpolish(self.status); self.status.style().polish(self.status)
        self.location.set_full_text("Bundled with the app" if self.bundled and found else str(self.binary), str(self.binary))
        self.gpu.setText(self._gpu or (self.GPU_UNKNOWN if found else "Unavailable"))

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()                                  # the binary may have been built since the app started


class RuntimeCard(QFrame):
    """The llama.cpp runtimes: every build this system can download is listed, installed or not, and runtimes that
    already exist on this computer can be located and used too."""

    def __init__(self, manager, parent=None):
        super().__init__(parent)
        self.manager = manager
        self.rows: dict = {}                    # row key -> RuntimeRow (catalog rows are keyed like their installed form)
        self._last_progress = (0, 0, "")
        self.setObjectName("settingsCard")
        box = QVBoxLayout(self); box.setContentsMargins(18, 16, 18, 16); box.setSpacing(10)
        heading_row = QHBoxLayout(); heading_row.setSpacing(8)
        title = QLabel("llama.cpp runtime"); title.setObjectName("themeName"); heading_row.addWidget(title); heading_row.addStretch(1)
        self.check_button = QPushButton("Check for updates"); self.check_button.setProperty("compact", True)
        self.check_button.setToolTip("Ask GitHub for the newest llama.cpp release. Nothing is downloaded until you choose Update or Download.")
        heading_row.addWidget(self.check_button); box.addLayout(heading_row)
        blurb = QLabel("Runs GGUF models")
        blurb.setObjectName("muted"); blurb.setWordWrap(True); box.addWidget(blurb)
        self.check_label = QLabel(); self.check_label.setObjectName("muted"); self.check_label.setWordWrap(True); box.addWidget(self.check_label)
        self.channel_box = QCheckBox("Also offer the newest builds (less tested)"); self.channel_box.setObjectName("filterCheck")      # the theme's checkbox look
        self.channel_box.setToolTip("Numbered releases (v1.1.1 and so on) are what Download and Update follow by default. The newest builds come "
                                    "straight from development: they have the latest model support and fixes, and may also have new bugs.")
        box.addWidget(self.channel_box)
        heading = QLabel("AVAILABLE RUNTIMES"); heading.setObjectName("eyebrow"); box.addSpacing(6); box.addWidget(heading)
        self.unavailable = QLabel("No prebuilt runtime is available for this system. Choose a llama-server you already have below.")
        self.unavailable.setObjectName("muted"); self.unavailable.setWordWrap(True); box.addWidget(self.unavailable)
        self.list_box = QVBoxLayout(); self.list_box.setSpacing(8); box.addLayout(self.list_box)
        self.error = QLabel(); self.error.setObjectName("configHint"); self.error.setProperty("bad", True); self.error.setWordWrap(True)
        self.error.setVisible(False); box.addWidget(self.error)
        self.note = QLabel(); self.note.setObjectName("configHint"); self.note.setWordWrap(True); self.note.setVisible(False); box.addWidget(self.note)
        header = QHBoxLayout(); header.setSpacing(8)
        found = QLabel("ALREADY ON THIS COMPUTER"); found.setObjectName("eyebrow"); header.addWidget(found); header.addStretch(1)
        self.choose_button = QPushButton("Choose existing\u2026"); self.choose_button.setProperty("compact", True); header.addWidget(self.choose_button)
        box.addSpacing(6); box.addLayout(header)
        self.external_box = QVBoxLayout(); self.external_box.setSpacing(8); box.addLayout(self.external_box)
        self.external_empty = QLabel("No existing runtime in use. If you already have llama.cpp, choose its llama-server file and the app will use it.")
        self.external_empty.setObjectName("muted"); self.external_empty.setWordWrap(True); box.addWidget(self.external_empty)
        self.choose_button.clicked.connect(self._choose)
        self.check_button.clicked.connect(self._check)
        self.channel_box.toggled.connect(lambda on: manager.set_channel("newest" if on else "release"))
        manager.changed.connect(self.refresh); manager.progress.connect(self._progress); manager.install_failed.connect(self._failed)
        self.refresh()

    @staticmethod
    def _clear(layout):
        while layout.count():
            item = layout.takeAt(0)
            if item.widget() is not None: discard(item.widget())

    def _connect(self, row):
        row.open_requested.connect(self._open); row.use_requested.connect(self.manager.use); row.remove_requested.connect(self._remove)
        row.download_requested.connect(self._download); row.cancel_requested.connect(self.manager.cancel_install)
        row.update_requested.connect(self._update)

    def refresh(self):
        manager = self.manager
        installing, flavor_id = manager.installing, manager.installing_flavor
        self.choose_button.setEnabled(not installing)
        if installing: self.error.setVisible(False)
        self._show_check_state(installing)
        self._clear(self.list_box); self._clear(self.external_box)
        self.rows = {}
        entries = {entry.key: entry for entry in manager.installed()}
        recommended = manager.recommended()
        used = set()
        for flavor in manager.flavors:                              # every build on offer, whether or not it is installed
            key = manager.install_key(flavor.id); entry = entries.get(key); used.add(key)
            row = RuntimeRow(flavor.label, entry=entry, flavor=flavor, recommended=flavor.id == recommended,
                             update_tip=manager.describe_update(entry.update_tag) if entry is not None and entry.update_tag else "",
                             version=entry.version if entry is not None else manager.offered_tag())   # what is installed, or the build a download would fetch
            row.name_label.setToolTip(flavor.detail)
            self._connect(row)
            if entry is None:
                downloading = installing and flavor.id == flavor_id and not manager.updating_key   # an update is shown on the row it replaces
                row.set_download_state(downloading=downloading, locked=installing)
                if downloading: row.set_progress(*self._last_progress)
            else:
                row.setEnabled(not installing)
            self.list_box.addWidget(row); self.rows[key] = row
        for key, entry in entries.items():                          # other downloads (an older build, say) stay manageable
            if key in used or entry.source != "managed": continue
            row = RuntimeRow(entry.name, entry=entry, version=entry.version, update_tip=manager.describe_update(entry.update_tag) if entry.update_tag else ""); self._connect(row)
            if entry.update_tag:
                updating = installing and key == manager.updating_key
                row.set_update_state(updating=updating, locked=installing)
                if updating: row.set_progress(*self._last_progress)
            else:
                row.setEnabled(not installing)
            self.list_box.addWidget(row); self.rows[key] = row
        for key, entry in entries.items():                          # runtimes that were not downloaded here
            if entry.source == "managed": continue
            row = RuntimeRow(entry.name, entry=entry); self._connect(row); row.setEnabled(not installing)
            self.external_box.addWidget(row); self.rows[key] = row
        self.unavailable.setVisible(not manager.flavors)
        self.external_empty.setVisible(not any(e.source != "managed" for e in entries.values()))

    def _show_check_state(self, installing: bool):
        """The Check for updates button, what the last check found, the channel choice and any note about the last install."""
        manager = self.manager
        for widget in (self.check_button, self.check_label, self.channel_box): widget.setVisible(manager.can_check)
        checking = manager.checking
        self.check_button.setText("Checking\u2026" if checking else "Check for updates"); self.check_button.setEnabled(not installing and not checking)
        text, kind = manager.check_summary()
        self.check_label.setText(text); self.check_label.setObjectName("muted" if kind == "info" else "configHint"); self.check_label.setProperty("bad", kind == "bad")   # accent when up to date, red on an error
        self.check_label.style().unpolish(self.check_label); self.check_label.style().polish(self.check_label)
        self.channel_box.setEnabled(not installing and not checking)
        self.channel_box.blockSignals(True); self.channel_box.setChecked(manager.channel == "newest"); self.channel_box.blockSignals(False)
        self.note.setText(manager.install_note); self.note.setVisible(bool(manager.install_note) and not installing)

    def _check(self):
        self.error.setVisible(False); self.manager.check_for_updates()

    def _download(self, flavor_id):
        self.error.setVisible(False); self._last_progress = (0, 0, "Starting\u2026")
        self.manager.start_install(flavor_id)

    def _update(self, key):
        self.error.setVisible(False); self._last_progress = (0, 0, "Starting\u2026")
        self.manager.update(key)

    def _progress(self, done, total, text):
        self._last_progress = (done, total, text)
        row = self.rows.get(self.manager.updating_key)
        if row is None and self.manager.installing_flavor: row = self.rows.get(self.manager.install_key(self.manager.installing_flavor))
        if row is not None: row.set_progress(done, total, text)

    def _failed(self, message):
        self.error.setText(message); self.error.setVisible(True)
        self.error.style().unpolish(self.error); self.error.style().polish(self.error)

    def _choose(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose llama-server", str(Path.home()), "")
        if path: self.manager.set_custom(path)

    def _open(self, folder):
        QDesktopServices.openUrl(QUrl.fromLocalFile(folder))

    def _remove(self, key):
        if key == "custom": self.manager.clear_custom()
        else: self.manager.remove_install(key)


class DefaultModelCard(QFrame):
    """Choose the model that loads by itself when the app starts.

    The card only shows the choice. Pressing the button asks the window (``choose_requested``) to open the same searchable
    model picker that the message box uses, in its "choose a default" form, so a long list of models can be searched.
    """
    choose_requested = Signal()
    NONE = "None  \u00b7  start with no model loaded"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("settingsCard")
        box = QVBoxLayout(self); box.setContentsMargins(18, 16, 18, 16); box.setSpacing(10)
        title = QLabel("Default model"); title.setObjectName("themeName"); box.addWidget(title)
        blurb = QLabel("Loaded automatically each time the app starts, so it is ready to chat straight away. "
                       "A loaded model uses memory (GPU memory for most models); choose None to start empty and pick one yourself.")
        blurb.setObjectName("muted"); blurb.setWordWrap(True); box.addWidget(blurb)
        self.button = DropdownButton(); self.button.setAccessibleName("Default model"); self.button.setToolTip("Choose the model that loads when the app starts")
        self.button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.button.clicked.connect(self.choose_requested)
        box.addWidget(self.button)
        self._selected = ""

    def value(self) -> str:
        """The path of the chosen default model, or "" for none."""
        return self._selected

    def set_models(self, models: list[tuple[str, str]], selected: str = ""):
        """`models` is a list of (path, label). A saved default whose file has gone is still shown, so merely opening
        Settings never forgets it."""
        self._selected = selected
        label = next((text for path, text in models if path == selected), None)
        if not selected: self.button.set_label(self.NONE, placeholder=True)
        elif label is None: self.button.set_label(f"{Path(selected).name}  \u00b7  not found")
        else: self.button.set_label(label)


class AboutCard(QFrame):
    """The About block at the top of Settings: the app's name, then one labelled row each for the version, how it was
    packaged, the system it runs on and who made it, and a link to the project at the bottom."""
    ICON = Path(__file__).parent / "assets" / "trance.svg"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("aboutCard")
        box = QVBoxLayout(self); box.setContentsMargins(20, 18, 20, 16); box.setSpacing(0)
        brand = QHBoxLayout(); brand.setSpacing(14); brand.setContentsMargins(0, 0, 0, 14)
        icon = QLabel(); icon.setFixedSize(44, 44); icon.setPixmap(QIcon(str(self.ICON)).pixmap(44, 44))
        self.name_label = QLabel(APP_NAME); self.name_label.setObjectName("aboutName")
        brand.addWidget(icon); brand.addWidget(self.name_label, 1); box.addLayout(brand)
        self.values = {}
        for title, value in (("Version", APP_VERSION), ("Format", install_format()), ("System", system_description()),
                             ("Developed by", f"{APP_DEVELOPER} ({APP_DEVELOPER_HANDLE})")):
            box.addWidget(self._rule())
            row = QHBoxLayout(); row.setContentsMargins(0, 10, 0, 10); row.setSpacing(8)
            caption = QLabel(title); caption.setObjectName("aboutLabel"); caption.setFixedWidth(130)
            text = QLabel(value); text.setObjectName("aboutValue"); text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            row.addWidget(caption); row.addWidget(text, 1); box.addLayout(row)
            self.values[title] = text
        box.addWidget(self._rule())
        links = QHBoxLayout(); links.setContentsMargins(0, 14, 0, 0)
        self.github_button = QPushButton("GitHub"); self.github_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.github_button.setToolTip(APP_REPO_URL); self.github_button.setAccessibleName("Open the Trance LLM project on GitHub")
        self.github_button.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(APP_REPO_URL)))       # opens only when clicked
        links.addWidget(self.github_button); links.addStretch(1); box.addLayout(links)

    @staticmethod
    def _rule() -> QFrame:
        rule = QFrame(); rule.setObjectName("aboutRule"); rule.setFixedHeight(1)
        return rule


class _BoxLabel(QLabel):
    """The words beside a check box, when they are too long for the box itself (which cannot wrap): a click ticks it."""
    def __init__(self, text: str, box: QCheckBox):
        super().__init__(text)
        self._box = box
        self.setWordWrap(True); self.setCursor(Qt.CursorShape.PointingHandCursor); self.setBuddy(box)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()): self._box.click()


class SpeechCard(QFrame):
    """Independent choices for recording a draft and listening to a message."""
    changed = Signal(str, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("settingsCard")
        box = QVBoxLayout(self)
        box.setContentsMargins(18, 16, 18, 16)
        box.setSpacing(8)
        self.checks, self.models, self.engines = {}, {}, {}
        for key, title, description in (
            ("dictation", "Dictation", "Use the microphone next to the model picker to write a draft. Choose a model that understands speech."),
            ("read_aloud", "Read aloud", "Listen to a message using the speaker below it. Choose a model that generates speech."),
        ):
            check = self.checks[key] = QCheckBox(title)
            check.setObjectName("filterCheck")
            check.setCursor(Qt.CursorShape.PointingHandCursor)
            box.addWidget(check)
            note = QLabel(description)
            note.setObjectName("muted")
            note.setWordWrap(True)
            box.addWidget(note)
            engine = self.engines[key] = NoWheelComboBox()
            engine.setAccessibleName(title + " runtime")
            engine.addItem("llama.cpp", "llama")
            if key == "dictation": engine.addItem("Whisper", "whisper")
            else: engine.addItem("Piper", "piper")
            style_combo_popup(engine)
            engine.currentIndexChanged.connect(lambda _, k=key: self.changed.emit(k + "_engine", self.engines[k].currentData()))
            row = QHBoxLayout()
            row.addWidget(engine)
            combo = self.models[key] = NoWheelComboBox()
            combo.setAccessibleName(title + " model")
            combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            style_combo_popup(combo)
            combo.setEnabled(False)
            check.toggled.connect(lambda on, c=combo: c.setEnabled(on and c.count() > 1))
            check.toggled.connect(lambda on, k=key: self.changed.emit(k, on))
            combo.currentIndexChanged.connect(lambda _, k=key: self._picked(k))
            row.addWidget(combo, 1)
            box.addLayout(row)
            if key == "dictation":
                self.language = NoWheelComboBox()
                self.language.setAccessibleName("Whisper language")
                for code, name in (("", "Auto-detect"), ("en", "English"), ("ar", "Arabic"),
                                   ("zh", "Chinese"), ("nl", "Dutch"), ("fr", "French"),
                                   ("de", "German"), ("hi", "Hindi"), ("it", "Italian"),
                                   ("ja", "Japanese"), ("ko", "Korean"), ("pl", "Polish"),
                                   ("pt", "Portuguese"), ("ru", "Russian"), ("es", "Spanish"),
                                   ("tr", "Turkish"), ("uk", "Ukrainian")):
                    self.language.addItem("Whisper language · " + name, code)
                style_combo_popup(self.language)
                self.language.currentIndexChanged.connect(
                    lambda _: self.changed.emit("whisper_language", self.language.currentData()))
                box.addWidget(self.language)
            box.addSpacing(6)
        self.gpu = QCheckBox("Use GPU for speech (llama.cpp)")
        self.gpu.setObjectName("filterCheck")
        self.gpu.toggled.connect(lambda on: self.changed.emit("speech_gpu", on))
        box.addWidget(self.gpu)
        note = QLabel("Whisper and Piper run locally on CPU. The GPU setting applies to llama.cpp, which retries on CPU if GPU memory runs out during loading.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        box.addWidget(note)
        self.manage = QPushButton("Get speech runtimes and models")
        self.manage.setProperty("compact", True)
        box.addWidget(self.manage, 0, Qt.AlignmentFlag.AlignLeft)

    def _picked(self, key):
        combo = self.models[key]
        path = combo.currentData() or ""
        combo.setToolTip(path)
        self.changed.emit(model_key(key, self.engines[key].currentData()), path)

    def refresh(self, preferences, models, packages=None, discovered=()):
        self.language.setVisible(engine_for(preferences, "dictation") == "whisper")
        self.language.blockSignals(True)
        self.language.setCurrentIndex(max(0, self.language.findData(preferences.get("whisper_language", ""))))
        self.language.blockSignals(False)
        for key, check in {**self.checks, "speech_gpu": self.gpu}.items():
            check.blockSignals(True)
            check.setChecked(preferences.get(key, key == "speech_gpu") is True)
            check.blockSignals(False)
        for key, combo in self.models.items():
            engine = engine_for(preferences, key)
            selector = self.engines[key]
            selector.blockSignals(True)
            selector.setCurrentIndex(selector.findData(engine))
            selector.blockSignals(False)
            saved = preferences.get(model_key(key, engine))
            combo.blockSignals(True)
            combo.clear()
            task = "speech-to-text" if key == "dictation" else "text-to-speech"
            if engine == "llama":
                choices = [(label, path) for path, label, caps in models if capabilities.supports_speech(caps, key)]
                empty = f"No compatible {task} models found"
            else:
                available = packages and packages.binary(engine)
                choices = [(label, path) for path, label in packages.models(engine, discovered).items()] if available else []
                empty = f"Download a {engine.title()} model" if available else f"Install {engine.title()} in Runtimes"
            prompt = "Choose a voice…" if engine == "piper" else "Choose a model…"
            combo.addItem(prompt if choices else empty, "")
            for label, path in sorted(choices, key=lambda pair: pair[0].casefold()):
                combo.addItem(label, path)
                combo.setItemData(combo.count() - 1, path, Qt.ItemDataRole.ToolTipRole)
            combo.setCurrentIndex(max(0, combo.findData(saved)) if isinstance(saved, str) else 0)
            combo.setToolTip(combo.currentData() or "")
            combo.setEnabled(self.checks[key].isChecked() and bool(choices))
            combo.blockSignals(False)
        self.gpu.setEnabled(any(engine.currentData() == "llama" for engine in self.engines.values()))


class AttachmentsCard(QFrame):
    """How attached text files reach the model."""
    inline_toggled = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("settingsCard")
        box = QVBoxLayout(self); box.setContentsMargins(18, 16, 18, 16); box.setSpacing(8)
        wording = "Add text documents directly to model context if small enough"
        self.inline = QCheckBox()
        self.inline.setObjectName("filterCheck"); self.inline.setChecked(True); self.inline.setCursor(Qt.CursorShape.PointingHandCursor)
        self.inline.setAccessibleName(wording)
        self.inline.toggled.connect(self.inline_toggled)
        row = QHBoxLayout(); row.setSpacing(4)
        row.addWidget(self.inline, 0, Qt.AlignmentFlag.AlignTop); row.addWidget(_BoxLabel(wording, self.inline), 1)
        box.addLayout(row)
        note = QLabel("Attached files are always copied into the chat\u2019s workspace folder, under attachments. Small ones are also "
                      "written into the prompt, so the model reads them without any tool. Larger ones, or all of them with this off, "
                      "are only named to the model, which opens them with the Read files tool.")
        note.setObjectName("muted"); note.setWordWrap(True); box.addWidget(note)


class WorkspacesCard(QFrame):
    """How much the chats' workspace folders hold, and the way to them."""
    manage_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("settingsCard")
        box = QVBoxLayout(self); box.setContentsMargins(18, 16, 18, 16); box.setSpacing(8)
        self.summary = QLabel(); self.summary.setWordWrap(True); box.addWidget(self.summary)
        note = QLabel("The folders where chats keep their files and attachments. Deleting a chat leaves its folder unless you say otherwise.")
        note.setObjectName("muted"); note.setWordWrap(True); box.addWidget(note)
        row = QHBoxLayout()
        self.manage_button = QPushButton("View and manage\u2026"); self.manage_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.manage_button.clicked.connect(lambda _checked=False: self.manage_requested.emit())
        row.addWidget(self.manage_button); row.addStretch(1); box.addLayout(row)
        self.set_summary("")

    def set_summary(self, text: str):
        self.summary.setText(text or "No workspace folders yet.")


def _scrolling_page(page: QWidget, title: str, trailing: QWidget | None = None) -> QVBoxLayout:
    """Give a page the standard scrolling form layout with its title; returns the layout to fill.
    ``trailing`` is an optional widget shown at the right end of the title row."""
    outer = QVBoxLayout(page); outer.setContentsMargins(0, 0, 0, 0)
    scroll = QScrollArea(); scroll.setObjectName("formScroll"); scroll.setWidgetResizable(True); outer.addWidget(scroll)
    content = QWidget(); scroll.setWidget(content)
    layout = QVBoxLayout(content); layout.setContentsMargins(30, 28, 30, 24); layout.setSpacing(14)
    heading = QLabel(title); heading.setObjectName("title")
    if trailing is None:
        layout.addWidget(heading)
    else:
        row = QHBoxLayout(); row.setSpacing(12); row.addWidget(heading, 1); row.addWidget(trailing, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(row)
    return layout


class SettingsPage(QWidget):
    """About, updates, the color theme and the model that loads at launch."""
    theme_selected = Signal(str)
    default_model_requested = Signal()          # the person pressed the default model button: the window opens the model picker

    def __init__(self, current: str = DEFAULT_PALETTE, parent=None):
        super().__init__(parent)
        self.version_badge = QLabel(f"Version {APP_VERSION}"); self.version_badge.setObjectName("badge")
        self.version_badge.setAccessibleName(f"Trance LLM version {APP_VERSION}")
        layout = _scrolling_page(self, "Settings", self.version_badge)
        about = QLabel("ABOUT"); about.setObjectName("eyebrow"); layout.addWidget(about)
        self.about_card = AboutCard(); layout.addWidget(self.about_card)
        updates = QLabel("UPDATES"); updates.setObjectName("eyebrow"); layout.addSpacing(8); layout.addWidget(updates)
        self.update_card = UpdateCard(); layout.addWidget(self.update_card)         # bound to the updater by the main window
        eyebrow = QLabel("APPEARANCE"); eyebrow.setObjectName("eyebrow"); layout.addSpacing(8); layout.addWidget(eyebrow)
        self.group = QButtonGroup(self); self.group.setExclusive(True); self.cards = {}
        for name in THEMES:
            card = ThemeCard(name); self.group.addButton(card); self.cards[name] = card
            card.clicked.connect(lambda checked=False, n=name: self.theme_selected.emit(n))
        self.theme_grid = ThemeGrid(self.cards.values()); layout.addWidget(self.theme_grid)
        heading = QLabel("MODELS"); heading.setObjectName("eyebrow"); layout.addSpacing(8); layout.addWidget(heading)
        self.default_model_card = DefaultModelCard(); layout.addWidget(self.default_model_card)
        self.default_model_card.choose_requested.connect(self.default_model_requested)
        speech = QLabel("SPEECH"); speech.setObjectName("eyebrow"); layout.addSpacing(8); layout.addWidget(speech)
        self.speech_card = SpeechCard(); layout.addWidget(self.speech_card)
        attachments = QLabel("ATTACHMENTS"); attachments.setObjectName("eyebrow"); layout.addSpacing(8); layout.addWidget(attachments)
        self.attachments_card = AttachmentsCard(); layout.addWidget(self.attachments_card)
        workspaces = QLabel("WORKSPACES"); workspaces.setObjectName("eyebrow"); layout.addSpacing(8); layout.addWidget(workspaces)
        self.workspaces_card = WorkspacesCard(); layout.addWidget(self.workspaces_card)
        storage_title = QLabel("STORAGE"); storage_title.setObjectName("eyebrow"); layout.addSpacing(8); layout.addWidget(storage_title)
        self.storage_card = StorageCard(storage.ROOT); layout.addWidget(self.storage_card)
        layout.addStretch(1)
        self.select(current)

    def set_models(self, models: list[tuple[str, str]], default: str = ""):
        """Refresh the models offered as the launch default."""
        self.default_model_card.set_models(models, default)

    def select(self, name: str):
        """Mark a theme as current without emitting theme_selected."""
        if name in self.cards: self.cards[name].setChecked(True)


class SpeechRuntimeCard(QFrame):
    def __init__(self, packages):
        super().__init__()
        self.packages = packages
        self.setObjectName("settingsCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)
        title = QLabel("Speech runtimes")
        title.setObjectName("themeName")
        layout.addWidget(title)
        intro = QLabel("Download a runtime and a model or voice, then select both in Settings → Speech. These run locally on CPU.")
        intro.setWordWrap(True)
        intro.setObjectName("muted")
        layout.addWidget(intro)
        self.rows = {}
        for key, runtime in packages.runtimes.items():
            heading = QLabel("DICTATION" if key == "whisper" else "READ ALOUD")
            heading.setObjectName("eyebrow")
            layout.addWidget(heading)
            row = QHBoxLayout()
            row.addWidget(QLabel(runtime.label), 1)
            install = QPushButton()
            install.setProperty("compact", True)
            install.clicked.connect(lambda _, p=runtime: self.toggle(p))
            row.addWidget(install)
            layout.addLayout(row)
            row = QHBoxLayout()
            combo = NoWheelComboBox()
            combo.setAccessibleName("Whisper model" if key == "whisper" else "Piper voice")
            combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            style_combo_popup(combo)
            for model in MODELS:
                if model.engine == key: combo.addItem(f"{model.label}  ·  {model.size/1e6:.0f} MB", model)
            combo.currentIndexChanged.connect(self.refresh)
            row.addWidget(combo, 1)
            download = QPushButton()
            download.setProperty("compact", True)
            download.clicked.connect(lambda _, c=combo: packages.start(c.currentData()))
            row.addWidget(download)
            layout.addLayout(row)
            self.rows[key] = install, combo, download
        row = QHBoxLayout()
        self.bar = QProgressBar()
        self.stop = QPushButton("Cancel")
        self.stop.setProperty("compact", True)
        self.stop.clicked.connect(packages.cancel)
        row.addWidget(self.bar, 1)
        row.addWidget(self.stop)
        layout.addLayout(row)
        self.message = QLabel()
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        self.settings = QPushButton("Open speech settings")
        self.settings.setProperty("compact", True)
        layout.addWidget(self.settings, 0, Qt.AlignmentFlag.AlignLeft)
        packages.changed.connect(self.refresh)
        packages.progress.connect(self.progress)
        self.refresh()

    def toggle(self, runtime):
        if self.packages.installed(runtime):
            from PySide6.QtWidgets import QMessageBox
            if QMessageBox.question(self, "Remove runtime", f"Remove {runtime.label}? Your downloaded models will be kept.") == QMessageBox.StandardButton.Yes:
                self.packages.remove(runtime)
        else:
            self.packages.start(runtime)

    def refresh(self):
        manager = self.packages
        busy = manager.worker is not None
        for key, (button, combo, download) in self.rows.items():
            runtime = manager.runtimes[key]
            installed = manager.installed(runtime)
            button.setText("Remove runtime" if installed else f"Download · {runtime.size/1e6:.0f} MB")
            button.setEnabled(not busy)
            combo.setEnabled(not busy)
            present = manager.installed(combo.currentData())
            download.setEnabled(not busy and not present)
            download.setText("Downloaded" if present else "Download model" if key == "whisper" else "Download voice")
        self.bar.setVisible(busy)
        self.stop.setVisible(busy)
        if busy: self.progress("", 0, manager.worker.package.size)
        self.message.setText(manager.message if self.rows else "Speech downloads are available on Linux and Windows x86-64.")
        self.message.setVisible(bool(self.message.text()))

    def progress(self, key, done, total):
        self.bar.setRange(0, total)
        self.bar.setValue(done)
        self.bar.setFormat(f"{done/1e6:.1f} / {total/1e6:.1f} MB" if done != total else "Verifying and installing…")


class RuntimesPage(QWidget):
    """The engines that run models: the built-in Trance engine and the llama.cpp runtimes."""

    def __init__(self, runtimes, engine_binary, parent=None, *, engine_bundled=False, speech=None):
        super().__init__(parent)
        layout = _scrolling_page(self, "Runtimes")
        intro = QLabel("The engines that run your models."); intro.setObjectName("muted"); intro.setWordWrap(True); layout.addWidget(intro)
        self.engine_card = EngineCard(engine_binary, engine_bundled); layout.addWidget(self.engine_card)
        self.runtime_card = RuntimeCard(runtimes); layout.addWidget(self.runtime_card)
        if speech is not None:
            self.speech_card = SpeechRuntimeCard(speech)
            layout.addWidget(self.speech_card)
        layout.addStretch(1)
