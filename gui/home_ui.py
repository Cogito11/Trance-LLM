"""Home setup and Storage preferences. Avoid importing project-bound modules before setup."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QIcon
from PySide6.QtWidgets import (QDialog, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QMessageBox, QProgressBar, QPushButton, QSizePolicy, QVBoxLayout, QWidget)

from .modal import ModalOverlay
from .home import default_home, FOLDERS, backup_home, folder_sizes, free_space, is_home, prepare_home, remember_home, validate_home
from .version import DEB, INSTALLER, SOURCE, install_kind


def label(text="", style="muted"):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setObjectName(style)
    widget.setWordWrap(True)
    widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    widget.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return widget


def button(text, callback):
    widget = QPushButton(text)
    widget.setProperty("compact", True)
    widget.clicked.connect(callback)
    return widget


class HomeDialog(QDialog):
    resized = Signal()

    def __init__(self, suggested: Path, parent=None, *, error=""):
        self.first_run = first_run = isinstance(parent, HomeOverlay)
        super().__init__(parent.card if first_run else parent)
        if first_run:
            self.setWindowFlags(Qt.WindowType.Widget)
            self.setStyleSheet("QDialog { background: transparent; }")
        self.setWindowTitle("Trance LLM · Home folder")
        self.setWindowIcon(QIcon(str(Path(__file__).parent / "assets/trance.svg")))
        self.setMinimumWidth(490)
        self.resize(560, 440)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 24, 26, 24)
        layout.setSpacing(14)
        layout.addWidget(label("STEP 2 OF 3   /   STORAGE" if first_run else "TRANCE LLM   /   STORAGE", "eyebrow"))
        layout.addWidget(label("Choose your home folder", "title"))
        if not first_run:
            intro = "Choose a location for a new home or open an existing home or backup."
        else:
            kind = install_kind()
            location = "in Documents" if kind in (DEB, INSTALLER) else (
                "in the source folder" if kind == SOURCE else "beside the app")
            intro = (f"By default, TranceLLM keeps your files in a single folder {location}. "
                     "Models can take several gigabytes. You can change this location later in Settings → Storage.")
        layout.addWidget(label(intro, "aboutValue"))
        frame = QFrame()
        frame.setObjectName("settingsCard")
        inside = QVBoxLayout(frame)
        inside.setContentsMargins(16, 14, 16, 14)
        self.path_label = label(style="themeName")
        self.free = label()
        inside.addWidget(self.path_label)
        inside.addWidget(self.free)
        inside.addSpacing(8)
        grid = QGridLayout()
        for index, name in enumerate(FOLDERS):
            item = QLabel(name + "/")
            item.setObjectName("parameter")
            item.setToolTip(FOLDERS[name])
            grid.addWidget(item, index // 3, index % 3)
        inside.addLayout(grid)
        layout.addWidget(frame)
        choices = QHBoxLayout()
        choices.addWidget(button("Choose location…", self._new))
        choices.addWidget(button("Use existing home…", self._existing))
        choices.addStretch()
        layout.addLayout(choices)
        if not first_run:
            layout.addWidget(label("The new home opens on the next launch. Your current files stay where they are."))
        self.error = label(style="configHint")
        self.error.setProperty("bad", True)
        layout.addWidget(self.error)
        actions = QHBoxLayout()
        if first_run:
            self.back = button("Back", parent.show_welcome)
            actions.addWidget(self.back)
        actions.addStretch()
        if not first_run: actions.addWidget(button("Cancel", self.reject))
        self.confirm = button("", parent.show_downloads if first_run else self._confirm)
        self.confirm.setObjectName("primary")
        self.confirm.setDefault(True)
        actions.addWidget(self.confirm)
        layout.addLayout(actions)
        self._select(suggested, existing=is_home(suggested))
        self._error(error)

    def _error(self, text):
        self.error.setText(text)
        self.error.setVisible(bool(text))
        if self.isVisible():
            self.layout().activate()
            self.resized.emit()

    def _select(self, path, *, existing):
        self.path = path
        self.existing = existing
        self.path_label.setText(str(path))
        self.free.setText(f"{free_space(path)}   ·   " + ("Existing home" if existing else "New home"))
        self.confirm.setText("Next" if self.first_run else "Use this home" if existing else "Create home")
        self._error("")

    def _new(self):
        selected = QFileDialog.getExistingDirectory(self, "Choose a parent folder for TranceLLM", str(self.path.parent))
        if selected:
            path = Path(selected).resolve()
            if path.name != "TranceLLM" and not is_home(path):
                path /= "TranceLLM"
            self._select(path, existing=is_home(path))

    def _existing(self):
        selected = QFileDialog.getExistingDirectory(self, "Select a TranceLLM home or backup", str(self.path.parent))
        if selected:
            self._select(Path(selected).resolve(), existing=True)

    def _confirm(self):
        try:
            prepare_home(self.path, create=not self.existing)
            remember_home(self.path)
        except (ValueError, OSError) as exc:
            self._error(str(exc))
            return
        self.accept()


class HomeOverlay(ModalOverlay):
    """First-run wizard. Bind the selected home only at Finish or the first download."""
    CARD_WIDTH = 560

    def __init__(self, parent, error):
        from .starters import StarterPage

        super().__init__(parent)
        self.pending = ""
        self.welcome = QWidget()
        self.welcome.setObjectName("setupPage")
        intro = QVBoxLayout(self.welcome)
        intro.setContentsMargins(30, 26, 30, 26)
        intro.setSpacing(14)
        intro.addWidget(label("STEP 1 OF 3   /   WELCOME", "eyebrow"))
        intro.addStretch()
        logo = QLabel()
        logo.setPixmap(parent.windowIcon().pixmap(60, 60))
        intro.addWidget(logo)
        intro.addWidget(label("Welcome to TranceLLM", "title"))
        intro.addWidget(label("Your all-in-one local AI app. Chat with models, compare their answers, or train a model of your own on this computer.", "aboutValue"))
        intro.addWidget(label("First, choose where to keep your chats and models. Then pick any optional downloads you’d like to start with."))
        intro.addStretch()
        actions = QHBoxLayout()
        actions.addStretch()
        self.next = button("Next", self.show_folder)
        self.next.setObjectName("primary")
        actions.addWidget(self.next)
        intro.addLayout(actions)
        self.form = HomeDialog(default_home(), self, error=error)
        self.starters = StarterPage()
        self.starters.previous.connect(self.show_folder)
        self.starters.requested.connect(self._commit)
        self.starters.finished.connect(self._finish)
        layout = QVBoxLayout(self.card)
        layout.setContentsMargins(1, 1, 1, 1)
        self.steps = (self.welcome, self.form, self.starters)
        for step in self.steps: layout.addWidget(step)
        self.form.resized.connect(self._fit)
        self._show(self.form if error else self.welcome)

    def _show(self, page):
        self.page = page
        for step in self.steps: step.setVisible(page is step)
        self.CARD_WIDTH = 734 if page is self.starters else 560
        self._fit()
        self.focus_page()

    def focus_page(self):
        (self.next if self.page is self.welcome else self.form.confirm if self.page is self.form
         else self.starters.finish).setFocus()

    def show_welcome(self):
        self._show(self.welcome)

    def show_folder(self):
        self._show(self.form)

    def show_downloads(self):
        try:
            validate_home(self.form.path, create=not self.form.existing)
        except (ValueError, OSError) as error:
            self.form._error(str(error))
            return
        self._show(self.starters)

    def _commit(self, key):
        if self.starters.window_owner is not None:
            return self.starters.start(key)
        self.pending = key
        self.form._confirm()
        if not self.form.result():
            self.pending = ""
            self.show_folder()

    def activate_downloads(self):
        window = self.parent()
        window.centralWidget().setEnabled(False)
        self.raise_()
        self.starters.activate(window, self.pending)
        self.focus_page()

    def _finish(self):
        if self.starters.window_owner is None:
            self._commit("")
            return
        self.parent().centralWidget().setEnabled(True)
        self._close()
        self.parent().composer.setFocus()
        self.deleteLater()

    def _card_height(self, width):
        target = self.page.layout().totalHeightForWidth(width - 4) + 4
        minimum = 380 if self.page is self.welcome else 604 if self.page is self.starters else 300
        return min(self.height() - 2 * self.MARGIN, max(minimum, target))

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and self.page is not self.form:
            if self.page is self.starters and self.pending: self._finish()
            elif self.page is self.starters: self.show_folder()
            else: self.form.reject()
        else:
            super().keyPressEvent(event)

    def can_dismiss(self):
        return False


class _Result(QObject):
    ready = Signal(object, str)


class _Task(QRunnable):
    def __init__(self, work, done):
        super().__init__()
        self.work = work
        self.result = _Result()
        self.result.ready.connect(done)

    def run(self):
        try:
            value = self.work()
        except Exception as exc:
            self.result.ready.emit(None, str(exc))
        else:
            self.result.ready.emit(value, "")


class _BackupProgress(QDialog):
    def reject(self):
        # Escape must not re-enable writes while the copy is running.
        pass


class StorageCard(QFrame):
    paths_changed = Signal(list)
    maintenance_requested = Signal(str)

    def __init__(self, root: Path, parent=None):
        super().__init__(parent)
        self.root = root
        self.setObjectName("settingsCard")
        box = QVBoxLayout(self)
        box.setContentsMargins(18, 16, 18, 16)
        box.setSpacing(10)
        from .widgets import CardGrid, ReflowRow

        location = QFrame()
        location.setObjectName("homeLocation")
        summary = QVBoxLayout(location)
        summary.setContentsMargins(16, 12, 16, 14)
        summary.setSpacing(8)
        title = QHBoxLayout()
        title.addWidget(label("Home folder", "findHeading"), 1)
        self.refresh = self._action("Refresh", self.refresh_usage, "regenerate")
        title.addWidget(self.refresh)
        summary.addLayout(title)
        self.path = label(str(root), "homePath")
        self.path.setToolTip(str(root))
        summary.addWidget(self.path)
        self.usage = label()
        summary.addWidget(self.usage)
        open_home = self._action("Open folder", self._open, "folder")
        open_home.setObjectName("primary")
        self.change = self._action("Change home…", self._change, "edit")
        summary.addWidget(ReflowRow([open_home], [self.change], spacing=10, align_left=True))
        self.notice = label(style="configHint")
        self.notice.hide()
        summary.addWidget(self.notice)
        box.addWidget(location)

        box.addWidget(label("Home contents", "themeName"))
        icons = {"Models": "cube", "Configs": "sliders", "Datasets": "grid", "Chats": "chat",
                 "Workspace": "folder", "Presets": "bookmark", "Training": "chart",
                 "Runtimes": "chip", "Settings": "settings"}
        self.sizes = {}
        folders = []
        for name, description in FOLDERS.items():
            tile = QPushButton()
            tile.setObjectName("homeFolder")
            tile.setProperty("subfolder", name)
            tile.setAccessibleName(f"Open {name} folder")
            tile.setAccessibleDescription(description)
            tile.setToolTip(str(root / name))
            tile.setCursor(Qt.CursorShape.PointingHandCursor)
            tile.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            tile.setMinimumWidth(164)
            tile.clicked.connect(self._open)
            details = QVBoxLayout(tile)
            details.setContentsMargins(14, 12, 14, 12)
            details.setSpacing(6)
            heading = QHBoxLayout()
            icon = QLabel()
            icon.setProperty("storageIcon", icons.get(name, "folder"))
            heading.addWidget(icon)
            heading.addWidget(label(name, "folderName"), 1)
            details.addLayout(heading)
            detail = label(description)
            detail.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
            details.addWidget(detail, 1)
            self.sizes[name] = QLabel("…")
            self.sizes[name].setObjectName("folderSize")
            details.addWidget(self.sizes[name])
            for child in tile.findChildren(QLabel):
                child.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            folders.append(tile)
        self.folder_grid = CardGrid(folders)
        box.addWidget(self.folder_grid)

        def section(name, action=None):
            rule = QFrame()
            rule.setObjectName("aboutRule")
            rule.setFixedHeight(1)
            box.addSpacing(4)
            box.addWidget(rule)
            row = QHBoxLayout()
            row.addWidget(label(name, "themeName"), 1)
            if action: row.addWidget(action)
            box.addLayout(row)

        section("Additional GGUF folders", self._action("Add folder…", self._add, "new_folder"))
        self.paths = []
        self.listing = QGridLayout()
        self.listing.setColumnStretch(0, 1)
        box.addLayout(self.listing)
        box.addWidget(label("External models stay in their original folders and are excluded from home usage and backups."))
        section("Maintenance")
        backup = self._action("Back up home…", self._request_backup, "copy")
        clear = self._action("Clear partial downloads…", self._request_cleanup, "close")
        box.addWidget(ReflowRow([backup], [clear], spacing=10, align_left=True))
        box.addWidget(label("To restore a backup, choose Change home → Use existing home and select the backup folder."))
        self.refresh_icons()

    @staticmethod
    def _action(text, callback, icon):
        from .icons import sidebar_icon
        action = button(text, callback)
        action.setProperty("storageIcon", icon)
        action.setIcon(sidebar_icon(icon))
        return action

    def refresh_icons(self):
        from .icons import sidebar_icon
        from .theme import COLORS as C
        for image in self.folder_grid.findChildren(QLabel):
            if icon := image.property("storageIcon"):
                image.setPixmap(sidebar_icon(icon).pixmap(16, 16))
        for action in self.findChildren(QPushButton):
            if icon := action.property("storageIcon"):
                tint = C["on_accent"] if action.objectName() == "primary" else C["text_subtle"]
                action.setIcon(sidebar_icon(icon, tint))

    def set_override(self):
        self.change.setEnabled(False)
        self.notice.setText("This launch uses --project or TRANCE_PROJECT_DIR. Launch normally to change your home.")
        self.notice.show()

    def _request_backup(self):
        self.maintenance_requested.emit("backup")

    def _request_cleanup(self):
        self.maintenance_requested.emit("clear")

    def _open(self):
        path = self.root / (self.sender().property("subfolder") or "")
        if not path.is_dir() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            QMessageBox.warning(self, "Open folder", f"Could not open {path}")

    def _change(self):
        dialog = HomeDialog(self.root, self)
        if dialog.exec():
            self.notice.setText(f"Next launch will use {dialog.path}")
            self.notice.setVisible(dialog.path != self.root)
        dialog.deleteLater()

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh_usage()

    def refresh_usage(self):
        if not self.refresh.isEnabled(): return
        self.refresh.setEnabled(False)
        self.usage.setText(f"{free_space(self.root)}   ·   Calculating usage…")
        root = self.root
        QThreadPool.globalInstance().start(_Task(lambda: folder_sizes(root), self._sizes_ready))

    def _sizes_ready(self, sizes, error):
        from .library import format_size
        self.refresh.setEnabled(True)
        if error:
            self.usage.setText(error)
            return
        for name, size in sizes.items():
            self.sizes[name].setText(format_size(size) if size is not None else "Unavailable")
        total = format_size(sum(n for n in sizes.values() if n is not None))
        extra = " (partial)" if None in sizes.values() else ""
        self.usage.setText(f"{total} in home{extra}   ·   {free_space(self.root)}")

    def set_search_paths(self, paths):
        self.paths = [p for p in paths if isinstance(p, str) and p] if isinstance(paths, list) else []
        while self.listing.count():
            widget = self.listing.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        for i, path in enumerate(self.paths):
            self.listing.addWidget(label(path, "aboutValue"), i, 0)
            remove = self._action("Remove", self._remove_path, "close")
            remove.setProperty("folder", path)
            remove.setToolTip("Stop searching this folder. Files stay on disk.")
            self.listing.addWidget(remove, i, 1)

    def _remove_path(self):
        folder = self.sender().property("folder")
        self._paths([p for p in self.paths if p != folder])

    def _paths(self, paths):
        self.set_search_paths(paths)
        self.paths_changed.emit(self.paths)

    def _add(self):
        path = QFileDialog.getExistingDirectory(self, "Search for GGUF models", str(self.root))
        if path and path not in self.paths and Path(path) != self.root / "Models":
            self._paths([*self.paths, path])

    def backup(self):
        parent = QFileDialog.getExistingDirectory(self, "Choose a backup location outside this home", str(self.root.parent))
        if not parent: return
        self.destination = Path(parent) / datetime.now().strftime("TranceLLM backup %Y-%m-%d %H-%M-%S")
        self.progress = _BackupProgress(self)
        self.progress.setWindowTitle("Backing up home")
        self.progress.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)
        layout = QVBoxLayout(self.progress)
        layout.addWidget(QLabel("Copying home folders, including models and runtimes…"))
        bar = QProgressBar()
        bar.setRange(0, 0)
        layout.addWidget(bar)
        self.progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.progress.show()
        root, destination = self.root, self.destination
        QThreadPool.globalInstance().start(_Task(lambda: backup_home(root, destination), self._backup_done))

    def _backup_done(self, _, error):
        self.progress.accept()
        self.progress.deleteLater()
        if error:
            QMessageBox.warning(self, "Backup failed", error)
        else:
            QMessageBox.information(self, "Backup complete", f"Home copied to {self.destination}")
