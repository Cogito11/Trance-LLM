"""Home setup and Storage preferences. Avoid importing project-bound modules before setup."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QIcon
from PySide6.QtWidgets import (QDialog, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QMessageBox, QProgressBar, QPushButton, QSizePolicy, QVBoxLayout)

from .modal import ModalOverlay
from .home import default_home, FOLDERS, backup_home, folder_sizes, free_space, is_home, prepare_home, remember_home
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
        first_run = isinstance(parent, HomeOverlay)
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
        layout.addWidget(label("TRANCE LLM   /   STORAGE", "eyebrow"))
        layout.addWidget(label("Choose your home folder" if not first_run else "Welcome to Trance LLM", "title"))
        if not first_run:
            intro = "Choose a location for a new home or open an existing home or backup."
        else:
            kind = install_kind()
            location = "in Documents" if kind in (DEB, INSTALLER) else (
                "in the source folder" if kind == SOURCE else "beside the app")
            intro = (f"By default, Trance LLM keeps your files in a single folder {location}. "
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
        actions.addStretch()
        actions.addWidget(button("Cancel", self.reject))
        self.confirm = button("", self._confirm)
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
        self.confirm.setText("Use this home" if existing else "Create home")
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
    """First launch shares the Storage form, embedded in the main window."""
    CARD_WIDTH = 560

    def __init__(self, parent, error):
        super().__init__(parent)
        self.form = HomeDialog(default_home(), self, error=error)
        layout = QVBoxLayout(self.card)
        layout.setContentsMargins(1, 1, 1, 1)
        layout.addWidget(self.form)
        self.form.resized.connect(self._fit)

    def _card_height(self, width):
        return max(300, min(self.height() - 2 * self.MARGIN, self.form.layout().totalHeightForWidth(width - 4) + 4))

    def can_dismiss(self):
        # A stray backdrop click shouldn't quit the application.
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
        box.addWidget(label("Home folder", "themeName"))
        self.path = label(str(root), "aboutValue")
        box.addWidget(self.path)
        self.usage = label()
        box.addWidget(self.usage)
        actions = QHBoxLayout()
        actions.addWidget(button("Open folder", self._open))
        self.change = button("Change home…", self._change)
        actions.addWidget(self.change)
        actions.addStretch()
        self.refresh = button("Refresh", self.refresh_usage)
        actions.addWidget(self.refresh)
        box.addLayout(actions)
        self.notice = label(style="configHint")
        self.notice.hide()
        box.addWidget(self.notice)
        self.sizes = {}
        table = QGridLayout()
        table.setColumnStretch(1, 1)
        table.setHorizontalSpacing(12)
        for index, (name, description) in enumerate(FOLDERS.items()):
            link = button(name, self._open)
            link.setProperty("subfolder", name)
            link.setAccessibleName(f"Open {name} folder")
            link.setToolTip(str(root / name))
            table.addWidget(link, index, 0)
            table.addWidget(label(description), index, 1)
            self.sizes[name] = QLabel("…")
            table.addWidget(self.sizes[name], index, 2, Qt.AlignmentFlag.AlignRight)
        box.addLayout(table)
        row = QHBoxLayout()
        row.addWidget(label("Additional GGUF folders", "themeName"), 1)
        row.addWidget(button("Add folder…", self._add))
        box.addLayout(row)
        self.paths = []
        self.listing = QGridLayout()
        self.listing.setColumnStretch(0, 1)
        box.addLayout(self.listing)
        box.addWidget(label("External models stay in their original folders and are excluded from home usage and backups."))
        row = QHBoxLayout()
        row.addWidget(button("Back up home…", self._request_backup))
        row.addWidget(button("Clear partial downloads…", self._request_cleanup))
        row.addStretch()
        box.addLayout(row)
        box.addWidget(label("To restore a backup, choose Change home → Use existing home and select the backup folder."))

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
            remove = button("Remove", self._remove_path)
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
