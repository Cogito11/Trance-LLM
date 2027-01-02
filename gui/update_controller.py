"""The state behind the Updates card in Settings: idle, checking, up to date, available, downloading, ready or failed.

It runs gui/updates.py on a worker thread and reports each change through ``changed``. Nothing starts by itself: every
network request begins with ``check()`` or ``download()``, which the card's buttons call.
"""
from __future__ import annotations

import os
import shutil
import threading
from pathlib import Path

from PySide6.QtCore import QObject, QThread, QTimer, Signal

from . import APP_VERSION, portable_update
from .updates import (UNSUPPORTED_REASONS, CheckResult, Cancelled, UpdateError, UpdateInfo, apply_update, check_for_update,
                      cleanup_after_update, download_update, staged_path, staging_dir, startup_report)
from .version import APPIMAGE, DEB, FROZEN, INSTALLER, appimage_path, can_update_in_place, install_kind, portable_root


class _Task(QThread):
    done = Signal(object)
    failed = Signal(str)
    progress = Signal(object, object)  # Update sizes can exceed a signed Qt int.

    def __init__(self, work, parent=None):
        super().__init__(parent); self._work = work

    def run(self):
        try: self.done.emit(self._work(self.progress.emit))
        except Cancelled: self.failed.emit("")
        except UpdateError as error: self.failed.emit(str(error))
        except Exception as error: self.failed.emit(f"{type(error).__name__}: {error}")


class UpdateController(QObject):
    """The state behind the Updates card: idle, checking, up to date, available, downloading, ready or failed."""
    changed = Signal()

    IDLE, CHECKING, CURRENT, AVAILABLE, MANUAL, DOWNLOADING, READY, ERROR = "idle", "checking", "current", "available", "manual", "downloading", "ready", "error"

    def __init__(self, state_dir: Path, parent=None, *, base_url: str | None = None, kind: str | None = None, public_key: str | None = None):
        super().__init__(parent)
        self.state_dir = Path(state_dir); self.base_url = base_url; self.kind = kind or install_kind(); self.public_key = public_key
        self.state, self.message = self.IDLE, ""
        self.result: CheckResult | None = None
        self.staged: Path | None = None
        self.done = self.total = 0
        self._task: _Task | None = None
        self._stop = threading.Event()
        self.notice = startup_report(self.state_dir)
        if self.notice and self.notice.ok:
            QTimer.singleShot(30_000, lambda: cleanup_after_update(self.state_dir, self.kind, self.notice.receipt))

    @property
    def info(self) -> UpdateInfo | None:
        return self.result.update if self.result else None

    @property
    def can_install(self) -> bool:
        if self.kind == APPIMAGE: return can_update_in_place()
        if self.kind == FROZEN: return portable_root() is not None
        return self.kind in (DEB, INSTALLER)

    @property
    def busy(self) -> bool:
        return self.state in (self.CHECKING, self.DOWNLOADING)

    def _set(self, state: str, message: str = ""):
        self.state, self.message = state, message; self.changed.emit()

    def _start(self, work, done, failed):
        task = _Task(work, self); self._task = task
        task.done.connect(done); task.failed.connect(failed); task.progress.connect(self._progress)
        task.finished.connect(self._task_finished)
        task.start()

    def _task_finished(self):
        task = self.sender()
        # A successful check may already have started the download.
        if self._task is task: self._task = None
        task._work = None   # the callback can hold this controller alive
        task.deleteLater()

    def check(self):
        if self.busy: return
        self.result = self.staged = None
        self._set(self.CHECKING, "Checking for updates\u2026")
        kind = self.kind if self.can_install else ""               # "" = only compare versions, there is nothing this copy can install
        self._start(lambda progress: check_for_update(self.base_url, kind=kind, public_key=self.public_key), self._checked, self._failed)

    def _checked(self, result: CheckResult):
        self.result = result
        if not result.newer: self._set(self.CURRENT, f"You have the latest version ({APP_VERSION}).")
        elif result.update is None:
            reason = UNSUPPORTED_REASONS.get(self.kind, "Download it from the releases page.")
            if self.kind == FROZEN and self.can_install:
                reason = "This release has no portable update in its manifest. Download the ZIP from Releases."
            self._set(self.MANUAL, f"Version {result.latest} is available. " + reason)
        else:
            staged = staged_path(result.update, staging_dir(self.state_dir, self.kind))
            self._set(self.AVAILABLE, f"Version {result.latest} is available.")
            try:
                if staged.is_file() and staged.stat().st_size == result.update.size: self.download()
            except OSError:
                pass  # A removed or inaccessible cache should not prevent a fresh download.

    def _failed(self, message: str):
        if not message:                                                 # cancelled: back to where the download can be started again
            self._set(self.AVAILABLE, f"Version {self.result.latest} is available. The download was stopped; it continues where it left off."); return
        self._set(self.ERROR, message)

    def download(self):
        if self.state not in (self.AVAILABLE, self.ERROR) or not self.info: return
        info, folder = self.info, staging_dir(self.state_dir, self.kind)
        self._stop.clear(); self.done, self.total = 0, info.size
        self._set(self.DOWNLOADING, f"Downloading version {info.version}\u2026")
        def fetch(progress):
            path = download_update(info, folder, base_url=self.base_url, progress=progress, cancelled=self._stop.is_set)
            if self.kind == FROZEN:
                root = portable_root()
                if not root: raise UpdateError(UNSUPPORTED_REASONS[FROZEN])
                portable_update.validate_archive(path, root)
            return path
        self._start(fetch, self._downloaded, self._failed)

    def _downloaded(self, path: Path):
        try: self._staged_stat = path.lstat()
        except OSError:
            self._failed("The downloaded update is missing. Download it again.")
            return
        self.staged = path; self._set(self.READY, f"Version {self.result.latest} is downloaded and ready.")

    def _progress(self, done: int, total: int):
        self.done, self.total = done, total; self.changed.emit()

    def cancel(self):
        self._stop.set()

    def restart_problem(self) -> str:
        """Why Restart to update cannot work right now (said before the app closes), or an empty string."""
        if self.state != self.READY or not self.info or not self.staged: return "There is no downloaded update to install."
        try:
            stat = self.staged.lstat()
            if (not os.path.samestat(stat, self._staged_stat) or stat.st_mtime_ns != self._staged_stat.st_mtime_ns
                    or stat.st_size != self.info.size or stat.st_nlink != 1 or self.staged.is_symlink()):
                return "The downloaded update changed. Check for updates and download it again."
        except OSError:
            return "The downloaded update is missing. Check for updates and download it again."
        if self.kind == FROZEN:
            root = portable_root()
            if not root: return UNSUPPORTED_REASONS[FROZEN]
            if self.state_dir.resolve().is_relative_to(root / "_internal"):
                return "Move your home outside the program’s _internal folder before updating."
            try: portable_update.validate_archive(self.staged, root)
            except (ValueError, OSError) as error: return str(error)
        if self.kind == DEB and not shutil.which("pkexec"):
            return f"This system has no pkexec to ask for permission. Install the downloaded package yourself: sudo apt install {self.staged}"
        if self.kind == APPIMAGE:
            current = appimage_path()
            if not current or not can_update_in_place(): return UNSUPPORTED_REASONS[APPIMAGE]
            current = current.resolve()
            if not os.access(self.staged, os.X_OK):
                return "The downloaded AppImage cannot be executed. Check file permissions before restarting."
            if os.path.lexists(current.with_name(current.name + ".previous")):
                return "Move the existing .previous backup before restarting to update."
        return ""

    def apply(self, args=()):
        """Called as the app quits after Restart to update: starts the helper that finishes the update."""
        problem = self.restart_problem()
        if problem: raise UpdateError(problem)
        apply_update(self.info, self.staged, self.state_dir, kind=self.kind, args=args)

    def shutdown(self):
        self._stop.set()
        if self._task is not None and self._task.isRunning(): self._task.wait(5000)
