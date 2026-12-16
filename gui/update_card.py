"""The Updates card in Settings: Check for updates, Download update, Restart to update.

It only shows the state of an UpdateController (gui/updates.py) and passes the three button presses on; nothing here
touches the network. Whether it is safe to close the app for the update (no training run, no download, no reply being
written) is decided by the main window, which answers Restart to update.
"""
from __future__ import annotations

from PySide6.QtCore import QUrl, Qt, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout

from . import APP_VERSION
from .update_controller import UpdateController
from .updates import RELEASES_PAGE, UNSUPPORTED_REASONS
from .version import APPIMAGE, DEB, INSTALLER, install_format

RESTART_EXPLANATIONS = {
    APPIMAGE: "The app closes, switches to the new AppImage and opens again. The old file is kept as .previous until the new version has run for a while.",
    DEB: "The app closes, asks for your password to install the package, and opens again.",
    INSTALLER: "The app closes, the installer updates it quietly and the app opens again. Your chats, models and settings are not touched.",
}


def megabytes(count: int) -> str:
    return f"{count / (1 << 20):.0f} MB" if count >= 10 * (1 << 20) else f"{count / (1 << 20):.1f} MB"


class UpdateCard(QFrame):
    restart_requested = Signal()                # the person pressed Restart to update; the window decides whether it is safe

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("aboutCard")
        self.controller: UpdateController | None = None
        box = QVBoxLayout(self); box.setContentsMargins(20, 16, 20, 16); box.setSpacing(10)
        self.status = QLabel(); self.status.setObjectName("aboutValue"); self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse); box.addWidget(self.status)
        self.detail = QLabel(); self.detail.setObjectName("muted"); self.detail.setWordWrap(True); box.addWidget(self.detail)
        self.progress = QProgressBar(); self.progress.setTextVisible(False); self.progress.setVisible(False); box.addWidget(self.progress)
        row = QHBoxLayout(); row.setSpacing(10)
        self.check_button = self._button("Check for updates", "Look for a newer version on GitHub. Nothing is checked until you press this.")
        self.download_button = self._button("Download update", "", primary=True)
        self.cancel_button = self._button("Cancel", "Stop the download. It continues where it left off next time.")
        self.restart_button = self._button("Restart to update", "Close the app, install the downloaded update and open the app again.", primary=True)
        self.releases_button = self._button("Open releases page", RELEASES_PAGE)
        for button in (self.check_button, self.download_button, self.cancel_button, self.restart_button, self.releases_button): row.addWidget(button)
        row.addStretch(1); box.addLayout(row)
        self.check_button.clicked.connect(lambda: self.controller and self.controller.check())
        self.download_button.clicked.connect(lambda: self.controller and self.controller.download())
        self.cancel_button.clicked.connect(lambda: self.controller and self.controller.cancel())
        self.restart_button.clicked.connect(self.restart_requested)
        self.releases_button.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(RELEASES_PAGE)))      # opens only when clicked
        self._notice, self._notice_ok = "", False
        self.refresh()

    def _button(self, text: str, tip: str, *, primary: bool = False) -> QPushButton:
        button = QPushButton(text); button.setCursor(Qt.CursorShape.PointingHandCursor); button.setToolTip(tip)
        if primary: button.setObjectName("primary")
        return button

    def bind(self, controller: UpdateController):
        self.controller = controller
        controller.changed.connect(self.refresh)
        if controller.notice: self._notice = controller.notice.text; self._notice_ok = controller.notice.ok
        self.refresh()

    def show_notice(self, text: str, *, ok: bool = False):
        """A line the card keeps until the next state change, for example why Restart to update was refused."""
        self._notice, self._notice_ok = text, ok
        self.refresh()

    def _style_status(self, bad: bool):
        self.status.setObjectName("configHint" if bad else "aboutValue"); self.status.setProperty("bad", bad)
        self.status.style().unpolish(self.status); self.status.style().polish(self.status)

    def refresh(self):
        c = self.controller
        state = c.state if c else "idle"
        installable = bool(c and c.can_install)
        info = c.info if c else None
        self._style_status(state == "error")
        if c is None: text = "Updates are not available here."
        elif state == "idle": text = f"Version {APP_VERSION} \u00b7 {install_format()}. Nothing is checked until you press Check for updates."
        elif state == "downloading": text = f"{c.message} {megabytes(c.done)} of {megabytes(c.total)}"
        else: text = c.message
        self.status.setText(text)
        detail = self._notice
        if not detail and c is not None:
            if state == "ready": detail = RESTART_EXPLANATIONS.get(c.kind, "")
            elif state == "idle" and not installable: detail = UNSUPPORTED_REASONS.get(c.kind, "")
        self.detail.setText(detail or ""); self.detail.setVisible(bool(detail))
        self.progress.setVisible(state == "downloading")
        if state == "downloading": self.progress.setRange(0, max(c.total, 1)); self.progress.setValue(min(c.done, max(c.total, 1)))
        self.check_button.setVisible(state not in ("downloading",)); self.check_button.setEnabled(bool(c) and not c.busy)
        self.check_button.setText("Checking\u2026" if state == "checking" else "Check for updates")
        self.download_button.setVisible(state in ("available", "error") and bool(info))
        if info:
            self.download_button.setText(f"Download update ({megabytes(info.size)})")
            self.download_button.setToolTip("The file is checked against the checksum in the release before it is used."
                                            + ("" if info.signed else " This release is not signed, so the checksum is the only check."))
        self.cancel_button.setVisible(state == "downloading")
        self.restart_button.setVisible(state == "ready")
        self.releases_button.setVisible(state in ("manual", "error"))
