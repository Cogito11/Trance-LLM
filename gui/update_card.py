"""The Updates row in Settings > About: Check for updates, Download update, Restart to update.

It only shows the state of an UpdateController (gui/updates.py) and passes the three button presses on; nothing here
touches the network. Whether it is safe to close the app for the update (no training run, no download, no reply being
written) is decided by the main window, which answers Restart to update.
"""
from __future__ import annotations

from PySide6.QtCore import QUrl, Qt, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QLabel, QProgressBar, QPushButton, QVBoxLayout, QWidget

from .update_controller import UpdateController
from .updates import RELEASES_PAGE, UNSUPPORTED_REASONS
from .version import APPIMAGE, DEB, FROZEN, INSTALLER

RESTART_EXPLANATIONS = {
    APPIMAGE: "The app reopens at the same path. The filename stays the same. The old file is kept as .previous until the new version has run for 30 seconds.",
    DEB: "The app closes, asks for your password to install the package, and opens again.",
    FROZEN: "The app closes, replaces the portable program files and reopens in the same folder. Your home and other folders stay in place.",
    INSTALLER: "The app closes, the installer updates it quietly and the app opens again. Your chats, models and settings are not touched.",
}


def megabytes(count: int) -> str:
    return f"{count / (1 << 20):.0f} MB" if count >= 10 * (1 << 20) else f"{count / (1 << 20):.1f} MB"


class UpdateCard(QWidget):
    restart_requested = Signal()                # the person pressed Restart to update; the window decides whether it is safe

    def __init__(self, parent=None):
        super().__init__(parent)
        self.controller: UpdateController | None = None
        box = QVBoxLayout(self); box.setContentsMargins(0, 0, 0, 0); box.setSpacing(8)
        self.check_button = self._button("Check for updates", "Look for a newer version on GitHub. Nothing is checked until you press this.")
        self.download_button = self._button("Download update", "", primary=True)
        self.cancel_button = self._button("Cancel", "Stop the download. It continues where it left off next time.")
        self.restart_button = self._button("Restart to update", "Close the app, install the downloaded update and open the app again.", primary=True)
        self.releases_button = self._button("Open releases page", RELEASES_PAGE)
        box.addWidget(self.check_button, 0, Qt.AlignmentFlag.AlignLeft)
        self.status = QLabel(); self.status.setObjectName("aboutValue")
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.detail = QLabel(); self.detail.setObjectName("muted")
        for label in (self.status, self.detail):
            label.setTextFormat(Qt.TextFormat.PlainText); label.setWordWrap(True); box.addWidget(label)
        self.progress = QProgressBar(); self.progress.setTextVisible(False); self.progress.setRange(0, 1000); box.addWidget(self.progress)
        for button in (self.download_button, self.cancel_button, self.restart_button, self.releases_button):
            box.addWidget(button, 0, Qt.AlignmentFlag.AlignLeft)
        self.check_button.clicked.connect(lambda: self.controller and self.controller.check())
        self.download_button.clicked.connect(lambda: self.controller and self.controller.download())
        self.cancel_button.clicked.connect(lambda: self.controller and self.controller.cancel())
        self.restart_button.clicked.connect(self.restart_requested)
        self.releases_button.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(RELEASES_PAGE)))      # opens only when clicked
        self._notice = ""
        self.refresh()

    def _button(self, text: str, tip: str, *, primary: bool = False) -> QPushButton:
        button = QPushButton(text); button.setCursor(Qt.CursorShape.PointingHandCursor); button.setToolTip(tip)
        button.setProperty("compact", True)
        if primary: button.setObjectName("primary")
        return button

    def bind(self, controller: UpdateController):
        self.controller = controller
        controller.changed.connect(self._state_changed)
        if controller.notice: self._notice = controller.notice.text
        if not controller.can_install:
            self.check_button.setToolTip(UNSUPPORTED_REASONS.get(controller.kind, self.check_button.toolTip()))
        self.refresh()

    def _state_changed(self):
        self._notice = ""
        self.refresh()

    def show_notice(self, text: str):
        """A line the card keeps until the next state change, for example why Restart to update was refused."""
        self._notice = text
        self.refresh()

    def _style_status(self, bad: bool):
        self.status.setObjectName("configHint" if bad else "aboutValue"); self.status.setProperty("bad", bad)
        self.status.style().unpolish(self.status); self.status.style().polish(self.status)

    def refresh(self):
        c = self.controller
        state = c.state if c else "idle"
        info = c.info if c else None
        if self.status.property("bad") != (state == "error"): self._style_status(state == "error")
        text = c.message if c else ""
        if state == "downloading": text = f"{text} {megabytes(c.done)} of {megabytes(c.total)}"
        self.status.setText(text); self.status.setVisible(bool(text))
        detail = self._notice
        if not detail and state == "ready": detail = RESTART_EXPLANATIONS.get(c.kind, "")
        self.detail.setText(detail or ""); self.detail.setVisible(bool(detail))
        self.progress.setVisible(state == "downloading")
        if state == "downloading":  # Qt progress values are signed 32-bit, packages can reach 4 GiB.
            self.progress.setValue(min(1000, 1000 * c.done // max(c.total, 1)))
        self.check_button.setVisible(state != "downloading"); self.check_button.setEnabled(bool(c) and not c.busy)
        self.check_button.setText("Checking\u2026" if state == "checking" else "Check for updates")
        self.download_button.setVisible(state in ("available", "error") and bool(info))
        if info:
            self.download_button.setText(f"Download update ({megabytes(info.size)})")
            self.download_button.setToolTip("The file is checked against the checksum in the release before it is used."
                                            + ("" if info.signed else " This release is not signed, so the checksum is the only check."))
        self.cancel_button.setVisible(state == "downloading")
        self.restart_button.setVisible(state == "ready")
        self.releases_button.setVisible(state in ("manual", "error"))
