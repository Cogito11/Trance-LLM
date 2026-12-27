"""The rename popup: a modal card over the window with one text box, in place of an operating system dialog.

The window owns the chats and does the renaming; this widget only asks for a name and reports it.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout

from .modal import ModalOverlay


class RenamePrompt(ModalOverlay):
    submitted = Signal(str, str)               # chat id, the new name (whitespace already tidied)

    CARD_WIDTH = 440

    def __init__(self, parent):
        super().__init__(parent)
        self._chat_id, self._original = "", ""
        box = QVBoxLayout(self.card); box.setContentsMargins(24, 22, 24, 20); box.setSpacing(12)
        self.title = QLabel("Rename chat"); self.title.setObjectName("modalTitle"); box.addWidget(self.title)
        self.input = QLineEdit(); self.input.setAccessibleName("Chat name"); self.input.setPlaceholderText("Chat name")
        self.input.setClearButtonEnabled(True)
        box.addWidget(self.input)
        box.addSpacing(4)
        row = QHBoxLayout(); row.setSpacing(8)
        self.cancel_button = QPushButton("Cancel"); self.save_button = QPushButton("Save"); self.save_button.setObjectName("primary")
        for b in (self.cancel_button, self.save_button): b.setCursor(Qt.CursorShape.PointingHandCursor)
        row.addStretch(1); row.addWidget(self.cancel_button); row.addWidget(self.save_button)
        box.addLayout(row)
        self.input.textChanged.connect(self._update_save)
        self.input.returnPressed.connect(self._submit)
        self.save_button.clicked.connect(self._submit)
        self.cancel_button.clicked.connect(self.dismiss)

    # ---- showing
    def ask(self, chat_id: str, current_title: str, *, heading: str = "Rename chat", placeholder: str = "Chat name", save: str = "Save"):
        """Open the popup for one chat, with its present name selected so typing replaces it. Sidebar folders are named
        here too, with their own words."""
        self._chat_id, self._original = chat_id, current_title
        self.title.setText(heading); self.save_button.setText(save)
        self.input.setPlaceholderText(placeholder); self.input.setAccessibleName(placeholder)
        self.input.setText(current_title)
        self._update_save()
        self.open()
        self.input.setFocus(); self.input.selectAll()

    @staticmethod
    def tidy(text: str) -> str:
        return " ".join(text.split())

    def _update_save(self):
        self.save_button.setEnabled(bool(self.tidy(self.input.text())))        # an empty name is never saved

    def _card_height(self, width: int) -> int:
        layout = self.card.layout()
        wanted = layout.totalHeightForWidth(width) if layout.hasHeightForWidth() else layout.sizeHint().height()
        return max(150, min(wanted, self.height() - 2 * self.MARGIN))

    # ---- finishing
    def _submit(self):
        title = self.tidy(self.input.text())
        if not title: return
        chat_id, changed = self._chat_id, title != self._original
        self._close()
        if changed: self.submitted.emit(chat_id, title)
