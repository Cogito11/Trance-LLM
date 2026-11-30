"""The edit popup: a modal card over the window with a text box holding one reply, in place of an operating system dialog.

The window owns the chats and does the editing; this widget only asks for the new text and reports it.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout

from .modal import ModalOverlay


class EditPrompt(ModalOverlay):
    submitted = Signal(str, int, str)          # chat id, index of the reply in that chat, the new text

    CARD_WIDTH, CARD_HEIGHT = 680, 480

    def __init__(self, parent):
        super().__init__(parent)
        self._chat_id, self._index, self._original = "", -1, ""
        box = QVBoxLayout(self.card); box.setContentsMargins(24, 22, 24, 20); box.setSpacing(12)
        self.title = QLabel("Edit response"); self.title.setObjectName("modalTitle"); box.addWidget(self.title)
        self.input = QPlainTextEdit(); self.input.setAccessibleName("Response text"); self.input.setTabChangesFocus(True)
        box.addWidget(self.input, 1)
        row = QHBoxLayout(); row.setSpacing(8)
        self.hint = QLabel("Ctrl+Enter to save"); self.hint.setObjectName("muted")
        self.cancel_button = QPushButton("Cancel"); self.save_button = QPushButton("Save"); self.save_button.setObjectName("primary")
        for b in (self.cancel_button, self.save_button): b.setCursor(Qt.CursorShape.PointingHandCursor)
        row.addWidget(self.hint); row.addStretch(1); row.addWidget(self.cancel_button); row.addWidget(self.save_button)
        box.addLayout(row)
        self.input.textChanged.connect(self._update_save)
        self.save_button.clicked.connect(self._submit)
        self.cancel_button.clicked.connect(self.dismiss)
        self.input.installEventFilter(self)

    # ---- showing
    def ask(self, chat_id: str, index: int, text: str, *, yours: bool = False):
        """Open the popup for one reply (or one of your own messages), with its text ready to change."""
        self._chat_id, self._index, self._original = chat_id, index, text
        self.title.setText("Edit message" if yours else "Edit response"); self.input.setAccessibleName("Message text" if yours else "Response text")
        self.input.setPlainText(text)
        self._update_save()
        self.open()
        self.input.setFocus()
        cursor = self.input.textCursor(); cursor.movePosition(cursor.MoveOperation.End); self.input.setTextCursor(cursor)

    def eventFilter(self, watched, event):
        if watched is self.input and event.type() == event.Type.KeyPress and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) \
                and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self._submit(); return True
        return super().eventFilter(watched, event)

    def _update_save(self):
        self.save_button.setEnabled(bool(self.input.toPlainText().strip()))        # a reply cannot be edited down to nothing: that is Delete

    # ---- finishing
    def _submit(self):
        text = self.input.toPlainText().strip()
        if not text: return
        chat_id, index, changed = self._chat_id, self._index, text != self._original.strip()
        self._close()
        if changed: self.submitted.emit(chat_id, index, text)
