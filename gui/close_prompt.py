"""Confirm closing with unfinished downloads or unsaved chat changes. Staying open is the default."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from .modal import ModalOverlay


class ClosePrompt(ModalOverlay):
    confirmed = Signal()

    CARD_WIDTH, CARD_HEIGHT = 480, 224

    def __init__(self, parent):
        super().__init__(parent)
        box = QVBoxLayout(self.card); box.setContentsMargins(24, 22, 24, 20); box.setSpacing(12)
        self.title = QLabel(); self.title.setObjectName("modalTitle"); self.title.setWordWrap(True); box.addWidget(self.title)
        self.names = QLabel(); self.names.setWordWrap(True); self.names.setTextFormat(Qt.TextFormat.PlainText); box.addWidget(self.names)
        self.note = QLabel(); self.note.setObjectName("muted"); self.note.setWordWrap(True); box.addWidget(self.note)
        box.addStretch(1)
        row = QHBoxLayout(); row.setSpacing(8)
        self.keep_button = QPushButton("Keep downloading"); self.keep_button.setObjectName("primary")
        self.close_button = QPushButton("Stop and close")
        for button in (self.keep_button, self.close_button): button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_button.setAutoDefault(False); self.keep_button.setAutoDefault(True)       # Enter never closes by surprise
        row.addStretch(1); row.addWidget(self.close_button); row.addWidget(self.keep_button); box.addLayout(row)
        self.keep_button.clicked.connect(self.dismiss)
        self.close_button.clicked.connect(self._confirm)

    def ask(self, records: list[dict]):
        self.keep_button.setText("Keep downloading")
        self.close_button.setText("Stop and close")
        count = len(records)
        self.title.setText("A download is still running" if count == 1 else f"{count} downloads are still running")
        lines = [f"{r['title']}  \u00b7  {r['detail']}" if r.get("detail") else r["title"] for r in records[:4]]
        if count > 4: lines.append(f"and {count - 4} more")
        self.names.setText("\n".join(lines))
        models = any(r["kind"] == "model" for r in records); runtimes = any(r["kind"] == "runtime" for r in records)
        notes = []
        if models: notes.append("A model download keeps what it has fetched. Resume it later from More \u203a Downloads.")
        if runtimes: notes.append("A runtime download starts over the next time you install it.")
        self.note.setText(" ".join(notes))
        self.open(); self.keep_button.setFocus()

    def unsaved(self, error, downloading=False):
        self.title.setText("Some chat changes could not be saved")
        self.names.setText(error[:180])
        self.note.setText("Stay open to retry or export your chat. Closing now may lose recent changes."
                          + (" It will also stop active downloads." if downloading else ""))
        self.keep_button.setText("Stay open")
        self.close_button.setText("Close anyway")
        self.open(); self.keep_button.setFocus()

    def _confirm(self):
        self._close()
        self.confirmed.emit()
