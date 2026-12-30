"""The delete-a-model confirmation: a modal card that lists exactly which files will be removed.

The window decides what to delete and does it (see library.deletion_plan); this widget only asks.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QTextOption
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout

from .library import format_size
from .modal import ModalOverlay


class DeletePrompt(ModalOverlay):
    confirmed = Signal(str, object)            # the model's path, the plan that was shown

    CARD_WIDTH, CARD_HEIGHT = 520, 440

    def __init__(self, parent):
        super().__init__(parent)
        self._path, self._plan = "", None
        box = QVBoxLayout(self.card); box.setContentsMargins(24, 22, 24, 20); box.setSpacing(12)
        self.title = QLabel(); self.title.setObjectName("modalTitle"); self.title.setWordWrap(True)
        self.title.setTextFormat(Qt.TextFormat.PlainText); box.addWidget(self.title)
        self.summary = QLabel(); self.summary.setWordWrap(True); box.addWidget(self.summary)
        self.files = QPlainTextEdit(); self.files.setReadOnly(True); self.files.setAccessibleName("Files to be deleted")
        self.files.setWordWrapMode(QTextOption.WrapMode.WrapAnywhere); self.files.setTabChangesFocus(True)
        box.addWidget(self.files, 1)
        self.note = QLabel(); self.note.setObjectName("muted"); self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.TextFormat.PlainText); box.addWidget(self.note)
        row = QHBoxLayout(); row.setSpacing(8)
        self.cancel_button = QPushButton("Cancel"); self.delete_button = QPushButton("Delete"); self.delete_button.setObjectName("dangerButton")
        for button in (self.cancel_button, self.delete_button): button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.delete_button.setAutoDefault(False); self.cancel_button.setAutoDefault(True)    # Enter never deletes by surprise
        row.addStretch(1); row.addWidget(self.cancel_button); row.addWidget(self.delete_button); box.addLayout(row)
        self.cancel_button.clicked.connect(self.dismiss)
        self.delete_button.clicked.connect(self._confirm)

    def ask(self, path: str, title: str, plan: dict):
        self._path, self._plan = path, plan
        count = len(plan["files"])
        self.title.setText(f"Delete {title}?")
        what = "1 file" if count == 1 else f"{count} files"
        if plan.get("links_only"): what = "1 link" if count == 1 else f"{count} links"
        self.delete_button.setText("Delete links" if plan.get("links_only") else "Delete original files" if plan.get("external") else "Delete")
        self.summary.setText(f"This permanently deletes {what} ({format_size(plan['size'])}) from this computer. It cannot be undone.")
        self.files.setPlainText("\n".join(sorted(str(f) for f in plan["files"])))
        self.note.setText(" ".join(plan["notes"])); self.note.setVisible(bool(plan["notes"]))
        self.open()
        self.cancel_button.setFocus()

    def _confirm(self):
        path, plan = self._path, self._plan
        self._close()
        if plan is not None: self.confirmed.emit(path, plan)
        self._plan = None
