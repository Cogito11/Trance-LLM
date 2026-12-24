"""The popup that shows a change a model wants to make to the workspace, before it is made.

A new file is shown whole; an edit as the lines it removes and adds; a rename or a new folder by name. The window
applies the change; this only asks.
"""
from __future__ import annotations

import difflib

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QSyntaxHighlighter, QTextCharFormat, QTextOption
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout

from .modal import ModalOverlay
from .theme import COLORS as C
from .workspace import Change


def change_preview(change: Change) -> str:
    """The whole new file, a unified diff of an edit, or the names a rename or new folder involves."""
    if change.kind == "create": return change.after_text
    if change.kind == "folder": return f"New folder: {change.path}/"
    if change.kind == "rename": return f"From: {change.path}\nTo:   {change.new_path}"
    lines = difflib.unified_diff(change.before_text.split("\n"), change.after_text.split("\n"), "before", "after", n=3, lineterm="")
    return "\n".join(lines) or "Only the line endings change."


class _DiffColors(QSyntaxHighlighter):
    active = False

    def highlightBlock(self, text):
        if not self.active or self.currentBlock().blockNumber() < 2: return       # the first two lines name the two sides
        token = {"+": "success", "-": "danger", "@": "text_muted"}.get(text[:1])
        if token:
            style = QTextCharFormat(); style.setForeground(QColor(C[token]))
            self.setFormat(0, len(text), style)


class ApprovalPrompt(ModalOverlay):
    decided = Signal(str)                   # "approve", "decline" or "stop"

    CARD_WIDTH, CARD_HEIGHT = 720, 560

    def __init__(self, parent):
        super().__init__(parent)
        box = QVBoxLayout(self.card); box.setContentsMargins(24, 22, 24, 20); box.setSpacing(10)
        self.title = QLabel(); self.title.setObjectName("modalTitle")
        self.summary = QLabel(); self.note = QLabel(); self.note.setObjectName("muted")
        for label in (self.title, self.summary, self.note):
            label.setWordWrap(True); label.setTextFormat(Qt.TextFormat.PlainText)       # names and paths come from a model
        box.addWidget(self.title); box.addWidget(self.summary)
        self.preview = QPlainTextEdit(); self.preview.setReadOnly(True); self.preview.setAccessibleName("Proposed file contents")
        self.preview.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere); self.preview.setTabChangesFocus(True)
        font = QFont("DejaVu Sans Mono"); font.setStyleHint(QFont.StyleHint.Monospace); font.setPixelSize(12)
        self.preview.setFont(font); self.preview.setStyleSheet("font-family: 'DejaVu Sans Mono', monospace; font-size: 12px;")
        self.highlighter = _DiffColors(self.preview.document())
        box.addWidget(self.preview, 1); box.addWidget(self.note)
        row = QHBoxLayout(); row.setSpacing(8)
        self.stop_button = QPushButton("Stop reply"); self.decline_button = QPushButton("Decline")
        self.approve_button = QPushButton("Approve"); self.approve_button.setObjectName("primary")
        for button, choice in ((self.stop_button, "stop"), (self.decline_button, "decline"), (self.approve_button, "approve")):
            button.setCursor(Qt.CursorShape.PointingHandCursor); button.setAutoDefault(False)
            button.clicked.connect(lambda _checked=False, c=choice: self._decide(c))
        row.addWidget(self.stop_button); row.addStretch(1); row.addWidget(self.decline_button); row.addWidget(self.approve_button)
        box.addLayout(row)

    def ask(self, change: Change, *, chat_title: str, folder: str, temporary: bool):
        heading, wants = {"create": ("Create this file?", f"create {change.path}"), "edit": ("Edit this file?", f"change {change.path}"),
                          "folder": ("Create this folder?", f"create the folder {change.path}"),
                          "rename": ("Rename this file?", f"rename {change.path} to {change.new_path}")}[change.kind]
        self.title.setText(heading)
        self.summary.setText(f"The model in \u201c{chat_title}\u201d wants to {wants}")
        where = f"In Workspace/{folder}. "
        self.note.setText(where + ("This temporary chat is not saved, but its files stay on disk." if temporary else
                                   "Nothing changes until you approve."))
        self.highlighter.active = change.kind == "edit"
        self.preview.setPlainText(change_preview(change))
        self.open()
        self.preview.setFocus()             # not a button: a key already on its way into the message box must not approve anything

    def finish(self):
        """Put the popup away without an answer (the reply ended some other way)."""
        self._close()

    def _decide(self, choice: str):
        if self.isHidden(): return
        self._close()
        self.decided.emit(choice)

    def dismiss(self):
        self._decide("decline")             # Escape

    def mousePressEvent(self, event):
        event.accept()                      # a stray click beside the card is not an answer
