"""The popup that shows a change a model wants to make to the workspace, before it is made.

A new file is shown whole; an edit as the lines it removes and adds; a rename or a new folder by name. The window
applies the change; this only asks.
"""
from __future__ import annotations

import difflib
from html import escape

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QSyntaxHighlighter, QTextCharFormat, QTextOption
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout, QScrollArea, QFrame

from .modal import ModalOverlay
from .theme import COLORS as C
from .terminal import Command, script_preview
from .terminal_policy import PROTECTIONS, validate
from .workspace import Change, WorkspaceError


def change_preview(change: Change | Command) -> str:
    """The whole new file, a unified diff of an edit, or the names a rename or new folder involves."""
    if change.kind == "command": return change.command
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
        box.addWidget(self.title)
        self.details = QScrollArea()
        self.details.setObjectName("formScroll")
        self.details.setWidgetResizable(True)
        self.details.setFrameShape(QFrame.Shape.NoFrame)
        self.details.setWidget(self.summary)
        self.summary.setAutoFillBackground(False)
        self.summary.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        box.addWidget(self.details)
        self.command_label = QLabel()
        self.command_label.setObjectName("rowName")
        self.view_button = QPushButton("View script")
        self.view_button.setObjectName("linkButton")
        self.view_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.view_button.clicked.connect(self._view_script)
        header = QHBoxLayout()
        header.addWidget(self.command_label, 1)
        header.addWidget(self.view_button)
        box.addLayout(header)
        self.jobs = parent.jobs
        self.preview = QPlainTextEdit(); self.preview.setReadOnly(True); self.preview.setAccessibleName("Proposed file contents")
        self.preview.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere); self.preview.setTabChangesFocus(True)
        font = QFont("DejaVu Sans Mono"); font.setStyleHint(QFont.StyleHint.Monospace); font.setPixelSize(12)
        self.preview.setFont(font); self.preview.setStyleSheet("font-family: 'DejaVu Sans Mono', monospace; font-size: 12px;")
        self.script = QPlainTextEdit()
        self.script.setReadOnly(True)
        self.script.setAccessibleName("Workspace script preview")
        self.script.setStyleSheet(self.preview.styleSheet())
        self.invalid = QLabel()
        self.invalid.setObjectName("findNotice")
        self.invalid.setWordWrap(True)
        self.invalid.setTextFormat(Qt.TextFormat.PlainText)
        self.invalid.hide()
        self.preview.textChanged.connect(self._check_text)
        self.highlighter = _DiffColors(self.preview.document())
        box.addWidget(self.preview, 1); box.addWidget(self.script, 1)
        box.addWidget(self.invalid); box.addWidget(self.note)
        row = QHBoxLayout(); row.setSpacing(8)
        self.stop_button = QPushButton("Stop reply"); self.decline_button = QPushButton("Decline")
        self.approve_button = QPushButton("Approve"); self.approve_button.setObjectName("primary")
        for button, choice in ((self.stop_button, "stop"), (self.decline_button, "decline"), (self.approve_button, "approve")):
            button.setCursor(Qt.CursorShape.PointingHandCursor); button.setAutoDefault(False)
            button.clicked.connect(lambda _checked=False, c=choice: self._decide(c))
        row.addWidget(self.stop_button); row.addStretch(1); row.addWidget(self.decline_button); row.addWidget(self.approve_button)
        box.addLayout(row)

    def ask(self, change: Change | Command, *, chat_title: str, folder: str, temporary: bool, review: str = ""):
        command = change.kind == "command"
        self._command = change if command else None
        self._review = review
        self.approved_command = None
        self.reviewed = self._scripts = ()
        self.script.hide()
        self.preview.show()
        self.command_label.setVisible(command)
        self.view_button.hide()
        self.approve_button.setEnabled(True)
        self.invalid.hide()
        self.preview.setReadOnly(not command)
        self.approve_button.setText("Run once" if command else "Approve")
        self.preview.setAccessibleName("Edit terminal command" if command else "Proposed file contents")
        if command:
            options = change.options
            self.title.setText("Run this terminal command?")
            self.summary.setTextFormat(Qt.TextFormat.RichText)
            self._command_summary = (f"<b>What it does</b> · {escape(change.action)}<br>"
                                 f"<b>Why the model needs it</b> · {escape(change.reason)}<br><br>"
                                 f"<b>Chat</b> · {escape(chat_title)}<br><b>Working directory</b> · {escape(str(change.root))}<br>"
                                 f"{options.shell} &nbsp;·&nbsp; {options.timeout} s &nbsp;·&nbsp; {options.output:,} characters")
            self.note.setText("Runs with your permissions. Can change or delete files outside this folder and use the network. "
                              "The command and output go to the model and chat history.")
        else:
            self.summary.setTextFormat(Qt.TextFormat.PlainText)
            self._describe_file(change, chat_title, folder, temporary)
            if review: self.summary.setText(f"Auto Review · {review}\n\n{self.summary.text()}")
        self.highlighter.active = change.kind == "edit"
        self.preview.setPlainText(change_preview(change))
        self._check_text()
        self.details.verticalScrollBar().setValue(0)
        self.open()
        self.preview.setFocus()  # A key already on its way into the composer must never approve a request.

    def _check_text(self):
        self.invalid.hide()
        if not self._command: return
        text = self.preview.toPlainText()
        note = ""
        if self._review:
            advice = self._review if text == self._command.command else "The edited command has not been reviewed."
            note = f"<b>Auto Review</b> · {escape(advice)}<br><br>"
        self.summary.setText(note + self._command_summary)
        self.command_label.setText("Edited command · Explanation above is for the original" if text != self._command.command
                                   else "Command · Editable")
        self.view_button.hide()
        try:
            review = validate(text, self._command.options)
        except WorkspaceError as error:
            self.approve_button.setEnabled(False)
            self.invalid.setText(str(error))
            self.invalid.show()
            return
        self.approve_button.setEnabled(True)
        if review.scripts != self._scripts: self.reviewed = ()
        self._scripts = review.scripts
        self.view_button.setText("View scripts" if len(self._scripts) > 1 else "View script")
        self.view_button.setVisible(bool(self._scripts))
        risks = list(review.risks)
        if "environment" not in self._command.options.protections: risks.append("environment")
        if risks:
            self.invalid.setText(" ".join(PROTECTIONS[key].warning for key in risks))
            self.invalid.show()

    def _view_script(self):
        if not self.script.isHidden():
            self.jobs.cancel("terminal-preview")
            self.script.hide()
            self.script.clear()
            self.preview.show()
            self.approve_button.setEnabled(True)
            self._check_text()
            self._fit()
            self.preview.setFocus()
            return
        root, scripts = self._command.root, self._scripts
        self.preview.hide()
        self.invalid.hide()
        self.script.setPlainText("Opening script…")
        self.script.show()
        self.command_label.setText("Workspace script · Read only")
        self.view_button.setText("Back to command")
        self.approve_button.setEnabled(False)
        self._fit()

        def load():
            try: return script_preview(root, scripts)
            except (WorkspaceError, OSError, RuntimeError) as error:
                return f"Cannot preview this script. {error}", ()

        def show(result):
            text, fingerprints = result
            if fingerprints: self.reviewed = fingerprints
            self.script.setPlainText(text)

        self.jobs.submit("terminal-preview", load, show)

    def _card_height(self, width):
        height = super()._card_height(width)
        if not hasattr(self, "_command"): return height
        lines = self.summary.heightForWidth(width - 72) + 8
        self.details.setFixedHeight(min(max(40, lines), max(75, height // 3)))
        if not self._command or not self.script.isHidden(): return height
        return min(height, max(420, 320 + self.details.height()))

    def _close(self):
        self.jobs.cancel("terminal-preview")
        self.script.clear()
        super()._close()

    def _describe_file(self, change, chat_title, folder, temporary):
        heading, wants = {"create": ("Create this file?", f"create {change.path}"), "edit": ("Edit this file?", f"change {change.path}"),
                          "folder": ("Create this folder?", f"create the folder {change.path}"),
                          "rename": ("Rename this file?", f"rename {change.path} to {change.new_path}")}[change.kind]
        if change.preview is not None: heading = "Create this document?"
        if len(change.edits) > 1:
            heading = f"Apply {len(change.edits)} edits together?"
            wants = f"edit {change.path}. All replacements apply together."
        self.title.setText(heading)
        self.summary.setText(f"The model in \u201c{chat_title}\u201d wants to {wants}")
        where = f"In {folder}. "
        self.note.setText(where + ("This temporary chat is not saved, but its files stay on disk." if temporary else
                                   "Nothing changes until you approve."))

    def finish(self):
        """Put the popup away without an answer (the reply ended some other way)."""
        self._close()

    def _decide(self, choice: str):
        if self.isHidden(): return
        if choice == "approve" and self._command:
            if not self.script.isHidden(): return
            text = self.preview.toPlainText()
            try: validate(text, self._command.options)
            except WorkspaceError as error:
                self.invalid.setText(str(error))
                self.invalid.show()
                self.preview.setFocus()
                return
            self.approved_command = text
        self._close()
        self.decided.emit(choice)

    def dismiss(self):
        self._decide("decline")             # Escape

    def mousePressEvent(self, event):
        event.accept()                      # a stray click beside the card is not an answer


class TerminalConsent(ModalOverlay):
    """Enablement is distinct from authorizing an individual command."""
    CARD_WIDTH, CARD_HEIGHT = 530, 310

    def __init__(self, parent):
        super().__init__(parent)
        self._accept = None
        box = QVBoxLayout(self.card)
        box.setContentsMargins(24, 22, 24, 20)
        box.setSpacing(12)
        self.title, self.scope, self.detail = QLabel(), QLabel(), QLabel()
        for label, style in ((self.title, "modalTitle"), (self.scope, "rowName"), (self.detail, "muted")):
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setObjectName(style)
            label.setWordWrap(True)
            box.addWidget(label)
        box.addStretch()
        row = QHBoxLayout()
        self.cancel_button = QPushButton("Cancel")
        self.confirm_button = QPushButton()
        self.confirm_button.setObjectName("primary")
        row.addStretch()
        for button in (self.cancel_button, self.confirm_button):
            button.setAutoDefault(False)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            row.addWidget(button)
        box.addLayout(row)
        self.cancel_button.clicked.connect(self.dismiss)
        self.confirm_button.clicked.connect(self._confirmed)

    def ask(self, scope, accept):
        if self.isVisible(): return
        self._accept = accept
        self.title.setText("Enable terminal commands?")
        self.scope.setText("Default for all chats" if scope == "default" else "This chat only")
        self.detail.setText("Commands run with your permissions. They can read, change or delete files outside the workspace "
                            "and use the network. The safeguards cannot control what a program or script does.\n\n"
                            "Review each command before it runs. Its output goes to the model and chat history.")
        self.confirm_button.setText("Enable by default" if scope == "default" else "Enable for this chat")
        self.open()
        self.cancel_button.setFocus()

    def dismiss(self):
        self._accept = None
        self._close()

    def _confirmed(self):
        accept = self._accept
        self.dismiss()
        if accept: accept()
