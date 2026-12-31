"""Inline, explicit answers to model questions. The chat composer keeps its own draft."""
import re

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget


def _label(text, style):
    label = QLabel()
    label.setObjectName(style)
    label.setTextFormat(Qt.TextFormat.PlainText)
    # Add display-only break opportunities for file names and unspaced text on narrow screens.
    label.setText(re.sub(r"(\S{14})(?=\S)", r"\1" + "\u200b", text))
    label.setWordWrap(style not in ("eyebrow", "badge"))
    label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    return label


class _Choice(QPushButton):
    """Use the wrapped label's layout instead of an empty button's fixed height."""
    def sizeHint(self):
        return self.layout().sizeHint()

    def minimumSizeHint(self):
        return self.layout().minimumSize()


class QuestionPrompt(QFrame):
    answered = Signal(str)     # empty means decline

    def __init__(self):
        super().__init__()
        self.setObjectName("settingsCard")
        self.hide()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)
        header = QHBoxLayout()
        self.heading = _label("QUESTION FROM THE MODEL", "eyebrow")
        header.addWidget(self.heading)
        header.addStretch()
        self.decline = QPushButton("Decline")
        self.decline.setObjectName("linkButton")
        self.decline.clicked.connect(lambda: self.answered.emit(""))
        header.addWidget(self.decline)
        layout.addLayout(header)
        self.scroll = QScrollArea()
        self.scroll.setObjectName("formScroll")
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setWidgetResizable(True)
        layout.addWidget(self.scroll)
        entry = QHBoxLayout()
        self.custom = QLineEdit()
        self.custom.setMaxLength(2000)
        self.custom.setPlaceholderText("Or type your own answer…")
        self.custom.setAccessibleName("Your own answer")
        self.custom.textChanged.connect(self._typed)
        self.custom.returnPressed.connect(self._submit)
        self.submit = QPushButton("Answer")
        self.submit.setObjectName("primary")
        self.submit.clicked.connect(self._submit)
        entry.addWidget(self.custom, 1)
        entry.addWidget(self.submit)
        layout.addLayout(entry)
        self.choices = []
        self._confirming = False

    def ask(self, question, *, approval_note="", heading="SCHEDULE TASK", confirm="Schedule once"):
        self.finish()
        confirming = bool(approval_note)
        self._confirming = confirming
        self.heading.setText(heading if confirming else "QUESTION FROM THE MODEL")
        self.custom.setVisible(not confirming)
        self.submit.setText(confirm if confirming else "Answer")
        self.submit.setEnabled(confirming)
        body = QWidget()
        body.setObjectName("generationContent")
        rows = QVBoxLayout(body)
        rows.setContentsMargins(0, 0, 4, 0)
        rows.setSpacing(6)
        if confirming:
            rows.addWidget(_label(approval_note, "muted"))
        rows.addWidget(_label(question.text, "themeName"))
        self.setAccessibleName((question.text + "\n" + approval_note).strip())
        for i, text in enumerate(question.options):
            choice = _Choice()
            choice.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            choice.setObjectName("questionChoice")
            choice.setCheckable(True)
            choice.setCursor(Qt.CursorShape.PointingHandCursor)
            choice.setAccessibleName(text + (" (recommended)" if not i else ""))
            row = QHBoxLayout(choice)
            row.setContentsMargins(10, 7, 10, 7)
            row.addWidget(_label(text, "aboutValue"), 1)
            if not i: row.addWidget(_label("Recommended", "badge"), 0, Qt.AlignmentFlag.AlignVCenter)
            choice.clicked.connect(lambda _, n=i: self._pick(n))
            rows.addWidget(choice)
            self.choices.append(choice)
        self.options = question.options
        rows.addStretch()
        self.scroll.setWidget(body)
        self.scroll.verticalScrollBar().setValue(0)
        self._fit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()

    def _fit(self):
        body = self.scroll.widget()
        if body:
            height = body.layout().totalHeightForWidth(max(200, self.width() - 30))
            self.scroll.setFixedHeight(min(204, max(100, height + 4)))

    def _pick(self, index):
        self.custom.clear()
        for i, choice in enumerate(self.choices):
            choice.setChecked(i == index)
        self.submit.setEnabled(True)

    def _typed(self, text):
        for choice in self.choices: choice.setChecked(False)
        self.submit.setEnabled(bool(text.strip()))

    def _submit(self):
        if self._confirming:
            self.answered.emit("approve")
            return
        answer = self.custom.text().strip()
        for i, choice in enumerate(self.choices):
            if choice.isChecked(): answer = self.options[i]
        if answer: self.answered.emit(answer)

    def finish(self):
        self.hide()
        self._confirming = False
        self.choices.clear()
        self.options = ()
        self.custom.clear()
        self.submit.setEnabled(False)
        body = self.scroll.takeWidget()
        if body: body.deleteLater()
