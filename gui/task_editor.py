"""Edit an approved prompt without granting it new capabilities."""
from PySide6.QtCore import QDateTime, Qt
from PySide6.QtWidgets import (QCheckBox, QDateTimeEdit, QHBoxLayout, QLabel,
                               QPlainTextEdit, QPushButton, QVBoxLayout, QWidget)

from . import time_tools
from .modal import ModalOverlay
from .widgets import NoWheelComboBox
from .utilities import ToolError


class TaskEditor(ModalOverlay):
    CARD_HEIGHT = 455

    def __init__(self, panel):
        super().__init__(panel.host)
        self.setGeometry(panel.host.rect())
        self.panel = panel
        self.key = None
        box = QVBoxLayout(self.card)
        box.setContentsMargins(22, 20, 22, 20)
        box.setSpacing(10)
        title = QLabel("Edit scheduled task")
        title.setObjectName("modalTitle")
        box.addWidget(title)
        self.destination = QLabel()
        self.destination.setTextFormat(Qt.TextFormat.PlainText)
        self.destination.setWordWrap(True)
        box.addWidget(self.destination)
        self.prompt = QPlainTextEdit()
        self.prompt.setAccessibleName("Task prompt")
        box.addWidget(self.prompt, 1)
        box.addWidget(QLabel("Next run in local time"))
        row = QHBoxLayout()
        self.when = QDateTimeEdit()
        self.when.setCalendarPopup(True)
        self.when.setDisplayFormat("MMM d, yyyy HH:mm:ss")
        self.repeat = NoWheelComboBox()
        self.repeat.addItems([s.capitalize() for s in time_tools.REPEATS])
        self.repeat.setAccessibleName("Repeat")
        row.addWidget(self.when, 2)
        row.addWidget(self.repeat, 1)
        box.addLayout(row)
        self.custom = QWidget()
        days = QHBoxLayout(self.custom)
        days.setContentsMargins(0, 0, 0, 0)
        self.days = [QCheckBox(name) for name in time_tools.DAYS]
        for day in self.days: days.addWidget(day)
        box.addWidget(self.custom)
        self.repeat.currentTextChanged.connect(lambda t: self.custom.setVisible(t == "Custom"))
        self.warning = QLabel()
        self.warning.setWordWrap(True)
        self.warning.setObjectName("muted")
        box.addWidget(self.warning)
        row = QHBoxLayout()
        row.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.dismiss)
        self.save = QPushButton("Save task")
        self.save.setObjectName("primary")
        self.save.clicked.connect(self.submit)
        row.addWidget(cancel)
        row.addWidget(self.save)
        box.addLayout(row)

    def edit(self, item):
        self.key = item.id
        self.destination.setText(f"{item.title} · {self.panel.host._model_name(item.model)}")
        self.prompt.setPlainText(item.request.prompt)
        self.when.setDateTime(QDateTime.fromSecsSinceEpoch(int(item.deadline)))
        self.repeat.setCurrentText(item.request.repeat.capitalize())
        self.custom.setVisible(item.request.repeat == "custom")
        for i, day in enumerate(self.days): day.setChecked(i in item.request.days)
        self.warning.setText("Missed runs are skipped. Changes apply to all future runs.")
        self.open()
        self.prompt.setFocus()

    def submit(self):
        item = self.panel.items.get(self.key)
        if not item or item.notice:
            self.dismiss()
            return
        try:
            request = time_tools.request("schedule_task", {
                "prompt": self.prompt.toPlainText(), "at": self.when.dateTime().toString("yyyy-MM-ddTHH:mm:ss"),
                "repeat": self.repeat.currentText().lower(), "label": item.request.label,
                "days": [day.text() for day in self.days if day.isChecked()]})
        except ToolError as error:
            self.warning.setText(str(error))
            return
        item.request, item.deadline = request, request.at
        self.dismiss()
        self.panel._refresh()
