"""The Workspace and Utilities sections of the Tools tab: one switch per tool, all off, chosen per chat.

Like shared context, the switches and the choice of whether file changes need approval live only in memory, so closing
the app turns every tool off again and asks again. The call limit is an ordinary setting that the window saves.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal, QSignalBlocker
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from . import agent_tools, tool_session
from .shared_context import Switch
from .widgets import CollapsibleSection, LinkedSlider, NoWheelComboBox, NoWheelSpinBox, SettingRow

APPROVAL = ("Always ask for approval", "Always approve")

GROUPS = {"tool_workspace": ("WORKSPACE", agent_tools.WORKSPACE), "tool_utilities": ("UTILITIES", agent_tools.UTILITIES)}


class ToolSwitches(QWidget):
    count_changed = Signal()
    open_folder_requested = Signal()
    limit_changed = Signal(int)

    def __init__(self, limit: int = tool_session.DEFAULT_LIMIT):
        super().__init__()
        self.setObjectName("generationContent")
        self._choices: dict[str, set[str]] = {}
        self._chat_id = None
        self._auto: set = set()                   # chats whose file changes go through without asking
        self._blocked = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(10)
        self.note = QLabel()
        self.note.setObjectName("parameterDescription")
        self.note.setWordWrap(True)
        self.note.hide()
        layout.addWidget(self.note)
        low, high = tool_session.LIMIT_RANGE
        self.limit_spin = NoWheelSpinBox()
        self.limit_spin.setRange(low, high)
        self.limit_spin.setValue(limit if type(limit) is int and low <= limit <= high else tool_session.DEFAULT_LIMIT)
        self.limit_slider = LinkedSlider(self.limit_spin, to_pos=lambda v: v - low, to_value=lambda p: p + low, maximum=high - low)
        self.limit_slider.setAccessibleName("Tool call limit per turn")
        about = "The most tool calls the reply to one message can make."
        self.limit_row = SettingRow("Tool call limit per turn", self.limit_spin, about, self.limit_slider)
        self.limit_spin.setFixedWidth(72)         # two digits; the usual field width would push this long label off the panel
        self.limit_spin.valueChanged.connect(self.limit_changed)
        layout.addWidget(self.limit_row)
        self.switches: dict[str, Switch] = {}
        self.sections: dict[str, CollapsibleSection] = {}
        self.resets: dict[str, QPushButton] = {}
        for group, (heading, tools) in GROUPS.items():
            reset = QPushButton("Turn off all")
            reset.setObjectName("linkButton")
            reset.setCursor(Qt.CursorShape.PointingHandCursor)
            reset.clicked.connect(lambda _checked=False, g=group: self.clear(g))
            section = CollapsibleSection(heading, reset)
            layout.addWidget(section)
            self.sections[group], self.resets[group] = section, reset
            for key, (name, hint) in tools.items():
                switch = Switch(name, hint)
                switch.toggled.connect(self._changed)
                section.body.addWidget(switch)
                self.switches[key] = switch
        self.sections["tool_workspace"].body.addWidget(QLabel("File changes"))
        self.approval = NoWheelComboBox()
        self.approval.setSizeAdjustPolicy(NoWheelComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.approval.setMinimumContentsLength(12)          # or its longest choice makes the whole panel wider
        self.approval.addItems(APPROVAL)
        self.approval.setAccessibleName("Approval for file changes")
        self.approval.currentIndexChanged.connect(self._approval_picked)
        self.sections["tool_workspace"].body.addWidget(self.approval)
        self.approval_note = QLabel()
        self.approval_note.setObjectName("parameterDescription")
        self.approval_note.setWordWrap(True)
        self.sections["tool_workspace"].body.addWidget(self.approval_note)
        self._describe_approval()
        folder = QHBoxLayout()
        folder.setSpacing(6)
        self.folder_label = QLabel()
        self.folder_label.setObjectName("parameterDescription")
        self.folder_label.setTextFormat(Qt.TextFormat.PlainText)
        self.folder_label.setWordWrap(True)
        folder.addWidget(self.folder_label, 1)
        self.folder_button = QPushButton("Open folder")
        self.folder_button.setObjectName("linkButton")
        self.folder_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.folder_button.clicked.connect(self.open_folder_requested)
        folder.addWidget(self.folder_button, 0, Qt.AlignmentFlag.AlignTop)
        self.sections["tool_workspace"].body.addLayout(folder)
        self.set_folder("")
        self._changed()

    # ---- which tools are on ------------------------------------------------------------------------------------------
    def select_chat(self, chat_id):
        self._chat_id = chat_id
        with QSignalBlocker(self.approval):
            self.approval.setCurrentIndex(int(chat_id in self._auto))
        self._describe_approval()
        self._set(self._choices.get(chat_id, set()))

    @property
    def limit(self) -> int:
        return self.limit_spin.value()

    def auto_approves(self, chat_id) -> bool:
        return chat_id in self._auto

    def _approval_picked(self, index):
        (self._auto.add if index == 1 else self._auto.discard)(self._chat_id)
        self._describe_approval()

    def _describe_approval(self):
        self.approval_note.setText("New files and folders, edits and renames happen without asking. An edit cannot be undone."
                                   if self.approval.currentIndex() == 1 else
                                   "You are shown each new file, folder, edit and rename before it happens.")

    def chosen(self, chat_id) -> set[str]:
        """The tools switched on for a chat, which need not be the open one."""
        return set() if self._blocked else set(self._choices.get(chat_id, set()))

    @property
    def enabled_keys(self) -> set[str]:
        return self.chosen(self._chat_id)

    def clear(self, group: str | None = None):
        keys = set(GROUPS[group][1]) if group else set(self.switches)
        self._set(self._choices.get(self._chat_id, set()) - keys)

    def _set(self, keys):
        for key, switch in self.switches.items():
            with QSignalBlocker(switch):
                switch.setChecked(key in keys)
        self._changed()

    def _changed(self):
        keys = {key for key, switch in self.switches.items() if switch.isChecked()}
        if keys: self._choices[self._chat_id] = keys
        else: self._choices.pop(self._chat_id, None)
        for group, (_, tools) in GROUPS.items():
            self.resets[group].setVisible(bool(keys & set(tools)))
        self.count_changed.emit()

    # ---- whether the loaded model can use them -----------------------------------------------------------------------
    def set_model_support(self, blocked: str, warning: str = ""):
        """``blocked`` says why no tool can be used (the switches dim); ``warning`` is advice that leaves them on."""
        text = blocked or warning
        self.note.setText(text)
        self.note.setVisible(bool(text))
        if blocked == self._blocked: return
        self._blocked = blocked
        self.approval.setEnabled(not blocked)
        self.limit_row.set_available(not blocked, blocked)
        for widget in (*self.switches.values(), *self.resets.values()):
            widget.setEnabled(not blocked)
            widget.setToolTip(blocked if widget in self.switches.values() else "")
        self.count_changed.emit()

    def set_folder(self, name: str):
        """Name the open chat's folder; "" until it has one."""
        self.folder_label.setText(f"Files are kept in Workspace/{name}" if name else "Each chat keeps its files in its own folder.")
        self.folder_button.setVisible(bool(name))
