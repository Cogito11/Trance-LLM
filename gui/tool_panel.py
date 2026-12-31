"""Callable tools in the sidebar. Saved defaults and per-chat overrides."""
from __future__ import annotations

from PySide6.QtCore import QEvent, Qt, Signal, QSignalBlocker
from PySide6.QtWidgets import QLabel, QPushButton, QSizePolicy, QVBoxLayout

from . import agent_tools, terminal, tool_session, time_tools
from .tool_session import ApprovalMode
from .shared_context import GroupActions, ToolSelection
from .widgets import CollapsibleSection, LinkedSlider, NoWheelComboBox, NoWheelSpinBox, SettingRow

APPROVAL = ("Always ask for approval", "Auto Review", "Always approve")

GROUPS = {"tool_workspace": ("WORKSPACE", agent_tools.WORKSPACE), "tool_utilities": ("UTILITIES", agent_tools.UTILITIES),
          "tool_chats": ("CHATS & MODELS", agent_tools.CHATS),
          "tool_time": ("TIMERS & TASKS", time_tools.TOOLS)}


class ToolSwitches(ToolSelection):
    count_changed = Signal()
    workspace_requested = Signal()
    limit_changed = Signal(int)
    confirm_terminal = Signal(str, object)

    def __init__(self, limit: int = tool_session.DEFAULT_LIMIT, shared=None):
        super().__init__()
        self.setObjectName("generationContent")
        self._approvals = {}
        self._default_approval = ApprovalMode.ASK
        self.options = terminal.Options()
        self._blocked = self._terminal_problem = ""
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
        self.folder_label = QLabel("Workspace folder")
        self.folder_label.setObjectName("parameterDescription")
        layout.addWidget(self.folder_label)
        self.folder_button = QPushButton()
        self.folder_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.folder_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)      # a long name must not widen the panel
        self.folder_button.clicked.connect(self.workspace_requested)
        self.folder_button.installEventFilter(self)
        layout.addWidget(self.folder_button)
        self._folder = ""
        self.set_folder("")
        self.approval_label = QLabel("Workspace approval")
        self.approval_label.setObjectName("parameterDescription")
        layout.addWidget(self.approval_label)
        self.approval = NoWheelComboBox()
        self.approval.setSizeAdjustPolicy(NoWheelComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.approval.setMinimumContentsLength(12)          # or its longest choice makes the whole panel wider
        self.approval.addItems(APPROVAL)
        self.approval.setAccessibleName("Workspace approval")
        self.approval.currentIndexChanged.connect(self._approval_picked)
        layout.addWidget(self.approval)
        self.approval_note = QLabel()
        self.approval_note.setObjectName("parameterDescription")
        self.approval_note.setWordWrap(True)
        layout.addWidget(self.approval_note)
        self._describe_approval()
        if shared is not None: layout.addWidget(shared)
        self.sections = {}
        self.actions = {}
        for group, (heading, tools) in GROUPS.items():
            actions = self.actions[group] = GroupActions(heading, lambda on, keys=tools: self._toggle(keys, on))
            section = self.sections[group] = CollapsibleSection(heading, actions)
            layout.addWidget(section)
            for key, (name, hint) in tools.items():
                self._add_switch(section, key, name, hint)
        note = QLabel("Timers and alarms show a popup. Scheduled tasks run a prompt in this chat. Nothing runs while TranceLLM is closed.")
        note.setObjectName("parameterDescription")
        note.setWordWrap(True)
        self.sections["tool_time"].body.addWidget(note)
        self.clocks_button = QPushButton("View timers && schedules")
        self.clocks_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.sections["tool_time"].body.addWidget(self.clocks_button)
        self._changed()

    # ---- which tools are on ------------------------------------------------------------------------------------------
    def select_chat(self, chat_id):
        self._chat_id = chat_id
        with QSignalBlocker(self.approval):
            self.approval.setCurrentIndex(self.approval_mode(chat_id))
        self._describe_approval()
        self._sync()

    @property
    def limit(self) -> int:
        return self.limit_spin.value()

    def approval_mode(self, chat_id) -> ApprovalMode:
        return self._approvals.get(chat_id, self._default_approval)

    def _approval_picked(self, index):
        self._approvals[self._chat_id] = ApprovalMode(index)
        self._describe_approval()

    def _describe_approval(self):
        self.approval_note.setText({
            ApprovalMode.ASK: "You are shown each new file, folder, edit and rename before it happens.",
            ApprovalMode.REVIEW: "The loaded model can approve file changes, ask you or reject them. "
                                 "It can make mistakes. You always approve terminal commands yourself.",
            ApprovalMode.ALWAYS: "Files and folders change without asking. Edits cannot be undone. Terminal commands still ask every time.",
        }[self.approval.currentIndex()])

    def apply_behavior(self, preferences):
        self.options = terminal.Options.load(preferences)
        self._default_approval = ApprovalMode.load(preferences)
        self._terminal_problem = terminal.unavailable()
        switch = self.switches["terminal_command"]
        switch.setEnabled(not self._blocked and not self._terminal_problem)
        hint = self._terminal_problem or f"{self.options.shell} · Runs with your permissions. Always asks first."
        switch.detail.setText(hint)
        switch.setAccessibleDescription(hint)
        self.select_chat(self._chat_id)

    def _toggle(self, keys, on):
        key = "terminal_command"
        if not on or key not in keys or key in self._hidden or key in self._selection(self._chat_id):
            super()._toggle(keys, on)
            return
        # Group actions can enable the ordinary tools immediately. Never enable
        # commands even transiently while waiting for the separate confirmation.
        chat = self._chat_id
        super()._toggle([k for k in keys if k != key], on)
        if self._terminal_problem or self._blocked: return

        def enable():
            if chat == self._chat_id and not self._terminal_problem and not self._blocked:
                super(ToolSwitches, self)._toggle((key,), True)
        self.confirm_terminal.emit("chat", enable)

    def _selection(self, chat_id):
        selected = super()._selection(chat_id)
        if self._terminal_problem: selected.discard("terminal_command")
        return selected

    def chosen(self, chat_id) -> set[str]:
        """The tools switched on for a chat, which need not be the open one."""
        return set() if self._blocked else self._selection(chat_id)

    def restore_task(self, chat_id):
        # Only restore the scheduling switch. Other per-chat tools still start from user defaults.
        if "schedule_task" not in self._hidden:
            self._overrides.setdefault(chat_id, {})["schedule_task"] = True

    def configured(self, chat_id):
        """Saved switches even while the model is unloaded."""
        return self._selection(chat_id)

    @property
    def enabled_keys(self) -> set[str]:
        return self.chosen(self._chat_id)

    def clear(self, group: str | None = None):
        self._toggle(GROUPS[group][1] if group else self.switches, False)

    def _changed(self):
        for group, (_, tools) in GROUPS.items():
            self.sections[group].setVisible(bool(tools.keys() - self._hidden))
        for widget in (self.approval_label, self.approval, self.approval_note):
            widget.setVisible(not self.sections["tool_workspace"].isHidden())
        self.limit_row.setVisible(bool(self.switches.keys() - self._hidden))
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
        for widget in (*self.switches.values(), *self.actions.values()):
            widget.setEnabled(not blocked)
            widget.setToolTip(blocked if widget in self.switches.values() else "")
        if self._terminal_problem: self.switches["terminal_command"].setEnabled(False)
        self.count_changed.emit()

    def set_folder(self, name: str, path: str = ""):
        """Name the open chat's workspace on the button that changes it; "" until it has one."""
        self._folder = name
        self.folder_button.setToolTip((path + "\n" if path else "") + "Choose which folder this chat works in")
        self.folder_button.setAccessibleName(f"Workspace folder: {name or 'its own folder'}. Change it")
        self._fit_folder_name()

    def folder_name(self) -> str:
        return self._folder

    def _fit_folder_name(self):
        text = self._folder or "This chat\u2019s own folder"
        self.folder_button.setText(self.folder_button.fontMetrics().elidedText(text, Qt.TextElideMode.ElideMiddle, max(60, self.folder_button.width() - 48)))

    def eventFilter(self, watched, event):
        if watched is self.folder_button and event.type() == QEvent.Type.Resize: self._fit_folder_name()
        return super().eventFilter(watched, event)

    def reset_approval(self, chat_id):
        """A chat that changes folders asks before changing files again."""
        self._approvals[chat_id] = ApprovalMode.ASK
        if chat_id == self._chat_id:
            with QSignalBlocker(self.approval): self.approval.setCurrentIndex(0)
            self._describe_approval()
