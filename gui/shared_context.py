"""Opt-in facts for a single chat. Never add the context block to stored messages."""
from __future__ import annotations

from datetime import datetime
import os
import platform
import time

from PySide6.QtCore import Qt, Signal, QTimer, QSignalBlocker
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from . import hardware
from .theme import COLORS
from .widgets import CollapsibleSection


OPTIONS = {
    "datetime": ("Date and time", "Share the current date and local time"),
    "timezone": ("Time zone", "Include the time zone name and UTC offset"),
    "usage": ("Context usage", "Report how many tokens are in use and the context limit"),
    "model": ("Model information", "Identify the loaded model, its format and architecture"),
    "hardware": ("Hardware information", "Share CPU details, system RAM and GPU memory"),
    "generation": ("Generation settings", "Include sampling settings and the reply token limit"),
    "conversation": ("Conversation information", "Include the message count and age of this chat"),
}


def clock_values(enabled):
    if not {"datetime", "timezone"} & enabled:
        return {}
    now = datetime.now().astimezone()
    values = {}
    if "datetime" in enabled:
        values["datetime"] = now.strftime("%A, %Y-%m-%d %H:%M:%S")
    if "timezone" in enabled:
        offset = now.strftime("%z")
        values["timezone"] = f"{now.tzname()} (UTC{offset[:3]}:{offset[3:]})"
    return values


def hardware_info():
    gpu, ram = hardware.memory()
    parts = [platform.machine() or "CPU"]
    count = os.cpu_count()
    if count:
        parts.append(f"{count} logical CPUs")
    if ram:
        parts.append(f"{ram / 2**30:.1f} GiB RAM")
    if gpu:
        parts.append(f"{gpu / 2**30:.1f} GiB GPU memory")
    return ", ".join(parts)


def generation_info(settings):
    # Only these fields are shareable. Speech options can include recordings and transcripts.
    limit = settings["max_new_tokens"] or "no limit"
    seed = "random" if settings["seed"] == -1 else settings["seed"]
    summary = (f"Temperature {settings['temperature']}, top P {settings['top_p']}, "
               f"top K {settings['top_k']}, seed {seed}, max tokens {limit}")
    if "thinking_level" in settings or "thinking" in settings:
        summary += ", thinking " + str(settings.get("thinking_level") or ("on" if settings.get("thinking") else "off"))
    return summary


def conversation_info(count, created):
    text = f"{count} prior message{'s' if count != 1 else ''}"
    if isinstance(created, (int, float)) and 0 < created <= time.time():
        minutes = int((time.time() - created) / 60)
        age = "under a minute" if not minutes else f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60} min"
        text += f", chat age {age}"
    return text


def with_context(prompt, values):
    """Preserve strict role alternation and the order of any image parts."""
    if not values:
        return prompt
    lines = [f"{title}: {values[key]}" for key, (title, _) in OPTIONS.items() if key in values]
    prefix = "[Shared context]\n" + "\n".join(lines) + "\n[/Shared context]\n\n"
    last = prompt[-1]
    content = last["content"]
    if isinstance(content, list):
        content = list(content)
        if content and content[-1]["type"] == "text":
            content[-1] = {**content[-1], "text": prefix + content[-1]["text"]}
        else:
            content.append({"type": "text", "text": prefix.rstrip()})
    else:
        content = prefix + content
    return [*prompt[:-1], {**last, "content": content}]


class Switch(QCheckBox):
    """A whole-row checkbox with a right-hand switch and a live value underneath."""
    def __init__(self, title, description):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setAccessibleName(title)
        self.setAccessibleDescription(description)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 6, 2, 6)
        layout.setSpacing(4)
        name = QLabel(title)
        name.setObjectName("parameter")
        name.setContentsMargins(0, 0, 38, 0)
        self.detail = QLabel(description)
        self.detail.setObjectName("parameterDescription")
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        for label in (name, self.detail):
            label.setWordWrap(True)
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            layout.addWidget(label)

    def sizeHint(self):
        return self.layout().sizeHint()

    def minimumSizeHint(self):
        return self.layout().minimumSize()

    def hitButton(self, pos):
        return self.rect().contains(pos)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.isEnabled():
            p.setOpacity(.5)
        on = self.isChecked()
        x, y = self.width() - 34, 5
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(COLORS["accent" if on else "border_hover" if self.underMouse() else "border_strong"]))
        p.drawRoundedRect(x, y, 32, 18, 9, 9)
        p.setBrush(QColor(COLORS["on_accent" if on else "text_subtle"]))
        p.drawEllipse(x + (17 if on else 3), y + 3, 12, 12)
        if self.hasFocus():
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(COLORS["accent"])))
            p.drawRoundedRect(x - 2, y - 2, 36, 22, 11, 11)


class GroupActions(QWidget):
    """Compact bulk actions shared by the sidebar and the defaults page."""
    def __init__(self, title, apply):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(2)
        self.all, self.none = QPushButton("All"), QPushButton("None")
        for button, on in ((self.all, True), (self.none, False)):
            name = f"Turn {'on' if on else 'off'} all {title.lower()}"
            button.setAccessibleName(name)
            button.setToolTip(name)
            button.setObjectName("linkButton")
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda _, value=on: apply(value))
            row.addWidget(button)


class ToolSelection(QWidget):
    """Saved defaults with per-chat overrides. Hidden tools never participate in a request."""
    def __init__(self):
        super().__init__()
        self.switches = {}
        self._overrides = {}
        self._chat_id = None
        self._defaults = set()
        self._hidden = set()

    def configure(self, defaults, hidden):
        self._hidden = hidden & self.switches.keys()
        self._defaults = (defaults & self.switches.keys()) - self._hidden
        for overrides in self._overrides.values():
            for key in self._hidden: overrides.pop(key, None)
        for key, switch in self.switches.items():
            switch.setVisible(key not in self._hidden)
        self._sync()

    def _add_switch(self, section, key, name, hint):
        switch = self.switches[key] = Switch(name, hint)
        switch.toggled.connect(lambda on: self._toggle((key,), on))
        section.body.addWidget(switch)

    def _toggle(self, keys, on):
        overrides = self._overrides.setdefault(self._chat_id, {})
        for key in keys:
            if key not in self._hidden: overrides[key] = on
        self._sync()

    def _selection(self, chat_id):
        changes = self._overrides.get(chat_id, {})
        return {k for k in self.switches if k not in self._hidden and changes.get(k, k in self._defaults)}

    def _sync(self):
        selected = self._selection(self._chat_id)
        for key, switch in self.switches.items():
            with QSignalBlocker(switch):
                switch.setChecked(key in selected)
        self._changed()


class SharedContext(ToolSelection):
    count_changed = Signal(int)

    def __init__(self, preview):
        super().__init__()
        self.setObjectName("generationContent")
        self._preview = preview
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 0)
        layout.setSpacing(10)
        self.scope = QLabel("This chat only")
        self.scope.setObjectName("settingsScope")
        self.scope.setWordWrap(True)
        layout.addWidget(self.scope)
        self.actions = GroupActions("Shared context", lambda on: self._toggle(OPTIONS, on))
        self.reset = self.actions.none
        self.section = CollapsibleSection("SHARED CONTEXT", self.actions)
        layout.addWidget(self.section)
        for key, (name, hint) in OPTIONS.items():
            self._add_switch(self.section, key, name, hint)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.refresh)
        self.section.toggled.connect(self.refresh)
        self._changed()

    def select_chat(self, chat_id):
        self._chat_id = chat_id
        self._sync()

    def clear(self):
        self._toggle(OPTIONS, False)

    @property
    def enabled_keys(self):
        return self._selection(self._chat_id) if self.section.isEnabled() else set()

    def _changed(self):
        self.section.setVisible(bool(OPTIONS.keys() - self._hidden))
        self.count_changed.emit(len(self.enabled_keys))
        self.refresh()

    def set_speech_only(self, speech_only):
        available = not speech_only
        if self.section.isEnabled() == available:
            return
        self.section.setEnabled(available)
        self.scope.setText("This chat only" if available else "Sharing paused for speech-only models.")
        self._changed()

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()

    def hideEvent(self, event):
        self._timer.stop()
        super().hideEvent(event)

    def refresh(self):
        if not self.section.isVisible() or not self.section.is_expanded():
            self._timer.stop()
            return
        keys = self.enabled_keys
        values = self._preview(keys) if keys else {}
        for key, switch in self.switches.items():
            text = values.get(key, OPTIONS[key][1])
            switch.detail.setText(text)
            switch.setAccessibleDescription(text)
        if "datetime" in keys:
            self._timer.start(1000)
        elif "conversation" in keys or "timezone" in keys:
            self._timer.start(60_000)
        else:
            self._timer.stop()
