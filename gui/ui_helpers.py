"""Shared controls and labels for the desktop pages."""
from __future__ import annotations

from pathlib import Path
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QFrame, QLabel, QPushButton, QComboBox


def fit_combo(combo):
    """Let a drop-down in a stretching row get narrower than its longest entry (long names are cut with an ellipsis)."""
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(4)
    combo.setMinimumHeight(37)  # Keep the original Train and Compare row height after lazy creation.


def label(text, name=None):
    widget = QLabel(text)
    if name: widget.setObjectName(name)
    return widget


def human_size(size):
    if size >= 1e9: return f"{size/1e9:.1f} GB"
    if size >= 1e7: return f"{size/1e6:.0f} MB"
    if size >= 1e6: return f"{size/1e6:.1f} MB"
    return f"{max(1, round(size/1e3))} KB"


def model_label(info):
    if info.get("kind") == "gguf":
        quant = f" {info['quantization']}" if info.get("quantization") else ""
        return f"{info['title']}  \u00b7  GGUF{quant}  \u00b7  {human_size(info['size_bytes'])}"
    return f"{friendly(info['path'])}  \u00b7  {info['parameters']/1e6:.1f}M"


def button(text, callback, primary=False):
    widget = QPushButton(text)
    if primary: widget.setObjectName("primary")
    widget.clicked.connect(callback)
    return widget


def segmented_bar(names, select):
    bar = QFrame(); bar.setObjectName("segBar")
    layout = QHBoxLayout(bar); layout.setContentsMargins(3,3,3,3); layout.setSpacing(2)
    tabs = []
    for i, name in enumerate(names):
        tab = button(name, lambda checked=False, index=i: select(index))
        tab.setObjectName("seg"); tab.setCheckable(True); tab.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(tab, 1); tabs.append(tab)
    return bar, tabs


def friendly(path):
    name = Path(path).stem
    for suffix in ("_21m", "_30m"):
        if name.endswith(suffix): name = name[:-len(suffix)]
    return name.replace("trance", "Trance ", 1)


def duration(seconds):
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600); mins, secs = divmod(rem, 60)
    return f"{hours}h {mins:02d}m" if hours else f"{mins}m {secs:02d}s"
