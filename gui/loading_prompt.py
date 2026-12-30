"""Controls shared by the Generation sidebar and the optional pre-load dialog."""
from __future__ import annotations

import math

from PySide6.QtCore import QObject, Qt, Signal, QSignalBlocker
from PySide6.QtWidgets import QVBoxLayout, QHBoxLayout

from . import memory_use
from .load_options import CACHE_TYPES, LoadOptions, layer_limit
from .modal import ModalOverlay
from .ui_helpers import button, label
from .widgets import LinkedSlider, NoWheelSpinBox, NoWheelComboBox, SettingRow

CONTEXT_MIN = 2048
CONTEXT_HELP = "How many tokens the conversation and reply can use together. A larger window takes more memory."


def context_mapping(spin, slider, native, chosen):
    high = native or max(chosen, 131072)
    low = min(CONTEXT_MIN, high)
    spin.setSpecialValueText("")
    spin.setRange(low, max(high, chosen))
    spin.setValue(chosen)
    span = math.log(high / low) if high > low else 0

    def to_pos(value):
        return round(1000 * math.log(max(value, low) / low) / span) if span else 0

    def to_value(pos):
        raw = low * math.exp(span * pos / 1000)
        return int(min(high, max(low, round(raw / 256) * 256 if raw >= 1024 else raw)))

    slider.retarget(to_pos, to_value, 1000 if span else 1)
    slider.follow()


class LoadingFields(QObject):
    changed = Signal()
    titles = ("GPU layers", "KV cache", "KV offload")

    def __init__(self, parent, row):
        super().__init__(parent)
        self.layers = NoWheelSpinBox()
        self.layers.setRange(-1, 1024)
        self.layers.setSpecialValueText("Auto")
        self.layers.setValue(-1)
        self.layers.setKeyboardTracking(False)
        self.slider = LinkedSlider(self.layers, to_pos=lambda n: n + 1, to_value=lambda p: p - 1, maximum=1025)
        self.cache = NoWheelComboBox()
        for key, name in CACHE_TYPES.items(): self.cache.addItem(name, key)
        self.offload = NoWheelComboBox()
        self.offload.addItem("Auto", True)
        self.offload.addItem("CPU", False)
        row("GPU layers", self.layers, "Auto lets llama.cpp choose. Use 0 for CPU inference or move the slider all the way right for all layers, including output.", self.slider)
        row("KV cache", self.cache, "FP16 is the default. Q8 and Q4 save memory but can affect quality and require Flash Attention support.")
        row("KV offload", self.offload, "Auto lets the cache follow model layers onto the GPU. CPU keeps it in system memory and can be slower.")
        for title, field in zip(self.titles, (self.layers, self.cache, self.offload)):
            field.setAccessibleName(title)
        self.layers.valueChanged.connect(self._edited)
        self.cache.currentIndexChanged.connect(self._edited)
        self.offload.currentIndexChanged.connect(self._edited)

    def _edited(self, _):
        self.changed.emit()

    def fill(self, info, options):
        with QSignalBlocker(self):
            high = layer_limit(info)
            self.layers.setMaximum(high)
            self.layers.setValue(options.gpu_layers)
            self.slider.retarget(lambda n: n + 1, lambda p: p - 1, high + 1)
            self.slider.follow()
            self.cache.setCurrentIndex(self.cache.findData(options.cache_type))
            self.offload.setCurrentIndex(0 if options.kv_offload else 1)

    def values(self):
        return LoadOptions(self.layers.value(), self.cache.currentData(), self.offload.currentData())


class LoadingPrompt(ModalOverlay):
    confirmed = Signal(str, int, object)
    CARD_HEIGHT = 460

    def __init__(self, parent):
        super().__init__(parent)
        self._info = None
        box = QVBoxLayout(self.card)
        box.setContentsMargins(24, 20, 24, 20)
        box.setSpacing(10)
        box.addWidget(label("Model loading settings", "modalTitle"))
        self.name = label("", "muted")
        self.name.setTextFormat(Qt.TextFormat.PlainText)
        box.addWidget(self.name)

        def row(title, field, description, slider=None):
            item = SettingRow(title, field, description, slider)
            item.help_changed.connect(self._help)
            item.set_available(True)
            box.addWidget(item)

        self.context = NoWheelSpinBox()
        self.context.setAccessibleName("Context")
        self.context.setGroupSeparatorShown(True)
        self.context.setSingleStep(256)
        self.context.setKeyboardTracking(False)
        self.slider = LinkedSlider(self.context, to_pos=lambda v: 0, to_value=lambda p: 0, maximum=1)
        row("Context", self.context, CONTEXT_HELP, self.slider)
        self.fields = LoadingFields(self, row)
        self.memory = label("", "muted")
        self.memory.setWordWrap(True)
        box.addWidget(self.memory)
        self.help = label("", "parameterDescription")
        self.help.setWordWrap(True)
        self.help.setAlignment(Qt.AlignmentFlag.AlignTop)
        box.addWidget(self.help, 1)
        actions = QHBoxLayout()
        actions.addWidget(button("Defaults", self._reset))
        actions.addStretch()
        actions.addWidget(button("Cancel", self.dismiss))
        self.load_button = button("Load model", self._confirm, primary=True)
        actions.addWidget(self.load_button)
        box.addLayout(actions)
        self.context.valueChanged.connect(self._estimate)
        self.fields.changed.connect(self._estimate)

    def _help(self, text):
        self.help.setText(text or "Settings are saved for this model when you load it. You can change them later in Generation.")

    def _estimate(self):
        if not self._info: return
        need = self.parent().memory_estimates.estimate(self._info, self.context.value(), self.fields.values().cache_type)
        cache = memory_use.cache_bytes(self._info, self.context.value(), self.fields.values().cache_type)
        self.memory.setToolTip(f"Across CPU and GPU, including about {memory_use.format_size(cache)} for the context cache. "
                               "The remaining estimate includes weights, any projector and working buffers.")
        self.memory.setText(f"Estimated total memory  ·  {memory_use.rounded(need)}")

    def _fill(self, context, options):
        with QSignalBlocker(self.context):
            context_mapping(self.context, self.slider, self._info.get("context_length", 0), context)
        self.fields.fill(self._info, options)
        self._estimate()

    def _reset(self):
        self._fill(self._default, LoadOptions())

    def choose(self, info, context, options, default):
        self._info, self._default = info, default
        title = info["title"]
        self.name.setToolTip(title)
        self.name.setText(self.name.fontMetrics().elidedText(title, Qt.TextElideMode.ElideRight, self.CARD_WIDTH - 52))
        self._fill(context, options)
        self._help("")
        self.load_button.setText("Reload model" if info["path"] == self.parent().active_model else "Load model")
        self.open()
        self.load_button.setFocus()

    def _confirm(self):
        self.dismiss()
        self.confirmed.emit(self._info["path"], self.context.value(), self.fields.values())
