"""Local speech controls in the Speech section of More → Runtimes."""
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QFrame, QHBoxLayout, QLabel, QMessageBox, QProgressBar,
                               QPushButton, QSizePolicy, QVBoxLayout, QWidget)

from . import capabilities
from .speech_packages import MODELS, STARTER_MODELS, engine_for, model_key, runtime_for
from .ui_helpers import label
from .widgets import NoWheelComboBox, style_combo_popup


def _combo(name):
    combo = NoWheelComboBox()
    combo.setAccessibleName(name)
    combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    style_combo_popup(combo)
    return combo


def _note(text):
    note = label(text, "muted")
    note.setWordWrap(True)
    return note


class SpeechCard(QWidget):
    """The selected engine, model and enabled state are independent per feature."""
    changed = Signal(str, object)

    def __init__(self, packages):
        super().__init__()
        self.packages = packages
        self.checks, self.models, self.engines, self.rows = {}, {}, {}, {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        for key, title, description, runtime in (
            ("dictation", "Dictation", "Show the microphone in chat to turn speech into a draft.", "whisper"),
            ("read_aloud", "Read aloud", "Show a speaker below each message to play it aloud.", "piper"),
        ):
            section = QFrame()
            section.setObjectName("settingsCard")
            layout.addWidget(section)
            box = QVBoxLayout(section)
            box.setContentsMargins(18, 16, 18, 16)
            box.setSpacing(8)
            heading = QHBoxLayout()
            heading.addWidget(label(title, "themeName"), 1)
            check = self.checks[key] = QCheckBox("Enable")
            check.setAccessibleName("Enable " + title.lower())
            check.setObjectName("filterCheck")
            check.setCursor(Qt.CursorShape.PointingHandCursor)
            check.toggled.connect(lambda on, k=key: self.changed.emit(k, on))
            heading.addWidget(check)
            box.addLayout(heading)
            box.addWidget(_note(description))
            if runtime in packages.runtimes:
                self._downloads(box, runtime, packages.runtimes[runtime])
                divider = QFrame()
                divider.setObjectName("setupDivider")
                divider.setFixedHeight(1)
                box.addWidget(divider)
            engine = self.engines[key] = _combo(title + " runtime")
            engine.addItem("llama.cpp", "llama")
            if key == "dictation":
                engine.addItem("Whisper", "whisper")
                engine.addItem("Moonshine Streaming", "moonshine")
            else:
                engine.addItem("Piper", "piper")
            engine.currentIndexChanged.connect(lambda _, k=key: self.changed.emit(k + "_engine", self.engines[k].currentData()))
            combo = self.models[key] = _combo(title + " model")
            combo.currentIndexChanged.connect(lambda _, k=key: self._picked(k))
            row = QHBoxLayout()
            for name, widget, stretch in (("Active runtime", engine, 2),
                                          ("Active model" if key == "dictation" else "Active voice or model", combo, 3)):
                column = QVBoxLayout()
                column.setSpacing(4)
                column.addWidget(label(name, "muted"))
                column.addWidget(widget)
                row.addLayout(column, stretch)
            box.addLayout(row)
            if key == "dictation":
                self.language = NoWheelComboBox()
                self.language.setAccessibleName("Whisper language")
                for code, name in (("", "Auto-detect"), ("en", "English"), ("ar", "Arabic"),
                                   ("zh", "Chinese"), ("nl", "Dutch"), ("fr", "French"),
                                   ("de", "German"), ("hi", "Hindi"), ("it", "Italian"),
                                   ("ja", "Japanese"), ("ko", "Korean"), ("pl", "Polish"),
                                   ("pt", "Portuguese"), ("ru", "Russian"), ("es", "Spanish"),
                                   ("tr", "Turkish"), ("uk", "Ukrainian")):
                    self.language.addItem("Whisper language · " + name, code)
                style_combo_popup(self.language)
                self.language.currentIndexChanged.connect(
                    lambda _: self.changed.emit("whisper_language", self.language.currentData()))
                box.addWidget(self.language)
                self.live_note = QLabel("Live English dictation. Dimmed words may change as you speak. Stop recording to edit the draft.")
                self.live_note.setObjectName("muted")
                self.live_note.setWordWrap(True)
                box.addWidget(self.live_note)
        if not packages.runtimes:
            layout.addWidget(_note("Dedicated speech downloads are available on Linux and Windows x86-64."))
        self.gpu = QCheckBox("Use GPU for speech (llama.cpp)")
        self.gpu.setObjectName("filterCheck")
        self.gpu.toggled.connect(lambda on: self.changed.emit("speech_gpu", on))
        layout.addWidget(self.gpu)
        layout.addWidget(_note("Whisper, Moonshine and Piper run on CPU. llama.cpp retries on CPU if GPU memory runs out while loading."))
        progress = QHBoxLayout()
        self.bar = QProgressBar()
        self.stop = QPushButton("Cancel")
        self.stop.setProperty("compact", True)
        self.stop.clicked.connect(lambda: packages.cancel())
        progress.addWidget(self.bar, 1)
        progress.addWidget(self.stop)
        layout.addLayout(progress)
        self.message = _note("")
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.message)
        packages.progress.connect(self.progress)
        self.refresh_downloads()

    def _downloads(self, box, key, runtime):
        box.addSpacing(5)
        row = QHBoxLayout()
        title = label(runtime.label, "rowName")
        title.setWordWrap(True)
        row.addWidget(title, 1)
        install = QPushButton()
        install.setProperty("compact", True)
        install.clicked.connect(lambda: self.toggle(self.packages.runtimes[key]))
        row.addWidget(install)
        box.addLayout(row)
        row = QHBoxLayout()
        combo = _combo("Available dictation models" if key == "whisper" else "Available Piper voices")
        for model in MODELS:
            if runtime_for(model.engine) == key:
                combo.addItem(f"{model.label}  ·  {model.size/1e6:.0f} MB", model)
                if model == STARTER_MODELS[key]:
                    combo.setCurrentIndex(combo.count() - 1)
        row.addWidget(combo, 1)
        download = QPushButton()
        download.setProperty("compact", True)
        download.clicked.connect(lambda: self._get_or_use(combo.currentData()))
        row.addWidget(download)
        box.addLayout(row)
        self.rows[key] = install, combo, download
        combo.currentIndexChanged.connect(self.refresh_downloads)

    def _get_or_use(self, package):
        if not self.packages.installed(package):
            self.packages.start(package)
            return
        feature = "read_aloud" if package.engine == "piper" else "dictation"
        engine = self.engines[feature]
        engine.setCurrentIndex(engine.findData(package.engine))
        path = self.packages.folder(package) / package.files[0].name
        combo = self.models[feature]
        combo.setCurrentIndex(max(0, combo.findData(str(path.resolve()))))

    def _picked(self, key):
        combo = self.models[key]
        path = combo.currentData() or ""
        combo.setToolTip(path)
        self.changed.emit(model_key(key, self.engines[key].currentData()), path)
        self.refresh_downloads()

    def refresh(self, preferences, models, discovered):
        packages = self.packages
        self.live_note.setVisible(engine_for(preferences, "dictation") == "moonshine")
        self.language.setVisible(engine_for(preferences, "dictation") == "whisper")
        self.language.blockSignals(True)
        self.language.setCurrentIndex(max(0, self.language.findData(preferences.get("whisper_language", ""))))
        self.language.blockSignals(False)
        for key, check in {**self.checks, "speech_gpu": self.gpu}.items():
            check.blockSignals(True)
            check.setChecked(preferences.get(key, key == "speech_gpu") is True)
            check.blockSignals(False)
        for key, combo in self.models.items():
            engine = engine_for(preferences, key)
            selector = self.engines[key]
            selector.blockSignals(True)
            selector.setCurrentIndex(selector.findData(engine))
            selector.blockSignals(False)
            saved = preferences.get(model_key(key, engine))
            combo.blockSignals(True)
            combo.clear()
            task = "speech-to-text" if key == "dictation" else "text-to-speech"
            if engine == "llama":
                choices = [(label, path) for path, label, caps in models if capabilities.supports_speech(caps, key)]
                empty = f"No compatible {task} models found"
            else:
                available = packages.binary(engine)
                choices = [(label, path) for path, label in packages.models(engine, discovered).items()] if available else []
                empty = f"Download a {engine.title()} model" if available else f"Install {engine.title()} above"
            prompt = "Choose a voice…" if engine == "piper" else "Choose a model…"
            combo.addItem(prompt if choices else empty, "")
            for label, path in sorted(choices, key=lambda pair: pair[0].casefold()):
                combo.addItem(label, path)
                combo.setItemData(combo.count() - 1, path, Qt.ItemDataRole.ToolTipRole)
            combo.setCurrentIndex(max(0, combo.findData(saved)) if isinstance(saved, str) else 0)
            combo.setToolTip(combo.currentData() or "")
            combo.setEnabled(bool(choices))
            combo.blockSignals(False)
        self.gpu.setEnabled(any(engine.currentData() == "llama" for engine in self.engines.values()))
        self.refresh_downloads()

    def toggle(self, runtime):
        if self.packages.installed(runtime):
            if QMessageBox.question(self, "Remove runtime", f"Remove {runtime.label}? Your downloaded models will be kept.") == QMessageBox.StandardButton.Yes:
                self.packages.remove(runtime)
        else:
            self.packages.start(runtime)

    def refresh_downloads(self):
        manager = self.packages
        busy = manager.worker is not None
        for key, (button, combo, download) in self.rows.items():
            runtime = manager.runtimes[key]
            installed = manager.installed(runtime)
            button.setText("Remove runtime" if installed else f"Get runtime · {runtime.size/1e6:.0f} MB")
            button.setEnabled(not busy)
            combo.setEnabled(not busy)
            package = combo.currentData()
            present = manager.installed(package)
            noun = "model" if key == "whisper" else "voice"
            feature = "dictation" if key == "whisper" else "read_aloud"
            selected = present and self.models[feature].currentData() == str((manager.folder(package) / package.files[0].name).resolve())
            download.setEnabled(not busy and not selected and (not present or installed))
            if selected: download.setText("Selected")
            elif present: download.setText(f"Use {noun}" if installed else "Downloaded")
            else: download.setText(f"Download {noun}")
        if busy and self.bar.isHidden(): self.progress("", 0, manager.worker.package.size)
        self.bar.setVisible(busy)
        self.stop.setVisible(busy)
        self.message.setText(manager.message)
        self.message.setVisible(bool(manager.message))

    def progress(self, key, done, total):
        self.bar.setRange(0, total)
        self.bar.setValue(done)
        self.bar.setFormat(f"{done/1e6:.1f} / {total/1e6:.1f} MB" if done != total else "Verifying and installing…")
