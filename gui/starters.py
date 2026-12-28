"""Optional first-run downloads. The normal Downloads page owns their records."""
from __future__ import annotations

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtWidgets import QCheckBox, QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from . import hardware
from .home_ui import button, label
from .huggingface import RepoFile, Variant
from .library import format_size
from .runtimes import FLAVORS, current_platform, recommended_flavor
from .speech_packages import STARTER_MODELS, runtime_packages
from .icons import sidebar_icon
from .widgets import NoWheelComboBox, style_combo_popup

# Public GGUF files, including the matching multimodal projector where available.
# Use the regular downloader's SHA-256 checks and resume format.
STARTERS = (
    ("LFM3 1.7B", "LiquidAI/LFM3-1.7B-GGUF", Variant("Q4_K_M",
        [RepoFile("LFM3-1.7B-Q4_K_M.gguf", 1_099_627_808,
                  "3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4")],
    )),
    ("Gemma 4 E4B", "unsloth/gemma-4-E4B-it-GGUF", Variant("Q4_K_M",
        [RepoFile("gemma-4-E4B-it-Q4_K_M.gguf", 4_977_171_584,
                  "85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87")],
        [RepoFile("mmproj-F16.gguf", 990_372_672,
                  "ddf46c21d7078e95338cfc22306b19b276a29a5ad089023449dd54d4b6170a51")],
    )),
    ("Gemma 4 12B QAT", "unsloth/gemma-4-12B-it-qat-GGUF", Variant("UD-Q4_K_XL",
        [RepoFile("gemma-4-12B-it-qat-UD-Q4_K_XL.gguf", 6_716_356_800,
                  "90fd44e29e0d7cffeb0fd00dc73cfdab9ed0b0e95306ecf7821ea634c940c370")],
        [RepoFile("mmproj-F16.gguf", 175_115_840,
                  "ecc4e93128da8363b7dbf2193eab98cf1142353f52ceaa0c95c0872997aaadd3")],
    )),
)


def starter_index(gpu_bytes):
    # Leave room for context, compute buffers, and the display. Allow for VRAM
    # reserved by the driver on cards sold as 8 or 12 GB.
    if gpu_bytes >= 11 << 30: return 2
    if gpu_bytes >= 7 << 30: return 1
    return 0


class StarterPage(QWidget):
    requested = Signal(str)
    finished = Signal()
    previous = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("setupPage")
        self.window_owner = None
        self.flavors = FLAVORS.get(current_platform(), [])
        self.packages = runtime_packages(current_platform())
        self.buttons = {}
        self.records = {}
        self.includes = {}
        self.sizes = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 22, 26, 22)
        layout.setSpacing(10)
        layout.addWidget(label("STEP 3 OF 3   /   DOWNLOADS", "eyebrow"))
        layout.addWidget(label("Choose what to download", "title"))
        layout.addWidget(label("Everything is optional. You can add or change these later under More.", "aboutValue"))

        chat = self._group(layout, "LOCAL CHAT", "Get both to start chatting")
        row = self._row(chat, "llama", "Chat runtime")
        row.addWidget(label("Chat runtime", "themeName"))
        self.runtime_title = label("Checking graphics…")
        row.addWidget(self.runtime_title)
        self._divider(chat)
        row = self._row(chat, "model", "starter model")
        row.addWidget(label("Your first model", "themeName"))
        self.models = NoWheelComboBox()
        self.models.setAccessibleName("Starter model")
        self.models.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        style_combo_popup(self.models)
        self.models.currentIndexChanged.connect(self._model_changed)
        row.addWidget(self.models)
        self.hint = label("Checking GPU memory…")
        row.addWidget(self.hint)

        speech = self._group(layout, "SPEECH", "Enable later in Runtimes → Speech")
        for key, title, description, extra, icon in (
            ("whisper", "Dictation", "Whisper / Moonshine turns your speech into a draft.",
             "Include Moonshine Streaming Small · English", "microphone"),
            ("piper", "Read aloud", "Piper reads messages out loud on your device.",
             "Include Lessac voice · English (US)", "speaker"),
        ):
            if key == "piper": self._divider(speech)
            row = self._row(speech, key, title + " runtime")
            heading = QHBoxLayout()
            symbol = QLabel()
            symbol.setPixmap(sidebar_icon(icon).pixmap(16, 16))
            heading.addWidget(symbol)
            heading.addWidget(label(title, "themeName"), 1)
            row.addLayout(heading)
            row.addWidget(label(description))
            check = self.includes[key] = QCheckBox(extra)
            check.setObjectName("filterCheck")
            check.setChecked(True)
            check.toggled.connect(lambda _, k=key: self._change_bundle(k))
            row.addWidget(check)
            if key in self.packages: self._speech_size(key)
            else:
                check.hide()
                self._unavailable(key)
        layout.addStretch()
        self.notice = label("Starting a download confirms your home folder. Downloads continue after Finish.")
        layout.addWidget(self.notice)
        foot = QHBoxLayout()
        self.back = button("Back", self.previous.emit)
        self.finish = button("Finish", self.finished.emit)
        self.finish.setObjectName("primary")
        foot.addWidget(self.back)
        foot.addStretch()
        foot.addWidget(self.finish)
        layout.addLayout(foot)
        hardware.start()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._recommend)
        self.timer.start(150)
        self._recommend()

    @staticmethod
    def _group(layout, title, hint):
        header = QHBoxLayout()
        header.addWidget(label(title, "eyebrow"), 1)
        note = QLabel(hint)
        note.setObjectName("muted")
        header.addWidget(note)
        layout.addSpacing(4)
        layout.addLayout(header)
        card = QFrame()
        card.setObjectName("settingsCard")
        rows = QVBoxLayout(card)
        rows.setContentsMargins(16, 13, 16, 13)
        rows.setSpacing(11)
        layout.addWidget(card)
        return rows

    @staticmethod
    def _divider(rows):
        line = QFrame()
        line.setObjectName("setupDivider")
        line.setFixedHeight(1)
        rows.addWidget(line)

    def _row(self, rows, key, name):
        row = QHBoxLayout()
        row.setSpacing(14)
        text = QVBoxLayout()
        text.setSpacing(5)
        row.addLayout(text, 1)
        size = self.sizes[key] = QLabel()
        size.setObjectName("aboutValue")
        size.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight)
        size.setFixedWidth(86)
        row.addWidget(size)
        item = self.buttons[key] = button("Download", lambda: self.requested.emit(key))
        item.setAccessibleName("Download " + name)
        item.setFixedWidth(118)
        row.addWidget(item)
        rows.addLayout(row)
        return text

    def _speech_items(self, key):
        items = [self.packages[key]]
        if self.includes[key].isChecked(): items.append(STARTER_MODELS[key])
        return items

    def _change_bundle(self, key):
        # After a partial failure the remaining files depend on the new choice.
        self.records.pop(key, None)
        self.buttons[key].setToolTip("")
        self._speech_size(key)

    def _speech_size(self, key):
        items = self._speech_items(key)
        if self.window_owner:
            items = [p for p in items if not self.window_owner.speech_packages.installed(p)]
        self.sizes[key].setText(format_size(sum(p.size for p in items)) if items else "")
        self.sizes[key].setToolTip("\n".join(f"{p.label} · {format_size(p.size)}" for p in items))
        if key not in self.records:
            self.buttons[key].setText("Download" if items else "Installed")
            self.buttons[key].setEnabled(bool(items))

    def _model_changed(self, index):
        if index < 0: return
        variant = STARTERS[index][2]
        self.sizes["model"].setText(format_size(variant.size))
        gpu, ram = hardware.memory()
        if hardware.fit(variant.size, gpu, ram)[0] == "no":
            text = "This model may exceed your available memory."
        elif not gpu:
            text = "The smallest model is suggested for CPU use."
        elif index == starter_index(gpu):
            text = f"Recommended for your {gpu / (1 << 30):.0f} GB of GPU memory."
        elif variant.size * hardware.OVERHEAD > gpu:
            text = "May use system RAM and run more slowly."
        else:
            text = "Estimated to fit in GPU memory."
        self.hint.setText(text)

    def _unavailable(self, key):
        self.buttons[key].setText("Unavailable")
        self.buttons[key].setEnabled(False)
        self.buttons[key].setToolTip("There is no packaged runtime for this platform.")

    def _recommend(self):
        ready = hardware.ready()
        for key in ("llama", "model"):
            self.buttons[key].setEnabled(ready)
        self.models.setEnabled(ready)
        if not ready: return
        self.timer.stop()
        self.flavor = recommended_flavor(self.flavors)
        selected = next((f for f in self.flavors if f.id == self.flavor), None)
        if selected:
            self.runtime_title.setText(f"llama.cpp  ·  {selected.label}  ·  Recommended for this computer")
            self.sizes["llama"].setText(f"~{selected.approx_mb} MB")
            self.runtime_title.setToolTip(selected.detail)
            if self.window_owner and self.window_owner.runtimes.resolve():
                self._installed("llama")
        else:
            self.runtime_title.setText("llama.cpp is unavailable on this platform.")
            self._unavailable("llama")
        gpu, _ = hardware.memory()
        pick = starter_index(gpu)
        for i, (name, repo, variant) in enumerate(STARTERS):
            self.models.addItem(name + ("  ·  Recommended" if i == pick else ""))
            self.models.setItemData(i, f"{repo} · {variant.label}", Qt.ItemDataRole.ToolTipRole)
        self.models.setCurrentIndex(pick)

    def activate(self, window, key):
        self.window_owner = window
        self.back.hide()
        self.notice.setText("Follow progress in More → Downloads. You can finish while downloads are running.")
        window.downloads_page.changed.connect(self.refresh)
        for engine in self.packages: self._speech_size(engine)
        if window.runtimes.resolve():
            self._installed("llama")
        self.start(key)

    def _installed(self, key):
        self.buttons[key].setText("Installed")
        self.buttons[key].setEnabled(False)

    def start(self, key):
        window = self.window_owner
        if not self.buttons[key].isEnabled(): return
        try:
            if key == "llama":
                self.records[key] = ["runtime:" + self.flavor]
                window.runtimes.start_install(self.flavor)
            elif key == "model":
                _, repo, variant = STARTERS[self.models.currentIndex()]
                self.records[key] = [f"{repo}:{variant.key}"]
                if not window.find_models_page.download_variant(repo, variant):
                    self.notice.setText("A model download is already running. Follow it in More → Downloads.")
            else:
                package = self.packages[key]
                self.records[key] = [p.key for p in self._speech_items(key) if not window.speech_packages.installed(p)]
                self.includes[key].setEnabled(False)
                window.speech_packages.enqueue_runtime(package, include_model=self.includes[key].isChecked())
        except OSError as error:
            self.notice.setText(str(error))

    def refresh(self):
        records = {r["id"]: r for r in self.window_owner.downloads_page.records()}
        for key, ids in self.records.items():
            group = [records[r] for r in ids if r in records]
            if not group: continue
            item = self.buttons[key]
            running = [r for r in group if r["state"] == "downloading"]
            failed = [r for r in group if r["state"] in ("failed", "paused")]
            retry = bool(failed and not running)
            item.setEnabled(retry)
            if key == "model": self.models.setEnabled(retry)
            if key in self.includes:
                self.includes[key].setEnabled(retry)
                if retry: self._speech_size(key)
            if running:
                item.setText("Queued" if all(r.get("message") == "Queued" for r in running) else "Downloading…")
            elif retry:
                item.setText("Retry")
                item.setToolTip(failed[0].get("message", ""))
                self.notice.setText("A download stopped. Retry here or check More → Downloads for details.")
            else:
                item.setText("Downloaded" if key == "model" else "Installed")
