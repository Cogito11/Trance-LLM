"""Optional speech runtimes and curated, revision-pinned speech models."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import shutil
import tempfile
import urllib.request

from PySide6.QtCore import QObject, QThread, Signal

from . import APP_VERSION
from .capabilities import DICTATION_ENGINES
from .runtimes import current_platform, safe_extract


def engine_for(preferences, feature):
    engine = preferences.get(feature + "_engine")
    allowed = DICTATION_ENGINES.values() if feature == "dictation" else ("piper",)
    return engine if engine in allowed else "llama"


def runtime_for(engine):
    return "whisper" if engine == "moonshine" else engine


def model_key(feature, engine):
    return (feature if engine == "llama" else engine) + "_model"


@dataclass(frozen=True)
class File:
    url: str
    size: int
    digest: str

    @property
    def name(self):
        return self.url.rsplit("/", 1)[1]


@dataclass(frozen=True)
class Package:
    engine: str
    name: str
    label: str
    files: tuple[File, ...]
    binary: str = ""

    @property
    def size(self):
        return sum(f.size for f in self.files)

    @property
    def key(self):
        return f"speech:{self.engine}:{self.name}"


def runtime_packages(platform):
    system, arch = platform
    if arch != "x64" or system not in ("linux", "windows"): return {}
    windows = system == "windows"
    base = "https://github.com/handy-computer/transcribe.cpp/releases/download/v0.6.0"
    whisper = File(f"{base}/transcribe-native-0.6.0-{system}-x86_64-cpu-vulkan.tar.gz",
                   18044508 if windows else 22614272,
                   "d30604227513b5b6545544940806379b5d4e2349efd47265d4db6611cdab453f" if windows else
                   "6c5825c73f98f7413c66450fabb31e9c3213434f9491356aa78e09ea8964da6d")
    base = "https://github.com/rhasspy/piper/releases/download/2023.11.14-2"
    piper = (File(f"{base}/piper_windows_amd64.zip", 22477236, "f3c58906402b24f3a96d92145f58acba6d86c9b5db896d207f78dc80811efcea")
             if windows else File(f"{base}/piper_linux_x86_64.tar.gz", 26460462, "a50cb45f355b7af1f6d758c1b360717877ba0a398cc8cbe6d2a7a3a26e225992"))
    return {
        "whisper": Package("whisper", "transcribe.cpp-0.6.0", "Whisper / Moonshine · transcribe.cpp 0.6.0", (whisper,),
                           "transcribe.dll" if windows else "libtranscribe.so"),
        "piper": Package("piper", "piper-2023.11.14-2", "Piper · 2023.11.14-2", (piper,), "piper.exe" if windows else "piper"),
    }


def _whisper(size, revision, length, digest):
    name = f"whisper-{size}"
    url = f"https://huggingface.co/handy-computer/{name}-gguf/resolve/{revision}/{name}-Q4_K_M.gguf"
    return Package("whisper", name, f"Whisper {size.title()} · Q4_K_M", (File(url, length, digest),))


def _moonshine(size, revision, length, digest):
    name = f"moonshine-streaming-{size}"
    url = f"https://huggingface.co/handy-computer/{name}-gguf/resolve/{revision}/{name}-Q8_0.gguf"
    return Package("moonshine", name, f"Moonshine Streaming {size.title()} · English · Q8_0", (File(url, length, digest),))


def _voice(code, language, size, digest, config_size, config_digest):
    locale, speaker = code.split("-")
    revision = "6992629d6fdfcf57cbf19cae34e747a532a390f6"
    url = f"https://huggingface.co/rhasspy/piper-voices/resolve/{revision}/{locale[:2]}/{locale}/{speaker}/medium/{code}-medium.onnx"
    return Package("piper", code, f"{speaker.title()} · {language}", (File(url, size, digest), File(url + ".json", config_size, config_digest)))


MODELS = (
    _whisper("base", "42fcd2077de47c36d779309e0e91b76ec620f56d", 58870848,
             "78bc9a8cb7e16a3354b262a4c71c0ed4892f6a66b681068f474dfada0729c0ae"),
    _whisper("tiny", "1bd61cda36bbd22c88fc5a33842498a6e1d30f45", 43621792,
             "86e1100470df173fa9079f941e33e4d52d11c03923407dd1ec51fd1937d8e609"),
    _whisper("small", "4afdc7942ecf1997f359deae48a63506b062eac4", 171630656,
             "b204d2005a3e5d4fe6153bd61e5e8b32e757ff7b017ac8f61c6f051c2f80e939"),
    _moonshine("small", "e53f28b0cb90308390c852068b950a1aadd238b0", 198506848,
               "d03670f69629b649085d0f44a63d97668b4119117cc9611a4e4ad94341713dfc"),
    _moonshine("tiny", "4125c28c22a76494162094ab3566387cd92fb2f5", 50462816,
               "930e4622ad3a24158b91406c30c977fa6a26b34cb32d6ac3e57cfb23383a869e"),
    _moonshine("medium", "56302cde2ae162d1357a833d91775bcd06e91e1b", 295793568,
               "f7c9564249b508f6012927ec4f9e536087da53a7047f858ca9975bea5f75299e"),
    _voice("en_US-lessac", "English (US)", 63201294, "5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f",
           4885, "efe19c417bed055f2d69908248c6ba650fa135bc868b0e6abb3da181dab690a0"),
    _voice("en_US-ryan", "English (US)", 63221984, "33b53106e049f68a51f014e4fa10bf5a04e0f7d6668692dc05228cc4554c1d71",
           6382, "d29061675e660113d51f81650e922134d94cab750271f9ce2bcb05121f925a60"),
    _voice("en_GB-alba", "English (UK)", 63221984, "1f9da809b6da1ef4190bb5dd6cce4f4af803274539e9cf9e0693085150bac3d7",
           6295, "ed4b1f015a8aae5eb26d4bdeed7b712c660f5698a0dd954aa6df9c8be60b900b"),
    _voice("en_GB-alan", "English (UK)", 63221984, "149984ff0aedb53d9d5a0051f5ce5d0532bca5237d7a8f16ec624d4d98904dd1",
           6251, "7031e69a78c5341023de991664157704abc5c2e1e8068cdf0e91c7338fcfe685"),
    _voice("de_DE-thorsten", "German", 63221984, "fd270eb3d1ebf91d763f8a0f949b1b1bebdfefaea18c3aaf8577dd34536e064f",
           6455, "e5bb7410dcbbcc0be6f4544f6bc66612b315ab5cb3099ec44bb46d860bc7cca9"),
    _voice("es_ES-davefx", "Spanish", 63221984, "d2c9224e122321aac3c33343957fff4d0f465226cb74c66b0f520ca3f8c0dd07",
           6175, "7d82d069eccca0f87963bd23c33166fe1ef6d24a6b231543931bfe692397f256"),
    _voice("fr_FR-siwis", "French", 63221984, "b1d946fd68d0347155fa59bce0a018924abbef3c1561181db45ca463d83963ef",
           6369, "3b3efdbcdcae930c40d8255527170ec5c87bf05e510b67f53d75fd028df40f43"),
    _voice("pt_BR-faber", "Portuguese (Brazil)", 63221984, "75e913eb463db0b6ac7ddf68d3e4c9ac19ace36dc3b710a81039b448352b8ffc",
           6257, "6b6801319e5a70aa4d75c63343515f55d1cd671ecd1ac511586bc16216812261"),
    _voice("zh_CN-huayan", "Chinese", 63201294, "9929917bf8cabb26fd528ea44d3a6699c11e87317a14765312420be230be0f3d",
           4822, "d521dc45504a8ccc99e325822b35946dd701840bfb07e3dbb31a40929ed6a82b"),
)


STARTER_MODELS = {
    "whisper": next(m for m in MODELS if m.name == "moonshine-streaming-small"),
    "piper": next(m for m in MODELS if m.name == "en_US-lessac"),
}


class Installer(QThread):
    progress = Signal(int, int)

    def __init__(self, package, target, parent):
        super().__init__(parent)
        self.package, self.target = package, target
        self.error = ""

    def check(self):
        if self.isInterruptionRequested(): raise InterruptedError("Download cancelled.")

    def run(self):
        try:
            self.target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=self.target.parent, prefix=".install-") as folder:
                root = Path(folder)
                payload = root / "files"
                payload.mkdir()
                done = 0
                for asset in self.package.files:
                    self.check()
                    path = (root if self.package.binary else payload) / asset.name
                    digest = hashlib.sha256()
                    request = urllib.request.Request(asset.url, headers={"User-Agent": f"TranceLLM/{APP_VERSION}"})
                    with urllib.request.urlopen(request, timeout=20) as response, path.open("xb") as out:
                        while block := response.read(256 * 1024):
                            self.check()
                            if out.tell() + len(block) > asset.size: raise ValueError("Unexpected download size.")
                            out.write(block)
                            digest.update(block)
                            done += len(block)
                            self.progress.emit(done, self.package.size)
                    if path.stat().st_size != asset.size or digest.hexdigest() != asset.digest:
                        raise ValueError("Download verification failed. Please try again.")
                    if self.package.binary:
                        safe_extract(path, payload)
                        if not (payload / self.package.binary).is_file(): raise ValueError("Missing runtime files.")
                        (payload / ".installed").write_text(asset.digest)
                self.check()
                if self.target.exists():
                    if self.target.is_symlink() or not self.target.is_dir() or any(self.target.iterdir()):
                        raise FileExistsError(f"Folder already exists. Check {self.target}")
                    self.target.rmdir()
                payload.rename(self.target)
        except Exception as error:
            self.error = str(error) or "Download failed."


class SpeechPackages(QObject):
    changed = Signal()
    starter_ready = Signal(object)
    progress = Signal(str, int, int)
    record = Signal(dict)

    def __init__(self, root, parent=None):
        super().__init__(parent)
        self.root = root
        self.runtimes = runtime_packages(current_platform())
        self.worker = None
        self._queue = []
        self._starters = {}
        self.message = ""

    def folder(self, package):
        parent = self.root / "Runtimes" if package.binary else self.root / "Models" / package.engine.title()
        return parent / package.name

    def installed(self, package):
        folder = self.folder(package)
        if package.binary:
            return (folder / package.binary).is_file() and (folder / ".installed").is_file()
        return all((folder / f.name).is_file() for f in package.files)

    def binary(self, engine):
        package = self.runtimes.get(runtime_for(engine))
        if package and self.installed(package): return self.folder(package) / package.binary
        return None

    def dictation_files(self):
        for package in MODELS:
            if package.engine in DICTATION_ENGINES.values() and self.installed(package):
                yield self.folder(package) / package.files[0].name, package

    def models(self, engine, discovered):
        if engine in DICTATION_ENGINES.values():
            choices = {m["path"]: m.get("title") or Path(m["path"]).stem for m in discovered if DICTATION_ENGINES.get(m.get("architecture")) == engine}
            for path, package in self.dictation_files():
                if package.engine == engine: choices[str(path.resolve())] = package.label
            return choices
        return {info["path"]: info["title"] for info in self.voices() if not info["incomplete"]}

    def voices(self):
        """Keep the listed path for deletion, even for manually linked voice files."""
        folder = self.root / "Models" / "Piper"
        labels = {p.files[0].name: p.label for p in MODELS if p.engine == "piper"}
        for p in (*folder.glob("*.onnx"), *folder.glob("*/*.onnx")):
            if not p.is_file() or p.parent.name.startswith(".install-") or p.parent.is_symlink(): continue
            yield {"kind": "piper", "path": str(p.absolute()), "listed_path": str(p),
                   "title": labels.get(p.name, p.stem), "incomplete": not Path(str(p) + ".json").is_file()}

    def package_for_path(self, path):
        for item in MODELS:
            if self.folder(item) / item.files[0].name == Path(path): return item
        return None

    def enqueue_runtime(self, package, *, include_model=False):
        """Queue a runtime and, optionally, its starter. Each file set has its own Downloads row."""
        if package not in self.runtimes.values(): return
        if include_model:
            self._starters[package.engine] = STARTER_MODELS[package.engine]
        for item in (package, self._starters.get(package.engine)):
            if not item or self.installed(item) or item in self._queue: continue
            if self.worker and item == self.worker.package: continue
            self._queue.append(item)
            self._record(item, "downloading", "Queued")
        self._advance()

    def _advance(self):
        while self._queue and not self.worker:
            package = self._queue.pop(0)
            if self.installed(package):
                self._record(package, "done")
            elif not package.binary and not self.binary(package.engine):
                self._record(package, "failed", "Install the speech runtime first.")
                self._starters.pop(runtime_for(package.engine), None)
            else:
                self.start(package)
        for engine, model in list(self._starters.items()):
            if self.binary(engine) and self.installed(model):
                del self._starters[engine]
                self.starter_ready.emit(model)

    def start(self, package):
        if self.worker or self.installed(package): return
        if package not in MODELS and package not in self.runtimes.values(): return
        self.message = ""
        self.worker = Installer(package, self.folder(package), self)
        self.worker.progress.connect(self._progress)
        self.worker.finished.connect(self._done)
        self._record(package, "downloading")
        self.changed.emit()
        self.worker.start()

    def _progress(self, done, total):
        if self.sender() is self.worker:
            self.progress.emit(self.worker.package.key, done, total)

    def _record(self, package, state, error=""):
        self.record.emit(dict(id=package.key, title=package.label, kind="runtime", state=state,
                              done=package.size if state == "done" else 0, total=package.size,
                              detail="Speech runtime" if package.binary else "Speech model", message=error))

    def _done(self):
        worker, self.worker = self.worker, None
        worker.deleteLater()
        self.message = worker.error or f"{worker.package.label} installed."
        self._record(worker.package, "failed" if worker.error else "done", worker.error)
        if worker.error: self._drop_starter(worker.package)
        self._advance()
        if not self.worker: self.changed.emit()

    def _drop_starter(self, package):
        model = self._starters.pop(runtime_for(package.engine), None)
        if model in self._queue:
            self._queue.remove(model)
            self._record(model, "failed", "Cancelled because the runtime was not installed.")

    def cancel(self, key=None):
        if self.worker and (key is None or key == self.worker.package.key):
            self.worker.requestInterruption()
            self._drop_starter(self.worker.package)
        for package in self._queue[:]:
            if package.key == key:
                self._queue.remove(package)
                self._record(package, "failed", "Cancelled.")
                self._drop_starter(package)
                break

    def remove(self, package):
        if self.worker or not package.binary or not self.installed(package): return
        folder = self.folder(package)
        try:
            if folder.is_symlink() or (folder / ".installed").read_text() != package.files[0].digest:
                raise ValueError("This folder is not a managed installation.")
            shutil.rmtree(folder)
            self.message = "Runtime removed. Your models are still available."
        except (ValueError, OSError) as error:
            self.message = str(error)
        self.changed.emit()

    def close(self):
        self._queue.clear()
        self._starters.clear()
        if self.worker:
            self.cancel()
            self.worker.wait()
