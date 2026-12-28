"""What a model can take in and put out (text, images, speech), and the companion file that gives it those abilities.

No Qt in here. Two sources feed it:

* **The running llama.cpp server**, which is the authority. ``GET /v1/models`` lists the model's ``input_modalities``
  and ``output_modalities`` (a speech-only model lists ``["audio"]`` without ``"text"``) and ``GET /props`` lists
  ``modalities`` and the predefined ``voices`` of a speech model. ``from_server`` turns the two answers into one record.
* **The files on disk**, which are only a hint, used before a model is loaded (the picker's tags). A model's multimodal
  projector is the ``mmproj-*.gguf`` file beside it; ``find_projector`` picks the one that belongs to it.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from .gguf import helper_kind, read_projector_abilities

# A record for a model that only reads and writes text (every Trance model, and a GGUF model that says nothing else).
TEXT_ONLY = {"vision": False, "audio_in": False, "audio_out": False, "text_out": True, "voices": [], "projector": ""}

_QUANT = re.compile(r"[-_.](?:bf16|f16|f32|i?q\d(?:_[a-z0-9]+)*)$", re.IGNORECASE)
# Which projector to prefer when several quantizations sit beside a model: Q8_0 is what the model cards pair with small quants.
_PREFERRED = ("q8_0", "f16", "bf16", "f32", "q4_k_m", "q4_0")
_PRECISE = ("f16", "bf16", "f32", "q8_0", "q4_k_m", "q4_0")
# Names that say a model speaks (used only for a hint in the picker; the server decides once the model is loaded).
_SPEECH_NAME = re.compile(r"(?:^|[-_. ])(?:tts|speech|kokoro|voice|voca|soprano|chatterbox|zonos\d*|voxcpm\d*|pocket[-_ ]?tts|orpheus|outetts|"
                          r"audio|omni)(?:$|[-_. \d])", re.IGNORECASE)


def _base(stem: str) -> str:
    """A file's name without its quantization tag, for matching a model with its projector."""
    stem = stem.lower()
    stem = re.sub(r"^mmproj[-_.]?", "", stem)
    stem = re.sub(r"[-_.]gguf$", "", stem)
    while True:
        shorter = _QUANT.sub("", stem)
        if shorter == stem: return stem
        stem = shorter


def pick_projector(model_name: str, candidates: list[str]) -> str | None:
    """Which of several projector file names belongs to a model (all names are bare file names).

    One candidate is that one. With several, the ones named for the same model win (``mmproj-<model>-<quant>.gguf``) and
    one quantization is preferred; if none is named for the model, none is chosen rather than guessing wrong. Q8_0 is
    what the model cards pair with small quantizations of a vision model. A speech model's projector holds its audio
    codec, which llama.cpp's notes say is best kept at full precision, so for those the unquantized files win.
    """
    if not candidates: return None
    if len(candidates) == 1: return candidates[0]
    wanted = _base(Path(model_name).stem)
    named = [c for c in candidates if _base(Path(c).stem) == wanted]
    if not named: return None
    order = _PRECISE if speech_hint(model_name) else _PREFERRED
    def rank(name: str):
        quant = Path(name).stem.lower().rsplit("-", 1)[-1]
        return order.index(quant) if quant in order else len(order)
    return min(sorted(named), key=rank)


def find_projector(model: str | Path, *, directories=None) -> Path | None:
    """The multimodal projector that belongs to a GGUF model on disk, or None (see ``pick_projector``).

    Pass the path the model is *listed* by: in the Hugging Face cache the real file is a blob in another folder, and
    the projector sits beside the link.
    """
    path = Path(model)
    if directories is None:
        directories = {}
    if path.parent not in directories:
        try:
            directories[path.parent] = sorted(p.name for p in path.parent.iterdir()
                if p.suffix.lower() == ".gguf" and helper_kind(p) == "projector" and p.is_file())
        except OSError:
            directories[path.parent] = []
    chosen = pick_projector(path.name, directories[path.parent])
    return path.parent / chosen if chosen else None


def speech_hint(*names: str) -> bool:
    """Whether a model's name suggests it speaks. Only a hint: the loaded server's answer is the one that counts."""
    return any(_SPEECH_NAME.search(name or "") for name in names)


STT = "automatic-speech-recognition"
TTS = "text-to-speech"
WHISPER_NOTICE = ("Whisper needs a different runtime. Install Whisper (transcribe.cpp) in More → Runtimes, "
                  "then select Whisper and a compatible GGUF in Runtimes → Speech → Dictation.")
MOONSHINE_NOTICE = ("Moonshine Streaming uses transcribe.cpp. Install the dictation runtime in More → Runtimes, "
                    "then select Moonshine Streaming in Runtimes → Speech → Dictation.")
DICTATION_ENGINES = {"whisper": "whisper", "moonshine_streaming": "moonshine"}
DICTATION_NOTICES = {"whisper": WHISPER_NOTICE, "moonshine_streaming": MOONSHINE_NOTICE}
_RECOGNITION = re.compile(r"(?:^|[-_. ])(?:stt|asr|whisper|moonshine[-_. ]streaming|voxtral|speech[-_ ]to[-_ ]text|qwen3asr)(?:$|[-_. \d])", re.I)
_SYNTHESIS = re.compile(r"(?:^|[-_. ])(?:tts|qwen3tts|text[-_ ]to[-_ ]speech|kokoro|soprano|chatterbox|zonos\d*|voxcpm\d*|pocket[-_ ]?tts|orpheus|outetts)(?:$|[-_. \d])", re.I)
_TWO_WAY = re.compile(r"(?:^|[-_. ])lfm3[-_. ]?(?:audio|omni)(?:$|[-_. ])", re.I)


def speech_tasks(*names: str) -> set[str]:
    """Conservative fallback for model cards and older projectors without an audio generation flag."""
    tasks = set()
    for name in names:
        if _TWO_WAY.search(name or ""): return {STT, TTS}
        if _RECOGNITION.search(name or ""): tasks.add(STT)
        if _SYNTHESIS.search(name or ""): tasks.add(TTS)
    return tasks


def supports_speech(caps: dict, feature: str) -> bool:
    if feature == "dictation": return bool(caps.get("audio_in") and caps.get("text_out"))
    return feature == "read_aloud" and bool(caps.get("audio_out"))


def _voice_names(raw) -> list[str]:
    names = []
    for voice in raw if isinstance(raw, list) else []:
        name = voice.get("id") or voice.get("name") if isinstance(voice, dict) else voice
        if isinstance(name, str) and name and name not in names: names.append(name)
    return names


def from_server(models: dict | None, props: dict | None, projector: str = "") -> dict:
    """One record from what ``/v1/models`` and ``/props`` said (either may be missing: an older server, or one still starting).

    Keys: ``vision`` (reads images), ``audio_in`` (reads speech), ``audio_out`` (can speak), ``text_out`` (can write text;
    false for a speech-only model), ``voices`` (the names a speech model accepts) and ``projector`` (the file in use).
    """
    record = {**TEXT_ONLY, "voices": [], "projector": projector}
    entry = ((models or {}).get("data") or [{}])[0] if isinstance((models or {}).get("data"), list) else {}
    architecture = entry.get("architecture") if isinstance(entry, dict) else None
    if isinstance(architecture, dict):
        inputs = architecture.get("input_modalities") if isinstance(architecture.get("input_modalities"), list) else []
        outputs = architecture.get("output_modalities") if isinstance(architecture.get("output_modalities"), list) else ["text"]
        record["vision"] = "image" in inputs
        record["audio_in"] = "audio" in inputs
        record["audio_out"] = "audio" in outputs
        record["text_out"] = "text" in outputs
    modalities = (props or {}).get("modalities")
    if isinstance(modalities, dict):                              # older servers only have this
        record["vision"] = record["vision"] or bool(modalities.get("vision"))
        record["audio_in"] = record["audio_in"] or bool(modalities.get("audio"))
    record["voices"] = _voice_names((props or {}).get("voices"))
    return record


def describe(record: dict) -> list[str]:
    """Short words for what a model can do beyond writing text, for the picker, My models and the generation panel."""
    words = []
    if record.get("vision"): words.append("Vision")
    if record.get("audio_in"): words.append("Hears speech")
    if record.get("audio_out"): words.append("Speaks" if record.get("text_out") else "Text to speech")
    return words


@lru_cache(maxsize=128)
def _projector_abilities(path: str, stamp: int, size: int) -> dict:
    try: return read_projector_abilities(Path(path))
    except (ValueError, OSError): return {}


def file_hints(info: dict) -> dict:
    """Read the projector without loading the model. A speaker reference encoder cannot transcribe."""
    record = {**TEXT_ONLY, "voices": []}
    projector = info.get("projector")
    if not projector or info.get("architecture") in DICTATION_ENGINES: return record
    try: stat = Path(projector).stat()
    except OSError: return record
    found = _projector_abilities(projector, stat.st_mtime_ns, stat.st_size)
    if not found: return record
    tasks = speech_tasks(info.get("title"), info.get("name"), info.get("architecture"))
    synthesis_only = found.get("speaker_reference") or tasks == {TTS}
    record.update(projector=projector, vision=found["vision"],
                  audio_in=found["audio"] and not synthesis_only,
                  audio_out=found.get("audio_out", TTS in tasks),
                  text_out=not synthesis_only)
    return record
