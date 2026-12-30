"""Minimal GGUF header reader and model discovery (no third-party packages).

Only the handful of metadata keys the model picker needs are read; reading
stops at the first tokenizer key because tokenizer arrays are large and always
come after the general and architecture keys in files written by llama.cpp.
"""
from __future__ import annotations

from functools import lru_cache
import mmap
import os
import re
import struct
from pathlib import Path

from . import storage

MAGIC = b"GGUF"
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_STRING, _ARRAY = 8, 9
FILE_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S",
              12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 32: "BF16"}
_WANTED = {"general.architecture", "general.name", "general.file_type", "general.size_label", "general.license", "general.finetune",
           "general.quantized_by", "general.organization"}
_PER_LAYER = (".attention.head_count", ".attention.head_count_kv", ".attention.sliding_window_pattern")
_ARCH_SUFFIXES = _PER_LAYER + (".context_length", ".block_count", ".embedding_length", ".expert_count",
                  ".attention.key_length", ".attention.value_length", ".attention.sliding_window",
                  ".attention.key_length_swa", ".attention.value_length_swa", ".attention.shared_kv_layers",
                  ".full_attention_interval")
# One part of a split model: ``<stem>-00001-of-00003.gguf``. Every module that deals with split files uses this.
SPLIT_PART = re.compile(r"^(?P<stem>.+)-(?P<index>\d{5})-of-(?P<count>\d{5})(?P<ext>\.gguf)$", re.IGNORECASE)


def _read(f, size: int) -> bytes:
    data = f.read(size)
    if len(data) != size:
        raise ValueError("Truncated GGUF file")
    return data


def _string(f, limit: int = 1 << 20) -> str:
    (length,) = struct.unpack("<Q", _read(f, 8))
    if length > limit:
        raise ValueError("Implausible GGUF string length")
    return _read(f, length).decode("utf-8", "replace")


def _value(f, kind: int, *, per_layer=False):
    if kind in _SCALARS:
        fmt = _SCALARS[kind]
        return struct.unpack(fmt, _read(f, struct.calcsize(fmt)))[0]
    if kind == _STRING:
        return _string(f)
    if kind == _ARRAY:
        (inner, count) = struct.unpack("<IQ", _read(f, 12))
        if inner in _SCALARS:
            if per_layer and inner in (0, 2, 4, 5, 7) and count <= 4096:
                fmt = _SCALARS[inner]
                return tuple(v for v, in struct.iter_unpack(fmt, _read(f, count * struct.calcsize(fmt))))
            f.seek(count * struct.calcsize(_SCALARS[inner]), os.SEEK_CUR)
        elif inner == _STRING:
            for _ in range(count):
                _string(f)
        else:
            raise ValueError("Unsupported GGUF array type")
        return None
    raise ValueError(f"Unsupported GGUF value type {kind}")


def helper_kind(path: str | Path) -> str:
    """What sort of companion file this is ("projector", "drafter", "imatrix" or "codec"), or "" for one that can be a model.

    Multimodal projectors are named ``mmproj-*``. MTP drafters (used beside a model for speculative decoding) are
    named ``mtp-*``, or ``*-MTP`` inside an ``MTP`` folder. Importance matrices (calibration data used to make quantized
    files) are named ``imatrix*`` or ``*-imatrix``. A full model that merely has "MTP" or "imatrix" in its name,
    such as ``name-Q4_K_M-imatrix``, is none of these. A speech codec (``qwen-tokenizer-12hz-Q8_0.gguf``,
    ``WavTokenizer-*``, ``*-codec-*``, ``*-vocoder-*``) turns a speech model's output into sound; it is loaded together
    with a speech model by that model's own program and is never a model by itself.
    """
    path = Path(path)
    name = path.name.lower()
    if name.startswith("mmproj"): return "projector"
    if name.startswith("mtp-") or (path.parent.name.lower() == "mtp" and "mtp" in name): return "drafter"
    stem = name.removesuffix(".gguf")
    if (re.match(r"imatrix(?:[-_.]|$)", stem) or re.search(r"[-_.]imatrix$", stem)) and not re.search(r"(?:^|[-_.])(?:i?q\d|bf16|f16|f32)", stem):
        return "imatrix"
    if re.search(r"(?:^|[-_.])(?:wav)?(?:tokenizer|codec|vocoder)(?:[-_.]|$)", stem): return "codec"
    return ""


def read_gguf_info(path: Path) -> dict:
    """Return a model-picker record for a GGUF file; raises ValueError for anything else."""
    kind = helper_kind(path)                     # checked before resolving: a cache link points at a blob with no name
    if kind == "drafter": raise ValueError("MTP drafter files only work beside a full model, so they are not chat models")
    if kind == "imatrix": raise ValueError("Importance matrix files are calibration data, not chat models")
    if kind == "codec": raise ValueError("Speech codec files are loaded together with a speech model, so they cannot be loaded as a model on their own")
    path = Path(path).resolve()
    meta = {}
    try:
        with path.open("rb") as f:
            head = _read(f, 24)
            if head[:4] != MAGIC:
                raise ValueError("Not a GGUF file")
            version, tensors, count = struct.unpack("<IQQ", head[4:])
            if version not in (2, 3) or count > 100_000:
                raise ValueError(f"Unsupported GGUF version {version}")
            for _ in range(count):
                key = _string(f)
                if key.startswith("tokenizer."):
                    break
                (kind,) = struct.unpack("<I", _read(f, 4))
                value = _value(f, kind, per_layer=key.endswith(_PER_LAYER))
                if key in _WANTED or key.endswith(_ARCH_SUFFIXES):
                    meta[key] = value
    except (OSError, struct.error) as error:
        raise ValueError(f"Cannot read GGUF file: {error}") from error
    architecture = meta.get("general.architecture") or ""
    if not architecture:
        raise ValueError("The GGUF file does not name an architecture")
    if architecture == "clip":
        raise ValueError("Multimodal projector files are not chat models")
    def attention(key):
        return meta.get(f"{architecture}.attention.{key}") or 0
    heads, kv = attention("head_count"), attention("head_count_kv")
    return {"path": str(path), "name": path.name, "title": meta.get("general.name") or path.stem, "kind": "gguf",
            "architecture": architecture, "context_length": int(meta.get(f"{architecture}.context_length") or 0),
            "quantization": FILE_TYPES.get(meta.get("general.file_type")), "size_label": meta.get("general.size_label"),
            "size_bytes": path.stat().st_size, "parameters": 0,
            # more detail for the My models page
            "gguf_version": version, "tensor_count": tensors, "layers": int(meta.get(f"{architecture}.block_count") or 0),
            "width": int(meta.get(f"{architecture}.embedding_length") or 0), "heads": max(heads) if isinstance(heads, tuple) else int(heads),
            "layer_heads": heads if isinstance(heads, tuple) else (),
            "experts": int(meta.get(f"{architecture}.expert_count") or 0),
            "kv_heads": max(kv) if isinstance(kv, tuple) else int(kv),
            "layer_kv_heads": kv if isinstance(kv, tuple) else (),
            "sliding_window": int(attention("sliding_window")), "window_pattern": attention("sliding_window_pattern"),
            "shared_kv_layers": int(attention("shared_kv_layers")),
            "key_length_swa": int(attention("key_length_swa")), "value_length_swa": int(attention("value_length_swa")),
            "full_attention_interval": int(meta.get(f"{architecture}.full_attention_interval") or 0),
            "key_length": int(meta.get(f"{architecture}.attention.key_length") or 0),
            "value_length": int(meta.get(f"{architecture}.attention.value_length") or 0), "license": meta.get("general.license") or "",
            "finetune": meta.get("general.finetune") or "", "quantized_by": meta.get("general.quantized_by") or "",
            "organization": meta.get("general.organization") or ""}


def _skip(m, pos: int, kind: int) -> int:
    """Offset just past a value of ``kind`` starting at ``pos`` (memory-mapped, so big tokenizer arrays are cheap)."""
    if kind in _SCALARS:
        return pos + struct.calcsize(_SCALARS[kind])
    if kind == _STRING:
        return pos + 8 + struct.unpack_from("<Q", m, pos)[0]
    if kind == _ARRAY:
        inner, count = struct.unpack_from("<IQ", m, pos); pos += 12
        if inner in _SCALARS:
            return pos + count * struct.calcsize(_SCALARS[inner])
        if inner == _STRING:
            for _ in range(count):
                pos += 8 + struct.unpack_from("<Q", m, pos)[0]
            return pos
    raise ValueError("Unsupported GGUF value type")


def _walk_metadata(path: Path, visit) -> None:
    """Call ``visit(key, kind, data, pos)`` for each key/value in a GGUF header (``data`` is the memory-mapped file and
    ``pos`` where the value starts) until it returns True. Raises ValueError for anything unreadable."""
    try:
        with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
            if m[:4] != MAGIC:
                raise ValueError("Not a GGUF file")
            version, _tensors, count = struct.unpack_from("<IQQ", m, 4)
            if version not in (2, 3) or count > 100_000:
                raise ValueError(f"Unsupported GGUF version {version}")
            pos = 24
            for _ in range(count):
                length = struct.unpack_from("<Q", m, pos)[0]
                key = bytes(m[pos + 8:pos + 8 + length]).decode("utf-8", "replace"); pos += 8 + length
                kind = struct.unpack_from("<I", m, pos)[0]; pos += 4
                if visit(key, kind, m, pos): return
                pos = _skip(m, pos, kind)
    except (OSError, struct.error) as error:
        raise ValueError(f"Cannot read GGUF file: {error}") from error


def _file_stamp(path: Path):
    path = Path(path)
    try:
        stat = path.stat()
    except OSError as error:
        raise ValueError(f"Cannot read GGUF file: {error}") from error
    return path, stat.st_mtime_ns, stat.st_size


def read_chat_template(path: Path) -> str:
    """The model's Jinja chat template, or "" if it has none. Raises ValueError for unreadable files."""
    return _cached_template(*_file_stamp(path))


@lru_cache(maxsize=128)
def _cached_template(path, mtime_ns, size):
    found = []
    def visit(key, kind, m, pos):
        if key != "tokenizer.chat_template" or kind != _STRING: return False
        size = struct.unpack_from("<Q", m, pos)[0]
        found.append(bytes(m[pos + 8:pos + 8 + size]).decode("utf-8", "replace")); return True
    _walk_metadata(path, visit)
    return found[0] if found else ""


def read_projector_abilities(path: Path) -> dict:
    """Read the vision and audio encoders plus optional generation and voice reference flags.
    Raises ValueError for unreadable files."""
    found = {"vision": False, "audio": False}
    # Keep an absent generation flag distinct from an explicit False in newer projectors.
    keys = {"clip.has_vision_encoder": "vision", "clip.has_audio_encoder": "audio",
            "clip.has_gen_audio_encoder": "audio_out"}
    def visit(key, kind, m, pos):
        if key in keys and kind == 7: found[keys[key]] = bool(struct.unpack_from("<?", m, pos)[0])
        if key == "clip.audio.projector_type" and kind == _STRING:
            length = struct.unpack_from("<Q", m, pos)[0]
            if length <= 128 and m[pos + 8:pos + 8 + length].endswith(b"_spkenc"):
                found["speaker_reference"] = True
        return False
    _walk_metadata(Path(path), visit)
    return found


# ---- sampling defaults --------------------------------------------------------------------------------------------
# GGUF files may carry the values their authors recommend, as general.sampling.* keys. llama-server applies them when a
# request leaves a value out; the app always sends its own, so it reads them here to show and send the model's values.
_SAMPLING_KEYS = {"general.sampling.temp": "temperature", "general.sampling.top_p": "top_p", "general.sampling.top_k": "top_k"}
GENERIC_SAMPLING = {"temperature": 0.8, "top_p": 0.95, "top_k": 40}       # llama.cpp's own defaults, used when a file says nothing
# Models whose authors publish settings that many files do not embed. Matched on the architecture or the model name.
_FAMILY_SAMPLING = (("gpt-oss", {"temperature": 1.0, "top_p": 1.0, "top_k": 0}),)


def read_sampling_metadata(path: Path) -> dict:
    """The sampling values stored in a GGUF file (temperature, top_p, top_k), a subset of them or {}. Raises ValueError for unreadable files."""
    return _cached_sampling(*_file_stamp(path)).copy()


@lru_cache(maxsize=128)
def _cached_sampling(path, mtime_ns, size):
    found = {}
    def visit(key, kind, m, pos):
        if key in _SAMPLING_KEYS and kind in _SCALARS and kind != 7:
            value = struct.unpack_from(_SCALARS[kind], m, pos)[0]
            found[_SAMPLING_KEYS[key]] = int(value) if key.endswith("top_k") else float(value)
        return False
    _walk_metadata(path, visit)
    return found


def model_sampling_defaults(path: Path, info: dict | None = None) -> dict:
    """Temperature, top P and top K for a model: what its file says, else what its family's authors recommend, else llama.cpp's defaults.
    The result's `source` says where they came from: "file", "family" or "generic"."""
    try: stored = read_sampling_metadata(Path(path))
    except ValueError: stored = {}
    identity = f"{(info or {}).get('architecture', '')} {(info or {}).get('title', '')} {Path(path).name}".lower().replace("_", "-")
    family = next((values for needle, values in _FAMILY_SAMPLING if needle in identity or needle.replace("-", "") in identity), {})
    values = {**GENERIC_SAMPLING, **family, **stored}
    source = "file" if stored else "family" if family else "generic"
    return {**values, "source": source}


# ---- context windows ----------------------------------------------------------------------------------------------
DEFAULT_CONTEXT, THINKING_CONTEXT = 8192, 16384


def default_context(native: int, thinking: bool = False) -> int:
    """The window to start with: 8,192 tokens, 16,384 for models that think (their reasoning uses a lot), never more than the file allows."""
    wanted = THINKING_CONTEXT if thinking else DEFAULT_CONTEXT
    return min(wanted, native) if native > 0 else wanted


_THINKING_MARKERS = ("enable_thinking", "<think>", "reasoning_content", "reasoning_effort")


def supports_thinking(template: str) -> bool:
    """Whether a chat template has a thinking mode (it mentions the switch, or emits think tags)."""
    return any(marker in template for marker in _THINKING_MARKERS)


# Chat templates that take a reasoning effort (gpt-oss reads ``reasoning_effort``) rather than only an on/off switch.
THINKING_LEVELS = ("low", "medium", "high")


def thinking_levels(template: str) -> tuple[str, ...]:
    """The thinking levels a chat template offers, lowest first, or an empty tuple when it only has an on/off switch.

    A template that reads ``reasoning_effort`` takes Low, Medium and High, plus Minimal when the template names that
    level itself. Level names are the ones the model's own template documents; the app does not invent any.
    """
    if "reasoning_effort" not in template: return ()
    extra = ("minimal",) if re.search(r"""['"]minimal['"]""", template) else ()
    return extra + THINKING_LEVELS


def thinking_can_turn_off(template: str) -> bool:
    """Whether a template can also have thinking switched off entirely (a model that always reasons cannot)."""
    return "enable_thinking" in template


def default_model_folders() -> list[Path]:
    home = Path.home()
    hub = Path(os.environ.get("HF_HOME", home / ".cache" / "huggingface")) / "hub"
    return [storage.ROOT / "Models", home / ".lmstudio" / "models", home / ".cache" / "lm-studio" / "models", hub]


def discover_gguf(folders: list[Path] | None = None, *, limit: int = 300, max_depth: int = 6) -> list[dict]:
    """Find readable chat-model GGUF files; later parts of split models are skipped."""
    found, seen = [], set()
    for folder in (default_model_folders() if folders is None else folders):
        stack = [(Path(folder), 0)]
        while stack and len(found) < limit:
            directory, depth = stack.pop()
            try:
                entries = sorted(os.scandir(directory), key=lambda e: e.name)
            except OSError:
                continue
            for entry in entries:
                if len(found) >= limit: break
                try:
                    if entry.is_dir() and depth < max_depth:
                        stack.append((Path(entry.path), depth + 1))
                    elif entry.name.lower().endswith(".gguf") and entry.is_file():
                        part = SPLIT_PART.match(entry.name)
                        real = str(Path(entry.path).resolve())
                        if (part and int(part["index"]) != 1) or real in seen:
                            continue
                        seen.add(real)
                        info = read_gguf_info(Path(entry.path))
                        info["listed_path"], info["folder"] = entry.path, str(folder)   # where it was found (the real path can be a cache blob)
                        found.append(info)
                except (OSError, ValueError):
                    continue
    return sorted(found, key=lambda m: m["title"].lower())
