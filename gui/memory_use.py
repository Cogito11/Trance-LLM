"""A guess at how much memory a model will take once it is loaded. No Qt here.

A GGUF model needs its weights, a cache that grows with the context window, llama.cpp's working buffers and, for a model
that sees or speaks, the projector beside it. The native engine keeps weights, layer KV data and one chunk of scratch buffers. These are estimates for a hint, never a gate: nothing is refused because of them.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from . import hardware
from .library import format_size, shard_paths

MB = 1_000_000
BUFFERS = 150 * MB              # llama.cpp's compute graph and runtime, before anything that grows with the model
RUNTIME = 300 * MB              # what CUDA itself takes for the Trance engine


def _size(path) -> int:
    try: return Path(path).stat().st_size
    except OSError: return 0


def _files_size(path, projector, fallback):
    weights = sum(_size(part) for part in shard_paths(Path(path))) or fallback
    return weights + (_size(projector) if projector else 0)


def gguf_bytes(info: dict, context: int, *, files_size=_files_size, cache_type="f16") -> int:
    weights = files_size(info.get("listed_path") or info["path"], info.get("projector"), info.get("size_bytes", 0))
    context = max(0, context)
    layers, width, heads = info.get("layers") or 0, info.get("width") or 0, info.get("heads") or 0
    if layers and width and heads:
        key = info.get("key_length") or width // heads
        value = info.get("value_length") or width // heads
        cache = context * layers * (info.get("kv_heads") or heads) * (key + value) * 2      # 16-bit keys and values
    else:
        cache = context * 100_000                                   # the file does not say: a middling model's cost per token
    # Each quantized block stores 32 values and a two-byte scale.
    cache = cache * {"q8_0": 34, "q4_0": 18}.get(cache_type, 64) // 64
    buffers = BUFFERS + 512 * width * 128                           # 512 is llama-server's batch
    return weights + cache + buffers


def trance_bytes(info: dict) -> int:
    ctx, width, layers = info.get("context_length", 0), info.get("width", 0), info.get("layers", 0)
    heads, ff, vocab = info.get("heads", 0), info.get("feed_forward_dim", 0), info.get("vocab_size", 0)
    rows = min(ctx, 128)  # native/inference.cuh, inference_cache
    kv = 2 * layers * ctx * width
    scratch = rows * (heads * ctx + 8 * width + 2 * ff + 3) + vocab
    return 4 * (info.get("parameters", 0) + kv + scratch) + RUNTIME


def estimate(info: dict, context: int = 0, *, files_size=_files_size, cache_type="f16") -> int:
    """Bytes for a model record from ``discover_models`` or ``discover_gguf``."""
    if info.get("kind") == "gguf": return gguf_bytes(info, context or info.get("context_length") or 0, files_size=files_size, cache_type=cache_type)
    return trance_bytes(info)


def fits(need: int, *, gpu_only: bool = False) -> tuple[str, str]:
    """("gpu" | "ram" | "no" | "", a warning worth showing beside the number, or "")."""
    gpu, ram = hardware.memory()
    if gpu and need <= gpu: return "gpu", ""
    if gpu_only: return ("no", "more than the GPU has") if gpu else ("", "")
    if ram and need <= ram * 0.85: return "ram", "partly on the CPU, slower" if gpu else ""
    if gpu or ram: return "no", "may not fit on this computer"
    return "", ""


def rounded(size: int) -> str:
    """An estimate's size without digits it cannot promise: "560 MB", "5.9 GB"."""
    return format_size(size) if size >= 995 * MB else f"{round(size / MB, -1):.0f} MB"


def _describe(info, need):
    warning = fits(need, gpu_only=info.get("kind") != "gguf")[1]
    return f"~{rounded(need)} memory" + (f" ({warning})" if warning else "")


class EstimateCache:
    """Cache disk probes within one model discovery cycle. Context and hardware can change independently."""

    def __init__(self):
        self._size = lru_cache(maxsize=512)(_files_size)

    def clear(self):
        self._size.cache_clear()

    def estimate(self, info, context=0, cache_type="f16"):
        return estimate(info, context, files_size=self._size, cache_type=cache_type)

    def short(self, info, context=0, cache_type="f16"):
        return _describe(info, self.estimate(info, context, cache_type))
