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


def _cache_bytes(info, context):
    """FP16 KV allocation. Hybrid models can have different cache layouts at each layer."""
    layers, width, heads = info.get("layers") or 0, info.get("width") or 0, info.get("heads") or 0
    if not (0 < layers <= 4096 and width and heads): return context * 100_000
    per_head = info.get("layer_heads") or ()
    per_kv = info.get("layer_kv_heads") or ()
    shared = info.get("shared_kv_layers", 0)
    interval = info.get("full_attention_interval", 0)
    window = info.get("sliding_window", 0)
    pattern = info.get("window_pattern") or {"gemma3": 6, "gpt-oss": 2}.get(info.get("architecture"), 0)
    cache = 0
    for i in range(layers - shared if 0 <= shared < layers else layers):
        if interval > 1 and (i + 1) % interval: continue
        count = per_head[i] if i < len(per_head) else heads
        kv = per_kv[i] if i < len(per_kv) else (info.get("kv_heads") or count)
        if not count or not kv: continue  # recurrent or convolutional layer
        local = (i < len(pattern) and pattern[i]) if isinstance(pattern, (tuple, list)) else (pattern and (i + 1) % pattern)
        local = bool(local and window > 0)
        key = (local and info.get("key_length_swa")) or info.get("key_length") or width // count
        value = (local and info.get("value_length_swa")) or info.get("value_length") or width // count
        tokens = min(context, window + 512) if local else context  # allow one prompt batch beyond the window
        cache += tokens * kv * (key + value) * 2
    return cache


def cache_bytes(info, context, cache_type="f16"):
    # Each quantized block stores 32 values and a two-byte scale.
    return _cache_bytes(info, max(0, context)) * {"q8_0": 34, "q4_0": 18}.get(cache_type, 64) // 64


def gguf_bytes(info: dict, context: int, *, files_size=_files_size, cache_type="f16") -> int:
    weights = files_size(info.get("listed_path") or info["path"], info.get("projector"), info.get("size_bytes", 0))
    width = info.get("width") or 0
    cache = cache_bytes(info, context, cache_type)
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
