"""Per-model llama.cpp startup options. Only known values become command arguments."""
from __future__ import annotations

from dataclasses import dataclass

CACHE_TYPES = {"f16": "FP16", "q8_0": "Q8", "q4_0": "Q4"}


def layer_limit(info):
    # llama.cpp counts the output layer separately.
    layers = (info or {}).get("layers", 0)
    return layers + 1 if isinstance(layers, int) and 0 < layers < 1024 else 1024


@dataclass(frozen=True)
class LoadOptions:
    gpu_layers: int = -1           # -1 leaves the runtime's automatic placement alone
    cache_type: str = "f16"
    kv_offload: bool = True

    @classmethod
    def from_settings(cls, saved, info=None):
        if not isinstance(saved, dict): return cls()
        layers = saved.get("gpu_layers")
        cache = saved.get("cache_type")
        return cls(layers if type(layers) is int and -1 <= layers <= layer_limit(info) else -1,
                   cache if isinstance(cache, str) and cache in CACHE_TYPES else "f16",
                   saved.get("kv_offload") is not False)

    def arguments(self):
        args = []
        if self.gpu_layers >= 0:
            args += ["--gpu-layers", str(self.gpu_layers)]
        if not self.kv_offload:
            args.append("--no-kv-offload")
        if self.cache_type != "f16":
            # Quantized values require Flash Attention on llama.cpp.
            args += ["--flash-attn", "on", "--cache-type-k", self.cache_type, "--cache-type-v", self.cache_type]
        return args
