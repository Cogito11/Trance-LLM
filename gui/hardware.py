"""How much memory this computer has, so the Find models page can say whether a download is likely to run well.

These are estimates for a hint, never a gate: the app never refuses to download or load something because of them.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from functools import lru_cache

OVERHEAD = 1.2          # a loaded model needs its weights plus room for the context and compute buffers


@lru_cache(maxsize=1)
def memory() -> tuple[int, int]:
    """(GPU memory in bytes, system RAM in bytes); 0 when it cannot be determined. GPU memory is the largest NVIDIA card."""
    return _gpu_memory(), _ram()


def _ram() -> int:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 0


def _gpu_memory() -> int:
    tool = shutil.which("nvidia-smi")
    if not tool: return 0
    try:
        out = subprocess.run([tool, "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        return max((int(line) for line in out.stdout.split() if line.strip().isdigit()), default=0) * (1 << 20)
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0


def fit(size_bytes: int, gpu: int | None = None, ram: int | None = None) -> tuple[str, str]:
    """("gpu" | "ram" | "no" | "", a short phrase) for a model of this size. Empty when memory is unknown."""
    if gpu is None or ram is None:
        gpu, ram = memory()
    need = size_bytes * OVERHEAD
    if gpu and need <= gpu: return "gpu", "Fits in GPU memory"
    if ram and need <= ram * 0.85: return "ram", "Fits in RAM (slower)"
    if gpu or ram: return "no", "Too large for this computer"
    return "", ""
