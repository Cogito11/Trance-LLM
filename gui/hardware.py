"""How much memory this computer has, so the Find models page can say whether a download is likely to run well.

These are estimates for a hint, never a gate: the app never refuses to download or load something because of them.
"""
from __future__ import annotations

import csv
import ctypes
from dataclasses import dataclass
import os
import platform
import shutil
import subprocess
import sys
import threading
import tempfile
from pathlib import Path

OVERHEAD = 1.2          # a loaded model needs its weights plus room for the context and compute buffers


_result: tuple[int, int] | None = None
_thread: threading.Thread | None = None


@dataclass(frozen=True)
class Nvidia:
    name: str
    driver: tuple[int, ...]
    capability: tuple[int, ...]
    memory: int


_cards: tuple[Nvidia, ...] = ()
_vulkan = -1


def graphics():
    """Cached NVIDIA adapters and whether a hardware Vulkan device was found."""
    return _cards, _vulkan >= 0


def _probe():
    global _result, _vulkan
    try:
        ram = _ram()
        memory = _gpu_memory()
        _vulkan = _vulkan_memory()
        _result = (memory or _unified_gpu_memory(ram) or max(0, _vulkan), ram)
    except Exception:                       # whatever goes wrong, an answer ("unknown") must exist, or the UI thread would be asked to probe
        _result = (0, 0)


def start():
    """Begin working out this computer's memory in the background (asking the GPU can take seconds). Safe to call again."""
    global _thread
    if _result is None and (_thread is None or not _thread.is_alive()):
        _thread = threading.Thread(target=_probe, name="memory-probe", daemon=True); _thread.start()


def ready() -> bool:
    return _result is not None


def memory() -> tuple[int, int]:
    """(GPU memory in bytes, system RAM in bytes); 0 when it cannot be determined.

    GPU memory is the total of all NVIDIA cards (llama.cpp spreads a model across them), or on Apple silicon the part of
    the shared memory the GPU may use.

    Never waits for a probe that ``start`` has begun: until it finishes this is (0, 0), which reads as "unknown".
    Without ``start`` the first call does the work itself.
    """
    if _result is None and _thread is not None and _thread.is_alive(): return 0, 0
    if _result is None: _probe()
    return _result


_WINDOWS = sys.platform == "win32"


class _MemoryStatus(ctypes.Structure):                 # MEMORYSTATUSEX, for GlobalMemoryStatusEx
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total_physical", ctypes.c_ulonglong),
                ("free_physical", ctypes.c_ulonglong), ("total_page_file", ctypes.c_ulonglong), ("free_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong), ("free_virtual", ctypes.c_ulonglong), ("free_extended", ctypes.c_ulonglong)]


def _ram() -> int:
    if _WINDOWS:                                       # Windows has no os.sysconf
        try:
            status = _MemoryStatus(); status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)): return int(status.total_physical)
        except (AttributeError, OSError): pass
        return 0
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 0


def _version(value):
    try: return tuple(int(part) for part in value.strip().split("."))
    except ValueError: return ()


def _nvidia_cards(text):
    for row in csv.reader(text.splitlines(), skipinitialspace=True):
        if len(row) not in (3, 4): continue
        name, driver, *cap, memory = row
        if not _version(driver): continue
        yield Nvidia(name, _version(driver), _version(cap[0]) if cap else (),
                     int(memory) << 20 if memory.isdecimal() else 0)


def _gpu_memory() -> int:
    global _cards
    _cards = ()
    tool = shutil.which("nvidia-smi")
    if not tool: return 0
    # Older drivers do not recognize the compute_cap column.
    for columns in ("name,driver_version,compute_cap,memory.total", "name,driver_version,memory.total"):
        try:
            out = subprocess.run([tool, "--query-gpu=" + columns, "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=4,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if out.returncode: continue
            _cards = tuple(_nvidia_cards(out.stdout))
            return sum(card.memory for card in _cards)
        except (OSError, subprocess.SubprocessError, ValueError, csv.Error):
            break
    return 0


def _vulkan_memory():
    if sys.platform not in ("linux", "win32"): return -1
    from .runtime import FROZEN, supervisor_program
    args = [supervisor_program()] if FROZEN else [sys.executable, "-m", "gui"]
    try:
        # A packaged Windows app has no stdout. Use the same file channel as
        # --diagnostics, in a separate temporary directory for each launch.
        with tempfile.TemporaryDirectory(prefix="trance-gpu-") as temp:
            output = Path(temp) / "vram"
            result = subprocess.run([*args, "--vulkan-probe"], capture_output=True, timeout=5,
                                    env=dict(os.environ, TRANCE_OUTPUT_FILE=str(output)),
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if not result.returncode: return int(output.read_text().strip())
    except (ValueError, OSError, subprocess.SubprocessError):
        pass
    return -1


def _unified_gpu_memory(ram: int) -> int:
    """Apple silicon shares one memory between the CPU and GPU. macOS lets the GPU use roughly two thirds of it (three
    quarters on bigger machines), so that is what a model has to fit in to run on the GPU. An estimate, like the rest."""
    if sys.platform != "darwin" or platform.machine() != "arm64" or not ram: return 0
    return int(ram * (0.66 if ram <= 36 << 30 else 0.75))


def fit(size_bytes: int, gpu: int | None = None, ram: int | None = None) -> tuple[str, str]:
    """("gpu" | "ram" | "no" | "", a short phrase) for a model of this size. Empty when memory is unknown."""
    if gpu is None or ram is None:
        gpu, ram = memory()
    need = size_bytes * OVERHEAD
    if gpu and need <= gpu: return "gpu", "Fits in GPU memory"
    if ram and need <= ram * 0.85: return "ram", "Fits in RAM (slower)"
    if gpu or ram: return "no", "Too large for this computer"
    return "", ""
