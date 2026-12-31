"""Detached run management and JSON-lines progress tracking."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
import uuid

from . import storage
from .storage import atomic_json, read_json, validate_config
from .runtime import FROZEN,BUNDLE,supervisor_program,supervisor_arguments


def _windows_alive(pid):
    """Wait for zero milliseconds on a process handle. Never send a console event."""
    import ctypes
    from ctypes import wintypes
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.OpenProcess.argtypes = wintypes.DWORD, wintypes.BOOL, wintypes.DWORD
    api.OpenProcess.restype = wintypes.HANDLE
    api.WaitForSingleObject.argtypes = wintypes.HANDLE, wintypes.DWORD
    api.WaitForSingleObject.restype = wintypes.DWORD
    api.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = api.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if not handle:
        return ctypes.get_last_error() == 5  # access denied, assume still active
    try:
        return api.WaitForSingleObject(handle, 0) == 258  # WAIT_TIMEOUT
    finally:
        api.CloseHandle(handle)


def run_alive(status: dict) -> bool:
    if not isinstance(status, dict) or status.get("status") not in ("running", "starting"):
        return False
    pid = status.get("runner_pid")
    if not pid:
        started = status.get("started_at")
        now = time.time()
        return status.get("status") == "starting" and type(started) in (float, int) and now - 15 < started <= now
    if type(pid) is not int or not 0 < pid <= 0x7fffffff:
        return False
    if sys.platform == "win32":
        return _windows_alive(pid)
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError, OSError):
        return False
    if sys.platform.startswith("linux"):
        try:
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
            # Avoid treating a reused PID as this training supervisor.
            directory = status.get("run_dir")
            return (isinstance(directory, str) and bool(directory) and
                    (b"gui.training_worker" in cmdline or b"--training-worker" in cmdline)
                    and os.fsencode(directory) in cmdline.split(b"\0"))
        except (OSError, UnicodeError):
            return False
    return True


def latest_run() -> Path | None:
    runs = storage.TRAINING / "runs"
    candidates = sorted(runs.glob("*/status.json"), key=lambda p: p.parent.name, reverse=True)
    latest = None
    for path in candidates:
        try:
            status = read_json(path)
            if not isinstance(status, dict): continue
            if latest is None: latest = path.parent
            if run_alive(status): return path.parent
        except (ValueError, OSError, RecursionError):
            continue
    return latest


def recent_runs(limit: int = 12) -> list[dict]:
    """Newest-first run summaries for the sidebar; unreadable runs are skipped."""
    found = []
    paths = sorted((storage.TRAINING / "runs").glob("*/status.json"), key=lambda p: p.parent.name, reverse=True)
    for path in paths:
        if len(found) >= limit: break
        try:
            status = read_json(path, {}); config = read_json(path.parent / "config.json", {})
            if not isinstance(status, dict) or not isinstance(config, dict): continue
        except (ValueError, OSError, RecursionError):
            continue
        recorded = status.get("status")
        if run_alive(status): state = "running"
        elif recorded in ("complete", "stopped", "failed"): state = recorded
        elif recorded in ("running", "starting"): state = "failed"  # supervisor vanished
        else: state = "unknown"
        found.append({"dir": path.parent, "model": str(config.get("output_model", "")), "state": state})
    return found


def launch_training(config: dict) -> Path:
    validate_config(config)
    active = latest_run()
    if active and run_alive(read_json(active / "status.json", {})):
        raise ValueError("A training run is already active")
    directory = storage.TRAINING / "runs" / (time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8])
    directory.mkdir(parents=True)
    (storage.ROOT / config["output_model"]).parent.mkdir(parents=True, exist_ok=True)
    atomic_json(directory / "config.json", config)
    # The snapshot is passed to the engine; later edits to the original config
    # cannot change a running job. Initial status also makes early Stop reliable.
    atomic_json(directory / "status.json", {"status": "starting", "started_at": time.time(), "run_dir": str(directory)})
    # Qt performs a true detached launch, with no owned child handle that
    # would be destroyed (or leave a Popen ResourceWarning) on GUI shutdown.
    from PySide6.QtCore import QProcess, QIODevice,QProcessEnvironment
    worker=QProcess()
    worker.setProgram(supervisor_program())
    worker.setArguments(supervisor_arguments(directory))
    environment=QProcessEnvironment.systemEnvironment()
    environment.insert("TRANCE_PROJECT_DIR", str(storage.ROOT))
    if FROZEN:
        environment.insert("PYINSTALLER_RESET_ENVIRONMENT","1")
    else:
        previous=environment.value("PYTHONPATH","")
        environment.insert("PYTHONPATH",str(BUNDLE)+(os.pathsep+previous if previous else ""))
    worker.setProcessEnvironment(environment)
    worker.setWorkingDirectory(str(storage.ROOT))
    worker.setStandardInputFile(QProcess.nullDevice())
    worker.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
    worker.setStandardOutputFile(str(directory/"supervisor.log"),QIODevice.OpenModeFlag.Append)
    result=worker.startDetached()
    started=result[0] if isinstance(result,tuple) else bool(result)
    if not started:
        atomic_json(directory/"status.json",{"status":"failed","error":"Cannot launch training supervisor","run_dir":str(directory)})
        raise OSError("Cannot launch the training supervisor")
    return directory


def stop_training(directory: Path):
    status = read_json(directory / "status.json", {})
    if not run_alive(status):
        raise ValueError("This training run is no longer active")
    (directory / "stop.request").touch()


class EventTail:
    MAX_LINE = 1 << 20

    def __init__(self, directory: Path):
        self.directory = directory
        self.offset = 0
        self.buffer = b""
        self.discarding = False
        self.identity = None
        self.more = False

    def read(self, max_bytes=None) -> list[dict]:
        self.more = False
        path = self.directory / "events.jsonl"
        if not path.exists():
            return []
        with path.open("rb") as f:
            stat = os.fstat(f.fileno())
            identity = stat.st_dev, stat.st_ino
            if identity != self.identity or stat.st_size < self.offset:
                self.offset, self.buffer, self.discarding = 0, b"", False
                self.identity = identity
            f.seek(self.offset)
            chunk = f.read(max_bytes)
            self.more = max_bytes is not None and len(chunk) == max_bytes
            self.buffer += chunk
            self.offset = f.tell()
        events = []
        lines = self.buffer.split(b"\n")
        self.buffer = lines.pop()
        for line in lines:
            if self.discarding:
                self.discarding = False
                continue
            try:
                if len(line) > self.MAX_LINE: raise ValueError("Oversized event")
                event=json.loads(line)
                if not isinstance(event,dict): raise ValueError("Expected event object")
                events.append(event)
            except (ValueError, RecursionError):
                events.append({"event": "log", "message": "Unreadable training event"})
        if len(self.buffer) > self.MAX_LINE:
            if not self.discarding:
                events.append({"event": "log", "message": "Oversized training event"})
            self.discarding = True
        if self.discarding: self.buffer = b""
        return events
