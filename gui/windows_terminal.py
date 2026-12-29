"""Windows PowerShell runner with a kill-on-close job for each approved command."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
import ctypes as c
from ctypes import wintypes as w
import msvcrt
import os
from pathlib import Path
import subprocess
import time


kernel = c.WinDLL("kernel32", use_last_error=True)
advapi = c.WinDLL("advapi32", use_last_error=True)
HANDLE, DWORD, PTR, SIZE = w.HANDLE, w.DWORD, c.c_void_p, c.c_size_t
LPDWORD = c.POINTER(DWORD)


def _api(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = result, args
    return fn


def _check(ok):
    if not ok: raise c.WinError(c.get_last_error())
    return ok


class Startup(c.Structure):
    _fields_ = [("cb", DWORD), ("reserved", w.LPWSTR), ("desktop", w.LPWSTR), ("title", w.LPWSTR),
                ("position_size_chars_fill", DWORD * 7), ("flags", DWORD), ("show", w.WORD),
                ("reserved_size", w.WORD), ("reserved_data", PTR), ("stdin", HANDLE), ("stdout", HANDLE),
                ("stderr", HANDLE), ("attributes", PTR)]


class ProcessInfo(c.Structure):
    _fields_ = [("process", HANDLE), ("thread", HANDLE), ("pid", DWORD), ("tid", DWORD)]


class JobLimits(c.Structure):
    _fields_ = [("process_time", c.c_int64), ("job_time", c.c_int64), ("flags", DWORD),
                ("min_ws", SIZE), ("max_ws", SIZE), ("active", DWORD), ("affinity", SIZE),
                ("priority", DWORD), ("scheduling", DWORD)]


class ExtendedLimits(c.Structure):
    _fields_ = [("limits", JobLimits), ("io", c.c_uint64 * 6), ("process_memory", SIZE),
                ("job_memory", SIZE), ("peak_process", SIZE), ("peak_job", SIZE)]


_close = _api(kernel, "CloseHandle", w.BOOL, HANDLE)
_open_token = _api(advapi, "OpenProcessToken", w.BOOL, HANDLE, DWORD, PTR)
_token_info = _api(advapi, "GetTokenInformation", w.BOOL, HANDLE, DWORD, PTR, DWORD, LPDWORD)
_create_job = _api(kernel, "CreateJobObjectW", HANDLE, PTR, w.LPCWSTR)
_set_job = _api(kernel, "SetInformationJobObject", w.BOOL, HANDLE, DWORD, PTR, DWORD)
_init_attrs = _api(kernel, "InitializeProcThreadAttributeList", w.BOOL, PTR, DWORD, DWORD, PTR)
_add_attr = _api(kernel, "UpdateProcThreadAttribute", w.BOOL, PTR, DWORD, SIZE, PTR, SIZE, PTR, PTR)
_delete_attrs = _api(kernel, "DeleteProcThreadAttributeList", None, PTR)
_create = _api(kernel, "CreateProcessW", w.BOOL, w.LPCWSTR, w.LPWSTR, PTR, PTR, w.BOOL, DWORD, PTR, w.LPCWSTR, PTR, PTR)
_resume = _api(kernel, "ResumeThread", DWORD, HANDLE)
_exit_code = _api(kernel, "GetExitCodeProcess", w.BOOL, HANDLE, LPDWORD)
_wait = _api(kernel, "WaitForSingleObject", DWORD, HANDLE, DWORD)
_peek = _api(kernel, "PeekNamedPipe", w.BOOL, HANDLE, PTR, DWORD, PTR, LPDWORD, PTR)


def _system():
    buffer = c.create_unicode_buffer(32768)
    get_system = _api(kernel, "GetSystemDirectoryW", w.UINT, w.LPWSTR, w.UINT)
    _check(get_system(buffer, len(buffer)))
    return Path(buffer.value)


def _token_flag(process, kind):
    token, value, size = HANDLE(), DWORD(), DWORD()
    _check(_open_token(process, 8, c.byref(token)))  # TOKEN_QUERY
    try:
        _check(_token_info(token, kind, c.byref(value), c.sizeof(value), c.byref(size)))
        return bool(value.value)
    finally:
        _close(token)


def unavailable():
    try:
        if _token_flag(-1, 20): return "Restart TranceLLM without administrator privileges to run commands."
        if not (_system() / "WindowsPowerShell/v1.0/powershell.exe").is_file():
            return "Windows PowerShell is unavailable."
    except OSError:
        return "Unable to verify Windows terminal permissions."
    return ""


def _attributes(stack, items):
    size = SIZE()
    _init_attrs(None, len(items), 0, c.byref(size))
    buf = c.create_string_buffer(size.value)
    _check(_init_attrs(buf, len(items), 0, c.byref(size)))
    stack.callback(_delete_attrs, buf)
    for key, value in items:
        _check(_add_attr(buf, 0, key, c.byref(value), c.sizeof(value), None, None))
    return c.addressof(buf)


def _job(stack):
    job = _check(_create_job(None, None))
    stack.callback(_close, job)
    limits = ExtendedLimits()
    limits.limits.flags = 0x2000 | 0x8  # KILL_ON_JOB_CLOSE and ACTIVE_PROCESS
    limits.limits.active = 64
    _check(_set_job(job, 9, c.byref(limits), c.sizeof(limits)))
    return job


def _launch(stack, request, folder, env, job, write_fd):
    system = _system()
    env.update(SYSTEMROOT=str(system.parent), WINDIR=str(system.parent), COMSPEC=str(system / "cmd.exe"),
               NoDefaultCurrentDirectoryInExePath="1")
    exe = system / "WindowsPowerShell/v1.0/powershell.exe"
    script = "[Console]::OutputEncoding = [Text.UTF8Encoding]::new(); " + request.command
    line = subprocess.list2cmdline([str(exe), "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", script])
    environment = c.create_unicode_buffer("".join(f"{k}={env[k]}\0" for k in sorted(env, key=str.upper)) + "\0")
    info = ProcessInfo()
    with ExitStack() as launch:
        stdin = launch.enter_context(open(os.devnull, "rb"))
        handles = (HANDLE * 2)(msvcrt.get_osfhandle(stdin.fileno()), msvcrt.get_osfhandle(write_fd))
        for handle in handles: os.set_handle_inheritable(handle, True)
        attrs = [(0x20002, handles), (0x2000D, HANDLE(job))]  # HANDLE_LIST and JOB_LIST
        startup = Startup(cb=c.sizeof(Startup), flags=0x100, stdin=handles[0], stdout=handles[1],
                          stderr=handles[1], attributes=_attributes(launch, attrs))
        flags = subprocess.CREATE_NO_WINDOW | 0x80000 | 0x400 | 0x4  # extended startup, Unicode, suspended
        _check(_create(str(exe), c.create_unicode_buffer(line), None, None, True, flags,
                       environment, str(folder), c.byref(startup), c.byref(info)))
        stack.callback(_close, info.process)
        launch.callback(_close, info.thread)
        _check(_resume(info.thread) != 0xffffffff)
    return info.process


@contextmanager
def process(request, folder, env):
    """Setting JOB_LIST at creation prevents an untracked child, including on failure."""
    with ExitStack() as stack:
        job = _job(stack)
        read_fd, write_fd = os.pipe()
        stack.callback(os.close, read_fd)
        try:
            handle = _launch(stack, request, folder, env, job, write_fd)
        finally:
            os.close(write_fd)
        reader = msvcrt.get_osfhandle(read_fd)

        def poll():
            status = _wait(handle, 0)
            if status == 258: return None
            _check(status == 0)
            code = DWORD()
            _check(_exit_code(handle, c.byref(code)))
            return code.value

        def read():
            count = DWORD()
            if not _peek(reader, None, 0, None, c.byref(count), None):
                if c.get_last_error() == 109: return b""
                raise c.WinError(c.get_last_error())
            if count.value: return os.read(read_fd, min(8192, count.value))
            if poll() is not None: return b""
            time.sleep(.025)
            return None

        try:
            yield read, poll, "utf-8"
        finally:
            _api(kernel, "TerminateJobObject", w.BOOL, HANDLE, w.UINT)(job, 1)
            _wait(handle, 1000)
