"""Approved local commands. Safety settings and resource limits are pinned for the turn."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
from time import monotonic

from .workspace import Workspace, WorkspaceError
from .terminal_policy import PROTECTIONS, validate

TIMEOUT = 30
OUTPUT_LIMIT = 16_000
TIME_RANGE = (1, 300)
OUTPUT_RANGE = (1000, 64_000)


def migrate_preferences(preferences):
    """Legacy defaults without an explicit Standard selection only covered isolated commands."""
    mode = preferences.pop("terminal_mode", None)
    defaults = preferences.get("default_tools")
    if isinstance(defaults, list) and "terminal_command" in defaults:
        if mode == "standard" or (mode is None and preferences.get("terminal_confirmed") is True):
            preferences["terminal_confirmed"] = True
        else:
            preferences["default_tools"] = [key for key in defaults if key != "terminal_command"]
            preferences.pop("terminal_confirmed", None)


def _bounded(value, bounds, default):
    return value if type(value) is int and bounds[0] <= value <= bounds[1] else default


@dataclass(frozen=True)
class Options:
    timeout: int = TIMEOUT
    output: int = OUTPUT_LIMIT
    protections: frozenset[str] = frozenset(PROTECTIONS)

    @classmethod
    def load(cls, preferences):
        saved = preferences.get("terminal_protections")
        if not isinstance(saved, dict): saved = {}
        return cls(_bounded(preferences.get("terminal_timeout"), TIME_RANGE, TIMEOUT),
                   _bounded(preferences.get("terminal_output"), OUTPUT_RANGE, OUTPUT_LIMIT),
                   frozenset(key for key in PROTECTIONS if saved.get(key) is not False))

    @property
    def shell(self):
        return "Windows PowerShell" if sys.platform == "win32" else "Bash"

    def description(self):
        checks = ", ".join(PROTECTIONS[key].title.removeprefix("Block ").lower()
                           for key in PROTECTIONS if key in self.protections and key != "environment")
        return (f"Request approval for one {self.shell} command in the real workspace with user permissions. "
                f"Blocked operations include {checks or 'none'}. "
                f"Limit {self.timeout} seconds and {self.output} output characters.")


@dataclass(frozen=True)
class Command:
    command: str
    root: Path
    action: str
    reason: str
    options: Options
    reviewed: tuple[tuple[str, bytes], ...] = ()
    kind = "command"


def unavailable():
    if sys.platform == "win32":
        try:
            from . import windows_terminal
        except (ImportError, AttributeError, OSError):
            return "Windows terminal process controls are unavailable."
        return windows_terminal.unavailable()
    if sys.platform != "linux": return "Terminal commands require Windows or Linux."
    if os.geteuid() == 0: return "Restart TranceLLM without root privileges to run commands."
    if not os.access("/bin/bash", os.X_OK): return "Terminal commands require Bash."
    return ""


def prepare(workspace, command, action, reason, options=None):
    options = options or Options()
    validate(command, options)
    for text, prompt in ((action, "Explain what the command does"), (reason, "Explain why this command is needed")):
        if not isinstance(text, str) or not text.strip() or not text.isprintable() or len(text) > 300:
            raise WorkspaceError(prompt + " in one sentence of at most 300 characters.")
    if problem := unavailable(): raise WorkspaceError(problem)
    return Command(command, workspace.root, action.strip(), reason.strip(), options)


def script_preview(root, scripts):
    """Read only explicitly requested workspace text, using the same link and size checks as file tools."""
    workspace = Workspace.at(root)
    if workspace.root != root: raise WorkspaceError("The workspace changed.")
    workspace.check_root()
    sections, fingerprints = [], []
    remaining = 256 << 10
    for script in scripts:
        path = Path(script)
        if path.is_absolute() and path.is_relative_to(root):
            script = str(path.relative_to(root))
        path, shown = workspace._locate(script)
        if path != root / script or script != script.strip():
            raise WorkspaceError("Use the exact workspace path for this script.")
        if path.lstat().st_size > remaining:
            raise WorkspaceError("The selected scripts exceed the 256 KB preview limit.")
        data = workspace._read_bytes(path, shown, limit=remaining)
        remaining -= len(data)
        sections.append(f"── {shown} ──\n\n" + data.decode("utf-8-sig"))
        fingerprints.append((shown, hashlib.sha256(data).digest()))
    return "\n\n".join(sections), tuple(fingerprints)


def _environment(options):
    from .runtime import external_environment
    env = external_environment()
    if "environment" not in options.protections: return env
    keep = ("HOME", "LANG", "USER", "TMPDIR", "SYSTEMROOT", "WINDIR", "TEMP", "TMP",
            "USERPROFILE", "LOCALAPPDATA", "APPDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "PATHEXT")
    clean = {k: env[k] for k in keep if k in env}
    clean["PATH"] = os.pathsep.join(p for p in env.get("PATH", os.defpath).split(os.pathsep)
                                    if os.path.isabs(p) and not p.startswith(("//", "\\\\")))
    clean["PYTHONSAFEPATH"] = "1"
    return clean


@contextmanager
def _linux_process(request, folder):
    args = ["/bin/bash", "--noprofile", "--norc", "-o", "pipefail", "-c", request.command]
    if os.access("/usr/bin/setpriv", os.X_OK):
        args[:0] = ["/usr/bin/setpriv", "--no-new-privs", "--"]
    cwd, env = folder, _environment(request.options)
    with subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          cwd=cwd, env=env, start_new_session=True) as process:
        try:
            with selectors.DefaultSelector() as poll:
                poll.register(process.stdout, selectors.EVENT_READ)

                def read():
                    if not poll.select(0.05): return None
                    return os.read(process.stdout.fileno(), 8192)

                yield read, process.poll, "utf-8"
        finally:
            # Also reap children left in the group after the shell itself exited.
            try: os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError: pass


def _collect(process, options, cancelled, on_output=None):
    from codecs import getincrementaldecoder
    deadline = monotonic() + options.timeout
    output, remaining = [], options.output
    with process as (read, poll, encoding):
        decode = getincrementaldecoder(encoding)(errors="replace")
        while True:
            if cancelled.is_set(): raise WorkspaceError("Command cancelled.")
            if monotonic() >= deadline: raise WorkspaceError(f"Command stopped after {options.timeout} seconds.")
            chunk = read()
            if chunk is None: continue
            text = decode.decode(chunk, final=not chunk).replace("\x00", "�")
            output.append(text[:remaining])
            if on_output and output[-1]: on_output(output[-1])
            remaining -= len(text)
            if remaining < 0:
                return False, "".join(output) + "\n[Stopped at output limit.]"
            if not chunk:
                while (code := poll()) is None:
                    if cancelled.wait(.03): raise WorkspaceError("Command cancelled.")
                    if monotonic() >= deadline: raise WorkspaceError(f"Command stopped after {options.timeout} seconds.")
                return code == 0, f"Exit code {code}\n{''.join(output)}"


def run(request, workspace, cancelled, *, on_output=None):
    """Only execute the command and policy that were shown for approval."""
    options = request.options
    validate(request.command, options)
    if problem := unavailable(): raise WorkspaceError(problem)
    if workspace.root != request.root: raise WorkspaceError("The workspace changed. Request approval again.")
    workspace.check_root()
    if cancelled.is_set(): raise WorkspaceError("Command cancelled.")
    if not workspace.external: workspace.root.mkdir(parents=True, exist_ok=True)
    workspace.check_root()
    if request.reviewed:
        _, current = script_preview(request.root, [name for name, _ in request.reviewed])
        if request.reviewed != current:
            raise WorkspaceError("A script changed after review. Request approval again.")
    if cancelled.is_set(): raise WorkspaceError("Command cancelled.")
    if sys.platform == "win32":
        from .windows_terminal import process
        runner = process(request, request.root, _environment(options))
    else:
        runner = _linux_process(request, request.root)
    return _collect(runner, options, cancelled, on_output)
