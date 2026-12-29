"""Review aids for local shell commands. These checks cannot constrain what a program does."""
from __future__ import annotations

from dataclasses import dataclass
import re
import shlex
import sys

from .workspace import WorkspaceError


@dataclass(frozen=True)
class Protection:
    title: str
    detail: str
    warning: str


PROTECTIONS = {
    "destructive": Protection("Block destructive commands", "Check for file deletion, disk formatting and destructive Git operations.",
                              "May permanently delete files or discard changes."),
    "elevation": Protection("Block privilege escalation", "Check for requests to run as another user or administrator.",
                            "Requests elevated permissions or another user account."),
    "system": Protection("Block system modifications", "Check for changes to permissions, services, the registry and power settings.",
                         "May change system settings, services or permissions."),
    "chaining": Protection("Block command chaining", "Keep commands separate. A single pipeline is allowed.",
                           "Can run multiple commands in one approval."),
    "redirection": Protection("Block redirection", "Check for shell operators that redirect input or output.",
                              "Redirects input or output and may overwrite files."),
    "inline": Protection("Block inline scripts", "Require named scripts instead of inline code, substitutions or piped code.",
                         "Can execute embedded code or interpret input as code."),
    "shells": Protection("Block nested shells", "Check for additional shells and command launchers.",
                         "Starts another shell or command launcher."),
    "network": Protection("Block network commands", "Check for common download, upload and remote access commands.",
                          "May send or receive data over the network."),
    "packages": Protection("Block package installation", "Check for install and update commands from common package managers.",
                           "May install software or run package scripts."),
    "environment": Protection("Filter environment variables", "Pass a limited set of variables to reduce exposure of tokens and secrets.",
                              "Environment filtering is off. Programs may receive credentials."),
}

_PROGRAMS = {
    "destructive": "rm rmdir unlink shred del erase rd remove-item ri clear-content clear-item truncate format diskpart mkfs dd wipefs",
    "elevation": "sudo su doas pkexec runas gsudo",
    "system": ("set-executionpolicy new-service set-service remove-service start-service stop-service restart-service sc "
               "shutdown reboot poweroff halt systemctl service reg regedit takeown icacls chmod chown chgrp schtasks crontab at "
               "set-acl regsvr32 rundll32"),
    "shells": ("bash sh zsh dash fish ksh cmd powershell pwsh eval exec source env xargs command builtin "
               "wscript cscript mshta nohup setsid start-process start-job start saps invoke-expression iex invoke-command"),
    "network": ("curl wget wget2 ssh scp sftp ftp telnet ping nc ncat netcat rsync aria2c invoke-webrequest iwr "
                "invoke-restmethod irm start-bitstransfer test-netconnection"),
}
_BY_NAME = {name: key for key, names in _PROGRAMS.items() for name in names.split()}
_INSTALL = set("install i add update upgrade ci reinstall sync restore link".split())
_MANAGERS = set("pip pipx npm yarn pnpm bun uv poetry conda pipenv apt apt-get dnf yum snap brew winget choco scoop dotnet cargo gem rustup".split())
_INTERPRETER = re.compile(r"py|python[0-9.]*|node(?:js)?|perl|ruby|php|lua|deno|bun")
_SCRIPT = (".py", ".pyw", ".js", ".mjs", ".cjs", ".ts", ".rb", ".pl", ".php", ".lua", ".ps1", ".sh", ".bash", ".cmd", ".bat")


@dataclass(frozen=True)
class Review:
    risks: tuple[str, ...]
    scripts: tuple[str, ...]


def _installs_packages(name, flags, interpreter):
    if name in ("install-module", "install-package", "install-script", "npx", "dpkg", "rpm"): return True
    if name in ("yarn", "pnpm") and not flags: return True
    if name == "pacman" and any(f.startswith("-s") for f in flags): return True
    if not flags & _INSTALL: return False
    if interpreter and {"-m", "pip"} <= flags: return True
    return name in _MANAGERS or bool(re.fullmatch(r"pip[0-9.]+", name))


def _program(words, piped, risks, scripts):
    # Inspect the program after a recognized wrapper too. Relaxing one protection
    # should not silently relax another one.
    for index, program in enumerate(words):
        if program.startswith("-"): continue
        if "=" in program:
            risks.add("inline")
            continue
        name = re.split(r"[/\\]", program)[-1].lower().removesuffix(".exe")
        if category := _BY_NAME.get(name): risks.add(category)
        if name not in ("sudo", "doas", "pkexec", "env", "command", "builtin", "nohup", "setsid", "xargs"): break
    else:
        return
    args = words[index+1:]
    flags = {arg.casefold() for arg in args}
    if name.startswith("mkfs.") or "-delete" in flags: risks.add("destructive")
    if name == "git":
        if "clean" in flags or {"reset", "--hard"} <= flags: risks.add("destructive")
        if flags & {"clone", "push", "pull", "fetch", "ls-remote"}: risks.add("network")
    if "-verb" in flags or "runas" in flags: risks.add("elevation")
    if flags & {"-exec", "-execdir", "-ok", "-okdir"} or name.endswith((".cmd", ".bat", ".ps1")):
        risks.add("shells")
    if name in ("iex", "invoke-expression", "eval") or flags & {"-enc", "-encodedcommand", "-encodedarguments"}:
        risks.add("inline")
    interpreter = _INTERPRETER.fullmatch(name)
    if interpreter and (piped or not args or "-" in flags or any(x.startswith(("-c", "-e", "--eval")) for x in flags)):
        risks.add("inline")
    if name in ("bash", "sh", "zsh", "cmd", "powershell", "pwsh") and flags & {"-c", "/c", "-command"}:
        risks.add("inline")
    if _installs_packages(name, flags, interpreter): risks.add("packages")

    # Only suggest the executed script, never arbitrary filenames passed as data.
    path = None
    if program.lower().endswith(_SCRIPT):
        path = program
    elif (interpreter or name in ("sh", "bash", "zsh", "powershell", "pwsh", "source", "cmd")) and "-m" not in flags:
        path = next((arg for arg in args if not arg.startswith("-") and arg.lower().endswith(_SCRIPT)), None)
    if path and path not in scripts: scripts.append(path)


def inspect_command(command: str) -> Review:
    if not isinstance(command, str) or not command.strip() or len(command) > 2048:
        raise WorkspaceError("Give a command of 1 to 2,048 characters.")
    if not command.isprintable():
        raise WorkspaceError("Use one line without control or invisible characters.")
    risks, scripts = set(), []
    # shlex is a tokenizer, not a shell parser. Keep checks conservative across shells.
    if any(char in command for char in "$`^%{}()"): risks.add("inline")
    lexer = shlex.shlex(command, posix=sys.platform != "win32", punctuation_chars="|;&<>")
    lexer.whitespace_split = True
    lexer.commenters = ""
    words, piped = [], False
    try:
        for token in lexer:
            if re.fullmatch(r"[|;&<>]+", token):
                if "<" in token or ">" in token:
                    risks.add("redirection")
                    continue
                if token != "|": risks.add("chaining")
                _program(words, piped, risks, scripts)
                words, piped = [], token == "|"
            else:
                words.append(token.strip("'\""))
    except ValueError:
        raise WorkspaceError("Use balanced quotes and simple arguments.") from None
    _program(words, piped, risks, scripts)
    return Review(tuple(key for key in PROTECTIONS if key in risks), tuple(scripts))


def validate(command, options):
    review = inspect_command(command)
    blocked = [PROTECTIONS[key].title for key in review.risks if key in options.protections]
    if blocked: raise WorkspaceError("Blocked by your terminal settings · " + " · ".join(blocked))
    return review
