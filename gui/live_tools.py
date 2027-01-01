"""Transient tool previews. Parsed values here never enter the execution path."""
from __future__ import annotations

import io
import json
import re
from time import monotonic

from .tool_session import MAX_ARGUMENT_CHARS

TAIL = 4000
_SPECIAL = re.compile(r'["\\]')


class PartialArguments:
    """Follow the JSON structure as it arrives. Keep only the tail of long fields.

    A quoted value can span many chunks. Resume at the last escape, without
    parsing all the preceding source on every redraw. Broken input can always
    be inspected in Raw. Only the backend's finished message can run a tool.
    """
    def __init__(self):
        self.fields = {}
        self.last = ""
        self._stack = []
        self._key = None
        self._string = self._scalar = False
        self._token = self._carry = ""
        self._items = 0
        self.failed = False

    def _put(self, value):
        self._items += 1
        if self._items > 256: raise ValueError
        parent = self._stack[-1]
        if isinstance(parent, list):
            parent.append(value)
        elif self._key is not None:
            parent[self._key] = value
            self._key = None
        else:
            raise ValueError

    def _publish(self, final):
        parent = self._stack[-1]
        if isinstance(parent, dict) and self._key is None:
            if final: self._key = self._token
            return
        self.last = self._token
        if final:
            self._put(self._token)
        elif isinstance(parent, dict):
            parent[self._key] = self._token

    def read(self):
        """Include a choice currently being written inside an array."""
        if self.failed: return {}
        if self._string and self._stack and isinstance(self._stack[-1], list):
            for key in ("options", "files"):
                if self._stack[-1] is self.fields.get(key):
                    return {**self.fields, key: [*self._stack[-1], self._token]}
        return self.fields

    def feed(self, text):
        if self.failed: return
        try:
            self._feed(self._carry + text)
            if self._string or self._scalar: self._publish(False)
        except (ValueError, IndexError):
            self.failed = True

    def _feed(self, text):
        self._carry = ""
        pos = 0
        while pos < len(text):
            if self._string:
                match = _SPECIAL.search(text, pos)
                end = match.start() if match else len(text)
                self._token = (self._token + text[pos:end])[-TAIL:]
                if not match: return
                if text[end] == '"':
                    self._string = False
                    self._publish(True)
                    pos = end + 1
                    continue
                pos = end + (6 if text[end+1:end+2] == "u" else 2)
                if pos > len(text):
                    self._carry = text[end:]
                    return
                escaped = json.loads('"' + text[end:pos] + '"')
                if len(escaped) == 1 and 0xD800 <= ord(escaped) <= 0xDBFF:
                    # A surrogate pair can be split even between its two escapes.
                    if pos + 6 > len(text):
                        self._carry = text[end:]
                        return
                    if text[pos:pos+2] != "\\u": raise ValueError
                    pos += 6
                    escaped = json.loads('"' + text[end:pos] + '"')
                if len(escaped) != 1 or 0xD800 <= ord(escaped) <= 0xDFFF: raise ValueError
                self._token = (self._token + escaped)[-TAIL:]
                continue
            ch = text[pos]
            pos += 1
            if self._scalar and (ch in ",]}" or ch.isspace()):
                self._publish(True)
                self._scalar = False
            if ch.isspace() or ch in ",:": continue
            if ch == '"':
                self._string = True
                self._token = ""
            elif ch in "{[":
                if len(self._stack) >= 12: raise ValueError
                if not self._stack:
                    if ch != "{": raise ValueError
                    self._stack.append(self.fields)
                else:
                    child = {} if ch == "{" else []
                    self._put(child)
                    self._stack.append(child)
            elif ch in "}]":
                self._stack.pop()
                self._key = None
            else:
                if not self._scalar: self._token = ""
                self._scalar = True
                if len(self._token) >= 80: raise ValueError
                self._token += ch


class LiveCall:
    def __init__(self, record, *, terminal=False):
        self.record = record
        self.started = monotonic()
        self.terminal = terminal
        self.field = "result" if terminal else "arguments"
        self.arguments = PartialArguments()
        self.buffer = io.StringIO()
        self.tail = ""

    def append(self, text):
        text = text[:MAX_ARGUMENT_CHARS - self.buffer.tell()]
        self.buffer.write(text)
        self.tail = (self.tail + text)[-TAIL:]
        if not self.terminal: self.arguments.feed(text)

    def header(self):
        elapsed = monotonic() - self.started
        name = self.record.get("name") or "tool call"
        path = self.arguments.read().get("path", "")
        if self.terminal:
            label = self.record["label"]
        else:
            label = {"create_file": "Writing file", "create_document": "Writing document",
                     "edit_file": "Preparing file edit", "ask_user": "Writing question",
                     "terminal_command": "Writing command", "search": "Preparing search",
                     "consult_model": "Writing consultation prompt", "calculate": "Writing calculation",
                     "schedule_task": "Preparing scheduled task", "convert_units": "Preparing unit conversion",
                     "present_files": "Presenting files", "read_file": "Preparing file read", "rename_file": "Preparing file rename",
                     "create_folder": "Preparing folder", "list_files": "Preparing file listing",
                     "send_message": "Writing message", "rename_chat": "Writing chat title",
                     "create_chat": "Writing new chat prompt"}.get(name, "Preparing · " + name.replace("_", " "))
        if isinstance(path, str) and path: label += " · " + path[:90]
        return f"{label} · {int(elapsed)}s", "◐◓◑◒"[int(elapsed * 4) % 4]

    def recent(self):
        if self.terminal: return self.tail or "Waiting for output…"
        return self.arguments.last if self.arguments.last and not self.arguments.failed else self.tail
