"""Validate model requests and keep clocks in memory for one TranceLLM session."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time as clock_time, timedelta
from itertools import count
import math
import time

from .activity import elapsed_text
from .utilities import ToolError

TOOLS = {
    "set_timer": ("Timer", "Count down and alert you when time is up"),
    "set_alarm": ("Alarm", "Alert you at a specific local time or date"),
    "stopwatch": ("Stopwatch", "Measure elapsed time, pause, resume or reset"),
    "schedule_follow_up": ("Scheduled follow-up", "Ask before scheduling a new reply in this chat"),
    "manage_timers": ("Manage timers", "List, adjust or cancel this chat’s clocks"),
}
MAX_CLOCKS = 32


def _seconds(args, *, signed=False):
    n = args.get("seconds")
    if type(n) is not int or not 1 <= abs(n) <= 366 * 86400 or (not signed and n < 0):
        raise ToolError("Provide whole seconds between 1 and 31,622,400 (up to a year).")
    return n


def _alarm(value, now):
    if not isinstance(value, str): raise ToolError("Give a local time HH:MM or an ISO date and time.")
    try:
        if ":" not in value: raise ValueError
        if len(value) >= 16 and value[4] == "-":
            target = datetime.fromisoformat(value)
        else:
            target = datetime.combine(datetime.fromtimestamp(now).date(), clock_time.fromisoformat(value))
            if target.timestamp() <= now: target += timedelta(days=1)
        stamp = target.timestamp()
        if datetime.fromtimestamp(stamp, target.tzinfo) != target:
            raise ValueError
    except (ValueError, OSError, OverflowError):
        raise ToolError("Give a local time HH:MM or an ISO date and time.") from None
    if stamp <= now: raise ToolError("That date and time has already passed.")
    return stamp


def _text(args, key, limit):
    value = args.get(key, "")
    if not isinstance(value, str) or len(value) > limit: raise ToolError(f"Use at most {limit} characters for {key}.")
    value = " ".join(value.split())
    if value and not value.isprintable(): raise ToolError("Use printable text.")
    return value


@dataclass(frozen=True)
class Request:
    tool: str
    action: str
    label: str = ""
    seconds: int = 0
    at: float = 0
    identifier: int = 0
    prompt: str = ""

    def when(self):
        if self.at: return datetime.fromtimestamp(self.at).strftime("on %Y-%m-%d at %H:%M:%S")
        return "in " + elapsed_text(self.seconds)


def request(tool, args):
    label = _text(args, "label", 100) or TOOLS[tool][0]
    if tool in ("manage_timers", "stopwatch"):
        action = args.get("action")
        valid = ("start", "read", "pause", "resume", "reset", "stop") if tool == "stopwatch" else ("list", "cancel", "adjust")
        if action not in valid: raise ToolError("Choose an action from " + ", ".join(valid))
        if action in ("start", "list"): return Request(tool, action, label)
        identifier = args.get("id")
        if type(identifier) is not int or identifier < 1: raise ToolError("Provide the clock’s numeric id.")
        return Request(tool, action, label, _seconds(args, signed=True) if action == "adjust" else 0, identifier=identifier)
    prompt = ""
    if tool == "schedule_follow_up":
        prompt = _text(args, "prompt", 500)
        if not prompt: raise ToolError("Specify the follow-up prompt.")
        if ("at" in args) == ("seconds" in args): raise ToolError("Provide either seconds or at.")
    if tool == "set_alarm" or (tool == "schedule_follow_up" and "at" in args):
        return Request(tool, "start", label, at=_alarm(args.get("at"), time.time()), prompt=prompt)
    return Request(tool, "start", label, seconds=_seconds(args), prompt=prompt)


def duration(seconds):
    minutes, seconds = divmod(max(0, math.ceil(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


@dataclass
class Clock:
    id: int
    chat_id: str
    title: str
    request: Request
    deadline: float
    started: float | None
    elapsed: float = 0
    model: str = ""
    tools: frozenset = frozenset()
    notice: str = ""

    @property
    def stopwatch(self):
        return self.request.tool == "stopwatch"

    def seconds(self):
        if self.stopwatch:
            return self.elapsed + (time.monotonic() - self.started if self.started is not None else 0)
        return self.deadline - time.time()

    def status(self):
        if self.notice: return self.notice
        if self.stopwatch:
            return duration(int(self.seconds())) + (" paused" if self.started is None else " elapsed")
        return duration(self.seconds()) + " remaining · " + datetime.fromtimestamp(self.deadline).strftime("%b %d, %H:%M:%S")

    def describe(self):
        return f"#{self.id} {self.request.label} · {self.status()}"


class Clocks:
    def __init__(self):
        self.items = {}
        self._ids = count(1)

    def apply(self, req, chat, model="", tools=()):
        owned = {i: c for i, c in self.items.items() if c.chat_id == chat["id"]}
        if req.action == "list":
            return "Listed clocks", "\n".join(c.describe() for c in owned.values()) or "No clocks in this chat."
        if req.action == "start":
            if len(self.items) >= MAX_CLOCKS: raise ToolError("Dismiss or cancel a clock before adding another.")
            if req.at and req.at <= time.time(): raise ToolError("That time passed before the schedule was approved.")
            item = Clock(next(self._ids), chat["id"], chat.get("title", ""), req,
                         req.at or time.time() + req.seconds, time.monotonic(), model=model, tools=frozenset(tools))
            self.items[item.id] = item
            return f"Started {req.label}", item.describe() + ". Closing TranceLLM cancels this clock."
        item = owned.get(req.identifier)
        if not item or (req.tool == "stopwatch" and not item.stopwatch):
            raise ToolError("No matching clock in this chat.")
        if req.action in ("cancel", "stop"):
            del self.items[item.id]
            return f"Stopped {item.request.label}", "Stopped " + item.describe()
        if req.action == "adjust":
            if item.stopwatch or item.notice or item.request.prompt:
                raise ToolError("Only active timers or alarms can be adjusted.")
            if item.seconds() + req.seconds <= 0: raise ToolError("The adjusted time must be in the future.")
            item.deadline += req.seconds
        elif req.action == "pause":
            item.elapsed, item.started = item.seconds(), None
        elif req.action == "resume" and item.started is None:
            item.started = time.monotonic()
        elif req.action == "reset":
            item.elapsed = 0
            if item.started is not None: item.started = time.monotonic()
        result = item.describe()
        if item.stopwatch: result += f" ({item.seconds():.2f} seconds)"
        return item.describe(), result
