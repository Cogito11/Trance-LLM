"""Validate model requests and compute future local calendar occurrences."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time as clock_time, timedelta
from itertools import count
import math
import time

from .activity import elapsed_text
from .utilities import ToolError

TOOLS = {
    "set_timer": ("Timer", "Show you a reminder after a countdown"),
    "set_alarm": ("Alarm", "Show you a reminder at a local date and time"),
    "stopwatch": ("Stopwatch", "Measure elapsed time until you pause or stop it"),
    "schedule_task": ("Schedule task", "Run an approved prompt once or on a schedule"),
    "manage_timers": ("Manage timers", "List or cancel this chat’s clocks and extend or shorten reminders"),
}
MAX_CLOCKS = 32
REPEATS = ("once", "daily", "weekdays", "weekly", "custom")
DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def weekdays(repeat, names, first):
    if repeat not in REPEATS: raise ToolError("Choose once, daily, weekdays, weekly or custom.")
    if repeat == "once": return ()
    if repeat == "daily": return tuple(range(7))
    if repeat == "weekdays": return tuple(range(5))
    if repeat == "weekly": return (datetime.fromtimestamp(first).weekday(),)
    if not isinstance(names, list) or not names or not all(d in DAYS for d in names):
        raise ToolError("For custom repeats, supply days such as Mon, Wed, Fri.")
    return tuple(i for i, day in enumerate(DAYS) if day in names)


def next_date(first, days, after):
    """Preserve local wall time across daylight savings and skip missed dates in one step."""
    if not days: return None
    start = datetime.fromtimestamp(first)
    day = max(start.date(), datetime.fromtimestamp(after).date())
    for i in range(15):
        candidate = datetime.combine(day + timedelta(days=i), start.time())
        if candidate.weekday() not in days: continue
        stamp = candidate.timestamp()
        if stamp > after and datetime.fromtimestamp(stamp) == candidate: return stamp
    raise ToolError("Cannot resolve the next local date.")



def _seconds(args, *, signed=False):
    n = args.get("seconds")
    if type(n) is not int or not 1 <= abs(n) <= 366 * 86400 or (not signed and n < 0):
        raise ToolError("Provide whole seconds between 1 and 31,622,400 (up to a year).")
    return n


def _alarm(value, now):
    invalid = "Give a local time HH:MM, today or tomorrow HH:MM, or an ISO date and time."
    if not isinstance(value, str): raise ToolError(invalid)
    value = value.strip()
    try:
        if ":" not in value: raise ValueError
        if len(value) >= 16 and value[4] == "-":
            target = datetime.fromisoformat(value)
        else:
            day, _, hour = value.lower().partition(" ")
            explicit = day in ("today", "tomorrow")
            clock = clock_time.fromisoformat(hour.strip() if explicit else value)
            if clock.tzinfo is not None: raise ValueError
            target = datetime.combine(datetime.fromtimestamp(now).date(), clock)
            if day == "tomorrow" or (not explicit and target.timestamp() <= now):
                target += timedelta(days=1)
        stamp = target.timestamp()
        if datetime.fromtimestamp(stamp, target.tzinfo) != target:
            raise ValueError
    except (ValueError, OSError, OverflowError):
        raise ToolError(invalid) from None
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
    repeat: str = "once"
    days: tuple = ()

    def frequency(self):
        return ", ".join(DAYS[i] for i in self.days) if self.repeat == "custom" else self.repeat.capitalize()

    def when(self):
        if self.at: return datetime.fromtimestamp(self.at).astimezone().strftime("%a, %b %d, %Y at %H:%M:%S %Z")
        return elapsed_text(self.seconds) + " after approval"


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
    if tool == "schedule_task":
        prompt = args.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4000:
            raise ToolError("Specify the task prompt, up to 4,000 characters.")
        if ("at" in args) == ("seconds" in args): raise ToolError("Provide either seconds or at.")
        repeat = args.get("repeat", "once")
        if "seconds" in args:
            if repeat != "once": raise ToolError("Repeating tasks require a local start time in at.")
            return Request(tool, "start", label, seconds=_seconds(args), prompt=prompt.strip())
        now = time.time()
        first = _alarm(args.get("at"), now)
        days = weekdays(repeat, args.get("days"), first)
        if days:
            if datetime.fromtimestamp(first).year >= 9999: raise ToolError("Choose an earlier start date.")
            first = next_date(first, days, now)
        return Request(tool, "start", label, at=first, prompt=prompt.strip(), repeat=repeat, days=days)
    if tool == "set_alarm":
        return Request(tool, "start", label, at=_alarm(args.get("at"), time.time()))
    return Request(tool, "start", label, seconds=_seconds(args))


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
    paused: bool = False
    temporary: bool = False
    last_run: str = ""

    @property
    def stopwatch(self):
        return self.request.tool == "stopwatch"

    def seconds(self):
        if self.stopwatch:
            return self.elapsed + (time.monotonic() - self.started if self.started is not None else 0)
        return self.deadline - time.time()

    def status(self):
        if self.notice: return self.notice
        if self.paused: return "Paused"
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
                         req.at or time.time() + req.seconds, time.monotonic(), model=model, tools=frozenset(tools), temporary=bool(chat.get("temporary")))
            self.items[item.id] = item
            if req.prompt:
                title = "Task scheduled"
                action = f"Reply in this chat · {req.frequency()}."
            elif item.stopwatch:
                title = "Stopwatch started"
                action = "Read on request. No automatic alert."
            else:
                title = "Alarm set" if req.tool == "set_alarm" else "Timer set"
                action = "The user will see a popup. No automatic reply."
            if req.label != TOOLS[req.tool][0]:
                title += " · " + req.label
            lifetime = "Missed runs are skipped." if req.prompt and not item.temporary else "Closing TranceLLM cancels this clock."
            return title, f"{item.describe()}. {action} {lifetime}"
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
