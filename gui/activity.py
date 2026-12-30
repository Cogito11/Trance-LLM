"""Chronological display metadata for tool replies. No duplicate model text or tool results."""
from time import monotonic


def elapsed_text(seconds):
    """Whole units for activity headers and scheduling prompts, with rounding before carrying."""
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    parts = [(hours, "hour"), (minutes, "minute"), (seconds, "second")]
    return " ".join(f"{n} {unit}{'s' if n != 1 else ''}" for n, unit in parts if n) or "0 seconds"


class WorkLog:
    """One span per change of stream, and one reference per call. Only publish on the first tool."""
    def __init__(self, message):
        self.message = message
        self.steps = []
        self._start = monotonic()
        self._paused = None
        self._span_start = 0.

    def pause(self):
        self._paused = monotonic()

    def resume(self):
        if self._paused is not None:
            self._start += monotonic() - self._paused
            self._paused = None

    def _elapsed(self):
        return (self._paused if self._paused is not None else monotonic()) - self._start

    def _close_span(self, now):
        if self.steps and self.steps[-1]["kind"] != "tool":
            step = self.steps[-1]
            step["end"] = len(self.message[step["kind"]])
            if step["kind"] == "thinking":
                step["seconds"] = round(now - self._span_start, 2)

    def text(self, kind):
        """Called just before appending a delta, including any inter-round separator."""
        if self.steps and self.steps[-1]["kind"] == kind: return
        now = self._elapsed()
        self._close_span(now)
        self._span_start = now
        self.steps.append({"kind": kind, "start": len(self.message.get(kind, ""))})

    def calls(self, records):
        self._close_span(self._elapsed())
        tools = self.message.setdefault("tools", [])
        for record in records:
            self.steps.append({"kind": "tool", "index": len(tools)})
            tools.append(record)
        self.message["activity"] = self.steps

    def finish(self):
        if not self.message.get("tools"): return
        now = self._elapsed()
        self._close_span(now)
        # The final answer stays outside the work group. Don't count time spent streaming it.
        if self.steps[-1]["kind"] == "content":
            now = self._span_start
        self.message["work_seconds"] = round(now, 2)
        self.message.pop("work_open", None)
        if self.message.get("thinking"):
            self.message["thinking_seconds"] = round(sum(s.get("seconds", 0) for s in self.steps), 2)


def steps_for(message):
    """Older chats have content offsets but no reasoning boundaries. Keep their thinking together."""
    steps = message.get("activity")
    if steps: return steps
    steps = []
    if message.get("thinking"):
        steps.append({"kind": "thinking", "start": 0, "seconds": message.get("thinking_seconds")})
    size = len(message.get("content", ""))
    start = 0
    for index, tool in enumerate(message.get("tools", [])):
        end = max(start, min(size, tool.get("at", 0)))
        if end > start: steps.append({"kind": "content", "start": start, "end": end})
        steps.append({"kind": "tool", "index": index})
        start = end
    if size > start: steps.append({"kind": "content", "start": start, "end": size})
    return steps


def final_output(message, steps=None):
    """The text outside the work group, including for older tool-call records."""
    content = message.get("content") or ""
    if not message.get("tools") or message.get("role") == "user": return content
    if steps is None: steps = steps_for(message)
    if not steps or steps[-1]["kind"] != "content": return ""
    return content[steps[-1]["start"]:]
