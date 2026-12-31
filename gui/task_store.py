"""Only approved tasks in saved chats survive a restart. No process runs on exit."""
from datetime import datetime
import time

from . import storage, time_tools
from .agent_tools import TASK_TOOLS, migrated_keys
from .utilities import ToolError


def records(items):
    return [dict(chat_id=c.chat_id, model=c.model, prompt=c.request.prompt, label=c.request.label,
                 repeat=c.request.repeat, days=[time_tools.DAYS[i] for i in c.request.days],
                 at=datetime.fromtimestamp(c.deadline).isoformat(timespec="microseconds"),
                 paused=c.paused, last_run=c.last_run, tools=sorted(c.tools & TASK_TOOLS))
            for c in items if c.request.prompt and not c.temporary and not c.notice]


def restore(path, clocks, chats):
    rows = storage.read_json(path, [])
    if not isinstance(rows, list): raise ValueError("Invalid schedule file")
    saved = {chat["id"]: chat for chat in chats}
    now = time.time()
    for row in rows[:time_tools.MAX_CLOCKS]:
        try:
            chat, model = saved[row["chat_id"]], row["model"]
            if not isinstance(model, str) or not model: continue
            first = datetime.fromisoformat(row["at"]).timestamp()
            days = time_tools.weekdays(row["repeat"], row["days"], first)
            if first <= now:
                if not days: continue
                first = time_tools.next_date(first, days, now)
            req = time_tools.request("schedule_task", {**row, "at": datetime.fromtimestamp(first).isoformat()})
            clocks.apply(req, chat, model, TASK_TOOLS.intersection(migrated_keys(row["tools"])))
            item = next(reversed(clocks.items.values()))
            item.paused = row.get("paused") is True
            if isinstance(row.get("last_run"), str): item.last_run = row["last_run"][:80]
        except (KeyError, ValueError, TypeError, OverflowError, OSError, ToolError):
            continue
    return rows
