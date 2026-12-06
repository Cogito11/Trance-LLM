"""Turning a chat into a Markdown document. No Qt here."""
from __future__ import annotations

import re

_FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})(.*)$")


def _close_fences(text: str) -> str:
    """Close a code block left open (a stopped reply often has one), so it cannot swallow the messages after it."""
    opened = ""
    for line in text.split("\n"):
        found = _FENCE.match(line)
        if not found: continue
        marks, rest = found.group(1), found.group(2)
        if not opened:
            if marks[0] == "~" or "`" not in rest: opened = marks
        elif marks[0] == opened[0] and len(marks) >= len(opened) and not rest.strip():
            opened = ""
    return f"{text}\n{opened}" if opened else text


def _outcome(message: dict) -> str:
    status = message.get("status")
    if status == "failed": return " ".join(f"Failed: {message.get('note') or 'no reason given'}".split())
    if status == "cancelled": return "Stopped before it finished"
    if status == "generating": return "Still being written when exported"
    reason = (message.get("metrics") or {}).get("reason")
    if reason == "length": return "Response limit reached" if message.get("token_limit") else "Context window full"
    return ""


def chat_markdown(chat: dict) -> str:
    """The chat as Markdown: its title, then each message under the name of whoever wrote it.

    Message text is written as it is. A reply's reasoning is quoted above it, and a reply that did not finish says so.
    """
    title = " ".join(str(chat.get("title") or "").split()) or "Conversation"
    blocks = [f"# {title}"]
    for message in chat.get("messages", []):
        user = message.get("role") == "user"
        name = "You" if user else " ".join(str(message.get("model_name") or "Assistant").split())
        blocks.append(f"## {name}")
        thinking = str(message.get("thinking") or "").strip()
        if thinking:
            quoted = "\n".join(f"> {line}".rstrip() for line in _close_fences(thinking).split("\n"))
            blocks.append(f"> **Reasoning**\n>\n{quoted}")
        content = str(message.get("content") or "").strip("\n")
        if content.strip(): blocks.append(_close_fences(content))
        outcome = "" if user else _outcome(message)
        if outcome: blocks.append(f"*{outcome}*")
    return "\n\n".join(blocks) + "\n"
