"""Turning a chat into a Markdown document. No Qt here."""
from __future__ import annotations

import re

from .storage import audio_clips

_FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})(.*)$")
_HEADING = re.compile(r"^(\s{0,3})(#{1,6})(?=\s|$)")


def _scan(text: str):
    """The lines of ``text`` as (line, inside_code), and the fence still open at the end ("" when none is)."""
    opened, lines = "", []
    for line in text.split("\n"):
        found = _FENCE.match(line)
        if found:
            marks, rest = found.group(1), found.group(2)
            if not opened:
                if marks[0] == "~" or "`" not in rest: opened = marks; lines.append((line, True)); continue
            elif marks[0] == opened[0] and len(marks) >= len(opened) and not rest.strip():
                opened = ""; lines.append((line, True)); continue
        lines.append((line, bool(opened)))
    return lines, opened


def _close_fences(text: str) -> str:
    """Close a code block left open (a stopped reply often has one), so it cannot swallow the messages after it."""
    opened = _scan(text)[1]
    return f"{text}\n{opened}" if opened else text


def _demote_headings(text: str) -> str:
    """Move headings in a message two levels down (to at most 6), so they cannot be mistaken for the speaker headings
    this export is built from. Lines inside code blocks are left alone."""
    def demote(line, inside):
        found = None if inside else _HEADING.match(line)
        return f"{found.group(1)}{'#' * min(6, len(found.group(2)) + 2)}{line[found.end(2):]}" if found else line
    return "\n".join(demote(line, inside) for line, inside in _scan(text)[0])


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
            quoted = "\n".join(f"> {line}".rstrip() for line in _close_fences(_demote_headings(thinking)).split("\n"))
            blocks.append(f"> **Reasoning**\n>\n{quoted}")
        used = [" ".join(str(r.get("label") or r.get("name") or "tool").split()) for r in message.get("tools") or [] if isinstance(r, dict)]
        if used: blocks.append("\n".join(["> **Tools used**", ">", *(f"> - {line}" for line in used)]))
        pictures = [str(i.get("name") or "picture") for i in message.get("images") or [] if isinstance(i, dict)]
        if pictures: blocks.append("*" + (f"Picture: {pictures[0]}" if len(pictures) == 1 else f"{len(pictures)} pictures: " + ", ".join(pictures)) + "*")
        files = [str(f.get("name") or "file") for f in message.get("files") or [] if isinstance(f, dict)]
        if files: blocks.append("*" + (f"File: {files[0]}" if len(files) == 1 else f"{len(files)} files: " + ", ".join(files)) + "*")
        content = str(message.get("content") or "").strip("\n")
        if content.strip(): blocks.append(_close_fences(_demote_headings(content)))
        for audio in audio_clips(message):
            label = "Voice memo" if user else "Spoken reply"
            blocks.append(f"*{label}, {float(audio.get('seconds') or 0):.1f} s of audio" + (f", voice: {audio['voice']}" if audio.get("voice") else "") + "*")
        outcome = "" if user else _outcome(message)
        if outcome: blocks.append(f"*{outcome}*")
    return "\n\n".join(blocks) + "\n"
