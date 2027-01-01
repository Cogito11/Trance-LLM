"""Context measurements and lightweight projections of the next prompt."""
from __future__ import annotations

import json
from . import documents, media, tool_session
from .storage import completed_context
from .workspace import WorkspaceError


def invalidate(messages, start):
    """Mark snapshots affected by a history edit, including alternate replies."""
    changed = []
    for message in messages[start:]:
        for version in [message, *message.get("alternatives", [])]:
            if version.get("prompt_tokens") is not None and not version.get("context_stale"):
                version["context_stale"] = True
                changed.append(version)
    return changed


def tokens(chars):
    return (chars + 3) // 4


def serialized(value):
    return len(json.dumps(value, ensure_ascii=False)) if value else 0


def text_costs(turns):
    """Count text once, including exactly the tool history selected for replay."""
    text = tools = 0
    for turn in turns:
        body = turn.get("content", "")
        if isinstance(body, list):
            body = "".join(item.get("text", "") for item in body if isinstance(item, dict))
        if turn["role"] == "tool":
            tools += len(body)
        else:
            text += len(body)
        tools += serialized(turn.get("tool_calls")) + len(turn.get("reasoning_content") or "")
    return tokens(text), tokens(tools)


def document_costs(history, pending, window, inline):
    """Mirror documents.expand's newest-first budget without reading files on the UI thread."""
    per_file, total = documents.budget(window)
    used = old = new = 0
    groups = [pending, *(turn.get("files") or [] for turn in reversed(history))]
    for index, files in enumerate(groups):
        for entry in files:
            if entry.get("loading"): continue
            size = max(0, entry.get("chars", 0))
            included = inline and size <= per_file and used + size <= total
            if included: used += size
            # Include the file label even for a document that has to be read on demand.
            cost = (size if included else 0) + len(entry.get("name", "")) + 40
            if index == 0: new += cost
            else: old += cost
    return tokens(old), tokens(new)


def request_estimate(prompt, settings):
    text, tools = text_costs(prompt)
    return text + tools + tokens(serialized(settings.get("tools"))) + 4 * len(prompt) + 2


def retained_usage(messages, model, model_name, window, replay, inline):
    """Use only a measurement for the selected history and model."""
    end = len(messages)
    while end and messages[end-1].get("status") in ("cancelled", "failed"):
        end -= 1
        if end and messages[end-1].get("role") == "user": end -= 1
    last = messages[end-1] if end else {}
    recorded = last.get("context_length") or 0
    compatible = (not model or (last.get("context_model", model) == model
                  and last.get("model_name", model_name) == model_name
                  and (not window or not recorded or window == recorded)))
    if (last.get("role") == "assistant" and not last.get("context_stale") and compatible
            and last.get("prompt_tokens") is not None):
        metrics = last.get("metrics") or {}
        generated = metrics.get("last_generated_tokens", metrics.get("generated_tokens")) or 0
        return last["prompt_tokens"] + generated, False, (last.get("dropped_messages") or 0) // 2, recorded
    history = completed_context(messages)
    text, tools = text_costs(tool_session.expand_history(history, replay))
    old, _ = document_costs(history, [], window or recorded, inline)
    return text + tools + old, bool(history), 0, recorded if compatible else 0


def project(count, prompt, prefix, definitions, settings, folder, chat_dir, window, inline, can_read):
    """Build the same text request used for generation, without committing attachments."""
    if folder:
        def read(entry):
            path = media.path_of(chat_dir, entry.get("text_file") or entry.get("file"))
            try: return path.read_bytes().decode("utf-8-sig") if path else None
            except (OSError, UnicodeError): return None
        try: present = folder().has_file
        except WorkspaceError: present = lambda path: False
        prompt, _ = documents.expand(prompt, read, inline=inline, window=window, can_read=can_read, present=present)
    prompt[-1] = dict(prompt[-1], content=prefix + prompt[-1]["content"])
    return count(tool_session.expand_history(prompt, replay=bool(definitions)), dict(settings, tools=definitions))
