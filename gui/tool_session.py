"""The back-and-forth of one reply that uses tools. No Qt here.

The model answers with tool calls, the app runs them, and the model is asked to carry on with the results, until it
answers in words. This keeps the messages for that exchange, and rebuilds earlier exchanges for later prompts.

A reply remembers its calls as records in ``message["tools"]``:
``{"id", "name", "arguments", "result", "status", "label", "round", "at"}``. ``at`` is how much of the reply's text had
been written when the call was made, so the conversation can show it in place.
"""
from __future__ import annotations

import json
import uuid

MAX_CALLS = 8                   # tool calls one message of yours can set off
MAX_ARGUMENT_CHARS = 1 << 20
HISTORY_CHARS = 2_000           # how much of an old result or argument later prompts carry
DECLINED = "The user declined this request. Do not try it again unless they ask."
NOT_RUN = "Not run: the reply was stopped."


def new_id() -> str:
    return uuid.uuid4().hex[:9]             # some chat templates require nine letters or digits


def _trimmed_arguments(raw: str, limit: int | None) -> str:
    """Arguments as they go back to the model: always a JSON object, which the server insists on."""
    try: value = json.loads(raw) if raw.strip() else {}
    except (ValueError, RecursionError): value = {}
    if not isinstance(value, dict): value = {}
    if limit:
        value = {k: (f"(left out: {len(v):,} characters)" if isinstance(v, str) and len(v) > limit else v) for k, v in value.items()}
    return json.dumps(value, ensure_ascii=False)


def call_message(text: str, records: list[dict], *, reasoning: str = "", limit: int | None = None) -> list[dict]:
    """One round as messages: each call, then its result. One call to a message, because some chat templates
    (Llama 3.1's among them) refuse more; the words written before the calls go with the first."""
    messages = []
    for record in records:
        result = record.get("result") or NOT_RUN
        if limit and len(result) > limit: result = result[:limit] + "\n[Older result cut short. Run the tool again to see all of it.]"
        assistant = {"role": "assistant", "content": "" if messages else text,
                     "tool_calls": [{"id": record["id"], "type": "function",
                                     "function": {"name": record["name"], "arguments": _trimmed_arguments(record.get("arguments", ""), limit)}}]}
        if reasoning and not messages: assistant["reasoning_content"] = reasoning
        messages += [assistant, {"role": "tool", "tool_call_id": record["id"], "content": result}]
    return messages


def expand_history(prompt: list[dict], replay: bool) -> list[dict]:
    """Turn the ``tools`` records that `storage.completed_context` leaves on assistant turns into real tool messages,
    or, when no tools are offered this time (or the model cannot take them), drop them."""
    out = []
    for turn in prompt:
        records = turn.get("tools")
        if not records:
            out.append({k: v for k, v in turn.items() if k != "tools"}); continue
        text = turn.get("content", "")
        if not replay:
            out.append({"role": turn["role"], "content": text or "(Used tools.)"}); continue
        done, position = 0, 0
        while done < len(records):
            end = done + 1
            while end < len(records) and records[end].get("round") == records[done].get("round") and records[end].get("at") == records[done].get("at"):
                end += 1
            at = max(position, min(len(text), records[done].get("at", 0)))
            out.extend(call_message(text[position:at].strip(), records[done:end], limit=HISTORY_CHARS))
            position, done = at, end
        out.append({"role": "assistant", "content": text[position:].strip() or "(Done.)"})
    return out


class ToolSession:
    def __init__(self, prompt: list[dict], settings: dict, definitions: list[dict], enabled: set[str]):
        self.prompt = list(prompt)
        self.settings = dict(settings)
        self.definitions, self.enabled = definitions, set(enabled)
        self.calls = 0                      # how many the model has made
        self.rounds = 0
        self.generated_tokens = 0
        self.elapsed = 0.0
        self.timed_tokens, self.timed_seconds = 0, 0.0

    @property
    def exhausted(self) -> bool:
        return self.calls >= MAX_CALLS

    def request_settings(self) -> dict:
        """What the next request is sent with. After the last allowed call the model is told to answer in words."""
        return {**self.settings, "tools": self.definitions, "tool_choice": "none" if self.exhausted else "auto"}

    def count(self, event: dict) -> None:
        tokens, elapsed = event.get("generated_tokens", 0) or 0, event.get("elapsed_seconds", 0) or 0
        self.generated_tokens += tokens; self.elapsed += elapsed
        speed = event.get("tokens_per_second")
        if speed and tokens: self.timed_tokens += tokens; self.timed_seconds += tokens / speed

    def totals(self, event: dict) -> dict:
        """The last round's event, with the counts of the whole reply."""
        speed = self.timed_tokens / self.timed_seconds if self.timed_seconds else None
        return {**event, "generated_tokens": self.generated_tokens, "elapsed_seconds": self.elapsed, "tokens_per_second": speed,
                "last_generated_tokens": event.get("generated_tokens", 0)}

    def begin_round(self, calls: list[dict], at: int) -> list[dict]:
        """New records for the calls the model just made."""
        self.rounds += 1
        records = []
        for call in calls[:MAX_CALLS * 2]:          # our own ids, not the server's: the chat may carry on with a model that is stricter about them
            records.append({"id": new_id(), "name": str(call.get("name", ""))[:80], "arguments": str(call.get("arguments", ""))[:MAX_ARGUMENT_CHARS],
                            "result": "", "status": "pending", "label": "", "round": self.rounds, "at": at})
        return records

    def end_round(self, text: str, records: list[dict], reasoning: str) -> None:
        self.prompt.extend(call_message(text, records, reasoning=reasoning))
