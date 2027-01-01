"""Streaming client for OpenAI-compatible /v1/chat/completions endpoints (stdlib only).

Used for the managed llama.cpp server today and for connections to LM Studio,
Ollama or any compatible server later. It runs in its own thread so the UI
never blocks on the network.
"""
from __future__ import annotations

import http.client
import io
import json
import math
import socket
import threading
import time
from urllib.parse import urlsplit

from PySide6.QtCore import QThread, Signal

from ..tool_session import LIMIT_RANGE, MAX_ARGUMENT_CHARS

MAX_TOOL_CALLS = LIMIT_RANGE[1] + 1  # The initial naming call can be free.
MAX_EVENT_BYTES = 16 * 1024 * 1024  # Allow a full tool call including JSON-escaped Unicode.


def build_payload(model: str, messages: list[dict], settings: dict) -> dict:
    """Map the app's sampling settings onto the request body."""
    payload = {"model": model, "messages": messages, "stream": True, "stream_options": {"include_usage": True}}
    for source, target in (("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k"),
                           ("max_new_tokens", "max_tokens"), ("seed", "seed")):
        if settings.get(source) is not None:
            payload[target] = settings[source]
    if not payload.get("max_tokens"):
        payload.pop("max_tokens", None)    # 0 means "no limit": the model decides when it is done, up to the context window
    template_kwargs = {}
    if settings.get("thinking") is not None:
        template_kwargs["enable_thinking"] = bool(settings["thinking"])
    if settings.get("thinking_level"):
        template_kwargs["reasoning_effort"] = str(settings["thinking_level"])       # models with several thinking levels
    if template_kwargs:
        payload["chat_template_kwargs"] = template_kwargs
    if settings.get("response_format"):
        payload["response_format"] = settings["response_format"]
    if settings.get("tools"):
        payload["tools"] = settings["tools"]
        payload["tool_choice"] = settings.get("tool_choice") or "auto"
    return payload


def _gather_tool_calls(calls: dict, pieces) -> list[tuple[int, str, str]]:
    """Tool calls arrive in fragments, told apart by their index: the id and name once, the arguments a bit at a time."""
    if not isinstance(pieces, list):
        raise ValueError("Expected a list of tool calls.")
    updates = []
    for piece in pieces:
        if not isinstance(piece, dict):
            raise ValueError("Expected a tool call object.")
        index = piece.get("index", 0)
        if type(index) is not int or not 0 <= index < MAX_TOOL_CALLS:
            raise ValueError("Invalid tool call index or too many tool calls.")
        first = index not in calls
        if first:
            calls[index] = {"id": "", "name": "", "arguments": io.StringIO()}
        call = calls[index]
        function = piece.get("function", {})
        if not isinstance(function, dict):
            raise ValueError("Invalid tool function.")
        for key, value in (("id", piece.get("id")), ("name", function.get("name"))):
            if value is None or value == "": continue
            if not isinstance(value, str) or (call[key] and call[key] != value):
                raise ValueError(f"Invalid or conflicting tool call {key}.")
            call[key] = value
        arguments = function.get("arguments")
        if isinstance(arguments, dict):
            if call["arguments"].tell(): raise ValueError("Conflicting tool arguments.")
            arguments = json.dumps(arguments)
        if arguments is not None and not isinstance(arguments, str):
            raise ValueError("Invalid tool arguments.")
        if isinstance(arguments, str): call["arguments"].write(arguments)
        if call["arguments"].tell() > MAX_ARGUMENT_CHARS:
            raise ValueError("The model sent too much data in one tool call.")
        if first or arguments or function.get("name"):
            updates.append((index, call["name"][:80], arguments or ""))
    return updates


def _error_text(body: bytes, status: int) -> str:
    try:
        error = json.loads(body).get("error", {})
        message = error.get("message") if isinstance(error, dict) else str(error)
        if message: return f"The server rejected the request ({status}): {message}"
    except (ValueError, AttributeError):
        pass
    return f"The server answered with HTTP {status}."


class ChatStream(QThread):
    """One streamed completion. Emits started, delta* and then exactly one of done or failed.

    A model that asks for tools ends with ``done`` carrying ``tool_calls``: a list of {"id", "name", "arguments"}."""
    prompt_progress = Signal(int, int, int)
    token_progress = Signal(int)
    started_stream = Signal()
    delta = Signal(str)
    thinking = Signal(str)      # the model's reasoning, kept apart from its answer
    tool_delta = Signal(int, str, str)  # index, name so far, new argument text
    calling = Signal(str)       # the model has begun writing a call to this tool
    done = Signal(dict)
    failed = Signal(str)

    def __init__(self, url: str, payload: dict, headers: dict | None = None, *, timeout: float = 3600, parent=None):
        super().__init__(parent)
        self.url, self.payload, self.timeout = url, payload, timeout
        self.headers = {"Content-Type": "application/json", "Accept": "text/event-stream", **(headers or {})}
        self._cancelled = threading.Event()
        self._conn: http.client.HTTPConnection | None = None

    def cancel(self):
        self._cancelled.set()
        conn = self._conn
        sock = conn.sock if conn is not None else None
        if sock is not None:
            try: sock.shutdown(socket.SHUT_RDWR)   # unblocks a read waiting for the next token
            except OSError: pass

    def run(self):
        started, tokens, reason, usage_tokens, prompt_tokens, speed = time.monotonic(), 0, None, None, None, None
        calls: dict[int, dict] = {}
        timings = {}
        last_count_at = 0.0
        ended = False
        try:
            parts = urlsplit(self.url)
            factory = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
            self._conn = conn = factory(parts.hostname, parts.port, timeout=self.timeout)
            path = parts.path + (f"?{parts.query}" if parts.query else "")
            body = json.dumps(self.payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            if self._cancelled.is_set():
                self.done.emit({"reason": "cancelled", "generated_tokens": 0, "elapsed_seconds": 0})
                return
            conn.request("POST", path or "/", body=body, headers=self.headers)
            del body
            response = conn.getresponse()
            if response.status != 200:
                self.failed.emit(_error_text(response.read(8192), response.status)); return
            last_progress = -1
            while not self._cancelled.is_set():
                line = response.readline(MAX_EVENT_BYTES + 1)
                if not line: break
                if len(line) > MAX_EVENT_BYTES:
                    raise ValueError("The server sent an oversized stream event.")
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"): continue
                data = line[5:].strip()
                if data == "[DONE]":
                    ended = True
                    break
                chunk = json.loads(data)
                if not isinstance(chunk, dict):
                    raise ValueError("Expected a streamed chat event.")
                if chunk.get("error"):                  # the server can fail part way, for instance on a tool call it cannot read
                    error = chunk["error"]
                    message = error.get("message") if isinstance(error, dict) else str(error)
                    self.failed.emit(f"The server stopped the reply: {message or 'no reason given'}"); return
                progress = chunk.get("prompt_progress")
                if isinstance(progress, dict) and "first_token_seconds" not in timings:
                    processed, total, cache = (progress.get(k, 0) for k in ("processed", "total", "cache"))
                    if (all(type(v) is int for v in (processed, total, cache)) and 0 < total < 2**31
                            and last_progress < processed <= total and 0 <= cache <= total):
                        self.prompt_progress.emit(processed, total, cache)
                        last_progress = processed
                stats = chunk.get("timings") or {}
                if stats.get("predicted_per_second"):
                    speed = float(stats["predicted_per_second"])
                    if not math.isfinite(speed) or speed <= 0: speed = None
                ms = stats.get("prompt_ms")
                if isinstance(ms, (int, float)) and math.isfinite(ms) and ms >= 0:
                    timings["prompt_seconds"] = ms / 1000
                evaluated = stats.get("prompt_n")
                if type(evaluated) is int and evaluated >= 0:
                    timings["evaluated_tokens"] = evaluated
                if chunk.get("usage"):
                    usage_tokens = chunk["usage"].get("completion_tokens", usage_tokens)
                    prompt_tokens = chunk["usage"].get("prompt_tokens", prompt_tokens)
                    if any(n is not None and (type(n) is not int or n < 0) for n in (usage_tokens, prompt_tokens)):
                        raise ValueError("Expected non-negative token counts.")
                for choice in chunk.get("choices") or []:
                    if choice.get("index", 0) != 0 or ended:
                        raise ValueError("Unexpected additional completion in the chat stream.")
                    piece = choice.get("delta") or {}
                    for key in ("content", "reasoning_content"):
                        if piece.get(key) is not None and not isinstance(piece[key], str):
                            raise ValueError(f"Expected text in {key}.")
                    if "first_token_seconds" not in timings and any(piece.get(k) for k in ("content", "reasoning_content", "tool_calls")):
                        timings["first_token_seconds"] = time.monotonic() - started
                        self.started_stream.emit()
                    if piece.get("reasoning_content"): self.thinking.emit(piece["reasoning_content"])
                    if piece.get("tool_calls"):
                        named = sum(bool(c["name"]) for c in calls.values())
                        for update in _gather_tool_calls(calls, piece["tool_calls"]):
                            self.tool_delta.emit(*update)
                        names = [c["name"] for c in calls.values() if c["name"]]
                        if len(names) > named: self.calling.emit(names[-1])     # a long file takes a while to write: say so
                    text = piece.get("content")
                    if text:
                        tokens += 1; self.delta.emit(text)
                    if choice.get("finish_reason"):
                        reason = choice["finish_reason"]
                        ended = True
                count = stats.get("predicted_n")
                if type(count) is int and 0 < count < 2**31 and time.monotonic() - last_count_at >= 0.1:
                    self.token_progress.emit(count)
                    last_count_at = time.monotonic()
            if self._cancelled.is_set(): reason = "cancelled"
            elif not ended:
                self.failed.emit("The server disconnected before finishing the reply.")
                return
            # [DONE] alone ends transport, but does not certify that an action or review finished.
            elif self.payload.get("response_format") and (calls or reason not in ("stop", "length", "cancelled")):
                self.failed.emit("The server did not complete the structured response.")
                return
            elif (reason is None and calls) or reason not in (None, "stop", "tool_calls", "length", "cancelled"):
                self.failed.emit("The server did not finish the reply normally.")
                return
            info = {"reason": "length" if reason == "length" else reason if reason == "cancelled" else "stop",
                    "generated_tokens": usage_tokens if usage_tokens is not None else tokens,
                    "elapsed_seconds": time.monotonic() - started, "prompt_tokens": prompt_tokens,
                    "tokens_per_second": speed, **timings}
            if calls and reason != "cancelled":
                info["tool_calls"] = [{**c, "arguments": c["arguments"].getvalue()} for _, c in sorted(calls.items())]
            self.done.emit(info)
        except (ValueError, TypeError, AttributeError, OverflowError, RecursionError) as error:
            self.failed.emit(f"The chat stream contained invalid data: {error}")
        except (OSError, http.client.HTTPException) as error:
            if self._cancelled.is_set():
                self.done.emit({"reason": "cancelled", "generated_tokens": tokens, "elapsed_seconds": time.monotonic() - started})
            elif isinstance(error, ConnectionRefusedError):
                self.failed.emit("Could not connect to the server. Is it running?")
            else:
                self.failed.emit(f"The connection to the server failed: {error}")
        finally:
            if self._conn is not None:
                try: self._conn.close()
                except OSError: pass
