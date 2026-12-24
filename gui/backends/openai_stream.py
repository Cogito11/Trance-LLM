"""Streaming client for OpenAI-compatible /v1/chat/completions endpoints (stdlib only).

Used for the managed llama.cpp server today and for connections to LM Studio,
Ollama or any compatible server later. It runs in its own thread so the UI
never blocks on the network.
"""
from __future__ import annotations

import http.client
import json
import socket
import threading
import time
from urllib.parse import urlsplit

from PySide6.QtCore import QThread, Signal


MAX_TOOL_CALLS = 32
MAX_ARGUMENT_CHARS = 1 << 20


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
    if settings.get("tools"):
        payload["tools"] = settings["tools"]
        payload["tool_choice"] = settings.get("tool_choice") or "auto"
    return payload


def _gather_tool_calls(calls: dict, pieces) -> None:
    """Tool calls arrive in fragments, told apart by their index: the id and name once, the arguments a bit at a time."""
    for piece in pieces if isinstance(pieces, list) else []:
        if not isinstance(piece, dict): continue
        index = piece.get("index", 0)
        if not isinstance(index, int) or (index not in calls and len(calls) >= MAX_TOOL_CALLS): continue
        call = calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
        function = piece.get("function") if isinstance(piece.get("function"), dict) else {}
        if isinstance(piece.get("id"), str) and piece["id"]: call["id"] = piece["id"]
        if isinstance(function.get("name"), str) and function["name"]: call["name"] = function["name"]
        arguments = function.get("arguments")
        if isinstance(arguments, dict): call["arguments"] = json.dumps(arguments)          # some servers send it whole
        elif isinstance(arguments, str) and len(call["arguments"]) < MAX_ARGUMENT_CHARS: call["arguments"] += arguments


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
    started_stream = Signal()
    delta = Signal(str)
    thinking = Signal(str)      # the model's reasoning, kept apart from its answer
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
        if conn is not None and conn.sock is not None:
            try: conn.sock.shutdown(socket.SHUT_RDWR)   # unblocks a read waiting for the next token
            except OSError: pass

    def run(self):
        parts = urlsplit(self.url)
        factory = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        started, tokens, reason, usage_tokens, prompt_tokens, speed = time.monotonic(), 0, "stop", None, None, None
        calls: dict[int, dict] = {}
        try:
            self._conn = conn = factory(parts.hostname, parts.port, timeout=self.timeout)
            path = parts.path + (f"?{parts.query}" if parts.query else "")
            conn.request("POST", path or "/", body=json.dumps(self.payload), headers=self.headers)
            response = conn.getresponse()
            if response.status != 200:
                self.failed.emit(_error_text(response.read(8192), response.status)); return
            self.started_stream.emit()
            while True:
                line = response.readline()
                if not line: break
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"): continue
                data = line[5:].strip()
                if data == "[DONE]": break
                try: chunk = json.loads(data)
                except ValueError: continue
                if chunk.get("error"):                  # the server can fail part way, for instance on a tool call it cannot read
                    error = chunk["error"]
                    message = error.get("message") if isinstance(error, dict) else str(error)
                    self.failed.emit(f"The server stopped the reply: {message or 'no reason given'}"); return
                if (chunk.get("timings") or {}).get("predicted_per_second"):
                    speed = float(chunk["timings"]["predicted_per_second"])     # generation only, prompt processing excluded
                if chunk.get("usage"):
                    usage_tokens = chunk["usage"].get("completion_tokens", usage_tokens)
                    prompt_tokens = chunk["usage"].get("prompt_tokens", prompt_tokens)
                for choice in chunk.get("choices") or []:
                    piece = choice.get("delta") or {}
                    if piece.get("reasoning_content"): self.thinking.emit(piece["reasoning_content"])
                    if piece.get("tool_calls"):
                        named = sum(bool(c["name"]) for c in calls.values())
                        _gather_tool_calls(calls, piece["tool_calls"])
                        names = [c["name"] for c in calls.values() if c["name"]]
                        if len(names) > named: self.calling.emit(names[-1])     # a long file takes a while to write: say so
                    text = piece.get("content")
                    if text:
                        tokens += 1; self.delta.emit(text)
                    if choice.get("finish_reason"): reason = choice["finish_reason"]
            if self._cancelled.is_set(): reason = "cancelled"
            info = {"reason": "length" if reason == "length" else reason if reason == "cancelled" else "stop",
                    "generated_tokens": usage_tokens if usage_tokens is not None else tokens,
                    "elapsed_seconds": time.monotonic() - started, "prompt_tokens": prompt_tokens,
                    "tokens_per_second": speed}
            if calls and reason != "cancelled": info["tool_calls"] = [calls[i] for i in sorted(calls)]
            self.done.emit(info)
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
