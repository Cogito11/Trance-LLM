"""A tiny OpenAI-compatible chat server for tests (streams chunked SSE like llama-server)."""
from __future__ import annotations

import io
import json
import os
import math
import random
import base64
import struct
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def tone_of(b64: str) -> float | None:
    """The pitch of a reference clip, from its zero crossings: the fake's stand-in for a model hearing a voice."""
    try:
        with wave.open(io.BytesIO(base64.b64decode(b64))) as w:
            frames, rate = w.readframes(w.getnframes()), w.getframerate()
        samples = struct.unpack("<" + "h" * (len(frames) // 2), frames)
        crossings = sum(1 for a, b in zip(samples, samples[1:]) if (a < 0) != (b < 0))
        return crossings / 2 / (len(samples) / rate)
    except Exception:
        return None


def make_wav(seconds: float, rate: int = 24000, tone: float = 440.0) -> bytes:
    """A short 16-bit mono WAV of a quiet sine tone, standing in for what a speech model returns."""
    frames = b"".join(struct.pack("<h", int(6000 * math.sin(2 * math.pi * tone * n / rate))) for n in range(int(seconds * rate)))
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(frames)
    return out.getvalue()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    token = None
    inputs = None              # e.g. ["text", "image"]; None = an older server that does not report modalities
    outputs = None             # e.g. ["text", "audio"], or ["audio"] for a speech-only model
    voices: list = []
    speech_delay = 0.0
    needs_ref = False          # like Pocket TTS: produces nothing useful without a speaker reference clip
    speed_ok = True            # models that cannot change pace reject a speed other than 1
    reject_ref = False         # like Soprano: has one fixed voice and refuses a speaker reference
    frame_chars = 400          # a model stops after a fixed number of audio frames, silently: here, after this many characters
    pieces = ["Hello", " from", " the", " fake", " server", "."]
    delay = 0.0
    seen: list = []
    script: list = []          # answers to give in order instead of `pieces`: {"text", "thinking", "calls": [(name, arguments)], "error", "finish"}

    def log_message(self, *args):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)

    def _speech(self, body):
        if "audio" not in (self.outputs or []):
            return self._json(400, {"error": {"message": "this model cannot generate audio"}})
        if self.voices and body.get("voice") and body["voice"] not in self.voices:
            return self._json(400, {"error": {"message": f"unknown voice '{body['voice']}'"}})
        if body.get("voice") and body.get("speaker_ref_b64"):
            return self._json(400, {"error": {"message": "a predefined voice cannot be combined with speaker_ref"}})
        if self.needs_ref and not body.get("speaker_ref_b64"):
            return self._json(400, {"error": {"message": "this model needs a speaker reference clip"}})
        if body.get("speed") not in (None, 1, 1.0) and not self.speed_ok:
            return self._json(400, {"error": {"message": "this model does not support speed"}})
        if self.reject_ref and body.get("speaker_ref_b64"):
            return self._json(400, {"error": {"message": "speaker reference is not supported by this model"}})
        # Without a voice or a reference the fake, like Qwen3-TTS Base, invents a new voice (a pitch) for every request; with a reference it follows it.
        heard = tone_of(body["speaker_ref_b64"]) if body.get("speaker_ref_b64") else None
        pitch = heard if heard else (440.0 if body.get("voice") or body.get("speaker_ref_b64") else random.choice([220.0, 262.0, 330.0, 392.0, 523.0, 659.0, 784.0]))
        log = os.environ.get("FAKE_SPEECH_LOG")
        if log:                                                      # one JSON line per request, for tests that run the server in another process
            with open(log, "a") as out:
                out.write(json.dumps({"input": body.get("input"), "voice": body.get("voice"), "lang": body.get("lang"), "speed": body.get("speed"),
                                      "ref": bool(body.get("speaker_ref_b64")), "pitch": pitch, "ref_len": len(body.get("speaker_ref_b64") or ""), "ref_text": body.get("speaker_ref_text")}) + "\n")
        time.sleep(self.speech_delay)
        wav = make_wav(max(0.6, 0.06 * len(str(body.get("input", ""))[:self.frame_chars])), tone=pitch)
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav"); self.send_header("Content-Length", str(len(wav)))
        self.end_headers()
        try: self.wfile.write(wav)
        except (BrokenPipeError, ConnectionResetError): pass

    def _chunk(self, text: str):
        data = text.encode()
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n"); self.wfile.flush()

    def do_GET(self):
        if self.path == "/health":
            return self._json(200, {"status": "ok"})
        if self.path in ("/v1/models", "/props") and self.token and self.headers.get("Authorization") != f"Bearer {self.token}":
            return self._json(401, {"error": {"message": "Invalid API Key"}})
        if self.path == "/v1/models":
            entry = {"id": "fake-model"}
            if self.inputs is not None: entry["architecture"] = {"input_modalities": self.inputs, "output_modalities": self.outputs or ["text"]}
            return self._json(200, {"data": [entry]})
        if self.path == "/props":
            props = {"total_slots": 1, "modalities": {"vision": "image" in (self.inputs or [])}}
            if self.voices: props["voices"] = self.voices
            return self._json(200, props)
        self._json(404, {"error": {"message": "not found"}})

    def _event(self, value):
        self._chunk("data: " + json.dumps(value) + "\n\n")

    def _scripted(self, step):
        """One answer from `script`, with tool calls cut into fragments the way llama-server streams them."""
        try:
            if step.get("thinking"): self._event({"choices": [{"delta": {"reasoning_content": step["thinking"]}}]})
            if step.get("text"): self._event({"choices": [{"delta": {"content": step["text"]}}]})
            for index, (name, arguments) in enumerate(step.get("calls", [])):
                raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
                self._event({"choices": [{"delta": {"tool_calls": [{"index": index, "id": f"call{len(self.seen)}x{index}", "type": "function",
                                                                    "function": {"name": name, "arguments": ""}}]}}]})
                for start in range(0, len(raw), 7):
                    self._event({"choices": [{"delta": {"tool_calls": [{"index": index, "function": {"arguments": raw[start:start + 7]}}]}}]})
            if step.get("error"): self._event({"error": {"message": step["error"]}})
            finish = step.get("finish") or ("tool_calls" if step.get("calls") else "stop")
            self._event({"choices": [{"delta": {}, "finish_reason": finish}]})
            self._event({"choices": [], "usage": {"completion_tokens": step.get("tokens", 10), "prompt_tokens": step.get("prompt_tokens", 100)}})
            self._chunk("data: [DONE]\n\n"); self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path == "/v1/audio/transcriptions":
            if self.token and self.headers.get("Authorization") != f"Bearer {self.token}":
                return self._json(401, {"error": {"message": "Invalid API Key"}})
            if "audio" not in self.inputs or self.headers.get_content_type() != "multipart/form-data" or b'name="file"' not in raw or b"RIFF" not in raw:
                return self._json(400, {"error": {"message": "Expected an audio file"}})
            return self._json(200, {"text": "The sky is blue."})
        body = json.loads(raw or b"{}")
        type(self).seen.append({"headers": dict(self.headers), "body": body, "path": self.path})
        requests = os.environ.get("FAKE_REQUEST_LOG")
        if requests and self.path == "/v1/chat/completions":          # one JSON line per request, for a server in another process
            with open(requests, "a") as out: out.write(json.dumps(body) + "\n")
        if self.token and self.headers.get("Authorization") != f"Bearer {self.token}":
            return self._json(401, {"error": {"message": "Invalid API Key"}})
        if self.path == "/v1/audio/speech":
            return self._speech(body)
        if body.get("model") == "boom":
            return self._json(400, {"error": {"message": "context too long"}})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream"); self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        if self.script:
            return self._scripted(self.script.pop(0))
        limit = body.get("max_tokens") or len(self.pieces)
        endless = limit >= 1000          # tests use a huge limit to get a stream that must be cancelled
        count = limit if endless else min(limit, len(self.pieces))
        reason = "length" if endless or limit < len(self.pieces) else "stop"
        try:
            self._chunk('data: ' + json.dumps({"choices": [{"delta": {"role": "assistant", "content": None}}]}) + "\n\n")
            if (body.get("chat_template_kwargs") or {}).get("enable_thinking"):
                for part in ("Let me ", "think ", "about it."):
                    self._chunk('data: ' + json.dumps({"choices": [{"delta": {"reasoning_content": part}}]}) + "\n\n")
            for n in range(count):
                time.sleep(self.delay)
                self._chunk('data: ' + json.dumps({"choices": [{"delta": {"content": self.pieces[n % len(self.pieces)]}}]}) + "\n\n")
            self._chunk('data: ' + json.dumps({"choices": [{"delta": {}, "finish_reason": reason}]}) + "\n\n")
            self._chunk('data: ' + json.dumps({"choices": [], "usage": {"completion_tokens": count}, "timings": {"predicted_per_second": 123.4}}) + "\n\n")
            self._chunk("data: [DONE]\n\n"); self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass


def start(token=None, delay=0.0, port=0, inputs=None, outputs=None, voices=(), speech_delay=0.0, needs_ref=False, speed_ok=True, frame_chars=400, reject_ref=False, script=()):
    """Start a server on a background thread; returns (server, port). Call server.shutdown() when done."""
    handler = type("H", (Handler,), {"token": token, "delay": delay, "seen": [], "inputs": inputs, "outputs": outputs,
                                     "voices": list(voices), "speech_delay": speech_delay,
                                     "needs_ref": needs_ref, "speed_ok": speed_ok, "frame_chars": frame_chars, "reject_ref": reject_ref,
                                     "script": list(script)})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]
