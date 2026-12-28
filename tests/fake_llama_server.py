#!/usr/bin/env python3
"""Stand-in for llama-server: same flags, same endpoints, no model. Used by backend tests.

A model file starting with b"BAD" makes it exit with an error like a real load failure.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("-m"); parser.add_argument("--host"); parser.add_argument("--port", type=int)
parser.add_argument("--api-key"); parser.add_argument("-c"); parser.add_argument("-np"); parser.add_argument("--no-webui", action="store_true")
parser.add_argument("--mmproj")
parser.add_argument("--device")
parser.add_argument("--no-mmproj-offload", action="store_true")
parser.add_argument("--gpu-layers", type=int)
parser.add_argument("--cache-type-k", choices=("q8_0", "q4_0", "f16"))
parser.add_argument("--cache-type-v", choices=("q8_0", "q4_0", "f16"))
parser.add_argument("--flash-attn", choices=("on", "off", "auto"))
parser.add_argument("--no-kv-offload", action="store_true")
parser.add_argument("--jinja", action="store_true")
parser.add_argument("--version", action="store_true")
args = parser.parse_args()
if args.version:
    print("version: 0.9.0-fake (build 4242, commit abc)"); sys.exit(0)
if args.device != "none" and os.environ.get("FAKE_GPU_OOM"):
    print("failed to allocate CUDA0 buffer of size 234095872", file=sys.stderr)
    print("error loading model\nGGML_ASSERT(buffer) failed", file=sys.stderr)
    sys.exit(6)
if Path(args.m).read_bytes()[:3] == b"BAD":
    print("llama_model_load: error loading model: unknown model architecture: 'nonsense'", file=sys.stderr, flush=True)
    sys.exit(1)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_openai  # noqa: E402  (imported late so --version works from an installed copy)

print("loading", args.m, "ctx", args.c, "mmproj", args.mmproj, flush=True)
time.sleep(0.4)   # a model takes a moment to load
# Like the real server, what the model can do follows from its projector: a file with "vl" in its name sees, "audio" hears and
# speaks (voices female and male), "tts" only speaks. Without a projector the server reports a plain text model.
name, caps = Path(args.m).name.lower(), {}
if args.mmproj:
    inputs, outputs, voices = ["text"], ["text"], []
    if "vl" in name: inputs.append("image")
    if "audio" in name: inputs.append("audio"); outputs.append("audio"); voices = ["female", "male"]
    if "tts" in name: outputs, voices = ["audio"], ["alice", "bob"]
    if "base" in name: voices = []                                        # like Qwen3-TTS Base: no voices of its own, it invents one each time
    if "soprano" in name: outputs, voices = ["audio"], []                 # one fixed voice: refuses a reference
    if "pocket" in name: outputs, voices = ["audio"], []                  # needs a reference clip and has no predefined voices
    caps = {"inputs": inputs, "outputs": outputs, "voices": voices, "needs_ref": "pocket" in name, "speed_ok": "audio" not in name, "reject_ref": "soprano" in name}   # LFM3-Audio cannot change pace
server, port = fake_openai.start(token=args.api_key, delay=0.01, port=args.port, speech_delay=float(os.environ.get("FAKE_SPEECH_DELAY", "0")), script=json.loads(os.environ.get("FAKE_TOOL_SCRIPT", "[]")), **caps)
print("listening on", port, flush=True)
while True:
    time.sleep(1)
