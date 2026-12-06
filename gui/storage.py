"""Project-local history, model discovery, and training configuration checks."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import struct
import tempfile
import uuid

from .runtime import PROJECT
ROOT = PROJECT
STATE = ROOT / "data/gui"


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def model_info(path: Path) -> dict:
    path = path.resolve()
    with path.open("rb") as f:
        raw = f.read(56)
    if len(raw) != 56:
        raise ValueError("Incomplete model header")
    magic, version, dtype, vocab, ctx, width, layers, heads, ff, step, optimizer = struct.unpack("<8sII6iQI4x", raw)
    if magic != b"TAIGPT1\0" or version != 2 or dtype != 1:
        raise ValueError("Unsupported model format")
    if not (259 <= vocab <= 1024 and 2 <= ctx <= 1024 and 1 <= width <= 4096 and
            1 <= layers <= 64 and heads > 0 and width % heads == 0 and 1 <= ff <= 16384):
        raise ValueError("Invalid model architecture")
    if not Path(str(path) + ".tok").is_file():
        raise ValueError("The model's .tok file is missing")
    parameters = 2*vocab*width + ctx*width + 2*width + vocab + layers*(4*width*width + 2*width*ff + 9*width + ff)
    if optimizer not in (0, 1) or path.stat().st_size != 56 + parameters*4*(3 if optimizer else 1):
        raise ValueError("Model weights are incomplete or have an invalid size")
    return {"path": str(path), "name": path.name, "parameters": parameters, "context_length": ctx,
            "vocab_size": vocab, "width": width, "layers": layers, "heads": heads, "step": step,
            "optimizer": bool(optimizer), "feed_forward_dim": ff}


def discover_models() -> list[dict]:
    models = []
    for path in sorted((ROOT / "models").glob("*.bin")):
        try:
            info = model_info(path); info["listed_path"] = str(path)           # model_info follows links; deleting must know the link
            models.append(info)
        except (OSError, ValueError):
            continue
    return models


def new_chat(model: str = "") -> dict:
    return {"id": uuid.uuid4().hex, "title": "New conversation", "model": model, "messages": []}


def completed_context(messages: list[dict]) -> list[dict]:
    """The history later prompts carry: successful messages only, as strictly alternating user and assistant turns.

    Partial output stays visible in the chat but is left out: a reply that failed, was stopped or is still being written
    is dropped together with the message it answered. Messages can be deleted one at a time, so the list is not always
    question-and-answer pairs; the native engine insists on alternation and models' chat templates expect it, so
    neighbouring messages from the same side are joined into one turn (a question whose reply was deleted is asked
    together with the next question) and a reply left at the very start, whose question is gone, is not sent.
    The result may end with a question that has no reply yet; `prompt_messages` joins that to the new message."""
    turns: list[list] = []                       # [role, [parts]]; roles alternate
    for i, message in enumerate(messages):
        role, text = message.get("role"), message.get("content")
        if role == "user":
            if not text: continue
            if turns and turns[-1][0] == "user": turns[-1][1].append((i, text))
            else: turns.append(["user", [(i, text)]])
        elif role == "assistant":
            if message.get("status") == "complete" and text:
                if turns and turns[-1][0] == "assistant": turns[-1][1].append((i, text))
                elif turns: turns.append(["assistant", [(i, text)]])
            elif turns and turns[-1][0] == "user" and turns[-1][1][-1][0] == i - 1:
                turns[-1][1].pop()               # the message this reply was for goes with it
                if not turns[-1][1]: turns.pop()
    context = [{"role": role, "content": "\n\n".join(text for _, text in parts)} for role, parts in turns]
    # Native protocol accepts at most 200 historic exchanges plus the current user.
    # Token-aware pruning happens in the engine, using the actual selected tokenizer.
    context = context[-400:]
    if context and context[0]["role"] != "user": context = context[1:]
    return context


def prompt_messages(messages: list[dict], text: str) -> list[dict]:
    """What is sent to the model for a new message: the history, then `text`, still alternating and ending on a user turn."""
    context = completed_context(messages)
    if context and context[-1]["role"] == "user":    # a question still waiting for its reply joins the new one
        context[-1] = {"role": "user", "content": context[-1]["content"] + "\n\n" + text}
        return context
    return context + [{"role": "user", "content": text}]


CONFIG_KEYS = {"vocab_size", "context_length", "embedding_dim", "layers", "attention_heads",
               "feed_forward_dim", "batch_size", "training_steps", "eval_interval", "checkpoint_interval",
               "learning_rate", "gradient_clip", "seed", "train_data", "validation_data", "output_model", "resume_model"}


def validate_config(config: dict, *, check_output=True, check_files=True) -> dict:
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object")
    unknown = set(config) - CONFIG_KEYS
    if unknown:
        raise ValueError("Unsupported settings: " + ", ".join(sorted(unknown)))
    for key in CONFIG_KEYS - {"train_data", "validation_data", "output_model", "resume_model"}:
        if key not in config:
            raise ValueError(f"Missing setting: {key}")
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number")
        if key not in ("learning_rate", "gradient_clip") and (not isinstance(value, int) or not 0 <= value <= 2**31-1):
            raise ValueError(f"{key} must be a nonnegative integer <= 2^31-1")
    if not 259 <= config["vocab_size"] <= 1024 or not 2 <= config["context_length"] <= 1024:
        raise ValueError("Vocabulary must be 259–1024 and context 2–1024")
    if config["attention_heads"] <= 0 or config["embedding_dim"] <= 0 or config["embedding_dim"] % config["attention_heads"]:
        raise ValueError("Attention heads must divide the embedding width")
    if any(config[k] <= 0 for k in ("layers", "feed_forward_dim", "batch_size", "training_steps", "learning_rate", "gradient_clip")):
        raise ValueError("Architecture, batch size, steps, learning rate and gradient clip must be positive")
    for key in ("train_data", "validation_data", "output_model", "resume_model"):
        value = config.get(key, "")
        if not isinstance(value, str) or len(value.encode("utf-8")) >= 1024 or any(c in value for c in '\x00\n\r'):
            raise ValueError(f"Invalid {key} path")
    if not config.get("train_data") or not config.get("output_model"):
        raise ValueError("Training data and output model paths are required")
    for key in ("train_data", "validation_data") if check_files else ():
        for name in filter(None, config.get(key, "").split(",")):
            path = ROOT / name
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"Missing or empty data file: {name}")
    if check_files and config.get("resume_model"):
        info = model_info(ROOT / config["resume_model"])
        if not info["optimizer"]:
            raise ValueError("Resume requires an optimizer checkpoint, not the final inference model")
        for key, meta in (("embedding_dim", "width"), ("layers", "layers"), ("attention_heads", "heads"),
                          ("context_length", "context_length"), ("vocab_size", "vocab_size"), ("feed_forward_dim", "feed_forward_dim")):
            if config[key] != info[meta]:
                raise ValueError(f"Resume checkpoint does not match {key}")
    if check_output and (ROOT / config["output_model"]).exists():
        raise ValueError("Output model already exists. Choose a new output_model to preserve it.")
    return config
