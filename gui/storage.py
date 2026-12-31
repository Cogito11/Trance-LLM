"""Project-local history, model discovery, and training configuration checks."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import struct
import tempfile
import time
import uuid

from . import runtime


def set_home(path: Path):
    """Bind paths once the startup overlay has confirmed a writable home."""
    global ROOT, STATE, CHATS, TRAINING
    runtime.PROJECT = ROOT = path
    STATE = ROOT / "Settings"
    CHATS = ROOT / "Chats"
    TRAINING = ROOT / "Training"


set_home(runtime.PROJECT)


def _atomic_write(path: Path, data: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if isinstance(data, str) else "wb"
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode=mode, encoding="utf-8" if mode == "w" else None,
                                         dir=path.parent, delete=False) as f:
            temp = Path(f.name)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def atomic_text(path: Path, text: str) -> None:
    _atomic_write(path, text)


def atomic_bytes(path: Path, data: bytes) -> None:
    _atomic_write(path, data)


def atomic_json(path: Path, value) -> None:
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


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
    for path in sorted((ROOT / "Models").glob("*.bin")):
        try:
            info = model_info(path); info["listed_path"] = str(path)           # model_info follows links; deleting must know the link
            models.append(info)
        except (OSError, ValueError):
            continue
    return models


def new_chat(model: str = "") -> dict:
    return {"id": uuid.uuid4().hex, "created_at": time.time(), "title": "New conversation", "model": model, "messages": []}


def _image_names(message: dict) -> list[str]:
    return [i["file"] for i in message.get("images") or [] if isinstance(i, dict) and isinstance(i.get("file"), str)]


def audio_clips(message: dict) -> list[dict]:
    """Single clips use the original audio record. Multiple memos are ordered."""
    audio = message.get("audio")
    clips = audio if isinstance(audio, list) else [audio]
    return [clip for clip in clips if isinstance(clip, dict)]


def memo_names(message: dict) -> list[str]:
    """Only recordings from the user are prompt inputs. Generated speech stays in the player."""
    if message.get("role") != "user": return []
    return [clip["file"] for clip in audio_clips(message) if isinstance(clip.get("file"), str)]


def has_user_input(message: dict) -> bool:
    """Whether a user message has text or an attachment to answer."""
    return bool(str(message.get("content", "")).strip() or message.get("images")
                or message.get("files") or memo_names(message))


def file_entries(message: dict) -> list[dict]:
    """The files a message carries (history is data from disk, so anything malformed is skipped)."""
    return [{"file": f["file"], "name": str(f.get("name") or "file"), "chars": f["chars"] if isinstance(f.get("chars"), int) else 0,
             **({"text_file": f["text_file"]} if isinstance(f.get("text_file"), str) else {}),
             "path": f["path"] if isinstance(f.get("path"), str) else ""}
            for f in message.get("files") or [] if isinstance(f, dict) and isinstance(f.get("file"), str)]


def _picture_paths(message: dict) -> list[str]:
    """Where the pictures of a message were copied to in the chat's workspace."""
    return [i["path"] for i in message.get("images") or [] if isinstance(i, dict) and isinstance(i.get("path"), str)]


def is_unnamed(chat: dict) -> bool:
    """Whether a chat still has the name the app gave it: nobody, person or model, has named it."""
    if chat.get("named"): return False
    title = re.sub(r" \((?:copy|branch)(?: \d+)?\)$", "", str(chat.get("title", "")))
    if title in ("", "New conversation", "Temporary chat", "Picture chat", "File chat", "Voice memo", "Conversation"): return True
    first = next((m.get("content", "") for m in chat.get("messages", []) if m.get("role") == "user"), "")
    return title == " ".join(str(first).split())[:45]           # chats from before names were marked


def completed_context(messages: list[dict]) -> list[dict]:
    """The history later prompts carry: successful messages only, as strictly alternating user and assistant turns.

    Partial output stays visible in the chat but is left out: a reply that failed, was stopped or is still being written
    is dropped together with the message it answered. Messages can be deleted one at a time, so the list is not always
    question-and-answer pairs; the native engine insists on alternation and models' chat templates expect it, so
    neighbouring messages from the same side are joined into one turn (a question whose reply was deleted is asked
    together with the next question) and a reply left at the very start, whose question is gone, is not sent.
    The result may end with a question that has no reply yet; `prompt_messages` joins that to the new message.

    A message of yours may carry pictures. A turn that has any gets an ``images`` list of the stored file names, in
    order; the window turns those into what the model reads (or leaves them out for a model that cannot see). Text
    files are carried the same way, as ``files`` (see gui.documents), with ``picture_paths`` for workspace copies. A
    reply that is only speech (a text-to-speech model's) has no text to carry forward, so it is left out like a failed one."""
    turns: list[list] = []                       # [role, [parts]]; roles alternate; a part is (message index, text, image names, tool records)
    attached: dict[int, tuple[list, list, list]] = {}  # files, workspace picture paths and voice memos
    for i, message in enumerate(messages):
        role, text, images = message.get("role"), message.get("content"), _image_names(message)
        if role == "user":
            attached[i] = (file_entries(message), _picture_paths(message), memo_names(message))
            if not text and not images and not attached[i][0] and not attached[i][2]: continue
            if turns and turns[-1][0] == "user": turns[-1][1].append((i, text or "", images, []))
            else: turns.append(["user", [(i, text or "", images, [])]])
        elif role == "assistant":
            tools = [r for r in message.get("tools") or [] if isinstance(r, dict) and r.get("id") and r.get("name")]
            if message.get("status") == "complete" and (text or tools):        # a reply may be nothing but tool use
                if turns and turns[-1][0] == "assistant": turns[-1][1].append((i, text or "", [], tools))
                elif turns: turns.append(["assistant", [(i, text or "", [], tools)]])
            elif turns and turns[-1][0] == "user" and turns[-1][1][-1][0] == i - 1:
                turns[-1][1].pop()               # the message this reply was for goes with it
                if not turns[-1][1]: turns.pop()
    context = []
    for role, parts in turns:
        turn = {"role": role, "content": "\n\n".join(text for _, text, _, _ in parts if text)}
        images = [name for _, _, names, _ in parts for name in names]
        if images: turn["images"] = images
        for key, position in (("files", 0), ("picture_paths", 1), ("memos", 2)):
            found = [item for i, _, _, _ in parts if i in attached for item in attached[i][position]]
            if found: turn[key] = found
        records, offset = [], 0                  # tool records say where in their own reply they happened; joined replies shift
        for n, (_, text, _, tools) in enumerate(parts):
            records += [{**r, "at": offset + min(r.get("at", 0), len(text)), "round": f"{n}.{r.get('round', 0)}"} for r in tools]
            if text: offset += len(text) + 2
        if records: turn["tools"] = records
        context.append(turn)
    # Native protocol accepts at most 200 historic exchanges plus the current user.
    # Token-aware pruning happens in the engine, using the actual selected tokenizer.
    context = context[-400:]
    if context and context[0]["role"] != "user": context = context[1:]
    return context


def prompt_messages(messages: list[dict], text: str, images: list[str] = (), files: list[dict] = (),
                    picture_paths: list[str] = (), memos: list[str] = ()) -> list[dict]:
    """What is sent to the model for a new message: the history, then `text` (and any `images`, as stored file names,
    and `files`, as the message records them), still alternating and ending on a user turn."""
    context = completed_context(messages)
    attachments = (("images", images), ("files", files), ("picture_paths", picture_paths), ("memos", memos))
    if context and context[-1]["role"] == "user":    # a question still waiting for its reply joins the new one
        last = context[-1]
        joined = {"role": "user", "content": "\n\n".join(t for t in (last["content"], text) if t)}
        for key, new in attachments:
            if last.get(key) or new: joined[key] = [*last.get(key, []), *new]
        context[-1] = joined
        return context
    turn = {"role": "user", "content": text}
    for key, new in attachments:
        if new: turn[key] = list(new)
    return context + [turn]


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
        if type(value) not in (int, float) or (isinstance(value, float) and not math.isfinite(value)):
            raise ValueError(f"{key} must be a finite number")
        if key in ("learning_rate", "gradient_clip"):
            if not 0 < value <= 3.4028234663852886e38 or struct.unpack("f", struct.pack("f", value))[0] == 0:
                raise ValueError(f"{key} must be positive and representable in FP32")
        if key not in ("learning_rate", "gradient_clip") and (not isinstance(value, int) or not 0 <= value <= 2**31-1):
            raise ValueError(f"{key} must be a nonnegative integer <= 2^31-1")
    if not 259 <= config["vocab_size"] <= 1024 or not 2 <= config["context_length"] <= 1024:
        raise ValueError("Vocabulary must be 259–1024 and context 2–1024")
    if config["attention_heads"] <= 0 or config["embedding_dim"] <= 0 or config["embedding_dim"] % config["attention_heads"]:
        raise ValueError("Attention heads must divide the embedding width")
    if any(config[k] <= 0 for k in ("layers", "feed_forward_dim", "batch_size", "training_steps", "learning_rate", "gradient_clip")):
        raise ValueError("Architecture, batch size, steps, learning rate and gradient clip must be positive")
    for key, maximum in (("embedding_dim", 4096), ("layers", 64), ("feed_forward_dim", 16384)):
        if config[key] > maximum:
            raise ValueError(f"{key} must be at most {maximum}")
    widest = max(config["vocab_size"], config["embedding_dim"], config["feed_forward_dim"])
    if config["batch_size"] * config["context_length"] * widest > 2**31 - 1:
        raise ValueError("Batch dimensions exceed kernel indexing limits")
    for key in ("train_data", "validation_data", "output_model", "resume_model"):
        value = config.get(key, "")
        if not isinstance(value, str) or len(value.encode("utf-8")) >= 1024 or any(c in value for c in '\x00\n\r'):
            raise ValueError(f"Invalid {key} path")
    if not config.get("train_data") or not config.get("output_model"):
        raise ValueError("Training data and output model paths are required")
    for key in ("train_data", "validation_data"):
        if not config.get(key): continue
        for name in config[key].split(","):
            if not name.strip(): raise ValueError(f"Empty path in {key}")
            if not check_files: continue
            path = ROOT / name
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"Missing or empty data file: {name}")
    if check_files and config.get("resume_model"):
        info = model_info(ROOT / config["resume_model"])
        if not info["optimizer"]:
            raise ValueError("Resume requires an optimizer checkpoint, not the final inference model")
        if info["step"] + config["training_steps"] >= 2**64 - 1:
            raise ValueError("Checkpoint step budget overflows")
        for key, meta in (("embedding_dim", "width"), ("layers", "layers"), ("attention_heads", "heads"),
                          ("context_length", "context_length"), ("vocab_size", "vocab_size"), ("feed_forward_dim", "feed_forward_dim")):
            if config[key] != info[meta]:
                raise ValueError(f"Resume checkpoint does not match {key}")
    if check_output and any(os.path.lexists(ROOT / (config["output_model"] + suffix)) for suffix in ("", ".tok")):
        raise ValueError("Output model or tokenizer already exists. Choose a new output_model to preserve it.")
    return config
