"""CPU-only dataset checks and native training allocation estimates."""
from __future__ import annotations

import codecs
import math
import re

from . import storage
from .config_builder import parameter_count
from .training import EventTail, recent_runs

MARKER = re.compile("<user>|<assistant>|<eot>")


def training_bytes(c):
    """Count FP32 weights, gradients, Adam slots and cache_new in trance.cu."""
    layers, width, ff = c["layers"], c["embedding_dim"], c["feed_forward_dim"]
    rows = c["batch_size"] * c["context_length"]
    attention = c["attention_heads"] * c["context_length"]
    # Per layer: x, nine width buffers, dout, two FF buffers, attention and norms.
    per_layer = 11 * width + 2 * ff + attention + 4
    scratch = 11 * width + 2 * ff + attention + 2 * c["vocab_size"] + 4
    return 16 * parameter_count(c) + rows * (4 * (layers * per_layer + scratch) + 9)


def inspect_dataset(path, cancelled):
    """Stream through the markers, keeping an incomplete marker across reads."""
    counts = {"<user>": 0, "<assistant>": 0, "<eot>": 0, "conversations": 0}
    last, problems = None, 0
    tail, preview = "", ""
    decoder = codecs.getincrementaldecoder("utf-8-sig")()
    with path.open("rb") as stream:
        while not cancelled.is_set():
            data = stream.read(256 * 1024)
            text = tail + decoder.decode(data, final=not data)
            if "\0" in text: raise ValueError(f"{path.name} contains a null byte")
            cut = text.rfind("<", max(0, len(text) - 10)) if data else -1
            if cut >= 0 and ">" not in text[cut:]:
                text, tail = text[:cut], text[cut:]
            else: tail = ""
            if len(preview) < 1200: preview += text[:1200 - len(preview)]
            for match in MARKER.finditer(text):
                marker = match.group()
                counts[marker] += 1
                if marker == "<eot>" and last == "<assistant>": counts["conversations"] += 1
                if (marker == "<user>" and last == "<user>" or
                        marker == "<assistant>" and last != "<user>" or
                        marker == "<eot>" and last != "<assistant>"):
                    problems += 1
                last = marker
            if not data: break
    if last != "<eot>": problems += 1
    return counts, problems, preview


def inspect_config(config, cancelled):
    reports, warnings, errors = [], [], []
    seen = set()
    for split in ("train_data", "validation_data"):
        if not config.get(split): continue
        assistant = 0
        for name in config[split].split(","):
            if cancelled.is_set(): return
            path = storage.ROOT / name
            try:
                resolved = path.resolve()
                if resolved in seen: warnings.append(f"{name} is used more than once. Keep validation examples separate.")
                seen.add(resolved)
                counts, issues, preview = inspect_dataset(path, cancelled)
            except (OSError, UnicodeError, ValueError, RuntimeError) as error:
                errors.append(f"{name} · {error}")
                continue
            assistant += counts["<assistant>"]
            if issues: warnings.append(f"{name} · {issues} unexpected or missing turn separators")
            reports.append(f"{split} · {name}\n{counts['conversations']:,} conversations · "
                           f"{counts['<user>']:,} user turns · {counts['<assistant>']:,} assistant turns\n\n{preview}")
        if split == "train_data" and not assistant:
            errors.append("Training data needs at least one <assistant> turn.")
    return errors, warnings, reports


def run_metrics(cancelled):
    rows = []
    for run in recent_runs(limit=100):
        if cancelled.is_set(): break
        try:
            config = storage.read_json(run["dir"] / "config.json")
            if not isinstance(config, dict): continue
            tail = EventTail(run["dir"])
            values = {}
            while not cancelled.is_set():
                for event in tail.read(256 * 1024):
                    if event.get("event") != "progress": continue
                    for key in ("step", "train_loss", "valid_loss", "elapsed_seconds"):
                        value = event.get(key)
                        if type(value) in (float, int) and abs(value) < 1e18 and math.isfinite(value):
                            values[key] = round(value, 5)
                if not tail.more: break
            rows.append([run["dir"].name, run["model"], run["state"],
                         *(values.get(k, "—") for k in ("step", "train_loss", "valid_loss", "elapsed_seconds")),
                         *(config.get(k, "—") for k in ("layers", "embedding_dim", "batch_size", "learning_rate", "validation_data"))])
        except (OSError, ValueError, RecursionError): continue
    return rows

