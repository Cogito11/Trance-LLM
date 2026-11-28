"""The My models page's data: one uniform record for every model the app has found, Trance or GGUF.

No Qt in here. A record carries what the list shows (title, format, size, where it lives and where it came from) and
a ``facts`` list of (label, value) pairs for the details view.
"""
from __future__ import annotations

import re
from pathlib import Path

from .gguf import default_model_folders

_SPLIT = re.compile(r"^(?P<stem>.+)-(?P<index>\d{5})-of-(?P<count>\d{5})\.gguf$", re.IGNORECASE)


def format_size(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1000 or unit == "GB":
            return f"{size:.0f} {unit}" if unit in ("B", "KB") else f"{size:.1f} {unit}"
        size /= 1000
    return ""


def format_count(n: float) -> str:
    """A parameter count the way model names write it: 8.0B, 21.3M."""
    if n >= 1e9: return f"{n / 1e9:.1f}B"
    if n >= 1e6: return f"{n / 1e6:.1f}M"
    return f"{n:,.0f}"


def shard_paths(path: Path) -> list[Path]:
    """All the files of a model: just the file itself, or every part of a split GGUF that is present beside it."""
    match = _SPLIT.match(path.name)
    if not match: return [path]
    parts = [path.with_name(f"{match['stem']}-{i:05d}-of-{match['count']}.gguf") for i in range(1, int(match["count"]) + 1)]
    return [p for p in parts if p.is_file()] or [path]


def source_of(info: dict, *, project_models: Path, download_folder: Path, saved: list[str]) -> str:
    """Where a model came from, in words a person would use."""
    where = Path(info.get("listed_path") or info["path"])
    home = Path.home()
    def inside(folder: Path) -> bool:
        try: where.resolve().relative_to(folder.resolve()); return True
        except (ValueError, OSError): return False
    if inside(download_folder) and download_folder != project_models: return "Downloaded in Trance LLM"
    if inside(project_models): return "Project models folder"
    if inside(home / ".lmstudio" / "models") or inside(home / ".cache" / "lm-studio" / "models"): return "LM Studio"
    if any("huggingface" in str(f) and inside(f) for f in default_model_folders()): return "Hugging Face cache"
    if info["path"] in saved: return "Added manually"
    return "Other folder"


def record(info: dict, *, project_models: Path, download_folder: Path, saved: list[str], title: str | None = None) -> dict:
    """The display record for one model (the dict ``discover_models`` or ``discover_gguf`` produced)."""
    path = Path(info["path"])
    listed = Path(info.get("listed_path") or info["path"])
    source = source_of(info, project_models=project_models, download_folder=download_folder, saved=saved)
    if info.get("kind") == "gguf":
        parts = shard_paths(path)
        size = sum(p.stat().st_size for p in parts if p.is_file()) or info["size_bytes"]
        quant = info.get("quantization") or ""
        facts = [("Format", f"GGUF (version {info['gguf_version']})" if info.get("gguf_version") else "GGUF"), ("Quantization", quant or "Not stated"),
                 ("Architecture", info["architecture"]), ("Parameters", info.get("size_label") or "Not stated"),
                 ("Context length", f"{info['context_length']:,} tokens" if info["context_length"] else "Not stated")]
        if info.get("layers"): facts.append(("Layers", f"{info['layers']:,}"))
        if info.get("width"): facts.append(("Embedding width", f"{info['width']:,}"))
        if info.get("heads"): facts.append(("Attention heads", f"{info['heads']:,}"))
        if info.get("experts"): facts.append(("Experts", f"{info['experts']:,}"))
        for label, key in (("License", "license"), ("Fine-tune", "finetune"), ("Organization", "organization"), ("Quantized by", "quantized_by")):
            if info.get(key): facts.append((label, info[key]))
        facts += [("Files", f"{len(parts)} parts" if len(parts) > 1 else "1 file"), ("Tensors", f"{info['tensor_count']:,}") if info.get("tensor_count") else ("Tensors", "Not stated")]
        return {"kind": "gguf", "path": info["path"], "title": title or info["title"], "format": "GGUF" + (f" {quant}" if quant else ""),
                "size": size, "location": str(listed), "folder": str(listed.parent), "source": source,
                "summary": [p for p in (info.get("size_label"), f"{info['context_length']:,} token context" if info["context_length"] else "") if p], "facts": facts}
    tok = Path(str(path) + ".tok")
    size = path.stat().st_size + (tok.stat().st_size if tok.is_file() else 0)
    contents = "Training checkpoint (weights and optimizer state)" if info.get("optimizer") else "Inference model (weights only)"
    facts = [("Format", "Trance native (.bin)"), ("Parameters", f"{info['parameters']:,}"), ("Context length", f"{info['context_length']:,} tokens"),
             ("Layers", f"{info['layers']:,}"), ("Embedding width", f"{info['width']:,}"), ("Attention heads", f"{info['heads']:,}"),
             ("Feed-forward width", f"{info['feed_forward_dim']:,}"), ("Vocabulary", f"{info['vocab_size']:,} tokens"),
             ("Training step", f"{info['step']:,}"), ("Contents", contents), ("Tokenizer file", tok.name if tok.is_file() else "Missing")]
    return {"kind": "trance", "path": info["path"], "title": title or path.stem, "format": "Trance", "size": size, "location": str(path),
            "folder": str(path.parent), "source": source, "summary": [f"{format_count(info['parameters'])} parameters", f"{info['context_length']:,} token context"],
            "facts": facts}
