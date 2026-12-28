"""The My models page's data: one uniform record for every model the app has found, Trance or GGUF.

No Qt in here. A record carries what the list shows (title, format, size, where it lives and where it came from) and
a ``facts`` list of (label, value) pairs for the details view.
"""
from __future__ import annotations

from pathlib import Path

from . import capabilities
from .gguf import SPLIT_PART, default_model_folders, helper_kind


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
    match = SPLIT_PART.match(path.name)
    if not match: return [path]
    parts = [path.with_name(f"{match['stem']}-{i:05d}-of-{match['count']}{path.suffix}") for i in range(1, int(match["count"]) + 1)]
    return [p for p in parts if p.is_file()] or [path]


def deletion_plan(info: dict) -> dict:
    """What deleting a model would remove: ``files`` (in the order to remove them), ``size`` in bytes and ``notes``.

    A model is every part of a split GGUF, or a Trance checkpoint with its ``.tok`` file. In the Hugging Face cache a
    model is a link to a stored blob, so both go. Any other link is removed by itself and its target is kept.
    """
    listed = Path(info.get("listed_path") or info["path"])
    if info.get("kind") == "gguf": entries = [p for p in shard_paths(listed) if p.exists() or p.is_symlink()]
    else:
        companion = ".json" if info.get("kind") == "piper" else ".tok"
        entries = [p for p in (listed, Path(str(listed) + companion)) if p.exists() or p.is_symlink()]
    real, links, notes = [], [], []
    for entry in entries:
        if not entry.is_symlink():
            real.append(entry); continue
        target = entry.resolve()
        repo = target.parent.parent                                            # <cache>/models--owner--name
        if info.get("kind") != "piper" and target.parent.name == "blobs" and entry.parent.resolve().is_relative_to(repo / "snapshots"):
            real.append(target)
            links += [p for p in sorted((repo / "snapshots").rglob("*")) if p.is_symlink() and p.resolve() == target]
            links.append(entry)
        else:
            links.append(entry)
            notes.append(f"{entry.name} is a link. Only the link is removed; the file it points to is kept.")
    if info.get("kind") == "gguf":
        try: companions = sorted(p.name for p in listed.parent.iterdir() if p.suffix.lower() == ".gguf" and helper_kind(p) and p not in entries)
        except OSError: companions = []
        if companions:
            shown = ", ".join(companions[:3]) + (f" and {len(companions) - 3} more" if len(companions) > 3 else "")
            notes.append(f"Companion files in this folder ({shown}) are kept, since other models may use them.")
    files = list(dict.fromkeys([*real, *links]))
    if listed in files: files.append(files.pop(files.index(listed)))          # the file the model is listed by goes last (see delete_files)
    size = sum(p.stat().st_size for p in files if p.is_file() and not p.is_symlink())
    return {"files": files, "size": size, "notes": notes}


def delete_files(files: list[Path], *, tidy: list[Path] = (), keep: list[Path] = ()) -> str:
    """Remove a model's files. Returns "" on success, or what went wrong.

    The last file is the one the model is listed by. It is only removed once all the others are, so a failure leaves
    the model listed and the rest of its parts can be deleted by trying again.

    Folders left empty are removed too, but only inside the ``tidy`` folders, and never those folders, the ``keep``
    folders (the places the app looks for models) or anything above them.
    """
    problems = []
    def remove(path: Path):
        try: path.unlink(missing_ok=True)
        except OSError as error: problems.append(f"Could not delete {path.name}: {error.strerror or error}.")
    for path in files[:-1]: remove(path)
    if files and not problems: remove(files[-1])
    elif files: problems.append("The model was kept, so you can try again.")
    roots, protected = [Path(r).resolve() for r in tidy], {Path(k).resolve() for k in keep}
    for folder in {path.parent.resolve() for path in files}:
        while folder not in protected and folder not in roots and any(folder.is_relative_to(root) for root in roots):
            try: folder.rmdir()
            except OSError: break
            folder = folder.parent
    return " ".join(problems)


def _resolved(path: str) -> str:
    try: return str(Path(path).resolve())
    except OSError: return str(path)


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
    if info["path"] in {_resolved(s) for s in saved}: return "Added manually"
    return "Other folder"


def record(info: dict, *, project_models: Path, download_folder: Path, saved: list[str], title: str | None = None) -> dict:
    """The display record for one model (the dict ``discover_models`` or ``discover_gguf`` produced)."""
    path = Path(info["path"])
    listed = Path(info.get("listed_path") or info["path"])
    source = source_of(info, project_models=project_models, download_folder=download_folder, saved=saved)
    if info.get("kind") == "piper":
        config = Path(str(listed) + ".json")
        size = listed.stat().st_size + (config.stat().st_size if config.is_file() else 0)
        return {"kind": "piper", "path": info["path"], "title": info["title"], "format": "Piper",
                "location": str(listed), "folder": str(listed.parent), "source": source, "size": size,
                "summary": ["Missing voice configuration" if info["incomplete"] else "ONNX voice"],
                "incomplete": info["incomplete"], "facts": [("Runtime", "Piper"), ("Voice", listed.name),
                ("Configuration", config.name if config.is_file() else "Missing")]}
    if info.get("kind") == "gguf":
        parts = shard_paths(listed)                 # a cache link keeps the part's name; the blob behind it does not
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
        abilities = capabilities.describe(capabilities.file_hints(info))       # what the projector beside it suggests; the loaded model's own answer is shown in the picker
        if info.get("projector"): facts.append(("Multimodal projector", Path(info["projector"]).name))
        if abilities: facts.append(("Abilities", ", ".join(abilities)))
        return {"kind": "gguf", "path": info["path"], "title": title or info["title"], "format": "GGUF" + (f" {quant}" if quant else ""),
                "size": size, "location": str(listed), "folder": str(listed.parent), "source": source, "removable": source == "Added manually",
                "summary": [p for p in (info.get("size_label"), f"{info['context_length']:,} token context" if info["context_length"] else "", *abilities) if p], "facts": facts}
    tok = Path(str(path) + ".tok")
    size = path.stat().st_size + (tok.stat().st_size if tok.is_file() else 0)
    contents = "Training checkpoint (weights and optimizer state)" if info.get("optimizer") else "Inference model (weights only)"
    facts = [("Format", "Trance native (.bin)"), ("Parameters", f"{info['parameters']:,}"), ("Context length", f"{info['context_length']:,} tokens"),
             ("Layers", f"{info['layers']:,}"), ("Embedding width", f"{info['width']:,}"), ("Attention heads", f"{info['heads']:,}"),
             ("Feed-forward width", f"{info['feed_forward_dim']:,}"), ("Vocabulary", f"{info['vocab_size']:,} tokens"),
             ("Training step", f"{info['step']:,}"), ("Contents", contents), ("Tokenizer file", tok.name if tok.is_file() else "Missing")]
    return {"kind": "trance", "path": info["path"], "title": title or path.stem, "format": "Trance", "size": size, "location": str(path),
            "folder": str(path.parent), "source": source, "removable": False, "summary": [f"{format_count(info['parameters'])} parameters", f"{info['context_length']:,} token context"],
            "facts": facts}
