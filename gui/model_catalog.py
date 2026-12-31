"""Model discovery and display metadata. Run on a worker using a snapshot of the search paths."""
from __future__ import annotations

import os
from pathlib import Path
from typing import NamedTuple

from . import capabilities, memory_use
from .gguf import (default_model_folders, read_gguf_info, supports_thinking,
                   thinking_can_turn_off, thinking_levels)
from .library import ModelLocations, record


def scan_models(models, folders, saved_paths, project, download, discover_models, discover_gguf, friendly):
    existing = {m["path"]:m for m in models}
    existing.update({m["path"]:m for m in discover_models()})
    folders = [Path(folder) for folder in folders]
    discovered = discover_gguf(default_model_folders() + folders) if folders else discover_gguf()
    existing.update({m["path"]:m for m in discovered})
    for saved in saved_paths:
        try: info = read_gguf_info(Path(saved))
        except (OSError, ValueError): continue
        found = existing.get(info["path"], {})
        kept = {k: found[k] for k in ("listed_path", "folder") if k in found}
        if "listed_path" in kept and not os.path.lexists(kept["listed_path"]): del kept["listed_path"]      # the link it was listed by is gone
        if "listed_path" not in kept and Path(saved) != Path(info["path"]): kept["listed_path"] = saved   # added through a link: the link is what is listed
        existing[info["path"]] = {**kept, **info}
    models = [dict(m) for m in existing.values() if Path(m["path"]).is_file()]
    directories = {}
    for info in models:
        if info.get("kind") == "gguf":                     # the projector beside a model is what lets it see pictures or speak
            found = capabilities.find_projector(info.get("listed_path") or info["path"], directories=directories)
            info["projector"] = str(found) if found else ""
    records = {}
    locations = ModelLocations(project, download, saved_paths)
    estimates = memory_use.EstimateCache()
    for info in models:
        path = info["path"]
        try:
            gguf = info.get("kind") == "gguf"
            if gguf:
                estimates.estimate(info)
            records[path] = record(info, locations=locations, title=None if gguf else friendly(path))
        except OSError:
            continue
    return models, records, estimates


class TemplateInfo(NamedTuple):
    stamp: float
    thinking: bool
    levels: tuple
    can_off: bool
    mentions_tools: bool | None


def template_info(path, stamp, read_chat_template):
    """Collect all template hints in one pass through the model metadata."""
    try:
        template = read_chat_template(Path(path))
    except (OSError, ValueError):
        return TemplateInfo(stamp, False, (), False, None)
    return TemplateInfo(stamp, supports_thinking(template), thinking_levels(template),
                        thinking_can_turn_off(template), "tools" in template)


def scan_templates(paths, thoughts, read_chat_template, cancelled):
    """Large vocabularies can precede the template. Never delay discovery on this walk."""
    result = {}
    for path in paths:
        if cancelled.is_set(): break
        try:
            stamp = Path(path).stat().st_mtime
        except OSError:
            continue
        if thoughts.get(path, (None,))[0] != stamp:
            result[path] = template_info(path, stamp, read_chat_template)
    return result
