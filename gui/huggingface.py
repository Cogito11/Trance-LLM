"""Talking to Hugging Face: searching for GGUF models, listing a repository's files, and downloading them.

No Qt in here, so it can be tested against a local fake server (``base`` is a parameter everywhere; the default is
the real site). The app makes no network requests on its own: nothing here runs until the person searches or presses
Download on the Find models page.

What is used from the Hub API (documented at huggingface.co/docs/hub/api):

* ``GET /api/models?search=...&filter=gguf&sort=...`` lists repositories (JSON array; ``id``, ``downloads``, ``likes``...).
* ``GET /api/models/{repo}/tree/main?recursive=true`` lists files with their size and, for large files, the LFS
  ``oid``, which is the file's SHA-256.
* ``GET /{repo}/resolve/main/{path}`` downloads a file (redirecting to a CDN; supports ``Range`` so a download can resume).

Downloads go to ``<folder>/<owner>/<repo>/<path in repo>.part`` and are renamed into place only once complete and,
when the Hub gave a hash, verified. Every name that comes from the network is checked before it is used as a path.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import APP_VERSION

HUB = "https://huggingface.co"
TIMEOUT = 30
SORTS = {"Most downloaded": "downloads", "Most liked": "likes", "Recently updated": "lastModified"}

_REPO = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}/[A-Za-z0-9][\w.-]{0,95}$")
_SHARD = re.compile(r"-(\d{5})-of-(\d{5})(?=\.gguf$)", re.IGNORECASE)
_QUANT = re.compile(r"(?:^|[-_.])((?:UD-)?(?:IQ|Q)\d(?:_[A-Z0-9]+)*|BF16|F16|F32|MXFP4)(?=[-_.]|$)", re.IGNORECASE)


class HubError(Exception):
    """Something went wrong talking to Hugging Face; the message is written for the person to read."""


class DownloadCancelled(Exception):
    """The person stopped a download. Whatever was fetched so far is kept so it can resume."""


@dataclass
class Repo:
    id: str
    downloads: int = 0
    likes: int = 0
    updated: str = ""
    tags: list[str] = field(default_factory=list)


@dataclass
class RepoFile:
    path: str                       # relative to the repository root, "/"-separated
    size: int
    sha256: str = ""                # "" when the Hub did not report one


@dataclass
class Variant:
    """One downloadable choice: usually a single .gguf file, or all the parts of a split model together."""
    label: str                      # the quantization ("Q4_K_M"), or the file name when there is none to read
    files: list[RepoFile]

    @property
    def size(self) -> int: return sum(f.size for f in self.files)
    @property
    def key(self) -> str: return self.files[0].path


# --- naming and checks --------------------------------------------------------------------------------------------

def valid_repo_id(repo_id: str) -> bool:
    return bool(_REPO.match(repo_id or "")) and ".." not in repo_id


def safe_relative(path: str) -> Path:
    """A repository path as a relative filesystem path, refusing anything that could escape the destination folder."""
    parts = path.split("/")
    if not path or path.startswith("/") or "\\" in path or "\x00" in path or any(p in ("", ".", "..") for p in parts):
        raise HubError(f"Refusing an unsafe file name from the server: {path!r}")
    return Path(*parts)


def quantization(filename: str) -> str:
    found = _QUANT.search(Path(filename).name)
    return found.group(1).upper() if found else ""


def format_count(n: int) -> str:
    for limit, unit in ((1_000_000_000, "B"), (1_000_000, "M"), (1_000, "K")):
        if n >= limit: return f"{n / limit:.1f}".rstrip("0").rstrip(".") + unit
    return str(n)


# --- requests -----------------------------------------------------------------------------------------------------

def _request(url: str, headers: dict | None = None):
    request = urllib.request.Request(url, headers={"User-Agent": f"TranceLLM/{APP_VERSION}", **(headers or {})})
    try:
        return urllib.request.urlopen(request, timeout=TIMEOUT)
    except urllib.error.HTTPError as error:
        raise HubError(_http_message(error.code)) from error
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        reason = getattr(error, "reason", error)
        raise HubError(f"Could not reach Hugging Face ({reason}). Check your internet connection.") from error


def _http_message(code: int) -> str:
    return {401: "This model needs a Hugging Face login (it is gated), which this app cannot do yet. Accept its terms on huggingface.co and download it there.",
            403: "Hugging Face refused the request. The model may be gated or private.",
            404: "Hugging Face does not have that model or file.",
            429: "Hugging Face is limiting requests from this connection. Wait a minute and try again."}.get(
        code, f"Hugging Face returned an error (HTTP {code}).")


def _json(url: str):
    with _request(url) as response:
        try:
            return json.loads(response.read().decode("utf-8")), response.headers.get("Link", "")
        except (ValueError, UnicodeDecodeError) as error:
            raise HubError("Hugging Face sent a reply this app could not read.") from error


# --- search and files ---------------------------------------------------------------------------------------------

def search(query: str = "", sort: str = "downloads", limit: int = 30, *, base: str = HUB) -> list[Repo]:
    """GGUF repositories matching ``query`` (everything, most popular first, when it is empty)."""
    params = {"filter": "gguf", "sort": sort if sort in SORTS.values() else "downloads", "direction": "-1", "limit": str(limit)}
    if query.strip(): params["search"] = query.strip()
    data, _ = _json(f"{base}/api/models?{urllib.parse.urlencode(params)}")
    if not isinstance(data, list): raise HubError("Hugging Face sent an unexpected reply.")
    repos = []
    for item in data:
        repo_id = item.get("id") or item.get("modelId") or ""
        if not valid_repo_id(repo_id): continue
        repos.append(Repo(repo_id, int(item.get("downloads") or 0), int(item.get("likes") or 0),
                          str(item.get("lastModified") or item.get("createdAt") or "")[:10],
                          [t for t in item.get("tags", []) if isinstance(t, str)]))
    return repos


def list_files(repo_id: str, *, base: str = HUB) -> list[RepoFile]:
    """Every file in the repository's main branch (follows the Hub's paging)."""
    if not valid_repo_id(repo_id): raise HubError("That is not a valid model name.")
    url, files = f"{base}/api/models/{repo_id}/tree/main?recursive=true", []
    for _ in range(10):
        data, link = _json(url)
        if not isinstance(data, list): raise HubError("Hugging Face sent an unexpected reply.")
        for item in data:
            if item.get("type") != "file": continue
            lfs = item.get("lfs") or {}
            files.append(RepoFile(str(item.get("path", "")), int(lfs.get("size") or item.get("size") or 0), str(lfs.get("oid") or "")))
        following = re.search(r'<([^>]+)>;\s*rel="next"', link or "")
        if not following: break
        url = following.group(1)
    return files


def variants(files: list[RepoFile]) -> list[Variant]:
    """Group a repository's .gguf files into downloadable choices, smallest first.

    Split models (``name-00001-of-00003.gguf``) become one choice with all their parts. Multimodal projector
    files (``mmproj-*``) are left out: this app runs text models.
    """
    groups: dict[tuple[str, str], list[RepoFile]] = {}
    for file in files:
        name = Path(file.path).name
        if not name.lower().endswith(".gguf") or name.lower().startswith("mmproj"): continue
        base = _SHARD.sub("", name)
        groups.setdefault((str(Path(file.path).parent), base), []).append(file)
    result = []
    for (_folder, base), parts in groups.items():
        parts.sort(key=lambda f: f.path)
        shard = _SHARD.search(parts[0].path)
        if shard and len(parts) != int(shard.group(2)): continue        # an incomplete set cannot be loaded
        result.append(Variant(quantization(base) or Path(base).stem, parts))
    return sorted(result, key=lambda v: (v.size, v.label))


# --- downloading --------------------------------------------------------------------------------------------------

def destination(root: Path, repo_id: str, file: RepoFile) -> Path:
    """Where a file lands: ``<root>/<owner>/<repo>/<path>``, guaranteed to be inside ``root``."""
    if not valid_repo_id(repo_id): raise HubError("That is not a valid model name.")
    target = (Path(root) / repo_id / safe_relative(file.path)).resolve()
    if not target.is_relative_to(Path(root).resolve()): raise HubError(f"Refusing an unsafe file name from the server: {file.path!r}")
    if target.suffix.lower() != ".gguf": raise HubError("Only .gguf files are downloaded.")
    return target


def local_state(repo_id: str, variant: Variant, root: Path) -> tuple[str, int]:
    """("done" | "partial" | "none", bytes already on disk) for a variant, so the button can say Download, Resume or Downloaded."""
    have, complete = 0, True
    for file in variant.files:
        target = destination(root, repo_id, file)
        if target.is_file() and (not file.size or target.stat().st_size == file.size):
            have += target.stat().st_size; continue
        complete = False
        part = target.with_name(target.name + ".part")
        if part.is_file(): have += min(part.stat().st_size, file.size or part.stat().st_size)
    if complete: return "done", have
    return ("partial" if have else "none"), have


def download(repo_id: str, variant: Variant, root: Path, progress: Callable[[int, int], None],
             cancelled: Callable[[], bool], *, base: str = HUB) -> list[Path]:
    """Download every file of a variant, resuming partial files. Returns the final paths.

    ``progress(done, total)`` is called as bytes arrive. Raises DownloadCancelled (partial files are kept) or HubError.
    """
    targets = [(file, destination(root, repo_id, file)) for file in variant.files]
    total = variant.size
    remaining = sum(f.size - (t.with_name(t.name + ".part").stat().st_size if t.with_name(t.name + ".part").is_file() else 0)
                    for f, t in targets if not (t.is_file() and (not f.size or t.stat().st_size == f.size)))
    anchor = Path(root)
    while not anchor.exists() and anchor != anchor.parent: anchor = anchor.parent
    if shutil.disk_usage(anchor).free < remaining + (256 << 20):
        raise HubError(f"Not enough free disk space: this needs about {remaining / 1e9:.1f} GB more.")
    done, finished = 0, []
    for file, target in targets:
        if target.is_file() and (not file.size or target.stat().st_size == file.size):
            done += target.stat().st_size; finished.append(target); progress(done, total); continue
        target.parent.mkdir(parents=True, exist_ok=True)
        _fetch(repo_id, file, target, lambda n, base_done=done: progress(base_done + n, total), cancelled, base)
        done += file.size or target.stat().st_size; finished.append(target)
    return finished


def _fetch(repo_id: str, file: RepoFile, target: Path, progress: Callable[[int], None], cancelled: Callable[[], bool], base: str):
    part = target.with_name(target.name + ".part")
    have = part.stat().st_size if part.is_file() else 0
    if file.size and have > file.size: part.unlink(); have = 0
    hasher = hashlib.sha256() if file.sha256 else None
    url = f"{base}/{repo_id}/resolve/main/{urllib.parse.quote(file.path)}"
    got = have
    if file.size and have == file.size:                 # a complete .part file (the rename never happened): just verify it
        if hasher:
            with part.open("rb") as existing:
                while block := existing.read(1 << 20): hasher.update(block)
    else:
        with _request(url, {"Range": f"bytes={have}-"} if have else None) as response:
            if have and response.status != 206:         # the server ignored the range: start over rather than corrupt the file
                have = got = 0
            if hasher and have:
                with part.open("rb") as existing:
                    while block := existing.read(1 << 20): hasher.update(block)
            with part.open("ab" if have else "wb") as out:
                while True:
                    if cancelled(): raise DownloadCancelled()
                    try: block = response.read(1 << 20)
                    except (OSError, TimeoutError) as error: raise HubError(f"The download was interrupted ({error}). Press Resume to continue.") from error
                    if not block: break
                    out.write(block); got += len(block)
                    if hasher: hasher.update(block)
                    progress(got)
    if file.size and got != file.size:
        raise HubError("The download ended early. Press Resume to continue.")
    if hasher and hasher.hexdigest() != file.sha256:
        part.unlink(missing_ok=True)
        raise HubError("The downloaded file did not match its published checksum, so it was discarded. Please try again.")
    part.replace(target)
