"""Talking to Hugging Face: searching for GGUF models, listing a repository's files, and downloading them.

No Qt in here, so it can be tested against a local fake server (``base`` is a parameter everywhere; the default is
the real site). The app makes no network requests on its own: nothing here runs until the person searches or presses
Download on the Find models page.

What is used from the Hub API (documented at huggingface.co/docs/hub/api):

* ``GET /api/models?search=...&filter=gguf&sort=...`` lists repositories (JSON array; ``id``, ``downloads``, ``likes``...).
  ``pipeline_tag``, ``author``, ``num_parameters`` and ``gated`` narrow it, ``expand[]`` asks for more fields (``gguf`` carries the
  parameter count, architecture and context length), and the ``Link`` header points to the next page.
  ``search`` only matches text that appears as written in the repository name, so a query of several words is sent as
  its most telling word and the rest are checked here (see :func:`parse_query`).
* ``GET /api/models/{repo}`` describes one repository, for a pasted link or ``owner/name``.
* ``GET /api/models/{repo}/tree/main?recursive=true`` lists files with their size and, for large files, the LFS
  ``oid``, which is the file's SHA-256.
* ``GET /{repo}/resolve/main/{path}`` downloads a file (redirecting to a CDN; supports ``Range`` so a download can resume).

Downloads go to ``<folder>/<owner>/<repo>/<path in repo>.part`` and are renamed into place only once complete and,
when the Hub gave a hash, verified. Every name that comes from the network is checked before it is used as a path.
"""
from __future__ import annotations

import hashlib
import http.client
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
from .capabilities import STT, TTS, MOONSHINE_NOTICE, WHISPER_NOTICE, pick_projector, speech_tasks
from .gguf import SPLIT_PART, helper_kind

HUB = "https://huggingface.co"
SPEECH_TASKS = {STT: "Speech to text (STT)", TTS: "Text to speech (TTS)"}
TIMEOUT = 30
SORTS = {"Most downloaded": "downloads", "Trending": "trendingScore", "Most liked": "likes", "Recently updated": "lastModified"}
PAGE_SIZE = 30
_FILTER_PAGE_SIZE = 100          # when words are checked here, fetch more at a time so enough survive
_FILTER_PAGES = 3                # ...and look at most this many pages before handing back what was found
_EXPAND = ("downloads", "likes", "lastModified", "gated", "tags", "pipeline_tag", "gguf")

_REPO = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}/[A-Za-z0-9][\w.-]{0,95}$")
_QUANT_WORD = re.compile(r"^(?:ud-)?(?:i?q\d(?:_[a-z0-9]+)*|bf16|f16|f32|mxfp4)$")
_SIZE_WORD = re.compile(r"^\d+(?:\.\d+)?[bm]$")
_GENERIC_WORDS = {"instruct", "chat", "it", "base", "model", "coder", "code", "reasoning", "thinking", "vision", "distill",
                  "mini", "small", "medium", "large", "uncensored", "abliterated"}      # in too many names to lead a search
_PARAMS_IN_NAME = re.compile(r"(?<![A-Za-z0-9.])(?:(\d+)x)?(\d+(?:\.\d+)?)([BbMm])(?![A-Za-z0-9])")
_QUANT = re.compile(r"(?:^|[-_.])((?:UD-)?(?:IQ|Q)\d(?:_[A-Z0-9]+)*|BF16|F16|F32|MXFP4)(?=[-_.]|$)", re.IGNORECASE)


class HubError(Exception):
    """Something went wrong talking to Hugging Face; the message is written for the person to read."""

    def __init__(self, message: str, code: int = 0):
        super().__init__(message)
        self.code = code                    # the HTTP status, when there was one


class DownloadCancelled(Exception):
    """The person stopped a download. Whatever was fetched so far is kept so it can resume."""


@dataclass
class Repo:
    id: str
    downloads: int = 0
    likes: int = 0
    updated: str = ""
    tags: list[str] = field(default_factory=list)
    params: int = 0                 # parameter count; 0 when neither the Hub nor the name says
    architecture: str = ""
    context: int = 0                # longest context the model was built for, in tokens
    pipeline: str = ""              # the Hub's task name, such as "text-generation"
    license: str = ""
    gated: bool = False             # needs a Hugging Face login, so it cannot be downloaded here

    @property
    def author(self) -> str: return self.id.split("/")[0]

    @property
    def whisper(self) -> bool:
        return (self.author.lower() == "handy-computer" or "transcribe.cpp" in self.tags) and (
            self.architecture.lower() == "whisper" or self.name.lower().startswith("whisper-"))

    @property
    def moonshine(self) -> bool:
        return self.architecture.lower() == "moonshine_streaming" or (
            self.author.lower() == "handy-computer" and self.name.lower().startswith("moonshine-streaming-"))

    @property
    def runtime_notice(self) -> str:
        """Use the GGUF architecture first. Some publishers supply only a name and tags."""
        if self.moonshine: return MOONSHINE_NOTICE
        if self.architecture:
            return WHISPER_NOTICE if self.architecture.lower() == "whisper" else ""
        if re.search(r"(?:^|[-_. ])whisper(?:$|[-_. \d])", self.name, re.I) and (
                self.pipeline in ("", STT) or "transcribe.cpp" in self.tags or "whisper.cpp" in self.tags):
            return WHISPER_NOTICE
        return ""

    @property
    def name(self) -> str:
        """The repository name without the "-GGUF" every one of them ends with."""
        short = self.id.split("/")[-1]
        return re.sub(r"[-_.]gguf$", "", short, flags=re.IGNORECASE) or short


@dataclass
class Page:
    repos: list[Repo]
    next_url: str = ""              # where the following page is; "" when this was the last


@dataclass
class Query:
    """What a person typed into the search box, taken apart."""
    repo_id: str = ""               # set when they pasted a link or wrote "owner/name"
    term: str = ""                  # the one word sent to the Hub
    words: tuple[str, ...] = ()     # the other words, which every result must also contain
    quant: str = ""                 # a file format they asked for, such as "Q5_K_M" or "Q4"


@dataclass
class RepoFile:
    path: str                       # relative to the repository root, "/"-separated
    size: int
    sha256: str = ""                # "" when the Hub did not report one


@dataclass
class Variant:
    """One downloadable choice: usually a single .gguf file, or all the parts of a split model together.

    ``companions`` is the multimodal projector (``mmproj-*.gguf``) that lets the model see pictures or speak. It is not
    part of the model, so the row does not count it as a part, but it is downloaded, checked and resumed with it.
    """
    label: str                      # the quantization ("Q4_K_M"), or the file name when there is none to read
    files: list[RepoFile]
    companions: list[RepoFile] = field(default_factory=list)

    @property
    def all_files(self) -> list[RepoFile]: return [*self.files, *self.companions]
    @property
    def size(self) -> int: return sum(f.size for f in self.all_files)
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


def parse_query(text: str) -> Query:
    """Take apart a search: a pasted link or ``owner/name``, or words, possibly with a file format among them."""
    text = text.strip()
    link = re.match(r"^(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)/([^/\s?#]+/[^/\s?#]+)", text, re.IGNORECASE)
    if link and valid_repo_id(link.group(1)): return Query(repo_id=link.group(1), term=link.group(1))
    if valid_repo_id(text): return Query(repo_id=text, term=text)
    quant, words = "", []
    for word in text.split():
        lower = word.lower()
        if _QUANT_WORD.match(lower): quant = word.upper()
        elif lower != "gguf": words.append(word)             # every result is GGUF already
    if not words: return Query(quant=quant)
    # Send the first word that names something (people lead with the family: "qwen 7b instruct"). Words found in
    # countless names come after it, and sizes or bare numbers last.
    term = sorted(words, key=lambda w: (_is_size(w), w.lower() in _GENERIC_WORDS))[0]
    rest = list(words); rest.remove(term)
    return Query(term=term, words=tuple(rest), quant=quant)


def _is_size(word: str) -> bool:
    return bool(_SIZE_WORD.match(word.lower())) or word.replace(".", "").isdigit()


def matches(repo_id: str, words: tuple[str, ...]) -> bool:
    """Whether a repository name contains every word, ignoring case and how the name is punctuated."""
    plain = repo_id.lower()
    squashed = re.sub(r"[-_\s]", "", plain)
    for word in (w.lower() for w in words):
        if _SIZE_WORD.match(word):                           # "7b" must not match "17b" or "1.7b"
            if not re.search(rf"(?<![\d.]){re.escape(word)}(?![a-z0-9])", plain): return False
        elif re.sub(r"[-_\s]", "", word) not in squashed: return False
    return True


def params_from_name(repo_id: str) -> int:
    """The parameter count a model name states ("8B", "1.7B", "8x7B", "135M"), or 0."""
    found = _PARAMS_IN_NAME.search(repo_id.split("/")[-1])
    if not found: return 0
    experts, number, unit = found.groups()
    return int(float(number) * int(experts or 1) * (1e9 if unit.lower() == "b" else 1e6))


# --- requests -----------------------------------------------------------------------------------------------------

def _request(url: str, headers: dict | None = None):
    request = urllib.request.Request(url, headers={"User-Agent": f"TranceLLM/{APP_VERSION}", **(headers or {})})
    try:
        return urllib.request.urlopen(request, timeout=TIMEOUT)
    except urllib.error.HTTPError as error:
        error.close()
        raise HubError(_http_message(error.code), error.code) from error
    except (OSError, http.client.HTTPException) as error:
        reason = getattr(error, "reason", error)
        raise HubError(f"Could not reach Hugging Face ({reason}). Check your internet connection.") from error


def _http_message(code: int) -> str:
    return {401: "This model needs a Hugging Face login (it is gated), which this app cannot do yet. Accept its terms on huggingface.co and download it there.",
            403: "Hugging Face refused the request. The model may be gated or private.",
            404: "Hugging Face does not have that model or file.",
            429: "Hugging Face is limiting requests from this connection. Wait a minute and try again."}.get(
        code, f"Hugging Face returned an error (HTTP {code}).")


MAX_REPLY = 16 << 20            # no real listing comes near this; a bigger reply is a broken or hostile server


def _json(url: str):
    with _request(url) as response:
        try:
            body = response.read(MAX_REPLY + 1)
            if len(body) > MAX_REPLY: raise HubError("Hugging Face sent a reply far larger than any real one, so it was ignored.")
            return json.loads(body.decode("utf-8")), response.headers.get("Link", "")
        except (ValueError, UnicodeDecodeError) as error:
            raise HubError("Hugging Face sent a reply this app could not read.") from error


# --- search and files ---------------------------------------------------------------------------------------------

def _repo(item) -> Repo | None:
    """One repository from the Hub's JSON, or None when it is not one this app should show."""
    if not isinstance(item, dict): return None
    repo_id = item.get("id") or item.get("modelId") or ""
    if not valid_repo_id(repo_id): return None
    tags = [t for t in item.get("tags") or [] if isinstance(t, str)]
    gguf = item.get("gguf") if isinstance(item.get("gguf"), dict) else {}
    def number(value) -> int:
        return int(value) if isinstance(value, (int, float)) and value > 0 else 0
    return Repo(repo_id, number(item.get("downloads")), number(item.get("likes")),
                str(item.get("lastModified") or item.get("createdAt") or "")[:10], tags,
                params=number(gguf.get("total")) or params_from_name(repo_id),
                architecture=str(gguf.get("architecture") or ""), context=number(gguf.get("context_length")),
                pipeline=str(item.get("pipeline_tag") or ""),
                license=next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), ""),
                gated=bool(item.get("gated")))


def _described(url: str, params: list[tuple[str, str]]):
    """GET ``url`` asking for the extra fields; fall back to the plain reply if the Hub will not take the request."""
    extra = [("expand[]", name) for name in _EXPAND]
    join = lambda pairs: url + ("?" + urllib.parse.urlencode(pairs) if pairs else "")
    try:
        return _json(join(params + extra))
    except HubError as error:
        if error.code != 400: raise
        return _json(join(params))


def matches_task(repo: Repo, task: str) -> bool:
    """Prefer the publisher's task labels. Some multimodal releases only have a chat label."""
    if not task: return True
    if repo.whisper or repo.moonshine: return task == STT
    if repo.runtime_notice: return False
    if task == repo.pipeline or task in repo.tags: return True
    if repo.pipeline in SPEECH_TASKS: return False
    return task in speech_tasks(repo.name, repo.architecture)


def search_page(query: str = "", sort: str = "downloads", *, author: str = "", min_params: int = 0, max_params: int = 0,
                hide_gated: bool = False, task: str = "", limit: int = PAGE_SIZE, after: str = "", base: str = HUB) -> Page:
    """One page of GGUF repositories matching ``query`` and the filters. ``after`` is a previous page's ``next_url``."""
    wanted = parse_query(query)
    words = () if wanted.repo_id else wanted.words
    params = [("filter", "gguf"), ("sort", sort if sort in SORTS.values() else "downloads"), ("direction", "-1"),
              ("limit", str(max(limit, _FILTER_PAGE_SIZE) if words else limit))]
    if wanted.term: params.append(("search", wanted.term))
    if task: params.append(("pipeline_tag", task))
    if author: params.append(("author", author))
    if hide_gated: params.append(("gated", "false"))
    sizes = [f"{label}:{_count_for_query(value)}" for label, value in (("min", min_params), ("max", max_params)) if value]
    if sizes: params.append(("num_parameters", ",".join(sizes)))

    def keep(repo: Repo) -> bool:
        # The filters are checked again here, so a result never contradicts what is selected on screen.
        if not matches_task(repo, task): return False
        if words and not matches(repo.id, words): return False
        if author and repo.author.lower() != author.lower(): return False
        if hide_gated and repo.gated: return False
        if repo.params and ((min_params and repo.params < min_params) or (max_params and repo.params > max_params)): return False
        return True

    repos, url = [], after
    for _ in range(_FILTER_PAGES):
        data, link = _json(url) if url else _described(f"{base}/api/models", params)
        if not isinstance(data, list): raise HubError("Hugging Face sent an unexpected reply.")
        repos += [repo for repo in map(_repo, data) if repo and keep(repo)]
        following = re.search(r'<([^>]+)>;\s*rel="next"', link or "")
        url = following.group(1) if following and following.group(1).startswith(base + "/") else ""
        if not url or not (words or task) or len(repos) >= min(10, limit): break

    # A named model may be published as multimodal or lack a task tag. Try its name once
    # without the server-side task restriction, still checking each result locally.
    if task and wanted.term and not after and not repos and not url:
        data, _ = _described(f"{base}/api/models", [(k, v) for k, v in params if k != "pipeline_tag"])
        if isinstance(data, list):
            repos = [repo for repo in map(_repo, data) if repo and keep(repo)]

    # Few hits: the word sent may have been the wrong one to lead with, so also ask for the next telling word.
    # (``keep`` reads ``words``, so replacing it here makes the second reply be checked for the first word instead.)
    others = [w for w in words if not _is_size(w)]
    if others and not after and len(repos) < 10:
        second = [(k, others[0] if k == "search" else v) for k, v in params]
        words = (wanted.term,) + tuple(w for w in words if w != others[0])
        data, _ = _described(f"{base}/api/models", second)
        if isinstance(data, list):
            seen = {repo.id for repo in repos}
            repos += [repo for repo in map(_repo, data) if repo and repo.id not in seen and keep(repo)]
            order = {"downloads": "downloads", "likes": "likes", "lastModified": "updated"}.get(sort)
            if order: repos.sort(key=lambda repo: getattr(repo, order), reverse=True)
    return Page(repos, url)


def _count_for_query(n: int) -> str:
    return f"{round(n / 1e9, 1):g}B" if n >= 1e9 else f"{round(n / 1e6)}M"


def search(query: str = "", sort: str = "downloads", limit: int = PAGE_SIZE, *, base: str = HUB) -> list[Repo]:
    """The first page of GGUF repositories matching ``query`` (everything, most popular first, when it is empty)."""
    return search_page(query, sort, limit=limit, base=base).repos


def get_repo(repo_id: str, *, base: str = HUB) -> Repo:
    """One repository by its exact name."""
    if not valid_repo_id(repo_id): raise HubError("That is not a valid model name.")
    data, _ = _described(f"{base}/api/models/{repo_id}", [])
    repo = _repo(data)
    if repo is None: raise HubError("Hugging Face sent an unexpected reply.")
    return repo


def list_files(repo_id: str, *, base: str = HUB) -> list[RepoFile]:
    """Every file in the repository's main branch (follows the Hub's paging)."""
    if not valid_repo_id(repo_id): raise HubError("That is not a valid model name.")
    url, files = f"{base}/api/models/{repo_id}/tree/main?recursive=true", []
    for _ in range(10):
        data, link = _json(url)
        if not isinstance(data, list): raise HubError("Hugging Face sent an unexpected reply.")
        for item in data:
            if not isinstance(item, dict) or item.get("type") != "file": continue
            lfs = item.get("lfs") or {}
            if not isinstance(lfs, dict): raise HubError("Unexpected file metadata from Hugging Face.")
            size = lfs.get("size") or item.get("size") or 0
            if type(size) is not int or size < 0: raise HubError("Invalid file size from Hugging Face.")
            files.append(RepoFile(str(item.get("path", "")), size, str(lfs.get("oid") or "")))
        following = re.search(r'<([^>]+)>;\s*rel="next"', link or "")
        if not following or not following.group(1).startswith(base + "/"): break
        url = following.group(1)
    return files


def variants(files: list[RepoFile]) -> list[Variant]:
    """Group a repository's .gguf files into downloadable choices, smallest first.

    Split models (``name-00001-of-00003.gguf``) become one choice with all their parts. Companion files that are not
    models by themselves (see ``gguf.helper_kind``: MTP drafters, importance matrices) are left out. A multimodal
    projector is not a choice either, but the one that belongs to a model (see ``capabilities.pick_projector``) is
    attached to its choice, because without it the model cannot see or speak.
    """
    groups: dict[tuple[str, str], list[RepoFile]] = {}
    projectors: dict[str, dict[str, RepoFile]] = {}          # folder -> file name -> file
    for file in files:
        name = Path(file.path).name
        if name.lower().endswith(".gguf") and helper_kind(file.path) == "projector":
            projectors.setdefault(str(Path(file.path).parent), {})[name] = file
            continue
        if not name.lower().endswith(".gguf") or helper_kind(file.path): continue
        shard = SPLIT_PART.match(name)
        base = shard["stem"] + shard["ext"] if shard else name
        groups.setdefault((str(Path(file.path).parent), base), []).append(file)
    result = []
    for (_folder, base), parts in groups.items():
        parts.sort(key=lambda f: f.path)
        shard = SPLIT_PART.match(Path(parts[0].path).name)
        if shard and len(parts) != int(shard["count"]): continue        # an incomplete set cannot be loaded
        beside = projectors.get(_folder, {})
        chosen = pick_projector(parts[0].path.rsplit("/", 1)[-1], sorted(beside))
        result.append(Variant(quantization(base) or Path(base).stem, parts, [beside[chosen]] if chosen else []))
    return sorted(result, key=lambda v: (sum(f.size for f in v.files), v.label))       # by the model itself: a shared projector must not reorder the quantizations


# --- downloading --------------------------------------------------------------------------------------------------

def destination(root: Path, repo_id: str, file: RepoFile) -> Path:
    """Where a file lands: ``<root>/<owner>/<repo>/<path>``, guaranteed to be inside ``root``."""
    if not valid_repo_id(repo_id): raise HubError("That is not a valid model name.")
    target = (Path(root) / repo_id / safe_relative(file.path)).resolve()
    if not target.is_relative_to(Path(root).resolve()): raise HubError(f"Refusing an unsafe file name from the server: {file.path!r}")
    if target.suffix.lower() != ".gguf": raise HubError("Only .gguf files are downloaded.")
    return target


def _is_complete(target: Path, file: RepoFile) -> bool:
    """Whether this file is already fully on disk (any size will do when the Hub did not say what it should be)."""
    return target.is_file() and (target.stat().st_size == file.size if file.size else target.stat().st_size > 0)


def local_state(repo_id: str, variant: Variant, root: Path) -> tuple[str, int]:
    """("done" | "partial" | "none", bytes already on disk) for a variant, so the button can say Download, Resume or Downloaded."""
    have, complete = 0, True
    for file in variant.all_files:
        target = destination(root, repo_id, file)
        if _is_complete(target, file):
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
    targets = [(file, destination(root, repo_id, file)) for file in variant.all_files]
    total = variant.size
    remaining = 0
    for file, target in targets:
        if _is_complete(target, file): continue
        part = target.with_name(target.name + ".part")
        have = part.stat().st_size if part.is_file() else 0
        remaining += file.size - have if have <= file.size else file.size
    anchor = Path(root)
    while not anchor.exists() and anchor != anchor.parent: anchor = anchor.parent
    if shutil.disk_usage(anchor).free < remaining + (256 << 20):
        raise HubError(f"Not enough free disk space: this needs about {remaining / 1e9:.1f} GB more.")
    done, finished = 0, []
    for file, target in targets:
        if _is_complete(target, file):
            done += target.stat().st_size; finished.append(target); progress(done, total); continue
        target.parent.mkdir(parents=True, exist_ok=True)
        _fetch(repo_id, file, target, lambda n, base_done=done: progress(base_done + n, total), cancelled, base)
        done += file.size or target.stat().st_size; finished.append(target)
    return finished


def _starts_at(response, offset: int, size: int = 0) -> bool:
    """Whether a partial reply really begins at ``offset``. A reply that does not say where it begins cannot be checked."""
    header = response.headers.get("Content-Range")
    found = re.fullmatch(r"bytes (\d{1,20})-(\d{1,20})/(\d{1,20})", header or "")
    if not found: return False
    start, end, total = map(int, found.groups())
    return start == offset <= end and end + 1 == total and (not size or size == total)


def _open_at(url: str, have: int, size: int):
    """(response, bytes already kept). Asks for the rest of a partial file; if the server answers from the wrong place the
    partial file is thrown away and the whole file is requested instead, rather than gluing mismatched bytes together."""
    if have:
        try:
            response = _request(url, {"Range": f"bytes={have}-"})
        except HubError as error:
            if error.code != 416: raise
        else:
            if response.status == 200: return response, 0
            if response.status == 206 and _starts_at(response, have, size): return response, have
            response.close()
    response = _request(url)
    if response.status != 200:
        response.close()
        raise HubError("The server did not send the whole model. Try again.")
    return response, 0


def _fetch(repo_id: str, file: RepoFile, target: Path, progress: Callable[[int], None], cancelled: Callable[[], bool], base: str):
    part = target.with_name(target.name + ".part")
    if part.is_symlink() or (part.exists() and (not part.is_file() or part.stat().st_nlink != 1)):
        raise HubError("The partial download must be a regular, unlinked file.")
    if cancelled(): raise DownloadCancelled()
    have = part.stat().st_size if part.is_file() else 0
    if file.size and have > file.size: part.unlink(); have = 0
    hasher = hashlib.sha256() if file.sha256 else None
    url = f"{base}/{repo_id}/resolve/main/{urllib.parse.quote(file.path)}"
    def hash_prefix():
        if hasher and have:
            with part.open("rb") as existing:
                while block := existing.read(1 << 20):
                    if cancelled(): raise DownloadCancelled()
                    hasher.update(block)

    got = have
    if file.size and have == file.size:
        hash_prefix()
    else:
        response, have = _open_at(url, have, file.size); got = have
        with response:
            hash_prefix()
            if cancelled(): raise DownloadCancelled()
            with part.open("ab" if have else "wb") as out:
                while True:
                    if cancelled(): raise DownloadCancelled()
                    try: block = response.read(1 << 20)
                    except (OSError, http.client.HTTPException) as error:
                        raise HubError(f"The download was interrupted ({error}). Press Resume to continue.") from error
                    if not block: break
                    if file.size and got + len(block) > file.size:
                        raise HubError("The server sent more than the published file size.")
                    out.write(block); got += len(block)
                    if hasher: hasher.update(block)
                    progress(got)
    if cancelled(): raise DownloadCancelled()
    if not got or (file.size and got != file.size):
        raise HubError("The download ended early. Press Resume to continue.")
    if hasher and hasher.hexdigest() != file.sha256:
        part.unlink(missing_ok=True)
        raise HubError("The downloaded file did not match its published checksum, so it was discarded. Please try again.")
    part.replace(target)
