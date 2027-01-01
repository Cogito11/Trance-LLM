"""Pictures, text files, voice memos and spoken replies: where they are kept and how they are read.

No Qt in here (``prepare_image`` is in ``gui/attachments.py``). Each chat JSON references files stored in
``Chats/media/`` under randomly generated names, for example

* a message of yours: ``"images": [{"file": "3fa9.jpg", "name": "cat.jpg", "width": 800, "height": 600}]`` and
  ``"files": [{"file": "9c1d.txt", "name": "data.csv", "chars": 1234}]`` (see ``gui/documents.py``)
* a voice memo: ``"audio": {"file": "104a.wav", "seconds": 2.5}``
* a reply: ``"audio": {"file": "b7e1.wav", "seconds": 3.2, "voice": "female"}``

Files are never changed after they are written, so a duplicated or branched chat simply points at the same files, and
``collect_garbage`` removes the ones no chat refers to any more.
"""
from __future__ import annotations

import base64
import mimetypes
import re
import struct
import uuid
from pathlib import Path

from .storage import atomic_bytes, audio_clips

_SAFE_NAME = re.compile(r"^[0-9a-f]{32}\.[a-z0-9]{1,5}$")


def media_dir(state: Path) -> Path:
    return Path(state) / "media"


def _linked(path: Path) -> bool:
    return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())


def store(state: Path, data: bytes, extension: str) -> str:
    """Write ``data`` to a new file in the media folder and return the name a message remembers it by."""
    extension = re.sub(r"[^a-z0-9]", "", extension.lower())[:5] or "bin"
    name = f"{uuid.uuid4().hex}.{extension}"
    if _linked(Path(state)) or _linked(media_dir(state)):
        raise OSError("Chat media cannot be stored through a link.")
    atomic_bytes(media_dir(state) / name, data)
    return name


def path_of(state: Path, name: str) -> Path | None:
    """The file for a stored name, or None for a name that is not one of ours (a message is data from disk: never trust it as a path)."""
    if not isinstance(name, str) or not _SAFE_NAME.fullmatch(name): return None
    path = media_dir(state) / name
    if _linked(Path(state)) or _linked(path.parent) or _linked(path): return None
    return path if path.is_file() else None


def data_url(state: Path, name: str) -> str | None:
    """A stored picture as a ``data:`` URL, the form llama.cpp's ``image_url`` content part accepts; None if the file is gone."""
    path = path_of(state, name)
    if path is None: return None
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def message_files(message: dict) -> set[str]:
    """The media names one message refers to."""
    names = set()
    for item in [*(message.get("images") or []), *(message.get("files") or [])]:
        if not isinstance(item, dict): continue
        for key in ("file", "text_file"):
            if isinstance(item.get(key), str): names.add(item[key])
    for other in message.get("alternatives", []):
        if isinstance(other, dict) and "alternatives" not in other:
            names.update(message_files(other))
    for audio in audio_clips(message):
        if isinstance(audio.get("file"), str): names.add(audio["file"])
    return names


def collect_garbage(state: Path, chats: list[dict], *, keep: set[str] = frozenset(), verify=None) -> int:
    """Delete media files that no saved chat refers to. ``keep`` names files still in use elsewhere (an open temporary
    chat, pictures waiting in the message box). Returns how many files were removed."""
    used = set(keep)
    for chat in chats:
        for message in chat.get("messages", []): used |= message_files(message)
    removed = 0
    if _linked(Path(state)) or _linked(media_dir(state)): return 0
    try: files = list(media_dir(state).iterdir())
    except OSError: return 0
    candidates = {file.name for file in files if _SAFE_NAME.fullmatch(file.name) and not _linked(file)} - used
    # A sidebar summary can prevent deletion, but cannot authorize it. Only
    # consult the original files if there is actually something to remove.
    if candidates and verify is not None:
        try:
            candidates.difference_update(verify())
        except (OSError, ValueError, TypeError):
            return 0
    for name in candidates:
        try:
            (media_dir(state) / name).unlink()
            removed += 1
        except OSError:
            pass
    return removed


def parse_wav(data: bytes) -> dict | None:
    """The format and sample data of a WAV file, or None if it is not one this can read.

    Python's ``wave`` module refuses the 32-bit float WAV that some speech models write, so the header is read directly.
    A streamed WAV may carry 0xFFFFFFFF as its sizes; the data is then taken to run to the end of the file.
    Returns ``fmt`` (the format chunk exactly as it was), ``format``, ``channels``, ``sample_rate``, ``byte_rate``,
    ``block_align``, ``bits`` and ``data`` (the samples).
    """
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE": return None
    pos, fmt = 12, None
    while pos + 8 <= len(data):
        tag, size = data[pos:pos + 4], struct.unpack_from("<I", data, pos + 4)[0]
        body = pos + 8
        if tag == b"fmt " and body + 16 <= len(data):
            raw = data[body:body + min(size, len(data) - body)]
            code, channels, rate, byte_rate, align, bits = struct.unpack_from("<HHIIHH", data, body)
            fmt = {"fmt": raw, "format": code, "channels": channels, "sample_rate": rate, "byte_rate": byte_rate, "block_align": align, "bits": bits}
        elif tag == b"data":
            if fmt is None or not fmt["byte_rate"]: return None
            length = len(data) - body if size in (0, 0xFFFFFFFF) or body + size > len(data) else size
            return {**fmt, "data": data[body:body + length]}
        pos = body + size + (size & 1)
    return None


def wav_info(data: bytes) -> dict | None:
    """Length and format of a WAV file: ``seconds``, ``sample_rate``, ``channels``, ``bits``; None if it is not readable."""
    parsed = parse_wav(memoryview(data))  # Measure without copying the entire PCM payload.
    if parsed is None: return None
    return {"seconds": len(parsed["data"]) / parsed["byte_rate"], "sample_rate": parsed["sample_rate"], "channels": parsed["channels"], "bits": parsed["bits"]}


def join_wavs(clips: list[bytes], pause_seconds: float = 0.18) -> bytes:
    """One WAV from several, in order, with a short silence between them (the pause between sentences read in pieces).

    All clips must share one format, which is true of the pieces one model makes; ValueError otherwise (or for a clip
    that is not a WAV).
    """
    if not clips: raise ValueError("There is no audio to join.")
    if len(clips) == 1: return clips[0]
    parsed = [parse_wav(c) for c in clips]
    if any(p is None for p in parsed): raise ValueError("A piece of the audio was not a readable WAV file.")
    first = parsed[0]
    if any(p["fmt"] != first["fmt"] for p in parsed[1:]): raise ValueError("The pieces of the audio were not in the same format.")
    align = max(1, first["block_align"])
    quiet = bytes([128]) if first["format"] == 1 and first["bits"] == 8 else b"\x00"          # 8-bit WAV is unsigned: silence is 128
    gap = quiet * (align * int(first["sample_rate"] * pause_seconds))
    samples = gap.join(p["data"] for p in parsed)
    fmt = first["fmt"] + (b"\x00" if len(first["fmt"]) & 1 else b"")
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(first["fmt"])) + fmt + b"data" + struct.pack("<I", len(samples)) + samples + (b"\x00" if len(samples) & 1 else b"")
    return b"RIFF" + struct.pack("<I", len(body)) + body


def waveform(data: bytes, bars=29):
    """Sample peaks from 16-bit microphone PCM once, independent of clip duration."""
    wav = parse_wav(data)
    if not wav or wav["bits"] != 16 or wav["format"] != 1: return [0.0] * bars
    from array import array
    import sys
    samples = array("h", wav["data"])
    if sys.byteorder != "little": samples.byteswap()
    peaks = []
    for i in range(bars):
        start, end = i * len(samples) // bars, (i + 1) * len(samples) // bars
        block = samples[start:end:max(1, (end - start) // 1024)]
        peaks.append(max(map(abs, block), default=0))
    scale = max(1, max(peaks))
    return [(peak / scale) ** 0.6 for peak in peaks]


def clock(seconds: float) -> str:
    """0:07, 1:05: a position or length for the audio player."""
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 60}:{seconds % 60:02d}"
