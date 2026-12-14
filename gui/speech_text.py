"""Getting text ready to be spoken: no Markdown noise, and pieces a speech model can say in one go.

No Qt in here. Two jobs:

* ``plain_speech_text`` turns a written reply (Markdown) into what a person would read out loud. Asterisks, heading marks,
  link addresses and code blocks are noise when spoken. It is used for a model's *own written reply* that is then spoken.
  Text that someone typed for a speech model is spoken as typed: ``<|speaker:1|>`` and ``[laughing]`` mean something to
  those models, and ``5*3`` is not emphasis.
* ``split_for_speech`` cuts text at sentence ends into pieces of at most ``CHUNK_CHARS`` characters. A speech model stops
  after a fixed number of audio frames (512 for most models, around 40 seconds), so a long text sent in one request would
  simply end early, with no error. Each piece is a separate request and ``media.join_wavs`` puts the audio together.
"""
from __future__ import annotations

import re

CHUNK_CHARS = 300                  # about 20 seconds of speech: comfortably inside a 512-frame limit
_SPEAKER_TAG = re.compile(r"<\|speaker:\d+\|>")
_FENCE = re.compile(r"(?ms)^[ \t]*(```|~~~).*?^[ \t]*\1[ \t]*$|^[ \t]*(```|~~~).*\Z")
_SENTENCE_END = re.compile(r"(?<=[.!?\u2026\u3002\uff01\uff1f])[\"')\]\u201d\u2019]*\s+")


def plain_speech_text(markdown: str) -> str:
    """What a Markdown reply sounds like when read aloud: formatting marks removed, code and links summarised."""
    text = markdown.replace("\r\n", "\n")
    text = _FENCE.sub("\nCode omitted.\n", text)
    text = re.sub(r"(?m)^[ \t]*\$\$.*?\$\$[ \t]*$", " ", text, flags=re.S)
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)                            # an image: its description
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)                             # a link: its words, not its address
    text = re.sub(r"https?://\S+", "link", text)
    text = re.sub(r"<[^>\n]+>", "", text)                                            # HTML tags
    text = re.sub(r"`([^`\n]+)`", r"\1", text)                                       # inline code: the code itself
    lines = []
    for line in text.split("\n"):
        if re.fullmatch(r"\s*\|?[\s:\-|]+\|?\s*", line) and "-" in line and "|" in line: continue       # a table's rule line
        line = re.sub(r"^\s{0,3}#{1,6}\s+", "", line)                                # heading marks
        line = re.sub(r"^\s*>+\s?", "", line)                                        # block quote
        line = re.sub(r"^\s*(?:[-*+\u2022]|\d{1,3}[.)])\s+", "", line)               # list marker
        if "|" in line: line = ", ".join(cell.strip() for cell in line.strip().strip("|").split("|") if cell.strip())
        lines.append(line.strip())
    text = "\n".join(lines)
    text = re.sub(r"(\*\*|__)(.+?)\1", r"\2", text)                                  # bold
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\1", text)         # italic with asterisks
    text = re.sub(r"(?<![\w_])_(?!\s)(.+?)(?<!\s)_(?![\w_])", r"\1", text)           # italic with underscores (not snake_case)
    text = re.sub(r"~~(.+?)~~", r"\1", text)
    text = text.replace("$", "")
    paragraphs = []
    for block in re.split(r"\n\s*\n", text):
        parts = [p.strip() for p in block.split("\n") if p.strip()]
        # lines that were list items or headings end without punctuation: a full stop gives the voice its pause
        parts = [p if re.search(r"[.!?\u2026:;,\u3002\uff01\uff1f]$", p) else p + "." for p in parts]
        if parts: paragraphs.append(" ".join(parts))
    return "\n\n".join(paragraphs).strip()


def _hard_split(piece: str, limit: int) -> list[str]:
    """Cut a piece that has no sentence end within ``limit`` characters at the last comma, semicolon or space."""
    out = []
    while len(piece) > limit:
        cut = max(piece.rfind(mark, 0, limit) for mark in (",", ";", ":", " ", "\u3001", "\uff0c"))
        cut = cut + 1 if cut > limit // 3 else limit
        out.append(piece[:cut].strip()); piece = piece[cut:].strip()
    return [*out, piece] if piece else out


def split_for_speech(text: str, limit: int = CHUNK_CHARS) -> list[str]:
    """Pieces of at most ``limit`` characters, cut after sentence ends (paragraphs are always cut, so each starts fresh).

    A text that already fits is one piece, unchanged. When a multi-speaker script is cut, the speaker tag in force
    (``<|speaker:N|>``) is repeated at the start of the next piece, or the voice would change mid-line.
    """
    text = text.strip()
    if not text: return []
    if len(text) <= limit: return [text]
    pieces: list[str] = []
    for paragraph in re.split(r"\n\s*\n|\n", text):
        paragraph = paragraph.strip()
        if not paragraph: continue
        current = ""
        for sentence in _SENTENCE_END.split(paragraph):
            for part in (_hard_split(sentence, limit) if len(sentence) > limit else [sentence]):
                if current and len(current) + 1 + len(part) > limit: pieces.append(current); current = part
                else: current = f"{current} {part}" if current else part
        if current: pieces.append(current)
    return _carry_speaker_tags(pieces)


def _carry_speaker_tags(pieces: list[str]) -> list[str]:
    carried, out = "", []
    for piece in pieces:
        if carried and not _SPEAKER_TAG.match(piece): piece = f"{carried} {piece}"
        tags = _SPEAKER_TAG.findall(piece)
        if tags: carried = tags[-1]
        out.append(piece)
    return out


MIN_SENTENCE = 25          # a shorter sentence ("Hi.", "Yes, of course.") is joined to the next one: spoken alone it sounds clipped


def split_sentences(text: str, limit: int = CHUNK_CHARS) -> list[str]:
    """One piece per sentence (a paragraph break is always a cut), for speaking with one voice kept across the pieces.

    A model that has no voice of its own makes one up for every request, and may change it between the sentences of one
    request, so the backend speaks such a model sentence by sentence and feeds the first sentence's audio back in as the
    voice to follow. A sentence longer than ``limit`` is cut at a comma or space; one under ``MIN_SENTENCE`` characters
    is joined to its neighbour. Speaker tags are carried as in ``split_for_speech``.
    """
    text = text.strip()
    if not text: return []
    pieces: list[str] = []
    for paragraph in re.split(r"\n\s*\n|\n", text):
        paragraph = paragraph.strip()
        if not paragraph: continue
        current = ""
        for sentence in _SENTENCE_END.split(paragraph):
            for part in (_hard_split(sentence, limit) if len(sentence) > limit else [sentence]):
                if current and len(current) < MIN_SENTENCE and len(current) + 1 + len(part) <= limit: current = f"{current} {part}"
                else:
                    if current: pieces.append(current)
                    current = part
        if current: pieces.append(current)
    return _carry_speaker_tags(pieces)
