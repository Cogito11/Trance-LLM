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

from bisect import bisect_right
import re

CHUNK_CHARS = 300                  # about 20 seconds of speech: comfortably inside a 512-frame limit
_SPEAKER_TAG = re.compile(r"<\|speaker:\d+\|>")
_FENCE = re.compile(r"(?ms)^[ \t]*(```|~~~).*?^[ \t]*\1[ \t]*$|^[ \t]*(```|~~~).*\Z")
_SENTENCE_END = re.compile(r"(?<=[.!?\u2026\u3002\uff01\uff1f])[\"')\]\u201d\u2019]*\s+")


def plain_speech_text(markdown: str, *, assistant=False) -> str:
    """What a Markdown reply sounds like when read aloud: formatting marks removed, code and links summarised."""
    text = markdown.replace("\r\n", "\n")
    # Some backends leave a leading reasoning block in the assistant's text.
    # Do not apply this rule to user messages or to quoted examples in code.
    if assistant:
        text = re.sub(r"^\s*(?:<(think|thinking|analysis)>.*?(?:</\1>|\Z)\s*)+", "", text,
                      flags=re.IGNORECASE | re.DOTALL)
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


def reading_chunks(text: str, *, piper: bool) -> list[str]:
    """Keep the reader and the speech engine on the same clip boundaries."""
    if piper:
        return [" ".join(s.splitlines()) for s in split_for_speech(text)]
    return split_sentences(text, limit=100)


# Keep contractions together. Treat unspaced Chinese and Japanese text as individual characters.
_WORD = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]|[^\W_\u3040-\u30ff\u3400-\u9fff]+(?:['’][^\W_]+)*")
_VISIBLE_WORD = re.compile(r"(?P<url>https?://\S+)|" + _WORD.pattern)


class ReadingGuide:
    """Approximate word timing within each WAV. Each new clip resets any drift."""
    def __init__(self, chunks):
        self.words = []
        self.parts = []
        for chunk in chunks:
            matches = list(_WORD.finditer(chunk))
            ends = []
            elapsed = 0
            self.parts.append((len(self.words), ends))
            for i, match in enumerate(matches):
                self.words.append(match[0].casefold())
                elapsed += 3 + min(14, len(match[0]))
                if i + 1 < len(matches):
                    gap = chunk[match.end():matches[i+1].start()]
                    if re.search(r"[.!?…。！？]", gap): elapsed += 6
                    elif re.search(r"[,;:，、]", gap): elapsed += 3
                ends.append(elapsed)

    def word_at(self, part, position_ms, duration_ms):
        if not 0 <= part < len(self.parts) or duration_ms <= 0: return None
        start, ends = self.parts[part]
        if not ends: return None
        relative = max(0, position_ms) / duration_ms
        return start + min(len(ends) - 1, bisect_right(ends, relative * ends[-1]))

    def locations(self, blocks):
        """Align spoken words with their rendered UTF-16 spans, allowing for Markdown substitutions."""
        found, visible, tokens = {}, [], []
        for base, text in blocks:
            offset = prev = 0
            for match in _VISIBLE_WORD.finditer(text):
                # A supplementary character such as an emoji occupies two cursor positions.
                offset += len(text[prev:match.end()].encode("utf-16-le")) // 2
                end = base + offset
                start = end - len(match[0].encode("utf-16-le")) // 2
                word = "link" if match.lastgroup == "url" else match[0].casefold()
                found.setdefault(word, []).append(len(visible))
                tokens.append(word)
                visible.append((start, end))
                prev = match.end()

        # Reserve the matching opening words. A later substitution must never
        # take a position needed by the start of the reply.
        prefix = 0
        for printed, spoken in zip(tokens, self.words):
            if printed != spoken: break
            prefix += 1
        if prefix == len(tokens) == len(self.words): return visible

        # Consume the positions backwards so repeated words stay in order. Every
        # position is discarded at most once, including in highly repetitive replies.
        limit = len(visible)
        def previous(word):
            candidates = found.get(word)
            while candidates and candidates[-1] >= limit: candidates.pop()
            return candidates[-1] if candidates else -1

        spans = [None] * len(self.words)
        for i in reversed(range(len(self.words))):
            pos = previous(self.words[i])
            if pos < 0 or (pos < prefix and pos < i): continue
            # A synthetic phrase like "Code omitted" can otherwise jump back to
            # "code" in the introduction and discard every intervening paragraph.
            # Prefer a closer match for a preceding word when crossing a gap.
            if pos + 1 < limit and i >= prefix:
                if any(previous(w) > pos for w in self.words[max(0, i - 5):i]): continue
                # A single common word or number in a formula is not enough
                # evidence to skip a large stretch of otherwise readable text.
                if limit - pos > 8 and pos and i and tokens[pos - 1] != self.words[i - 1]: continue
            spans[i] = visible[pos]
            limit = pos
        return spans
