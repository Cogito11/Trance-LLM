"""Conversation layout, message actions and transcript navigation."""
from __future__ import annotations

from collections import OrderedDict
import html
import math
import re
import unicodedata
import weakref
from urllib.parse import unquote
from pathlib import Path
from PySide6.QtCore import QEvent, Qt, QTimer, QUrl, Signal, QPoint, QPointF, QRectF
from PySide6.QtGui import (
    QTextLayout, QColor, QCursor, QDesktopServices, QFont, QFontMetrics, QFontMetricsF,
    QGuiApplication, QImage, QImageReader, QPainter, QPainterPath, QPen, QTextCursor, QTextDocument,
    QTextTable, QTextOption
)
from PySide6.QtWidgets import QPushButton, QTextBrowser, QTextEdit, QToolTip
from . import file_cards, media, tool_preview
from .activity import elapsed_text, final_output, steps_for
from .storage import has_user_input, audio_clips
from .markdown import (
    CODE_BODY_PAD, CODE_HEAD_PAD, COPY_SCHEME, TABLE_PAD, mark_copied, named_targets,
    tool_field_html, tool_divider_html, to_html as to_markdown_html
)
from .library import format_size
from .presented_files import presented_files
from .speech_text import ReadingGuide
from .theme import COLORS as C
from .icons import draw_line_icon
from .composer import rounded_thumbnail


FOOTER_MARK = "\u2063"                      # an invisible character: it marks the line a reply's footer is drawn on
FOOTER_BUTTON = 28                           # the footer's icon buttons are this many pixels square
FOOTER_ACTIONS = (("copy", "Copy"), ("speaker", "Read aloud"), ("regenerate", "Regenerate"), ("edit", "Edit"), ("branch", "Branch"), ("delete", "Delete"))
RESPOND_LABEL = "Generate response"          # the button under a message of yours that nothing has answered yet
RESPOND_PAD = 10                             # its room at each side of the icon and the words
FOOTER_GAP = 0                               # extra room between the buttons and the speed that follows them: none, the speed keeps the buttons' own rhythm
BUBBLE_MARK = "\u2064"                      # an invisible character: it starts the paragraph of a message that is drawn in a bubble
THINK_MARK = "\u2062"                       # an invisible character: it starts the header of a thinking box, whose outline is painted around the table that holds it
THINK_PAD, THINK_PAD_FONT, THINK_RADIUS = 12, 9, 10      # a thinking box's side padding, the font size (px) of the blank lines that pad it above and below, and its corner radius
BUBBLE_PAD_X, BUBBLE_PAD_V, BUBBLE_RADIUS = 16, 15, 16     # the space between a bubble's edge and the text's ink: at the sides, and above and below
BUBBLE_SHARE = 0.8                           # a bubble is at most this share of the width, so it reads as yours rather than as a full-width block
AUDIO_MARK = "\u2060"                       # an invisible character: it marks the line a reply's audio player is drawn on
PLAYER_HEIGHT, PLAYER_WIDTH, PLAYER_BUTTON = 44, 440, 30     # the audio player's row: its height, its widest, and the round play button
IMAGE_HEIGHT = 120                           # a picture in your message, in pixels tall
MORE_MARK = "\u2061"                       # an invisible character: it marks the line under reasoning that is only partly shown
MESSAGE_MARK = "\u206a"                     # an invisible character: it sits where each message starts, so the chat can jump to one
ANSWER_MARK = "\u206b"                      # last paragraph of the thinking or work section, just before the answer
MARKS = (FOOTER_MARK, BUBBLE_MARK, THINK_MARK, AUDIO_MARK, MORE_MARK, MESSAGE_MARK, ANSWER_MARK)
_FIRST_BLOCK = re.compile(r"(<(?:p|h[1-6]|li|pre)\b[^>]*>)")
# A long conversation is not laid out whole: redrawing it takes time in proportion to what is shown.
WINDOW_CHARS, WINDOW_MESSAGES = 40_000, 40          # how much of a chat is drawn at first, and added each time you scroll back
THINK_PAGE = 16_000                                 # characters of reasoning shown at a time
THINK_PREVIEW_LINES = 3                              # how many wrapped lines a folded box shows while the model is still thinking
CODE_RADIUS = 8
PAGE_SIDE = 28                               # the text's distance from the viewport's edge: the page's margin plus the document's


def _fragments(block):
    """The pieces of one paragraph that share a format."""
    iterator = block.begin()
    while not iterator.atEnd():
        yield iterator.fragment(); iterator += 1


def reply_status(message: dict) -> str:
    """The words that say why a reply ended early (or was changed), shown beside its speed."""
    reason = (message.get("metrics") or {}).get("reason")
    words = []
    if reason == "cancelled": words.append("stopped")
    elif reason == "length": words.append("response limit reached" if message.get("token_limit") else "context window full")
    skipped = message.get("memos_left_out")
    if skipped: words.append(f"{skipped} voice memo{'s' if skipped != 1 else ''} left out")
    if message.get("edited"): words.append("edited")
    return " \u00b7 ".join(words)


def _slug(words: str) -> str:
    """The name GitHub would give a heading, which is what models usually write after the "#"."""
    return re.sub(r"[^\w\- ]", "", words.strip().casefold()).replace(" ", "-")


def _bare(words: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", words).casefold() if ch.isalnum())


def find_section(wanted: str, sections: list) -> int | None:
    """The position of the section ``wanted`` names, from ``[(position, words, rank)]``. Models are not exact about these
    names, so closer forms are tried first and looser ones after."""
    name, key = wanted.strip().casefold(), _bare(wanted)
    if not key: return None
    seen, slugs = {}, []
    for _position, words, _rank in sections:
        slug = _slug(words); number = seen.get(slug, 0); seen[slug] = number + 1
        slugs.append(f"{slug}-{number}" if number else slug)
    ordered = sorted(range(len(sections)), key=lambda n: sections[n][2])
    unnumbered = lambda text: text.lstrip("0123456789")
    parts = set(re.findall(r"[^\W_]+", name))
    for same in (lambda n: slugs[n] == name,
                 lambda n: _bare(sections[n][1]) == key,
                 lambda n: unnumbered(key) and unnumbered(_bare(sections[n][1])) == unnumbered(key),
                 lambda n: min(len(key), len(_bare(sections[n][1]))) >= 4 and (_bare(sections[n][1]).startswith(key) or key.startswith(_bare(sections[n][1]))),
                 lambda n: parts and parts <= set(re.findall(r"[^\W_]+", sections[n][1].casefold()))):
        for n in ordered:
            if same(n): return sections[n][0]
    return None


class Transcript(QTextBrowser):
    """The conversation view: plain text for you, rendered markdown for the model, and a collapsible thinking block.

    With ``actions=True`` each finished reply ends with a footer: its speed (hover for the tokens and seconds behind
    it) and the Copy, Edit, Branch and Delete buttons, plus Regenerate on the newest reply. A message of yours that
    nothing has answered (a branch ends on one, so does a chat whose reply was deleted) gets a Generate response button. The footer is painted over a blank line that `render` leaves
    for it, so it scrolls and wraps with the text; `message_action` reports Edit, Branch, Delete, Regenerate and Generate
    response, and Copy is handled here. Without ``actions`` a reply's note is shown as plain text instead (the comparison page does this).
    """
    presented_action = Signal(int, int, str)
    save_clip = Signal(int, int)
    message_action = Signal(str, int)              # "edit" / "branch" / "delete" / "regenerate" / "respond", and the index of the message in the list given to render

    view_changed = Signal()                    # redrawn, or jumped: what is on screen may be different

    def __init__(self, parent=None, *, actions: bool = False):
        super().__init__(parent)
        self._actions, self._locked = actions, False
        self._read_aloud, self._reading = False, None
        self.queued_messages = {}
        self.task_messages = {}  # virtual rows keyed below -1, never part of conversation history
        self._guide = self._spoken_word = None
        self._word_spans = []
        self._follow_words = False
        self._generation_blocked = ""              # why Regenerate and Generate response cannot be used right now (the engine is busy), or ""
        self._footers = []                         # (message index, document position of its footer line), in order
        self._bubbles = []                         # document positions of the paragraphs drawn in a bubble
        self._bubble_width = 0                     # the width the bubbles were laid out for
        self._thinks = []                          # document positions of the thinking boxes' headers
        self._think_width = 0                      # the width the thinking boxes were laid out for, or 0 when there are none
        self._stream_key = None
        self.setUndoRedoEnabled(False)
        self._rendering = False                    # true while `render` is replacing the document: the viewport resizes itself then, and that is not the reader resizing it
        self._reflow = QTimer(self); self._reflow.setSingleShot(True); self._reflow.timeout.connect(self._reflow_if_needed)
        self._resize_anchor = None
        self._players = []                         # (message index, document position of its audio player line), in order
        self._audio = None                         # the window's AudioPlayback; without one a reply's audio is not drawn (the comparison view has none)
        self._media_state: Path | None = None      # the folder that holds pictures and audio (see gui.media)
        self._thumbs: OrderedDict[str, QImage] = OrderedDict()       # pictures shown in your messages, rounded and sized, by stored name
        self._scrub = None                         # (message index, part) while the pointer drags a player's position bar
        self._hover = self._pressed = None         # (message index, part) under the pointer / being pressed
        self._copy_hover = None                    # viewport rectangle of the hovered code or tool Copy link
        self._reply_copied = -1                    # index of the reply whose text was just copied
        self._armed = -1                           # index of the reply whose Delete button has been clicked once
        self._first, self._window_of = 0, None     # the first message drawn, and the list it is an index into
        self._end = None                           # one past the last message drawn, after jumping back in a long chat; None = through the newest
        self._places = {}                          # message index -> document position where it starts
        self._jumped = None                        # (message index, scroll position) of the last jump, until the view moves
        self._click = None                         # where the pointer was last released, to know which reply a link is in
        self._think_pages: dict[int, int] = {}     # id(message) -> pages of its reasoning being shown
        self._mores = []                           # (message index, document position) under partly shown reasoning
        self._codes = []                           # document positions of the code blocks' top bars
        self._file_cards, self._file_width = [], 0
        self._tables = []                          # document positions inside the other tables that are outlined
        self._page_timer = QTimer(self, singleShot=True)
        self._page_timer.timeout.connect(self._load_page)
        self.viewport().setMouseTracking(True)
        self.setOpenLinks(False)           # links never navigate this view; see _link_clicked
        self.setOpenExternalLinks(False)
        self.setObjectName("transcript")
        self.setReadOnly(True)
        self.anchorClicked.connect(self._link_clicked)
        # Scroll-follow: stay glued to the newest text while the reader is at the end, and leave the view alone once
        # they scroll up. Qt lays a redrawn document out lazily, so the scroll range changes *after* setHtml returns;
        # position is therefore decided by remembered intent (_stick) and re-applied whenever the range changes.
        self._stick, self._programmatic, self._restore = True, False, None
        self.live_tools = {}
        self._raw_tools = {}  # view preference per call, never written to history
        self._copied_tool = None
        self._tool_copy_timer = QTimer(self)
        self._tool_copy_timer.setSingleShot(True)
        self._tool_copy_timer.timeout.connect(self._forget_tool_copy)
        self._copied = ""                  # the code that was just copied, so its Copy link can say "Copied" for a moment
        bar = self.verticalScrollBar()
        bar.valueChanged.connect(self._value_changed)
        bar.rangeChanged.connect(self._range_changed)

        self.floating_copy = QPushButton("Copy", self)
        self.floating_copy.setFixedSize(80, 30)
        self.floating_copy.setProperty("compact", True)
        self.floating_copy.setAccessibleName("Copy entire code block")
        self.floating_copy.clicked.connect(self._copy_visible_code)
        self.floating_copy.hide()
        self.latest = QPushButton("↓", self)
        # Hiding a focused child gives focus back to QTextBrowser, which
        # then scrolls to its old text cursor, undoing the jump.
        for control in (self.latest, self.floating_copy):
            control.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            control.setCursor(Qt.CursorShape.PointingHandCursor)
        self.latest.setFixedSize(36, 36)
        self.latest.setStyleSheet("QPushButton {border-radius:18px; padding:0; font-size:21px;}")
        self.latest.setToolTip("Jump to latest message")
        self.latest.setAccessibleName("Jump to latest message")
        self.latest.clicked.connect(self._jump_latest)
        self.latest.hide()
        for bar in (self.verticalScrollBar(), self.horizontalScrollBar()):
            bar.valueChanged.connect(self._position_controls)
            bar.rangeChanged.connect(self._position_controls)

    def _jump_latest(self):
        paged = self._end is not None
        self._follow_words = False
        self.follow_end()
        if paged:
            self.restyle()
        bar = self.verticalScrollBar()
        self._range_changed(0, bar.maximum())
        self._position_controls()

    def _copy_visible_code(self):
        if self._visible_code_link:
            self._link_clicked(QUrl(self._visible_code_link))

    def _position_controls(self, *_):
        if self._rendering or not hasattr(self, "latest"): return
        bar = self.verticalScrollBar()
        width, height = self.viewport().width(), self.viewport().height()
        show = self._actions and (self._end is not None or bar.value() < bar.maximum() - 6)
        origin = self.viewport().pos()
        self.latest.move(origin + QPoint(width - 62, height - 44))
        self.latest.setVisible(show)
        self._visible_code_link = ""
        for card, header, table in self._code_cards(with_table=True):
            if card.top() + header > 0 or card.bottom() < 40: continue
            block = table.cellAt(0, 1).firstCursorPosition().block()
            link = next((f.charFormat().anchorHref() for f in _fragments(block)
                         if f.charFormat().anchorHref().startswith(COPY_SCHEME)), "")
            if not link: continue
            self._visible_code_link = link
            self.floating_copy.setText("Copied" if self._copied and unquote(link[len(COPY_SCHEME):]) == self._copied else "Copy")
            self.floating_copy.move(origin + QPoint(round(min(width - 16, card.right()) - 90), 8))
            break
        self.floating_copy.setVisible(bool(self._visible_code_link))

    def set_media(self, state: Path, audio):
        """Say where pictures and speech are kept and which player plays them, so messages that hold some can show them."""
        self._media_state, self._audio = Path(state), audio
        if audio is not None: audio.changed.connect(self.viewport().update)

    def _thumb(self, name: str):
        """A stored picture as the thumbnail shown in a bubble, or None when the file is gone."""
        if name not in self._thumbs:
            path = media.path_of(self._media_state, name) if self._media_state else None
            reader = QImageReader(str(path)) if path else None
            if reader is not None: reader.setAutoTransform(True)
            image = reader.read() if reader is not None else QImage()
            self._thumbs[name] = rounded_thumbnail(image, IMAGE_HEIGHT, 12, max_width=320) if not image.isNull() else QImage()
            if len(self._thumbs) > 64:
                self._thumbs.popitem(last=False)
        else:
            self._thumbs.move_to_end(name)
        return self._thumbs[name] if not self._thumbs[name].isNull() else None

    def loadResource(self, kind, name):
        if name.scheme() == "media":
            image = self._thumb(name.path())
            if image is not None: return image
        return super().loadResource(kind, name)

    def _images_html(self, message: dict) -> str:
        """The pictures of one of your messages, right-aligned above its bubble; a click opens one in the system's viewer."""
        cells = []
        for item in message.get("images") or []:
            name = item.get("file") if isinstance(item, dict) else None
            if not isinstance(name, str): continue
            if self._thumb(name) is not None: cells.append(f'<a href="image:{name}"><img src="media:{name}"></a>')
            else: cells.append(f'<span style="color:{C["text_muted"]};font-size:12px">[picture no longer available]</span>')
        if not cells: return ""
        return f'<p align="right" style="margin-top:0px;margin-bottom:8px;margin-right:0px;line-height:100%">' + "&nbsp;&nbsp;".join(cells) + "</p>"

    def _files_html(self, message: dict) -> str:
        """The text files of one of your messages, listed on the right above its bubble; a click opens the app's copy."""
        lines = []
        for item in message.get("files") or []:
            name = item.get("file") if isinstance(item, dict) else None
            if not isinstance(name, str): continue
            label = html.escape(" ".join(str(item.get("name") or "file").split()))
            size = format_size(item["bytes"]) if isinstance(item.get("bytes"), int) else ""
            gone = self._media_state is not None and media.path_of(self._media_state, name) is None
            link = label if gone else f'<a href="file:{name}" style="color:{C["text"]};text-decoration:none">{label}</a>'
            detail = "no longer available" if gone else size
            lines.append(f'{link}<span style="color:{C["text_muted"]}">&nbsp;&nbsp;{detail}</span>')
        if not lines: return ""
        return f'<p align="right" style="margin-top:0px;margin-bottom:8px;margin-right:0px;font-size:12px;line-height:150%">' + "<br>".join(lines) + "</p>"

    @staticmethod
    def _strip(text: str) -> str:
        for mark in MARKS: text = text.replace(mark, "")
        return text

    def follow_end(self):
        """Resume following the newest text (a new chat was opened, or a message was just sent)."""
        self._page_timer.stop()
        self._jumped = None
        self._stick, self._restore = True, None
        if self._end is not None: self._end, self._window_of = None, None        # draw the newest part again

    def _value_changed(self, value):
        if not self._rendering: self._refresh_copy_hover()
        if self._programmatic: return
        self._resize_anchor = None
        # The playback controls can resize the viewport while the first clip is loading.
        if self._spoken_word is not None: self._follow_words = False
        self._restore = None                                   # the reader moved: forget any position we were holding for them
        self._stick = self._end is None and value >= self.verticalScrollBar().maximum() - 6
        if not self._rendering: self._load_what_is_in_sight(value)

    def wheelEvent(self, event):
        super().wheelEvent(event)
        if event.angleDelta().y() > 0 and self.verticalScrollBar().value() <= 0: self._load_what_is_in_sight(0)      # already at the top: the value cannot change

    # ---- drawing long conversations a part at a time ----------------------------------------------------------------

    @staticmethod
    def _cost(message: dict) -> int:
        """Roughly how much there is to lay out for one message."""
        thinking = len(message.get("thinking", "")) if message.get("thinking_open") else 0
        if message.get("work_open") and any(s.get("open") and s.get("kind") == "thinking"
                                             for s in message.get("activity") or []):
            thinking = len(message.get("thinking", ""))
        return 100 + len(message.get("content", "")) + min(thinking, THINK_PAGE) + 200 * len(message.get("tools") or [])

    def _window_start(self, messages: list, end: int) -> int:
        """Where drawing starts if it stops at `end`: one window's worth back, at least two messages, on a message of yours."""
        start, total = end, 0
        while start > 0:
            total += self._cost(messages[start - 1])
            if end - start >= 2 and (total > WINDOW_CHARS or end - start >= WINDOW_MESSAGES): break
            start -= 1
        if start > 0 and start < len(messages) and messages[start].get("role") != "user": start -= 1
        return start

    def _set_window(self, messages: list):
        if messages is not self._window_of:                      # another chat (or a new list): start from its end
            self._window_of, self._first = messages, self._window_start(messages, len(messages))
            self._think_pages.clear()
            self._end = None
        elif self._stick and (len(messages) - self._first > 2 * WINDOW_MESSAGES or sum(map(self._cost, messages[self._first:])) > 2 * WINDOW_CHARS):
            self._first = self._window_start(messages, len(messages))      # it grew while being followed: let the oldest part go
        self._first = max(0, min(self._first, len(messages) - 1))

    def _load_page(self):
        # Recheck after the event loop has settled. A jump can supersede a
        # request made while the document briefly had a zero scroll range.
        self._load_what_is_in_sight(self.verticalScrollBar().value(), defer=False)

    def _load_what_is_in_sight(self, value: int, *, defer=True):
        """Scrolling to the top draws earlier messages; scrolling to the end of partly shown reasoning draws more of it."""
        if self._page_timer.isActive(): return
        if self._first > 0 and value <= 40:
            return self._page_timer.start(0) if defer else self.show_earlier()
        if self._end is not None and value >= self.verticalScrollBar().maximum() - 40:
            return self._page_timer.start(0) if defer else self.show_later()
        layout, height = self.document().documentLayout(), self.viewport().height()
        for index, position in self._mores:
            rect = layout.blockBoundingRect(self.document().findBlock(position))
            if rect.bottom() - value > 0 and rect.top() - value < height:
                return self._page_timer.start(0) if defer else self.show_more_reasoning(index)

    def _redraw_keeping(self, from_bottom: bool):
        """Redraw with the reader's place held: counted from the end when text was added above them, from the top when below."""
        bar = self.verticalScrollBar()
        value, distance = bar.value(), bar.maximum() - bar.value()
        self._stick, self._restore = False, None
        self.restyle()
        self._programmatic = True
        try: bar.setValue(bar.maximum() - distance if from_bottom else value)
        finally: self._programmatic = False

    def show_earlier(self):
        self._page_timer.stop()
        messages = getattr(self, "_last", ([],))[0]
        if self._first <= 0 or messages is not self._window_of: return
        self._first = self._window_start(messages, self._first)
        self._redraw_keeping(from_bottom=True)

    def show_later(self):
        """The other way from `show_earlier`, after jumping back: draw the next part of the chat."""
        self._page_timer.stop()
        messages = getattr(self, "_last", ([],))[0]
        if self._end is None or messages is not self._window_of: return
        self._end = self._window_end(messages, self._end)
        self._redraw_keeping(from_bottom=False)

    def _window_end(self, messages: list, start: int):
        """Where drawing stops if it starts at `start`: one window's worth on, at least two messages. None at the end."""
        end, total = start, 0
        while end < len(messages) and (end - start < 2 or (total <= WINDOW_CHARS and end - start < WINDOW_MESSAGES)):
            total += self._cost(messages[end]); end += 1
        return None if end >= len(messages) else end

    # ---- moving between messages (see gui/ticks.py) ------------------------------------------------------------------

    def messages(self) -> list:
        return getattr(self, "_last", ([],))[0]

    def partly_drawn(self) -> bool:
        return self._first > 0 or self._end is not None

    def _top_of(self, position: int) -> float:
        return self.document().documentLayout().blockBoundingRect(self.document().findBlock(position)).top()

    def current_message(self) -> int:
        """The message being read: the one covering the top of the view (the newest, at the end)."""
        if not self._places: return -1
        bar = self.verticalScrollBar()
        if self._jumped and self._jumped[1] == bar.value() and self._jumped[0] in self._places: return self._jumped[0]
        if self._end is None and bar.maximum() and bar.value() >= bar.maximum() - 6: return max(self._places)
        line, found = bar.value() + 48, min(self._places)
        for index, position in self._places.items():
            if self._top_of(position) > line: break
            found = index
        return found

    def jump_to(self, index: int):
        """Scroll so that a message starts at the top of the view, drawing that part of a long chat first if need be."""
        messages = self.messages()
        if not 0 <= index < len(messages): return
        if index not in self._places:
            start = index if index == 0 or messages[index].get("role") == "user" else index - 1
            self._window_of, self._first, self._end = messages, start, self._window_end(messages, start)
            self._stick, self._restore = False, None
            self.restyle()
        if index not in self._places: return
        bar = self.verticalScrollBar()
        self._restore = None
        bar.setValue(max(0, min(bar.maximum(), round(self._top_of(self._places[index])) - 8)))
        self._stick = self._end is None and bar.value() >= bar.maximum() - 6
        self._jumped = (index, bar.value())
        self.view_changed.emit()

    # -- links to a section ("[Setup](#setup)") ----------------------------------------------------------------------

    def _sections(self, index: int):
        """(position, words, rank) of what a link could mean in one drawn message: headings (rank 0, or 1 inside a box
        such as the thinking box), and lines that are bold all through, which some models use as headings (rank 2)."""
        start = self._places[index]
        stop = min((p for p in self._places.values() if p > start), default=self.document().characterCount())
        block = self.document().findBlock(start)
        while block.isValid() and block.position() < stop:
            words = self._strip(block.text()).strip()
            if words:
                if block.blockFormat().headingLevel():
                    yield block.position(), words, 1 if QTextCursor(block).currentTable() else 0
                elif len(words) <= 120 and all(f.charFormat().fontWeight() >= QFont.Weight.DemiBold for f in _fragments(block)):
                    yield block.position(), words, 2
            block = block.next()

    def go_to_section(self, fragment: str) -> bool:
        """Scroll to the section a link names, looking in the reply the link is in before the others."""
        if not self._places: return False
        point, self._click = self._click, None
        clicked = (self.cursorForPosition(point) if point is not None else self.textCursor()).position()
        here = max((i for i, position in self._places.items() if position <= clicked), default=min(self._places))
        for index in sorted(self._places, key=lambda i: (i != here, i > here, abs(i - here))):
            message = self.messages()[index]
            wanted = named_targets(str(message.get("content", ""))).get(fragment, fragment)
            position = find_section(wanted, list(self._sections(index)))
            if position is None: continue
            bar = self.verticalScrollBar()
            self._restore = self._jumped = None
            bar.setValue(max(0, min(bar.maximum(), round(self._top_of(position)) - 8)))
            self._stick = self._end is None and bar.value() >= bar.maximum() - 6
            self.view_changed.emit()
            return True
        return False

    def show_more_reasoning(self, index: int):
        self._page_timer.stop()
        message = self._message(index)
        if not message: return
        self._think_pages[id(message)] = self._think_pages.get(id(message), 1) + 1
        self._redraw_keeping(from_bottom=message.get("status") == "generating")     # while it is being written the newest part is shown

    def _range_changed(self, _low, high):
        if self._programmatic: return
        bar = self.verticalScrollBar()
        self._programmatic = True
        try:
            if self._stick: bar.setValue(high)
            elif self._restore is not None:
                bar.setValue(min(self._restore, high))
                if high >= self._restore: self._restore = None
        finally: self._programmatic = False

    def restyle(self):
        """Redraw with the current theme colors (the HTML bakes them in)."""
        messages, title, text = getattr(self, "_last", ([], "", ""))
        self.render(messages, title, text)

    def _link_clicked(self, url):
        if url.scheme() == "earlier":
            self.show_earlier()
        elif url.scheme() == "later":
            self.show_later()
        elif not url.scheme() and not url.path() and url.hasFragment():
            if not self.go_to_section(url.fragment()):
                QToolTip.showText(QCursor.pos(), "There is no section by that name in this reply", self)
        elif url.scheme() == "more":
            if url.path().isdigit(): self.show_more_reasoning(int(url.path()))
        elif url.scheme() == "think":
            messages = getattr(self, "_last", ([],))[0]
            try: message = messages[int(url.path())]
            except (ValueError, IndexError): return
            message["thinking_open"] = not self.thinking_opened(message)
            self.restyle()
        elif url.scheme() in ("work", "step"):
            parts = url.path().split(":")
            if not all(part.isdigit() and len(part) < 10 for part in parts): return
            message = self._message(int(parts[0]))
            if not message.get("tools"): return
            if url.scheme() == "work" and len(parts) == 1:
                message["work_open"] = not self._work_open(message)
            elif url.scheme() == "step" and len(parts) == 2:
                steps = steps_for(message)
                number = int(parts[1])
                if number >= len(steps): return
                step = steps[number]
                step["open"] = not step.get("open")
                message["activity"] = steps
            self.restyle()
        elif url.scheme() == "presented":
            match = re.fullmatch(r"([0-9]{1,9}):([0-9]{1,6}):(open|menu|save|folder|copy|all)", url.path())
            if match: self._activate((int(match[1]), int(match[2])), match[3])
        elif url.scheme() == "toolcopy":
            self._copy_tool_field(url.path())
        elif url.scheme() in ("tool", "toolview"):
            mode = url.scheme() == "toolview"
            pattern = r"([0-9]{1,9}):([0-9]{1,9})" + (r":(raw|formatted)" if mode else "")
            match = re.fullmatch(pattern, url.path())
            if not match: return
            message = self._message(int(match[1]))
            tools = message.get("tools") or []
            if not self._work_open(message) or int(match[2]) >= len(tools): return
            record = tools[int(match[2])]
            if mode:
                if not record.get("open"): return
                if match[3] == "raw": self._raw_tools[id(record)] = record
                else: self._raw_tools.pop(id(record), None)
            else:
                record["open"] = not record.get("open")
            # Keep the selector in view if an expanded call grows past the bottom.
            self._stick, self._restore = False, None
            self.restyle()
            bar = self.verticalScrollBar()
            self._stick = self._end is None and bar.value() >= bar.maximum() - 6
        elif url.scheme() in ("image", "file"):
            path = media.path_of(self._media_state, url.path()) if self._media_state else None
            if path is not None: QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))      # your own picture or file (a .txt copy), in the system's viewer
        elif url.scheme() in ("http", "https"):
            QDesktopServices.openUrl(url)        # only when the reader clicks; nothing is ever fetched automatically
        elif url.scheme() == COPY_SCHEME.rstrip(":"):
            self.copy_code(unquote(url.toEncoded().data().decode("ascii", "replace")[len(COPY_SCHEME):]))

    def _copy_tool_field(self, path):
        match = re.fullmatch(r"([0-9]{1,9}):([0-9]{1,9}):(arguments|review|result)", path)
        if not match: return
        index, number, field = match.groups()
        message = self._message(int(index))
        tools = message.get("tools") or []
        if not self._work_open(message) or int(number) >= len(tools): return
        record = tools[int(number)]
        if not record.get("open"): return
        live = self.live_tools.get(id(record))
        value = live.buffer.getvalue() if live and field == live.field else record.get(field)
        if not value: return
        QGuiApplication.clipboard().setText(str(value))
        self._copied_tool = (id(record), field)
        self._tool_copy_timer.start(1600)
        self.restyle()

    def _forget_tool_copy(self):
        self._copied_tool = None
        self.restyle()

    def copy_code(self, code: str):
        """Put a code block on the clipboard and show "Copied" on its link for a moment."""
        QGuiApplication.clipboard().setText(code)
        self._copied = code
        self.restyle()
        QTimer.singleShot(1600, self, lambda: self._forget_copied(code))

    def _forget_copied(self, code: str):
        if self._copied == code:
            self._copied = ""
            self.restyle()

    @staticmethod
    def thinking_opened(message: dict) -> bool:
        """Start folded and keep an explicit choice through streaming and completion."""
        return message.get("thinking_open") is True

    @staticmethod
    def _preview_lines(thinking: str, font: QFont, width: int, limit: int = THINK_PREVIEW_LINES, *, literal=False) -> list[str]:
        """The last few lines of what the model is writing, as plain text without markdown marks, wrapped to ``width`` as
        the open block would wrap them."""
        option = QTextOption(); option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        out, end = [], len(thinking)
        while end > 0 and len(out) < limit:
            start = thinking.rfind("\n", 0, end) + 1
            # A very long paragraph is wrapped from a point that moves only now and then, so its lines hold still.
            begin = start + max(0, end - start - 4000) // 2000 * 2000
            if literal:
                plain = thinking[begin:end].expandtabs(4)
            else:
                line = re.sub(r"^\s*(?:#{1,6}\s+|>+\s*|[-*+]\s+|\d+[.)]\s+)", "", thinking[begin:end])
                plain = " ".join(re.sub(r"(?<!\w)[*_]+|[*_]+(?!\w)|[`$]+", "", line).split())
            end = start - 1
            if not plain or (literal and not plain.strip()): continue
            layout = QTextLayout(plain, font); layout.setTextOption(option); layout.beginLayout()
            units, rows = plain.encode("utf-16-le", "surrogatepass"), []          # Qt counts in UTF-16
            while (row := layout.createLine()).isValid():
                row.setLineWidth(width)
                first = row.textStart() * 2
                rows.append(units[first:first + row.textLength() * 2].decode("utf-16-le", "replace").rstrip())
            layout.endLayout()
            out[:0] = rows
        return out[-limit:]

    def _thinking_font(self) -> QFont:
        font = QFont("DejaVu Sans"); font.setPixelSize(12); font.setItalic(True)                  # the thinking text's own style (see gui/markdown.py)
        return font

    def _thinking_html(self, index: int, message: dict) -> str:
        """A message's reasoning. Showing text (open, or a collapsed block that is still thinking) it sits in a rounded, outlined
        box: the box is a one-cell table that only provides the padding, and `paintEvent` draws its outline. A finished block that is
        folded away is just its header line, with room under it."""
        thinking = message.get("thinking", "")
        if not thinking: return ""
        thinking = self._strip(thinking)
        waiting = message.get("status") == "generating" and not message.get("content")
        opened = self.thinking_opened(message)
        seconds = message.get("thinking_seconds")
        title = "Thinking\u2026" if waiting else ("Thought" + self._duration(seconds, compact=True) if seconds and seconds >= 1 else "Thoughts")
        muted = C["text_muted"]
        arrow = "\u25be" if opened else "\u25b8"
        link = f'<a href="think:{index}" style="color:{muted};text-decoration:none">{arrow} {title}</a>'
        if not opened and not waiting:                                                              # finished and folded: only the header, with space before the answer
            return f'<p style="font-size:12px;margin-top:0px;margin-bottom:12px">{link}</p>'
        if not opened: return self._thinking_preview(link, thinking, standalone=True)
        return self._outlined_step(link, self._reasoning_html(index, message, thinking), 6, standalone=True)

    def _thinking_preview(self, link, thinking, *, standalone=False):
        """Show the most recent wrapped lines of the active, folded thought."""
        room = max(40, self.viewport().width() - 2 * PAGE_SIDE - 2 * THINK_PAD - 16)
        lines = "<br>".join(html.escape(line) for line in self._preview_lines(thinking, self._thinking_font(), room))
        inner = f'<p style="margin-top:0px;margin-bottom:0px;color:{C["text_muted"]};font-size:12px;font-style:italic;white-space:pre">{lines}</p>'
        return self._outlined_step(link, inner, 4, standalone=standalone)

    def _outlined_step(self, link, inner, head_gap=8, *, standalone=False):
        """One rounded outline for a visible thinking block or an expanded work step."""
        self._think_width = self.viewport().width()
        # The sides' padding is the cell's. The padding above and below is two blank lines (the first carries the mark): Qt's
        # own vertical cell padding is not the same on every side, and the outline is drawn from these two lines, so they set it exactly.
        gap = f'<p style="margin-top:0px;margin-bottom:0px;font-size:{THINK_PAD_FONT}px">'
        above, below = (8, 14) if standalone else (5, 8)
        return (f'<table width="100%" cellspacing="0" cellpadding="0" style="margin-top:{above}px;margin-bottom:{below}px"><tr><td style="padding-left:{THINK_PAD}px;padding-right:{THINK_PAD}px">'
                f'{gap}{THINK_MARK}&nbsp;</p><p style="font-size:12px;margin-top:0px;margin-bottom:{head_gap}px">{link}</p>{inner}{gap}&nbsp;</p></td></tr></table>')

    def _reasoning_html(self, index: int, message: dict, thinking: str) -> str:
        """Open reasoning. Very long reasoning is shown a page at a time: the newest part while it is being written, else from the start."""
        limit = self._think_pages.get(id(message), 1) * THINK_PAGE
        if len(thinking) <= limit: return to_markdown_html(thinking, "thinking", live=message.get("status") == "generating")
        link = lambda words: (f'<p style="font-size:12px;margin-top:6px;margin-bottom:6px"><a href="more:{index}" style="color:{C["accent"]};'
                              f'text-decoration:none">{words}</a></p>')
        if message.get("status") == "generating":
            start = len(thinking) - limit
            found = thinking.find("\n", start, start + 2000)
            if found >= 0: start = found + 1
            shown = thinking[start:]
            if thinking[:start].count("```") % 2: shown = "```\n" + shown      # the cut fell inside a code block
            return link("Show earlier reasoning") + to_markdown_html(shown, "thinking", live=True)
        end = thinking.rfind("\n\n", limit - 4000, limit)
        if end < 0: end = thinking.rfind("\n", limit - 4000, limit)
        if end < 0: end = limit
        return to_markdown_html(thinking[:end], "thinking") + link(f"{MORE_MARK}Show more reasoning ({100 * end // len(thinking)}% shown)")

    def _tool_html(self, index: int, number: int, record: dict) -> str:
        """One tool call as a quiet line in the reply; a click shows what was asked and what came back."""
        status = record.get("status")
        mark, color = {"ok": ("\u2713", C["success"]), "error": ("\u2715", C["danger"]), "declined": ("\u2715", C["warning"]),
                       "cancelled": ("\u25a0", C["text_muted"])}.get(status, ("\u2026", C["text_muted"]))
        label = self._strip(str(record.get("label") or record.get("name") or "Tool"))
        live = self.live_tools.get(id(record))
        if live:
            label, mark = live.header()
            label, color = self._strip(label), C["accent"]
        elif status == "pending" and record.get("label") and not record.get("running"):
            label = "Waiting for your answer" if record.get("name") == "ask_user" else f"Waiting for your approval: {label}"
        if record.get("review_decision") == "approve" and status == "ok" and record.get("name") != "terminal_command":
            label += " · Auto-approved"
        opened = bool(record.get("open"))
        arrow = "▾" if opened else "▸"
        link = (f'<a href="tool:{index}:{number}" style="color:{C["text_muted"]};text-decoration:none">{arrow} {html.escape(label)}</a>'
                f'&nbsp; <span style="color:{color}">{mark}</span>')
        if live and not opened:
            room = max(40, self.viewport().width() - 2 * PAGE_SIDE - 2 * THINK_PAD - 16)
            font = QFont("DejaVu Sans Mono")
            font.setPixelSize(12)
            lines = self._preview_lines(self._strip(live.recent()), font, room, literal=True)
            # Qt drops a trailing blank line in <pre> and can wrap the same
            # line twice. Use the already measured rows and keep a stable height
            # across indentation, field boundaries and partial escape sequences.
            lines += [""] * (THINK_PREVIEW_LINES - len(lines))
            preview = "<br>".join(html.escape(line) or "&nbsp;" for line in lines)
            inner = (f'<p style="margin:0;white-space:pre;font-size:12px;color:{C["text_subtle"]};'
                     f'font-family:{tool_preview.MONO}">{preview}</p>')
            return self._outlined_step(link, inner, 4)
        if not opened: return self._folded_step(link)

        raw = id(record) in self._raw_tools
        toolbar = tool_preview.toolbar(f"{index}:{number}", raw, record, self._copied_tool, live)
        if not raw:
            body = tool_preview.streaming(live) if live else tool_preview.formatted(record)
            return self._outlined_step(link, self._strip(toolbar + body))

        def section(field, title, empty, name=""):
            streaming = live is not None and field == live.field
            text = live.tail if streaming else str(record.get(field) or "")
            if streaming and live.buffer.tell() > len(text): title += " · Recent text"
            return tool_field_html(title, text, f"toolcopy:{index}:{number}:{field}",
                                   self._copied_tool == (id(record), field), empty=empty, name=name, streaming=streaming)

        name = str(record.get("name") or "Tool")
        if name == "terminal_command":
            if record.get("proposed_command"): name += " · Edited by you"
        inner = toolbar + section("arguments", "Parameters", "None", name) + tool_divider_html()
        if record.get("review"):
            title = "Auto Review · Original command" if record.get("proposed_command") else "Auto Review"
            inner += section("review", title, "") + tool_divider_html()
        if not live or live.terminal:
            inner += section("result", "Live output" if live else "Result", "Waiting for result…" if status == "pending" else "No result")
        return self._outlined_step(link, self._strip(inner))

    @staticmethod
    def _folded_step(link):
        return f'<p style="font-size:12px;margin-left:16px;margin-top:4px;margin-bottom:8px">{link}</p>'

    @staticmethod
    def _work_open(message):
        return message.get("work_open", message.get("status") == "generating")

    @staticmethod
    def _duration(seconds, compact=False):
        if not isinstance(seconds, (float, int)) or not math.isfinite(seconds): return ""
        if seconds < 1: return " for <1 second"
        if compact and round(seconds) < 60: return f" for {seconds:.0f} s"
        return " for " + elapsed_text(seconds)

    def _activity_text(self, index, number, message, step, active):
        kind = step["kind"]
        thinking = kind == "thinking"
        if thinking:
            title = "Thinking…" if active else "Thought" + self._duration(step.get("seconds"))
        else:
            title = "Intermediate output"
        opened = step.get("open", False)
        arrow = "▾" if opened else "▸"
        link = (f'<a href="step:{index}:{number}" style="color:{C["text_muted"]};text-decoration:none">'
                f'{arrow} {html.escape(title)}</a>')
        if not opened and not (thinking and active): return self._folded_step(link)
        text = self._strip(message.get(kind, "")[step["start"]:step.get("end")]).strip()
        if not opened: return self._thinking_preview(link, text)
        inner = self._reasoning_html(index, message, text) if thinking else to_markdown_html(text)
        return self._outlined_step(link, inner)

    def _reply_with_tools(self, index: int, message: dict) -> tuple[str, str]:
        """Group activity in stream order. Only the final output sits outside the disclosure."""
        tools = message["tools"]
        live = message.get("status") == "generating"
        opened = self._work_open(message)
        steps = steps_for(message)
        end = len(steps)
        answer = self._strip(final_output(message, steps))
        if steps and steps[-1]["kind"] == "content":
            end -= 1
        title = "Working…" if live else "Worked" + self._duration(message.get("work_seconds"))
        arrow = "▾" if opened else "▸"
        parts = [f'<p style="font-size:12px;margin-top:0px;margin-bottom:10px">'
                 f'<a href="work:{index}" style="color:{C["text_subtle"]};text-decoration:none">'
                 f'<b>{arrow} {html.escape(title)}</b></a></p>']
        if opened:
            for n in range(end):
                step = steps[n]
                if step["kind"] == "tool":
                    number = step["index"]
                    parts.append(self._tool_html(index, number, tools[number]))
                else:
                    parts.append(self._activity_text(index, n, message, step, live and n == len(steps) - 1))
        return "".join(parts), to_markdown_html(answer, live=live) if answer.strip() else ""

    def _presented_html(self, index, message):
        files = presented_files(message)
        if not files: return ""
        self._file_width = self.viewport().width()
        return self._strip(file_cards.markup(index, files, self._file_width - 2 * PAGE_SIDE))

    def _visible_files(self):
        offset = QPointF(-self.horizontalScrollBar().value(), -self.verticalScrollBar().value())
        return file_cards.visible(self.document(), self._file_cards, offset, self.viewport().height())

    def _file_menu(self, target):
        index, number = target
        message = self._message(index)
        # The transient menu belongs to the viewport. Its callback must not keep the parent alive.
        view = weakref.ref(self)
        def choose(action):
            transcript = view()
            if transcript is not None and transcript._message(index) is message:
                transcript.presented_action.emit(index, number, action)

        for key, _, _, parts in self._visible_files():
            if key != target: continue
            for action, area, _, _ in parts:
                if action == "menu":
                    file_cards.show_menu(self.viewport(), area, choose)
                    return

    def _replace_reply(self, start, markup):
        """Replace only the final assistant block. Markdown can reinterpret earlier lines of this reply."""
        cursor = QTextCursor(self.document())
        cursor.setPosition(start)
        heading = cursor.blockFormat()
        cursor.movePosition(QTextCursor.MoveOperation.End, QTextCursor.MoveMode.KeepAnchor)
        cursor.beginEditBlock()
        try:
            cursor.insertHtml(markup)
            # Qt merges the end spacer's block format into the first paragraph.
            cursor.setPosition(start)
            cursor.setBlockFormat(heading)
        finally:
            cursor.endEditBlock()

    def render(self, messages: list[dict], empty_title="", empty_text="", *, streaming=False):
        self._resize_anchor = None
        if self._raw_tools:
            if messages is not getattr(self, "_last", (None,))[0]:
                self._raw_tools.clear()
            elif not streaming:
                # A deletion or retry can replace tool records inside the same list.
                self._raw_tools = {id(r): r for m in messages for r in m.get("tools") or []
                                   if id(r) in self._raw_tools}
        self._last = (messages, empty_title, empty_text)
        order, players = [], []                                # the replies that get a footer; the replies that get an audio player
        bar = self.verticalScrollBar()
        target = self._restore if self._restore is not None else bar.value()      # where the reader was, before this redraw
        if messages: self._set_window(messages)
        else: self._window_of, self._first, self._end = None, 0, None
        if self._end is not None and self._end >= len(messages): self._end = None
        stop = len(messages) if self._end is None else self._end
        # Reuse the stable prefix only on engine updates. Explicit renders (edits, theme,
        # reflow, navigation and completion) always rebuild all markers and formatting.
        key = None
        if (self._actions and self._end is None and messages and messages[-1]["role"] == "assistant"
                and messages[-1].get("status") == "generating" and not messages[-1].get("audio")):
            key = (id(messages), id(messages[-1]), stop, self._first, self.viewport().width())
        incremental = streaming and key is not None and key == self._stream_key and stop - 1 in self._places
        self._stream_key = key
        if not incremental:
            self._think_width = self._file_width = 0
        if not messages:
            body = f'<h2 style="color:{C["text"]}">{html.escape(empty_title)}</h2><p style="color:{C["text_muted"]}">{html.escape(empty_text)}</p>' if empty_title or empty_text else ""
        else:
            blocks, muted = [], C["text_muted"]
            if self._first and not incremental:
                blocks.append(f'<p align="center" style="font-size:12px;margin-top:0px;margin-bottom:18px"><a href="earlier:" style="color:{muted}">'
                              f'Show earlier messages ({self._first})</a></p>')
            for index in range(stop - 1 if incremental else self._first, stop):
                m = messages[index]
                user = m["role"] == "user"
                role = "You" if user else (m.get("model_name") or "Trance")
                color = C["text_subtle"] if user else C["accent"]
                content = m.get("content", "")
                if user or not m.get("tools"): content = self._strip(content)
                bubble = user and self._actions                                                # your messages sit in a bubble beside the replies
                pictures = self._images_html(m) + self._files_html(m) if bubble else ""
                activity = "" if user or m.get("tools") else self._thinking_html(index, m)
                if bubble and not content.strip(): text = ""                                   # pictures with no words: no empty bubble
                elif bubble:
                    left, right = self._bubble_margins(content)
                    above, below = self._bubble_spacers()
                    spacer = lambda size: f'<p style="margin-top:0px;margin-bottom:0px;font-size:{size}px">&nbsp;</p>'
                    text = (spacer(above) + f'<p style="color:{C["text"]};line-height:150%;margin-top:0px;margin-bottom:0px;margin-left:{left}px;margin-right:{right}px">'
                            f'{BUBBLE_MARK}{html.escape(content).replace(chr(10), "<br>")}</p>' + spacer(below))
                elif user: text = f'<p style="color:{C["text"]};line-height:150%;margin-top:0px;margin-bottom:0px">{html.escape(content).replace(chr(10), "<br>")}</p>'
                elif m.get("tools"): activity, text = self._reply_with_tools(index, m)
                elif content.strip(): text = to_markdown_html(content, live=m.get("status") == "generating")
                elif m.get("status") == "generating": text = "" if m.get("thinking") else f'<p style="color:{muted};margin-top:0px;margin-bottom:0px">{"Generating speech" if m.get("speech_mode") == "speak" else "Generating"}\u2026</p>'
                elif m.get("audio") and self._audio is not None: text = ""                     # a spoken reply: the player below is the reply
                else: text = f'<p style="color:{muted};margin-top:0px;margin-bottom:0px">No response text.</p>'
                if not user and self._actions and m.get("tools"):
                    text += self._presented_html(index, m)
                answering = user and index + 1 < len(messages) and messages[index + 1].get("status") == "generating"      # its reply is still being written
                footer = self._actions and m.get("status") != "generating" and not answering
                if footer and activity:
                    # Keep the boundary out of the answer itself, including its headings and links.
                    before, closing, after = activity.rpartition("</p>")
                    activity = before + ANSWER_MARK + closing + after
                # A footer shows the speed itself; a reply without numbers (an error, an older chat) keeps its note as text.
                note = "" if footer and isinstance(m.get("metrics"), dict) and m.get("status") != "failed" else html.escape(m.get("note", ""))
                note_html = f'<p style="color:{muted};font-size:11px;margin-top:2px;margin-bottom:0px">{note}</p>' if note else ""
                footer_html = f'<p style="margin-top:6px;margin-bottom:0px;font-size:20px">{FOOTER_MARK}</p>' if footer else ""
                if footer: order.append(index)
                audio_html = ""
                clips = audio_clips(m) if self._audio is not None else []
                if clips:
                    audio_html = f'<p style="margin-top:{8 if content.strip() else 0}px;margin-bottom:0px;font-size:{self._player_font_size()}px">{AUDIO_MARK}</p>'
                    audio_html *= len(clips)
                    players.extend((index, n) for n in range(len(clips)))
                elif not user and self._audio is not None and m.get("audio_pending") and m.get("status") == "generating":
                    audio_html = f'<p style="color:{muted};margin-top:8px;margin-bottom:0px">Generating audio\u2026</p>'
                elif not user and self._audio is not None and m.get("speech_error"):          # the text was written but could not be spoken: say so where the player would be
                    audio_html = f'<p style="color:{C["warning"]};font-size:12px;margin-top:8px;margin-bottom:0px">Couldn\u2019t turn this reply into speech: {html.escape(str(m["speech_error"]))}</p>'
                blocks.append(("" if bubble else f'<p style="color:{color};font-size:12px;margin-top:0px;margin-bottom:8px"><b>{html.escape(role.upper())}</b></p>')
                              + activity + pictures + text + audio_html + note_html + footer_html
                              + f'<p style="margin-top:0px;margin-bottom:0px;font-size:{14 if footer else 26}px">&nbsp;</p>')     # the gap between messages
                if self._actions: blocks[-1] = _FIRST_BLOCK.sub(r"\1" + MESSAGE_MARK, blocks[-1], count=1)
            if self._end is not None:
                blocks.append(f'<p align="center" style="font-size:12px;margin-top:0px;margin-bottom:12px"><a href="later:" style="color:{muted}">'
                              f'Show later messages ({len(messages) - stop})</a></p>')
            body = "".join(blocks)
            if self._copied: body = mark_copied(body, self._copied)
        if (self.task_messages or self.queued_messages) and self._end is None:
            for index, task in (self.task_messages | self.queued_messages).items():
                heading = html.escape(task["note"])
                content = html.escape(self._strip(task["content"])).replace(chr(10), "<br>")
                body += (f'<p align="right" style="color:{C["text_subtle"]};font-size:12px;margin-bottom:6px">{heading}</p>'
                         f'<p align="right" style="color:{C["text_muted"]};line-height:150%;margin-top:0px;margin-bottom:0px">{content}</p>'
                         f'<p style="margin-top:6px;margin-bottom:16px;font-size:20px">{FOOTER_MARK}</p>')
                order.append(index)
        # Redraw atomically. After setHtml returns, Qt still reports the scroll range of the *previous*, half-laid-out
        # document and only corrects it during the next paint. Pinning the view to that stale range painted one frame
        # at the wrong position and a second one at the right position (a jump that grows with the length of the
        # reply, which is the flicker seen while following a long response). So: hold painting back, finish the layout
        # now, set the true range from the document itself, then position the view and let exactly one frame through.
        #
        # The scroll bar must also stay on screen through the swap. `setHtml` empties the document for a moment, the range
        # drops to nothing, and with the "as needed" policy Qt hides the bar and shows it again (about once per redraw, 25
        # times a second while a reply streams). A scroll bar that is hidden forgets that the mouse is holding it: a drag
        # was cut off at the next redraw, and the release that followed was never seen, so the bar stayed "held" and
        # seemed dead. Holding the policy at "always on" for the swap means it is never hidden while it is in use.
        viewport = self.viewport()
        viewport.setUpdatesEnabled(False)
        pinned = bar.isVisible()
        self._programmatic = self._rendering = True
        if pinned: self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        try:
            markup = '<html><body style="font-family:DejaVu Sans;font-size:14px;margin:24px">' + body + '</body></html>'
            if incremental:
                self._replace_reply(self._places[stop - 1], markup)
                if self.task_messages or self.queued_messages:
                    self._find_footers(order, self._places[stop - 1])
            else:
                self.setHtml(markup)
            self.document().idealWidth()
            if not incremental:
                self._find_places(stop)
                self._find_footers(order)
                self._find_bubbles()
                self._find_players(players)
            start = self._places[stop - 1] if incremental else 0
            self._find_thinks(start)
            self._find_mores(start)
            self._find_cards()
            bar.setRange(0, max(0, round(self.document().size().height()) - viewport.height()))
            if self._stick:
                bar.setValue(bar.maximum()); self._restore = None
            else:
                bar.setValue(min(target, bar.maximum()))
                self._restore = target if target > bar.maximum() else None            # layout is not finished yet: finish restoring later
        finally:
            if pinned: self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            self._programmatic = self._rendering = False
            viewport.setUpdatesEnabled(True)
        if self._guide and not incremental: self._map_reading()
        self._refresh_copy_hover()
        self._position_controls()
        self._queue_reflow()                                   # only if the scroll bar came or went and so changed the width the bubbles were sized for
        self.view_changed.emit()

    def _find_places(self, stop: int):
        self._places = {}
        if not self._actions: return
        document, cursor = self.document(), QTextCursor(self.document())
        for index in range(self._first, stop):
            cursor = document.find(MESSAGE_MARK, cursor)
            if cursor.isNull(): break
            self._places[index] = cursor.selectionStart()


    # ---- the footer under each finished reply ----------------------------------------------------------------------

    def set_generation_blocked(self, reason: str):
        """Regenerate and Generate response need the engine, so they wait (with `reason` as their tip) while it is busy,
        whichever chat is open. Edit, Branch and Delete follow `set_actions_locked` instead."""
        if reason == self._generation_blocked: return
        self._generation_blocked = reason
        self.viewport().update()

    def set_read_aloud(self, enabled, reading=None):
        if reading is not self._reading and self._guide:
            self._guide = self._spoken_word = None
            self._word_spans = []
            self.setExtraSelections([])
        self._read_aloud, self._reading = enabled, reading
        self.viewport().update()

    def prepare_reading(self, chunks):
        self._guide = ReadingGuide(chunks)
        self._follow_words = True
        self._map_reading()

    def _map_reading(self):
        """Index the final answer only, even when the work or thinking section is expanded."""
        def blocks():
            for index, position in self._footers:
                if index < -1 and self._message(index) is self._reading:
                    block = self.document().findBlock(position).previous()
                    yield block.position(), block.text()
                    return
            for index, start in self._places.items():
                if self._message(index) is not self._reading: continue
                doc = self.document()
                stop = self._places.get(index + 1, doc.characterCount())
                user = self._reading["role"] == "user"
                if user or self._reading.get("thinking") or self._reading.get("tools"):
                    answer = doc.find(BUBBLE_MARK if user else ANSWER_MARK, start)
                    if answer.isNull() or answer.selectionStart() >= stop: return
                    block = answer.block() if user else answer.block().next()
                else:
                    block = doc.findBlock(start).next()  # Ordinary replies start immediately after the role.
                while block.isValid() and block.position() < stop:
                    text = block.text()
                    if FOOTER_MARK in text: break
                    yield block.position(), text
                    block = block.next()
                return
        self._word_spans = self._guide.locations(blocks())
        self._paint_spoken_word()

    def reading_position(self, part, position_ms, duration_ms, *, seek=False):
        if not self._guide: return
        if seek: self._follow_words = True
        word = self._guide.word_at(part, position_ms, duration_ms)
        if seek or word != self._spoken_word:
            self._spoken_word = word
            self._paint_spoken_word()

    def _paint_spoken_word(self):
        # A foreground-only selection lets the painter round the background independently.
        span = self._word_spans[self._spoken_word] if self._spoken_word is not None else None
        if not span:
            self.setExtraSelections([])
            return
        mark = QTextEdit.ExtraSelection()
        mark.cursor = QTextCursor(self.document())
        mark.cursor.setPosition(span[0])
        if self._follow_words and not self._rendering:
            rect = self.cursorRect(mark.cursor)
            height = self.viewport().height()
            if rect.top() < 0 or rect.bottom() >= height:
                bar = self.verticalScrollBar()
                self._stick, self._restore = False, None
                self._programmatic = True
                try: bar.setValue(bar.value() + rect.top() - height // 4)
                finally: self._programmatic = False
        mark.cursor.setPosition(span[1], QTextCursor.MoveMode.KeepAnchor)
        mark.format.setForeground(QColor(C["on_accent"]))
        self.setExtraSelections([mark])

    def _spoken_rects(self):
        """Resolve the word's current viewport coordinates, including wrapped lines."""
        if self._spoken_word is None: return
        span = self._word_spans[self._spoken_word]
        if not span: return
        start, stop = span
        cursor = QTextCursor(self.document())
        cursor.setPosition(start)
        block = cursor.block()
        layout = block.layout()
        while start < stop:
            offset = start - block.position()
            line = layout.lineForTextPosition(offset)
            if not line.isValid(): return
            end = min(stop - block.position(), line.textStart() + line.textLength())
            if end <= offset: return
            rect = QRectF(self.cursorRect(cursor))
            rect.setWidth(line.cursorToX(end)[0] - line.cursorToX(offset)[0])
            yield rect.normalized().adjusted(-2, -1, 2, 1)
            start = block.position() + end
            cursor.setPosition(start)

    def set_actions_locked(self, locked: bool):
        """While a reply is being written, Edit, Branch and Delete wait (Copy keeps working)."""
        if locked == self._locked: return
        self._locked = locked
        if locked: self._armed = -1
        self.viewport().update()

    # ---- your messages in a bubble -------------------------------------------------------------------------------------

    @staticmethod
    def _bubble_font() -> QFont:
        font = QFont("DejaVu Sans"); font.setPixelSize(14)                               # the page font (see `render`)
        return font

    def _bubble_margins(self, text: str):
        """(left, right) margins that push a message's paragraph to the right edge, as wide as its text needs and no wider.
        The text is laid out here the way the transcript will lay it out (same font, same wrapping), so the widest line it
        reports is the width the paragraph needs, and the bubble has the same space at its right as at its left."""
        self._bubble_width = self.viewport().width()
        room = max(120, self._bubble_width - 2 * PAGE_SIDE)                              # the text column
        limit = max(120, int(room * BUBBLE_SHARE) - 2 * BUBBLE_PAD_X)
        probe = QTextDocument(); probe.setDefaultFont(self._bubble_font()); probe.setDocumentMargin(0)
        option = QTextOption(); option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere); probe.setDefaultTextOption(option)
        probe.setTextWidth(limit); probe.setPlainText(text or " ")
        wanted = math.ceil(probe.idealWidth()) + 1                                       # one pixel so rounding can never wrap a line early
        wide = min(limit, wanted) + 2 * BUBBLE_PAD_X
        return (room - wide) + BUBBLE_PAD_X, BUBBLE_PAD_X                               # added to the page's own 24px side margins

    def _bubble_ink(self):
        """How far the ink of ordinary text reaches above its baseline and below it, and the leading `line-height:150%` adds under each line."""
        metrics = QFontMetricsF(self._bubble_font())
        ink = metrics.tightBoundingRect("Hlg")                                            # a capital and ascender, and a descender
        return -ink.top(), ink.bottom(), metrics

    def _bubble_spacers(self):
        """Font sizes (px) of the blank lines above and below a bubble's text. They only have to reserve the room the
        bubble is painted into (see `_bubble_rects`, which centers it on the ink), so each is sized to just cover it:
        the one below is much smaller because the text line's own leading already sits under the text."""
        up, down, metrics = self._bubble_ink()
        per_px = metrics.height() / 14.0                                                 # a blank line's height for each pixel of its font size
        above = BUBBLE_PAD_V - (metrics.ascent() - up)                                   # room above the text line: the gap, less the empty space over the ink inside it
        below = BUBBLE_PAD_V + down - (metrics.descent() + 0.5 * metrics.height())       # room under it: the gap, less what the line already has under the ink
        return max(1, math.ceil(above / per_px)), max(1, math.ceil(below / per_px))

    def _find_bubbles(self):
        """Remember where each bubble's paragraph landed, as document positions that stay valid until the next render."""
        self._bubbles = []
        document, cursor = self.document(), QTextCursor(self.document())
        while True:
            cursor = document.find(BUBBLE_MARK, cursor)
            if cursor.isNull(): break
            self._bubbles.append(cursor.selectionStart())

    def _bubble_rects(self):
        """The bubbles that are on screen now, in viewport coordinates.

        A bubble is drawn around the ink of its text, the same distance (BUBBLE_PAD_V) above the first line's capitals
        and below the last line's descenders, rather than around the paragraph's boxes: `line-height:150%` puts its extra
        room under every line, so the paragraph's box is lopsided and a bubble hugging it had more space below than above."""
        document, layout = self.document(), self.document().documentLayout()
        offset = QPointF(-self.horizontalScrollBar().value(), -self.verticalScrollBar().value())
        up, down, _metrics = self._bubble_ink()
        for position in self._bubbles:
            block = document.findBlock(position)
            lines = block.layout()
            if lines.lineCount() == 0: continue
            first, last = lines.lineAt(0), lines.lineAt(lines.lineCount() - 1)
            rect = layout.blockBoundingRect(block).translated(offset)
            top = lines.position().y() + offset.y() + first.y() + first.ascent() - up - BUBBLE_PAD_V               # the first baseline, less the ink above it, less the gap
            bottom = lines.position().y() + offset.y() + last.y() + last.ascent() + down + BUBBLE_PAD_V            # the last baseline, plus the ink below it, plus the gap
            if bottom < 0 or top > self.viewport().height(): continue
            left = rect.left() + block.blockFormat().leftMargin() - BUBBLE_PAD_X                 # the text starts after the paragraph's own margin
            yield QRectF(left, top, rect.width() + 2 * BUBBLE_PAD_X, bottom - top)

    # ---- the outlined boxes around thinking ------------------------------------------------------------------------

    def _find_mores(self, start=0):
        """Remember where each "Show more reasoning" line landed, so that scrolling to it can load the next part."""
        self._mores = [(i, pos) for i, pos in self._mores if pos < start] if start else []
        document, cursor = self.document(), QTextCursor(self.document())
        cursor.setPosition(start)
        while True:
            cursor = document.find(MORE_MARK, cursor)
            if cursor.isNull(): break
            block = cursor.block()
            anchor = next((f.charFormat().anchorHref() for f in _fragments(block) if f.charFormat().anchorHref().startswith("more:")), "")
            if anchor[5:].isdigit(): self._mores.append((int(anchor[5:]), cursor.selectionStart()))

    def _find_cards(self):
        """Remember where the code blocks and markdown tables are. A code block is known by the Copy link in its top right
        cell; a markdown table by its cell padding (the tables that only lay the page out have none)."""
        self._codes, self._tables, self._file_cards = [], [], []
        pending = [self.document().rootFrame()]
        while pending:
            frame = pending.pop()
            pending.extend(frame.childFrames())
            if not isinstance(frame, QTextTable): continue
            if frame.format().toTableFormat().cellPadding() in TABLE_PAD:
                self._tables.append(frame.cellAt(0, 0).firstPosition())
            elif target := file_cards.identify(frame):
                self._file_cards.append((frame.cellAt(0, 0).firstPosition(), target))
            elif frame.rows() == 2 and frame.columns() == 2:
                corner = frame.cellAt(0, 1).firstCursorPosition().block()
                if any(f.charFormat().anchorHref().startswith(COPY_SCHEME) for f in _fragments(corner)):
                    self._codes.append(frame.cellAt(0, 0).firstPosition())

    def _table_grids(self):
        """(outline, row edges, column edges) for the tables on screen now, in viewport coordinates."""
        document, layout = self.document(), self.document().documentLayout()
        offset = QPointF(-self.horizontalScrollBar().value(), -self.verticalScrollBar().value())
        height = self.viewport().height()
        for position in self._tables:
            cursor = QTextCursor(document); cursor.setPosition(position)
            table = cursor.currentTable()
            if table is None: continue
            pad = table.format().cellPadding()
            box = lambda row, column, last=False: layout.blockBoundingRect((table.cellAt(row, column).lastCursorPosition() if last
                                                                           else table.cellAt(row, column).firstCursorPosition()).block()).translated(offset)
            top = box(0, 0).top() - pad
            if top > height: continue
            bottom = max(box(table.rows() - 1, c, True).bottom() for c in range(table.columns())) + pad
            if bottom < 0: continue
            rows = [box(r, 0).top() - pad for r in range(1, table.rows())]
            columns = [box(0, c).left() - pad for c in range(1, table.columns())]
            left, right = box(0, 0).left() - pad, box(0, table.columns() - 1).right() + pad
            yield QRectF(left, top, right - left, bottom - top), rows, columns

    def _paint_tables(self, painter: QPainter):
        for rect, rows, columns in self._table_grids():
            card = rect.adjusted(0.5, 0.5, -0.5, -0.5)
            shape = QPainterPath(); shape.addRoundedRect(card, CODE_RADIUS, CODE_RADIUS)
            if rows:                                                                  # the header row stands apart
                head = QPainterPath(); head.addRect(QRectF(card.left(), card.top(), card.width(), rows[0] - card.top()))
                painter.fillPath(shape.intersected(head), QColor(C["table_header"]))
            painter.setPen(QPen(QColor(C["border_strong"]), 1)); painter.setBrush(Qt.BrushStyle.NoBrush)
            for y in rows: painter.drawLine(QPointF(card.left(), round(y) + 0.5), QPointF(card.right(), round(y) + 0.5))
            for x in columns: painter.drawLine(QPointF(round(x) + 0.5, card.top()), QPointF(round(x) + 0.5, card.bottom()))
            painter.drawPath(shape)

    def _code_cards(self, *, with_table=False):
        """(card, height of its top bar) for the code blocks on screen now, in viewport coordinates."""
        document, layout = self.document(), self.document().documentLayout()
        offset = QPointF(-self.horizontalScrollBar().value(), -self.verticalScrollBar().value())
        height = self.viewport().height()
        for position in self._codes:
            cursor = QTextCursor(document); cursor.setPosition(position)
            table = cursor.currentTable()
            if table is None: continue
            head = layout.blockBoundingRect(cursor.block()).translated(offset)
            first = layout.blockBoundingRect(table.cellAt(1, 0).firstCursorPosition().block()).translated(offset)
            last = layout.blockBoundingRect(table.cellAt(1, 0).lastCursorPosition().block()).translated(offset)
            top, bottom = head.top() - CODE_HEAD_PAD, last.bottom() + CODE_BODY_PAD
            if bottom < 0 or top > height: continue
            geometry = QRectF(first.left() - 16, top, first.width() + 32, bottom - top), head.bottom() + CODE_HEAD_PAD - top
            yield (*geometry, table) if with_table else geometry

    def _paint_codes(self, painter: QPainter):
        """A rounded card with one even outline: the top bar in its own tint, the code below it."""
        for rect, bar in self._code_cards():
            card = rect.adjusted(0.5, 0.5, -0.5, -0.5)
            shape = QPainterPath(); shape.addRoundedRect(card, CODE_RADIUS, CODE_RADIUS)
            painter.fillPath(shape, QColor(C["control"]))
            top = QPainterPath(); top.addRect(QRectF(card.left(), card.top(), card.width(), bar))
            painter.fillPath(shape.intersected(top), QColor(C["hover"]))
            painter.setPen(QPen(QColor(C["border_strong"]), 1)); painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(shape)

    def _find_thinks(self, start=0):
        """Remember where each thinking box's header landed, as document positions that stay valid until the next render."""
        self._thinks = [pos for pos in self._thinks if pos < start] if start else []
        document, cursor = self.document(), QTextCursor(self.document())
        cursor.setPosition(start)
        while True:
            cursor = document.find(THINK_MARK, cursor)
            if cursor.isNull(): break
            self._thinks.append(cursor.selectionStart())

    def _think_rects(self):
        """The thinking boxes that are on screen now, in viewport coordinates.

        Each runs from the blank line above the header to the blank line under the text, and the width of the cell's padding
        beyond the text on each side. (Qt's own rectangle for the table frame starts inside the padding and is no use for drawing.)"""
        document, layout = self.document(), self.document().documentLayout()
        offset = QPointF(-self.horizontalScrollBar().value(), -self.verticalScrollBar().value())
        height = self.viewport().height()
        for position in self._thinks:
            cursor = QTextCursor(document); cursor.setPosition(position)
            table = cursor.currentTable()
            if table is None: continue
            first = layout.blockBoundingRect(cursor.block()).translated(offset)           # the blank line above the header
            last = layout.blockBoundingRect(table.cellAt(cursor).lastCursorPosition().block()).translated(offset)   # and the one under the text
            rect = QRectF(first.left() - THINK_PAD, first.top(), first.width() + 2 * THINK_PAD, last.bottom() - first.top())
            if rect.bottom() < 0 or rect.top() > height: continue
            yield rect

    def _needs_reflow(self):
        """Rebuild width-dependent bubbles, thinking lines and file cards after a resize."""
        width = self.viewport().width()
        return ((self._bubbles and width != self._bubble_width) or (self._think_width and width != self._think_width)
                or (self._file_cards and width != self._file_width))

    def _reflow_if_needed(self):
        anchor, self._resize_anchor = self._resize_anchor, None
        if self._needs_reflow():
            self.restyle()
            self._restore_line(anchor)

    def _restore_line(self, anchor):
        if not anchor or self._stick: return
        number, offset, y = anchor
        block = self.document().findBlockByNumber(number)
        if not block.isValid(): return
        cursor = QTextCursor(block)
        cursor.setPosition(block.position() + min(offset, block.length()-1))
        bar = self.verticalScrollBar()
        self._programmatic = True
        try:
            self._restore = None
            bar.setValue(bar.value() + self.cursorRect(cursor).top() - y)
        finally:
            self._programmatic = False

    def _queue_reflow(self, delay=0):
        if self._needs_reflow(): self._reflow.start(delay)

    def resizeEvent(self, event):
        # Keep the same text in view through every frame of a slide. A fixed
        # pixel offset drifts by paragraphs as lines above the viewport wrap.
        anchor = None
        if (not self._rendering and not self._programmatic and not self._stick
                and event.oldSize().width() != event.size().width() and self.verticalScrollBar().value()):
            if self._resize_anchor is None:
                cursor = self.cursorForPosition(QPoint(PAGE_SIDE, 12))
                self._resize_anchor = cursor.blockNumber(), cursor.positionInBlock(), self.cursorRect(cursor).top()
            anchor = self._resize_anchor
        super().resizeEvent(event)
        self._restore_line(anchor)
        self._position_controls()
        # While `render` swaps the document the scroll bar briefly goes away and comes back, which resizes the viewport
        # twice. Reacting to that started another render, whose own swap started another, and so on forever: the
        # transcript redrew itself about sixteen times a second, which is the jitter seen when scrolled to the bottom.
        if not self._rendering:
            # A scrollbar can change the viewport while the outer width stays
            # fixed. Settle that immediately, but debounce live window resizes.
            width = self.width()
            delay = 60 if getattr(self, "_outer_width", width) != width else 0
            self._outer_width = width
            if anchor: self._reflow.start(60)
            else: self._queue_reflow(delay)
            self._refresh_copy_hover()

    # ---- the audio player under a spoken reply ---------------------------------------------------------------------

    def _player_font_size(self) -> int:
        """Font size (px) of the blank line the player is drawn on, so that the line is as tall as the player."""
        per_px = QFontMetricsF(self._bubble_font()).height() / 14.0
        return max(1, math.ceil(PLAYER_HEIGHT / per_px))

    def _find_players(self, order):
        """Remember where each player's line landed, as document positions that stay valid until the next render."""
        self._players = []
        if not order: return
        document, cursor = self.document(), QTextCursor(self.document())
        for index in order:
            cursor = document.find(AUDIO_MARK, cursor)
            if cursor.isNull(): break
            self._players.append((index, cursor.selectionStart()))

    def _audio_info(self, index: int, clip=0):
        """(file, seconds) of a reply's audio; the file is None when it has been removed from disk."""
        clips = audio_clips(self._message(index))
        if not 0 <= clip < len(clips): return None, 0.0
        audio = clips[clip]
        path = media.path_of(self._media_state, audio.get("file")) if self._media_state else None
        return (str(path) if path else None), float(audio.get("seconds") or 0)

    def _player_layout(self, index: tuple[int, int], line: QRectF):
        """The player's row and its pieces, as (row rectangle, [(name, rectangle, tip, enabled)]). The pieces are the round play
        button, the position bar, the time (not clickable) and the download button."""
        path, _seconds = self._audio_info(*index)
        row = QRectF(line.left() - 2, line.center().y() - PLAYER_HEIGHT / 2 + 4, min(PLAYER_WIDTH, max(220.0, line.width() - 4)), PLAYER_HEIGHT - 8)
        if self._message(index[0]).get("role") == "user":
            row.moveRight(line.right() - 2)
        mid = row.center().y()
        play = QRectF(row.left() + 6, mid - PLAYER_BUTTON / 2, PLAYER_BUTTON, PLAYER_BUTTON)
        download = QRectF(row.right() - 6 - FOOTER_BUTTON, mid - FOOTER_BUTTON / 2, FOOTER_BUTTON, FOOTER_BUTTON)
        clock_width = QFontMetrics(self._footer_font()).horizontalAdvance("00:00 / 00:00") + 4
        time = QRectF(download.left() - 6 - clock_width, mid - 10, clock_width, 20)
        track = QRectF(play.right() + 12, mid - 3, max(30.0, time.left() - 10 - (play.right() + 12)), 6)
        playing = bool(path) and self._audio is not None and self._audio.playing(path)
        missing = "This audio file is no longer on disk"
        parts = [("play", play, ("Pause" if playing else "Play") if path else missing, bool(path)),
                 ("seek", track.adjusted(-2, -9, 2, 9), "Click or drag to move through the clip" if path else missing, bool(path)),
                 ("time", time, "", False),
                 ("download", download, "Download this audio as a WAV file" if path else missing, bool(path))]
        return row, parts

    def _visible_players(self):
        """(message index, row, parts) for the players that are on screen now, in viewport coordinates."""
        if not self._players: return
        document, layout = self.document(), self.document().documentLayout()
        offset = QPointF(-self.horizontalScrollBar().value(), -self.verticalScrollBar().value())
        height = self.viewport().height()
        for index, position in self._players:
            block = document.findBlock(position)
            line = layout.blockBoundingRect(block).translated(offset)
            line.adjust(block.blockFormat().leftMargin(), 0, 0, 0)
            if line.bottom() < -PLAYER_HEIGHT or line.top() > height + PLAYER_HEIGHT: continue
            row, parts = self._player_layout(index, line)
            yield index, row, parts

    def _player_hit(self, point):
        for index, _row, parts in self._visible_players() or ():
            for name, rect, tip, enabled in parts:
                if name != "time" and rect.contains(QPointF(point)): return index, name, rect, tip, enabled
        return None

    def _scrub_to(self, index: tuple[int, int], x: float):
        """Move a clip to where the pointer is on its position bar."""
        path, seconds = self._audio_info(*index)
        for i, _row, parts in self._visible_players() or ():
            if i != index: continue
            track = next(rect for name, rect, _t, _e in parts if name == "seek").adjusted(2, 9, -2, -9)
            fraction = min(1.0, max(0.0, (x - track.left()) / max(1.0, track.width())))
            if path and self._audio is not None:
                length = (self._audio.duration_ms(path) / 1000.0) or seconds
                self._audio.seek(path, int(fraction * length * 1000))
            return

    def _paint_players(self, painter: QPainter):
        for index, row, parts in self._visible_players():
            path, seconds = self._audio_info(*index)
            active = bool(path) and self._audio.is_current(path)
            length = ((self._audio.duration_ms(path) / 1000.0) or seconds) if active else seconds
            position = self._audio.position_ms(path) / 1000.0 if active else 0.0
            painter.setPen(QPen(QColor(C["border_strong"]), 1)); painter.setBrush(QColor(C["surface"]))
            painter.drawRoundedRect(row.adjusted(0.5, 0.5, -0.5, -0.5), row.height() / 2, row.height() / 2)
            for name, rect, tip, enabled in parts:
                hovered = self._hover is not None and self._hover[:2] == (index, name) and enabled
                if name == "play":
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor(C["accent"] if enabled else C["border"]))
                    painter.drawEllipse(rect.adjusted(-1, -1, 1, 1) if hovered else rect)
                    ink = QColor(C["on_accent"] if enabled else C["text_disabled"]); painter.setBrush(ink)
                    c = rect.center()
                    if self._audio.playing(path or ""):                                   # two bars
                        painter.drawRoundedRect(QRectF(c.x() - 5, c.y() - 5.5, 3.6, 11), 1, 1); painter.drawRoundedRect(QRectF(c.x() + 1.4, c.y() - 5.5, 3.6, 11), 1, 1)
                    else:                                                                  # a triangle, nudged right so it looks centered
                        triangle = QPainterPath(); triangle.moveTo(c.x() - 3.4, c.y() - 6); triangle.lineTo(c.x() + 6, c.y()); triangle.lineTo(c.x() - 3.4, c.y() + 6); triangle.closeSubpath()
                        painter.drawPath(triangle)
                elif name == "seek":
                    track = rect.adjusted(2, 9, -2, -9)
                    painter.setPen(Qt.PenStyle.NoPen); painter.setBrush(QColor(C["border_strong"]))
                    painter.drawRoundedRect(track, 3, 3)
                    fraction = min(1.0, position / length) if length > 0 else 0.0
                    if fraction > 0:
                        painter.setBrush(QColor(C["accent"]))
                        painter.drawRoundedRect(QRectF(track.left(), track.top(), max(6.0, track.width() * fraction), track.height()), 3, 3)
                    if active or hovered:
                        painter.setBrush(QColor(C["accent"]))
                        painter.drawEllipse(QPointF(track.left() + track.width() * fraction, track.center().y()), 5, 5)
                elif name == "time":
                    painter.setFont(self._footer_font()); painter.setPen(QColor(C["text_muted"]))
                    painter.drawText(rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, f"{media.clock(position)} / {media.clock(length)}")
                elif name == "download":
                    if hovered:
                        painter.setPen(Qt.PenStyle.NoPen); painter.setBrush(QColor(C["pressed"] if self._pressed is not None and self._pressed[:2] == (index, name) else C["hover"]))
                        painter.drawRoundedRect(rect, 6, 6)
                    draw_line_icon(painter, "download", rect.center(), C["text"] if hovered else C["text_muted"] if enabled else C["text_disabled"], size=15)

    def _find_footers(self, order, start=0):
        """Remember where each footer line landed, as document positions that stay valid until the next render."""
        self._footers = [(i, pos) for i, pos in self._footers if pos < start] if start else []
        if not order: return
        document, cursor = self.document(), QTextCursor(self.document())
        cursor.setPosition(start)
        for index in order:
            cursor = document.find(FOOTER_MARK, cursor)
            if cursor.isNull(): break
            self._footers.append((index, cursor.selectionStart()))

    def _message(self, index: int) -> dict:
        if index in self.queued_messages: return self.queued_messages[index]
        if index < -1: return self.task_messages.get(index, {})
        messages = getattr(self, "_last", ([],))[0]
        return messages[index] if 0 <= index < len(messages) else {}

    def _speed_text(self, message: dict):
        """The speed (or the token count when there is no speed) and the longer text it reveals on hover."""
        metrics = message.get("metrics")
        if not isinstance(metrics, dict): return "", ""
        tokens, seconds, speed = metrics.get("generated_tokens") or 0, metrics.get("elapsed_seconds") or 0, metrics.get("tokens_per_second")
        detail = f"{tokens:,} tokens \u00b7 {seconds:.1f} s"
        first = metrics.get("first_token_seconds")
        if isinstance(first, (int, float)):
            detail += f"\nFirst token in {first:.2f} s"
        prompt, evaluated = metrics.get("prompt_seconds"), metrics.get("evaluated_tokens")
        if isinstance(prompt, (int, float)):
            detail += f"\nPrompt processing took {prompt:.2f} s"
            if isinstance(evaluated, int): detail += f" for {evaluated:,} tokens"
        if speed: return f"{speed:,.1f} tok/s", detail
        return (f"{tokens:,} tokens", detail) if tokens else ("", "")

    def _footer_font(self) -> QFont:
        font = QFont(self.font()); font.setPixelSize(12)
        return font

    def _footer_parts(self, index: int, line: QRectF):
        """The pieces of one footer, as (name, rectangle, tip, enabled). A reply's footer starts at the left edge of its
        line: the buttons, a gap, then the speed and why it ended. Your own message's footer is lined up under its bubble,
        against the right edge, and holds just the buttons (and "edited")."""
        message, metrics = self._message(index), QFontMetrics(self._footer_font())
        yours = message.get("role") == "user"
        top = line.center().y() - FOOTER_BUTTON / 2
        if index in self.queued_messages:
            x, parts = self.viewport().width() - PAGE_SIDE, []
            actions = [("queue_cancel", "Cancel"), ("queue_edit", "Edit")]
            if message["resume"]: actions.append(("queue_resume", "Resume queue"))
            for name, label in actions:
                width = metrics.horizontalAdvance(label) + 18
                x -= width
                parts.append((name, QRectF(x, top, width, FOOTER_BUTTON), label,
                              name != "queue_resume" or not self._generation_blocked))
            return parts
        has_text = bool(str(message.get("content", "")).strip())
        newest = index == len(getattr(self, "_last", ([],))[0]) - 1                  # only the last message can be answered again
        regenerate = not yours and newest and self._follows_user(index)
        buttons = []
        for name, title in FOOTER_ACTIONS:
            if index < -1 and name == "branch": continue
            if name == "speaker" and (not self._read_aloud or
                                      (message.get("tools") and not final_output(message).strip())): continue
            if name == "regenerate" and not regenerate: continue
            enabled = has_text or name in ("branch", "delete", "regenerate") or (name == "edit" and yours and has_user_input(message))
            tip = title
            if name == "copy" and self._reply_copied == index: tip = "Copied"
            elif name == "speaker" and message is self._reading: tip = "Stop reading"
            elif name == "speaker" and not has_text: tip = "No text to read"
            elif name == "regenerate": tip = "Regenerate and keep this version"
            elif name == "delete" and self._armed == index: tip = "Click again to delete this message" if yours else "Click again to delete this reply"
            elif name == "delete": tip = "Delete this message (the reply stays)" if yours else "Delete this reply (the message it answers stays)"
            elif name == "branch": tip = "Branch: copy the chat up to and including this message into a new chat"
            if index < -1 and name == "delete":
                tip = "Click again to cancel this task" if self._armed == index else "Cancel this scheduled task"
            if name == "regenerate" and self._generation_blocked: enabled, tip = False, f"{title} ({self._generation_blocked})"
            elif self._locked and name not in ("copy", "speaker"): enabled, tip = False, f"{title} (available when the current reply has finished)"
            buttons.append((name, tip, enabled))
        width = len(buttons) * (FOOTER_BUTTON + 2)
        respond = yours and newest and has_user_input(message)                       # nothing has answered this message of yours
        respond_width = (self._respond_width(metrics) + 6) if respond else 0
        status = reply_status(message)
        if yours:
            shown = metrics.elidedText(status, Qt.TextElideMode.ElideRight, 160) if status else ""
            used = width + respond_width + ((metrics.horizontalAdvance(shown) + 12) if shown else 0)
            x = self.viewport().width() - PAGE_SIDE - used + 2                         # flush with the bubble above
            parts = []
            if shown:
                parts.append(("status", QRectF(x, top, metrics.horizontalAdvance(shown) + 2, FOOTER_BUTTON), status, False)); x += metrics.horizontalAdvance(shown) + 12
            if respond:
                tip = f"Generate a response ({self._generation_blocked})" if self._generation_blocked else "Generate a response to this message"
                parts.append(("respond", QRectF(x, top, respond_width - 6, FOOTER_BUTTON), tip, not self._generation_blocked and not self._locked)); x += respond_width
        else:
            x, parts = line.left() - 6, []
        for name, tip, enabled in buttons:
            parts.append((name, QRectF(x, top, FOOTER_BUTTON, FOOTER_BUTTON), tip, enabled)); x += FOOTER_BUTTON + 2
        if yours: return parts
        versions = message.get("alternatives")
        if versions:
            current = message.get("version_index", 0)
            x += 4
            for name, caption, available in (("previous_version", "‹", current > 0),
                    ("status", f"{current + 1} / {len(versions) + 1}", False),
                    ("next_version", "›", current < len(versions))):
                size = metrics.horizontalAdvance(caption) + 6 if name == "status" else FOOTER_BUTTON
                tip = caption if name == "status" else name.replace("_", " ").capitalize()
                parts.append((name, QRectF(x, top, size, FOOTER_BUTTON), tip, available and not self._locked))
                x += size
        text, detail = self._speed_text(message)
        if text:                                                                      # the speed follows the buttons, set apart from them
            x += FOOTER_GAP
            speed_width = metrics.horizontalAdvance(text) + 14
            parts.append(("speed", QRectF(x, top + 3, speed_width, FOOTER_BUTTON - 6), detail, True)); x += speed_width + 6
        if status:
            room = self.viewport().width() - 24 - (x + 8)
            if room > 48:
                shown = metrics.elidedText(status, Qt.TextElideMode.ElideRight, int(room))
                parts.append(("status", QRectF(x + 8, top, metrics.horizontalAdvance(shown) + 2, FOOTER_BUTTON), status, False))
        return parts

    def _follows_user(self, index: int) -> bool:
        """Whether the message before `index` is one of yours: a reply can only be written again to a message it answered."""
        return index >= 1 and self._message(index - 1).get("role") == "user" and has_user_input(self._message(index - 1))

    def _respond_width(self, metrics: QFontMetrics) -> int:
        return RESPOND_PAD + 14 + 6 + metrics.horizontalAdvance(RESPOND_LABEL) + RESPOND_PAD       # padding, icon, gap, words, padding

    def _visible_footers(self):
        """(message index, parts) for the footers that are on screen now, in viewport coordinates."""
        if not self._footers: return
        document, layout = self.document(), self.document().documentLayout()
        offset = QPointF(-self.horizontalScrollBar().value(), -self.verticalScrollBar().value())
        height = self.viewport().height()
        for index, position in self._footers:
            block = document.findBlock(position)
            line = layout.blockBoundingRect(block).translated(offset)
            line.adjust(block.blockFormat().leftMargin(), 0, 0, 0)               # the page's side margin is the block's own, so the text starts after it
            if line.bottom() < -FOOTER_BUTTON or line.top() > height + FOOTER_BUTTON: continue
            yield index, self._footer_parts(index, line)

    def _part_at(self, point):
        if self._file_cards:
            for target, _, _, parts in self._visible_files():
                for action, area, tip, _ in parts:
                    if area.contains(QPointF(point)): return target, action, area, tip, True
        for index, parts in self._visible_footers() or ():
            for name, rect, tip, enabled in parts:
                if name != "status" and rect.contains(QPointF(point)): return index, name, rect, tip, enabled
        return self._player_hit(point)

    def paintEvent(self, event):
        if self._file_cards or self._bubbles or self._thinks or self._codes or self._tables or self._spoken_word is not None or self._copy_hover is not None:
            back = QPainter(self.viewport()); back.setRenderHint(QPainter.RenderHint.Antialiasing); back.setClipRegion(event.region())
            if self._bubbles:
                back.setPen(QPen(QColor(C["bubble_border"]), 1)); back.setBrush(QColor(C["bubble"]))
                for rect in self._bubble_rects(): back.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), BUBBLE_RADIUS, BUBBLE_RADIUS)
            if self._thinks:                                                           # an outline only: the reasoning stays quieter than the answer
                back.setPen(QPen(QColor(C["border_strong"]), 1)); back.setBrush(Qt.BrushStyle.NoBrush)
                for rect in self._think_rects(): back.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), THINK_RADIUS, THINK_RADIUS)
            if self._file_cards: file_cards.paint(back, self._visible_files(), self._hover, self._pressed)
            if self._codes: self._paint_codes(back)
            if self._tables: self._paint_tables(back)
            if self._copy_hover is not None:
                tint = QColor(C["accent"])
                tint.setAlpha(32)
                back.setBrush(tint)
                tint.setAlpha(110)
                back.setPen(QPen(tint, 1))
                back.drawRoundedRect(self._copy_hover, 5, 5)
            if self._spoken_word is not None:
                back.setPen(Qt.PenStyle.NoPen)
                back.setBrush(QColor(C["accent"]))
                for rect in self._spoken_rects(): back.drawRoundedRect(rect, 5, 5)
            back.end()
        super().paintEvent(event)
        if not self._footers and not self._players: return
        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setClipRegion(event.region())
        if self._players: self._paint_players(painter)
        painter.setFont(self._footer_font())
        for index, parts in self._visible_footers() or ():
            for name, rect, tip, enabled in parts:
                hovered = self._hover is not None and self._hover[:2] == (index, name) and enabled
                if name == "status":
                    painter.setPen(QColor(C["text_muted"])); painter.drawText(rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, tip if rect.width() >= painter.fontMetrics().horizontalAdvance(tip) else painter.fontMetrics().elidedText(tip, Qt.TextElideMode.ElideRight, int(rect.width())))
                    continue
                fill = QColor(C["pressed"] if self._pressed is not None and self._pressed[:2] == (index, name) else C["hover"])
                if hovered and name != "respond":
                    painter.setPen(Qt.PenStyle.NoPen); painter.setBrush(fill); painter.drawRoundedRect(rect, 6, 6)
                if name.startswith("queue_"):
                    color = C["text"] if hovered else C["text_muted"] if enabled else C["text_disabled"]
                    painter.setPen(QColor(color))
                    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, tip)
                    continue
                if name == "respond":                                                  # a labelled button: it is the one thing to do here
                    color = C["text"] if hovered else C["text_subtle"] if enabled else C["text_disabled"]
                    pill = rect.adjusted(0.5, 3.5, -0.5, -3.5)
                    painter.setPen(QPen(QColor(C["border_hover"] if hovered else C["border_strong"] if enabled else C["border"]), 1))
                    painter.setBrush(fill if hovered else Qt.BrushStyle.NoBrush)
                    painter.drawRoundedRect(pill, pill.height() / 2, pill.height() / 2)
                    draw_line_icon(painter, "regenerate", QPointF(rect.left() + RESPOND_PAD + 7, rect.center().y()), color, size=13)
                    painter.setPen(QColor(color))
                    painter.drawText(QRectF(rect.left() + RESPOND_PAD + 20, rect.top(), rect.width() - RESPOND_PAD - 20, rect.height()),
                                     Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, RESPOND_LABEL)
                    continue
                if name in ("previous_version", "next_version"):
                    painter.setPen(QColor(C["accent"] if enabled else C["text_disabled"]))
                    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "◀" if name == "previous_version" else "▶")
                    continue
                if name == "speed":
                    painter.setPen(QColor(C["text"] if hovered else C["text_muted"]))
                    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self._speed_text(self._message(index))[0])
                    continue
                kind = "check" if name == "copy" and self._reply_copied == index else "trash" if name == "delete" else name
                if name == "speaker" and self._message(index) is self._reading: kind = "stop"
                if not enabled: color = C["text_disabled"]
                elif kind == "stop": color = C["accent"]
                elif name == "delete" and self._armed == index: color = C["danger"]
                elif name == "copy" and self._reply_copied == index: color = C["success"]
                else: color = C["text"] if hovered else C["text_muted"]
                draw_line_icon(painter, kind, rect.center(), color, size=15)
        painter.end()

    def _set_hover(self, hit):
        key = None if hit is None else hit[:2]
        if key == (self._hover[:2] if self._hover else None): return
        self._hover = hit
        self.viewport().update()
        if hit is not None and hit[1] == "speed":              # the speed explains itself at once rather than after the usual tooltip delay
            rect = hit[2].toRect()
            QToolTip.showText(self.viewport().mapToGlobal(rect.bottomLeft()) + QPoint(0, 4), hit[3], self.viewport(), rect)
        elif QToolTip.isVisible():                              # leaving the speed (for nothing, or for a button with a tip of its own)
            QToolTip.hideText()

    def _refresh_copy_hover(self):
        if self._copy_hover is not None or ((self._codes or self._thinks) and self.viewport().underMouse()):
            self._update_copy_hover(self.viewport().mapFromGlobal(QCursor.pos()))

    def _update_copy_hover(self, point):
        # Several Copy links can share a paragraph in a formatted tool call.
        rect = None
        if point is not None and self.viewport().rect().contains(point):
            link = self.anchorAt(point)
            if link.startswith((COPY_SCHEME, "toolcopy:")):
                cursor = self.cursorForPosition(point)
                for fragment in _fragments(cursor.block()):
                    if fragment.charFormat().anchorHref() != link: continue
                    cursor.setPosition(fragment.position())
                    start = self.cursorRect(cursor)
                    cursor.setPosition(fragment.position() + fragment.length())
                    rect = QRectF(start.united(self.cursorRect(cursor))).adjusted(-4, -2, 4, 2)
                    break
        if rect == self._copy_hover: return
        for area in (self._copy_hover, rect):
            if area is not None: self.viewport().update(area.toAlignedRect().adjusted(-1, -1, 1, 1))
        self._copy_hover = rect

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        if self._scrub is not None:                                                   # dragging a clip's position bar
            self._scrub_to(self._scrub[0], event.position().x()); return
        hit = self._part_at(event.position().toPoint()) if (self._footers or self._players or self._file_cards) else None
        self._set_hover(hit)
        if self._codes or self._thinks or self._copy_hover is not None:
            self._update_copy_hover(event.position().toPoint())
        if hit is not None and hit[4] and hit[1] != "speed": self.viewport().setCursor(Qt.CursorShape.PointingHandCursor)

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self._set_hover(None)
        if self._copy_hover is not None: self._update_copy_hover(None)

    def contextMenuEvent(self, event):
        if not self._actions or self._locked:
            return super().contextMenuEvent(event)
        position = self.cursorForPosition(event.pos()).position()
        if self.task_messages or self.queued_messages:
            # A scheduled or queued row does not belong to the preceding prompt.
            for i, footer in reversed(self._footers):
                if i in self.queued_messages or i in self.task_messages: continue
                if position > footer: return super().contextMenuEvent(event)
                break
        index = max((i for i, start in self._places.items() if start <= position), default=-1)
        if index < 0: return super().contextMenuEvent(event)
        if self._message(index).get("role") == "assistant": index -= 1
        if index < 0 or self._message(index).get("role") != "user" or not self._message(index).get("content"):
            return super().contextMenuEvent(event)
        menu = self.createStandardContextMenu(event.pos())
        menu.addSeparator()
        compare = menu.addAction("Compare this prompt…")
        compare.setEnabled(not self._generation_blocked)
        if menu.exec(event.globalPos()) == compare: self.message_action.emit("compare", index)
        menu.deleteLater()

    def mousePressEvent(self, event):
        hit = self._part_at(event.position().toPoint()) if (self._footers or self._players or self._file_cards) and event.button() == Qt.MouseButton.LeftButton else None
        if hit is not None and hit[1] == "seek" and hit[4]:
            self._scrub = hit; self._scrub_to(hit[0], event.position().x()); event.accept(); return
        if hit is not None:
            self._pressed = hit; self.viewport().update(); event.accept(); return       # a button press is not the start of a text selection
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if self._scrub is not None:
            self._scrub = None; event.accept(); return
        pressed, self._pressed = self._pressed, None
        if pressed is not None:
            self.viewport().update()
            hit = self._part_at(event.position().toPoint())
            if hit is not None and hit[:2] == pressed[:2] and hit[4] and hit[1] != "speed": self._activate(hit[0], hit[1])
            event.accept(); return
        self._click = event.position().toPoint()
        super().mouseReleaseEvent(event)

    def viewportEvent(self, event):
        if event.type() == QEvent.Type.ToolTip and (self._footers or self._players or self._file_cards):
            hit = self._part_at(event.pos())
            if hit is not None:
                if hit[1] != "speed":                       # the speed's own text is shown as soon as the pointer arrives
                    QToolTip.showText(event.globalPos(), hit[3], self.viewport(), hit[2].toRect())
                return True
        return super().viewportEvent(event)

    def _activate(self, index: int | tuple[int, int], name: str):
        if name == "menu":
            self._file_menu(index)
        elif name in ("open", "all", "save", "folder", "copy") and isinstance(index, tuple):
            self.presented_action.emit(*index, name)
        elif name == "play":
            path, _seconds = self._audio_info(*index)
            if path and self._audio is not None: self._audio.toggle(path)
        elif name == "download":
            self.save_clip.emit(*index)
        elif name == "copy":
            QGuiApplication.clipboard().setText(str(self._message(index).get("content", "")))
            self._reply_copied = index; self.viewport().update()
            QTimer.singleShot(1600, self, lambda: self._forget_reply_copied(index))
        elif name == "delete" and self._armed != index:      # the first click only arms the button; a second one deletes
            self._armed = index; self.viewport().update()
            QTimer.singleShot(3000, self, lambda: self._disarm(index))
        else:
            self._armed = -1
            self.message_action.emit(name, index)

    def _forget_reply_copied(self, index: int):
        if self._reply_copied == index: self._reply_copied = -1; self.viewport().update()

    def _disarm(self, index: int):
        if self._armed == index: self._armed = -1; self.viewport().update()

    def createMimeDataFromSelection(self):
        data = super().createMimeDataFromSelection()          # the invisible footer marker is not part of what the reader copied
        if data.hasText(): data.setText(self._strip(data.text()))
        if data.hasHtml(): data.setHtml(self._strip(data.html()))
        return data
