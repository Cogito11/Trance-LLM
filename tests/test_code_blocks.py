"""Code blocks in replies (language bar, Copy, syntax colours) and the spacing that gives replies a visual hierarchy."""
from __future__ import annotations

import html
import os
import re
import unittest
from unittest.mock import patch
from collections import OrderedDict
from urllib.parse import unquote

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QPoint, QUrl
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from gui import highlight, markdown
from gui.theme import COLORS as C
from gui.widgets import Transcript

app = QApplication.instance() or QApplication([])


def text_of(markup: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", markup))


def copy_payloads(markup: str) -> list[str]:
    return [unquote(m) for m in re.findall(r'href="copy:([^"]*)"', markup)]


class LanguageTests(unittest.TestCase):
    def test_the_label_comes_from_the_fence(self):
        cases = {"python": "Python", "Python": "Python", "js": "JavaScript", "": "Code", "c++": "C++", 'js title="x.js"': "JavaScript",
                 "{.python .numberLines}": "Python", "language-ts": "TypeScript", "python:main.py": "Python", "bash": "Bash", "mylang": "mylang"}
        for info, label in cases.items(): self.assertEqual(highlight.parse_language(info)[1], label, info)
        self.assertEqual(highlight.parse_language("Python")[0], "python")
        self.assertEqual(highlight.parse_language("")[0], "")


class HighlightTests(unittest.TestCase):
    def test_cache_bounds_expanded_html_and_skips_oversized_blocks(self):
        with patch.multiple(highlight, _cache=OrderedDict(), _cache_bytes=0, _CACHE_BYTES=4096):
            highlight.highlight_html(">" * (highlight.MAX_HIGHLIGHT + 1), "python")
            self.assertFalse(highlight._cache)
            for i in range(50):
                highlight.highlight_html(f"print({i})\n" * 10, "python")
            self.assertGreater(len(highlight._cache), 0)
            self.assertLess(len(highlight._cache), 50)
            self.assertEqual(highlight._cache_bytes, sum(size for _, size in highlight._cache.values()))
            self.assertLessEqual(highlight._cache_bytes, 4096)

    SAMPLES = {
        "python": 'def f(x: int) -> str:\n    """doc"""\n    # note\n    return f"a{x}" + str(0x1F)  # tail\n',
        "json": '{"name": "x", "n": 3, "ok": true, "u": "http://a.b/c"}',
        "bash": '$ sudo apt install -y foo --force\nls -la | grep "x" # c\necho $HOME',
        "sql": "select a, count(*) from t where x = 'q' -- c\n", "html": '<!-- c --><div class="a" id=b>hi & <b>x</b></div>',
        "yaml": "name: x\nlist:\n  - key: 1  # c\n", "css": "a { color: #fff; margin: 10px; } /* c */",
        "diff": "@@ -1 +1 @@\n-old\n+new\n unchanged", "": "tree\n|-- a.txt  # not code\nhttp://x.y/z 42 \"s\" and the words not math",
        "text": "<b>raw</b> & stuff", "go": "func main() {\n\tfmt.Println(`raw\nstring`)\n}\n", "weird": "'unterminated \" quote\nand /* open comment",
    }

    def test_colouring_never_changes_the_text(self):
        for lang, code in self.SAMPLES.items():
            self.assertEqual(text_of(highlight.highlight_html(code, lang)), code.expandtabs(4), lang)

    def test_python_colours_the_things_people_look_for(self):
        out = highlight.highlight_html(self.SAMPLES["python"], "python")
        def coloured(token, colour): return f'<span style="color:{colour}">{html.escape(token, quote=False)}</span>' in out
        self.assertTrue(coloured("def", C["important"])); self.assertTrue(coloured("return", C["important"]))
        self.assertTrue(coloured('"""doc"""', C["success"])); self.assertTrue(coloured("0x1F", C["warning"]))
        self.assertTrue(coloured("int", C["accent_hi"])); self.assertTrue(coloured("str", C["accent_hi"]))
        self.assertIn(f'<span style="color:{C["text_muted"]};font-style:italic"># note</span>', out)
        self.assertIn(f'<span style="color:{C["info"]}">f</span>', out)

    def test_a_block_with_no_language_gets_only_the_safe_colours(self):
        out = highlight.highlight_html("if the answer is not 42 then print 'done'  # why\n", "")
        self.assertNotIn(C["important"], out)                                  # no keyword colouring on possible prose
        self.assertIn(f'<span style="color:{C["warning"]}">42</span>', out); self.assertIn(f'<span style="color:{C["success"]}">\'done\'</span>', out)
        self.assertIn(f'<span style="color:{C["text_muted"]};font-style:italic"># why</span>', out)

    def test_plain_text_and_output_are_not_coloured_but_are_escaped(self):
        for lang in ("text", "output", "log", "markdown"):
            self.assertEqual(highlight.highlight_html("a < b && 'c' 42", lang), "a &lt; b &amp;&amp; 'c' 42")

    def test_json_keys_differ_from_string_values(self):
        out = highlight.highlight_html('{"name": "x", "n": 3, "ok": true}', "json")
        self.assertIn(f'<span style="color:{C["info"]}">"name"</span>', out)
        self.assertIn(f'<span style="color:{C["success"]}">"x"</span>', out)
        self.assertIn(f'<span style="color:{C["warning"]}">true</span>', out)

    def test_diffs_colour_added_and_removed_lines(self):
        out = highlight.highlight_html("@@ -1 +1 @@\n-old\n+new\n same", "diff")
        self.assertIn(f'<span style="color:{C["danger"]}">-old</span>', out); self.assertIn(f'<span style="color:{C["success"]}">+new</span>', out)
        self.assertIn(f'<span style="color:{C["info"]}">@@ -1 +1 @@</span>', out)

    def test_shell_flags_commands_and_prompts(self):
        out = highlight.highlight_html("$ git commit --amend", "bash")
        self.assertIn(f'<span style="color:{C["info"]}">git</span>', out); self.assertIn(f'<span style="color:{C["info"]}">--amend</span>', out)

    def test_comment_markers_inside_strings_are_not_comments(self):
        out = highlight.highlight_html('url = "http://x.y/z"  # real', "python")
        self.assertEqual(out.count("font-style:italic"), 1)
        out = highlight.highlight_html('const u = "http://x.y/z"; // real', "js")
        self.assertEqual(out.count("font-style:italic"), 1)

    def test_oversized_blocks_skip_colouring_so_the_ui_stays_responsive(self):
        big = "x = 1\n" * (highlight.MAX_HIGHLIGHT // 3)
        self.assertNotIn("<span", highlight.highlight_html(big, "python"))


class CodeCardTests(unittest.TestCase):
    def test_the_card_has_the_language_a_copy_link_and_coloured_code(self):
        out = markdown.to_html("Here:\n\n```python\ndef f():\n    return 1\n```\n\nDone.")
        self.assertIn(">Python</span>", out)
        self.assertEqual(copy_payloads(out), ["def f():\n    return 1"])
        self.assertIn("Copy</a>", out); self.assertIn(C["important"], out)
        plain = text_of(out); self.assertIn("def f():", plain); self.assertNotIn("```", plain); self.assertIn("Done.", plain)

    def test_a_block_without_a_language_is_labelled_code(self):
        out = markdown.to_html("```\njust text\n```")
        self.assertIn(">Code</span>", out); self.assertEqual(copy_payloads(out), ["just text"])

    def test_every_block_gets_its_own_card_and_its_own_copy_link(self):
        out = markdown.to_html("```js\nlet a = 1\n```\n```bash\nls -la\n```")
        self.assertEqual(copy_payloads(out), ["let a = 1", "ls -la"]); self.assertIn(">JavaScript</span>", out); self.assertIn(">Bash</span>", out)

    def test_copying_gives_back_exactly_what_the_model_wrote(self):
        code = '100% sure & <b>bold</b>\n#hash ?q=1 "quoted" \u00e9\u4e2d\n\tTabbed\n\n    spaced'
        out = markdown.to_html(f"```text\n{code}\n```")
        self.assertEqual(copy_payloads(out), [code])

    def test_a_longer_fence_can_contain_a_shorter_one(self):
        out = markdown.to_html("````markdown\n```python\nprint(1)\n```\n````\n\nafter")
        self.assertEqual(copy_payloads(out), ["```python\nprint(1)\n```"]); self.assertIn("after", text_of(out))

    def test_a_block_that_is_still_streaming_renders_as_far_as_it_has_got(self):
        out = markdown.to_html("Here:\n```python\nprint('stream")
        self.assertEqual(copy_payloads(out), ["print('stream"]); self.assertIn(">Python</span>", out)
        self.assertEqual(markdown.to_html("```python\n"), markdown.to_html("```python\n"))              # an empty opening fence does not break

    def test_code_in_a_list_item_stays_in_the_list(self):
        out = markdown.to_html("1. Install it:\n\n   ```bash\n   pip install x\n   ```\n\n2. Run it.")
        self.assertEqual(copy_payloads(out), ["pip install x"])                                      # dedented to the fence's indent
        plain = text_of(out); self.assertLess(plain.index("Install it"), plain.index("pip install x")); self.assertLess(plain.index("pip install x"), plain.index("Run it"))

    def test_html_in_code_is_shown_not_interpreted(self):
        out = markdown.to_html("```html\n<script>alert(1)</script>\n```")
        self.assertNotIn("<script>", out); self.assertIn("&lt;", out)

    def test_the_thinking_style_uses_smaller_type(self):
        self.assertIn("font-size:12px", markdown.to_html("```py\nx=1\n```", "thinking")); self.assertIn("font-size:13px", markdown.to_html("```py\nx=1\n```"))

    def test_mark_copied_changes_only_the_matching_link(self):
        out = markdown.to_html("```py\na\n```\n```py\nb\n```")
        marked = markdown.mark_copied(out, "a")
        self.assertEqual(marked.count("Copied</a>"), 1); self.assertEqual(marked.count("Copy</a>"), 1)
        self.assertEqual(markdown.mark_copied(out, "zzz"), out)


class ClickToCopyTests(unittest.TestCase):
    def test_code_and_tool_copy_hover_follows_the_pointer_without_rewriting_the_reply(self):
        view = Transcript()
        view.resize(700, 560)
        view.show()
        try:
            call = dict(name="calculate", arguments="{}", result="5", status="ok", at=0, open=True)
            view.render([dict(role="assistant", content="```python\nprint(5)\n```", status="complete",
                              tools=[call], work_open=True)])
            app.processEvents()
            revision = view.document().revision()
            cursor = 0
            for scheme in ("toolcopy:", "toolcopy:", "copy:"):
                cursor = view.document().find("Copy", cursor)
                point = view.cursorRect(cursor).center() - QPoint(10, 0)
                self.assertTrue(view.anchorAt(point).startswith(scheme))
                QTest.mouseMove(view.viewport(), point)
                self.assertTrue(view._copy_hover.contains(point))
            QTest.mouseMove(view.viewport(), QPoint(10, 10))
            self.assertIsNone(view._copy_hover)
            self.assertEqual(view.document().revision(), revision)
        finally:
            view.close(); view.deleteLater(); QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_clicking_copy_puts_the_code_on_the_clipboard_and_confirms_briefly(self):
        view = Transcript(); view.resize(700, 500); view.show()
        try:
            code = "line one\n100% & more\n\tindented"
            view.render([{"role": "assistant", "content": f"```text\n{code}\n```", "status": "complete"}])
            link = copy_payloads(markdown.to_html(f"```text\n{code}\n```"))[0]
            self.assertEqual(link, code)
            QGuiApplication.clipboard().clear()
            from urllib.parse import quote
            view.anchorClicked.emit(QUrl("copy:" + quote(code, safe="")))                                 # what clicking the Copy link does
            self.assertEqual(QGuiApplication.clipboard().text(), code)
            self.assertIn("Copied", view.toPlainText())
            view._forget_copied(code)
            self.assertNotIn("Copied", view.toPlainText()); self.assertIn("Copy", view.toPlainText())
        finally:
            view.close(); view.deleteLater(); QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


MARKDOWN = """# Title

Intro paragraph.

## Section

Text before list:

- one
- two
  - nested

After list.

---

### Sub

> quoted line

| a | b |
|---|---|
| 1 | 2 |

#### Minor

Last paragraph.
"""


def margins(markup: str, tag: str) -> list[tuple[int, int]]:
    return [(int(a), int(b)) for a, b in re.findall(rf"<{tag}\b[^>]*margin-top:\s*(\d+)px;\s*margin-bottom:\s*(\d+)px", markup)]


class SpacingTests(unittest.TestCase):
    def setUp(self): self.out = markdown.to_html(MARKDOWN)

    def test_headings_sit_closer_to_what_follows_than_to_what_precedes(self):
        h2, h3, h4 = margins(self.out, "h2")[0], margins(self.out, "h3")[0], margins(self.out, "h4")[0]
        for above, below in (h2, h3, h4): self.assertGreater(above, below * 2)
        self.assertGreater(h2[0], h3[0]); self.assertGreater(h3[0], h4[0])                              # bigger heading, bigger break before it

    def test_heading_sizes_step_down(self):
        sizes = [int(re.search(rf"<h{n}\b.*?font-size:(\d+)px", self.out, re.S).group(1)) for n in (1, 2, 3, 4)]
        self.assertEqual(sizes, sorted(sizes, reverse=True)); self.assertEqual(len(set(sizes)), 4)

    def test_the_first_block_has_no_space_above_it(self):
        self.assertEqual(margins(self.out, "h1")[0][0], 0)
        self.assertEqual(margins(markdown.to_html("Just a paragraph."), "p")[0][0], 0)

    def test_lists_and_paragraphs_are_separated(self):
        ul = margins(self.out, "ul")
        self.assertGreaterEqual(ul[0][0], 4); self.assertGreaterEqual(ul[0][1], 10)                      # space around the list
        self.assertLess(ul[1][0], ul[0][0])                                                              # a nested list is tighter
        self.assertEqual({m for m in margins(self.out, "p") if m != (0, 0)} - {(0, 10)}, set())          # paragraphs share one rhythm

    def test_horizontal_rules_are_drawn_inside_the_text_column_with_room_around_them(self):
        self.assertNotIn("<hr", self.out)
        rules = re.findall(r'<table width="100%"[^>]*margin-top:(\d+)px;margin-bottom:(\d+)px"><tr><td bgcolor="' + re.escape(C["border_strong"]), self.out)
        self.assertEqual(len(rules), 1); self.assertGreaterEqual(int(rules[0][0]), 16)

    def test_big_headings_get_a_thin_rule_beneath(self):
        self.assertEqual(self.out.count(f'bgcolor="{C["border"]}"'), 2)                                  # h1 and h2 only
        self.assertEqual(markdown.to_html("# T\n\ntext", "thinking").count(f'bgcolor="{C["border"]}"'), 0)

    def test_plain_quotes_get_a_bar_not_a_tinted_box(self):
        out = markdown.to_html("> a quote")
        self.assertIn(f"border-left:3px solid {C['border_hover']}", out); self.assertNotIn("bgcolor", out); self.assertIn("a quote", text_of(out))

    def test_quotes_can_hold_formatting_and_code(self):
        out = markdown.to_html("> **bold** and\n>\n> - item")
        self.assertIn("<b>", out.replace("font-weight:700", "<b>")); self.assertIn("item", text_of(out))

    def test_tables_leave_room_around_them_and_their_outline_to_the_transcript(self):
        self.assertRegex(self.out, r'<table cellspacing="0" cellpadding="7" style="margin-top:4px;margin-bottom:14px">')
        self.assertNotIn('border="1"', self.out)                                                          # Qt's own borders are bevelled and square

    def test_the_transcript_finds_every_table_and_code_block_it_has_to_outline(self):
        view = Transcript(); view.resize(700, 600); view.show()
        try:
            content = "| a | b |\n|---|---|\n| 1 | 2 |\n\n```py\nx = 1\n```\n\n> [!NOTE]\n> | c |\n> |---|\n> | 3 |\n> ```\n> y\n> ```\n\n---\n"
            view.render([{"role": "assistant", "content": content, "thinking": "t\n\n```js\n1\n```", "thinking_open": True, "status": "complete"}])
            self.assertEqual((len(view._tables), len(view._codes)), (2, 3))
            grids = list(view._table_grids()); self.assertEqual(sorted((len(r), len(c)) for _box, r, c in grids), [(1, 0), (1, 1)])
        finally:
            view.close(); view.deleteLater(); QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_thinking_text_is_set_tighter_than_a_reply(self):
        reply, thought = margins(markdown.to_html("a\n\n## H\n\nb"), "h2")[0], margins(markdown.to_html("a\n\n## H\n\nb", "thinking"), "h2")[0]
        self.assertLess(thought[0], reply[0])

    def test_indented_code_lines_keep_their_tight_line_spacing(self):
        out = markdown.to_html("Text\n\n    line one\n    line two\n")
        self.assertNotIn("margin-bottom:10px", "".join(re.findall(r"<p[^>]*monospace[^>]*>", out)))


if __name__ == "__main__":
    unittest.main()
