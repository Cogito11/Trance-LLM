"""Links in a reply that point at a part of it: "[Setup](#setup)"."""
import sys
import unittest
from pathlib import Path

from PySide6.QtCore import QPoint, Qt, QUrl
from PySide6.QtTest import QTest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_message_footer import FooterCase, exchange  # noqa: E402

from gui.markdown import named_targets, to_html  # noqa: E402
from gui.widgets import Transcript, find_section  # noqa: E402

FILLER = "\n\n".join(f"Filler paragraph {n}." for n in range(25))
REPLY = f"""- [Getting started](#getting-started)
- [Usage](#2-usage)
- [Extras](#extras)
- [Notes](#notes-1)

## \U0001F680 Getting Started

{FILLER}

## 2. Usage

{FILLER}

<a id="extras"></a>
**Extra settings**

{FILLER}

## Notes

{FILLER}

## Notes

{FILLER}
"""


class NameTests(unittest.TestCase):
    def test_names_are_matched_the_way_models_write_them(self):
        sections = [(10, "Installation and Setup", 0), (20, "2. Usage", 0), (30, "What's new?", 0), (40, "Notes", 0), (50, "Notes", 0), (60, "Summary", 2)]
        for name, where in (("installation-and-setup", 10), ("installation", 10), ("setup", 10), ("2-usage", 20), ("usage", 20), ("whats-new", 30),
                            ("what-s-new", 30), ("notes", 40), ("notes-1", 50), ("Summary", 60), ("missing", None), ("", None)):
            self.assertEqual(find_section(name, sections), where, name)

    def test_marks_a_model_makes_are_hidden_and_understood(self):
        text = '<a id="one"></a>\n## First\n\n## Second {#two}\n\n`<a id="kept"></a>`\n\n```html\n<a id="code"></a>\n```'
        self.assertEqual(named_targets(text), {"one": "First", "two": "Second"})
        shown = to_html(text)
        self.assertNotIn("{#two}", shown); self.assertNotIn('id=&quot;one', shown); self.assertIn("kept", shown); self.assertIn("code", shown)


class LinkTests(FooterCase):
    def open(self):
        t = Transcript(actions=True); t.resize(700, 500); t.show(); self.settle()
        self.messages = exchange("how?", REPLY) + exchange("again", "## Getting Started\n\nThe later one.")
        t.render(self.messages); self.settle()
        t.verticalScrollBar().setValue(0); self.settle()
        return t

    def top(self, t):
        return t.cursorForPosition(QPoint(40, 14)).block().text()

    def test_clicking_a_link_scrolls_to_that_section_of_the_same_reply(self):
        t = self.open()
        point = next(QPoint(x, y) for y in range(0, 200, 3) for x in range(20, 200, 6) if t.anchorAt(QPoint(x, y)) == "#getting-started")
        QTest.mouseClick(t.viewport(), Qt.MouseButton.LeftButton, pos=point); self.settle()
        self.assertEqual(self.top(t), "\U0001F680 Getting Started")
        self.assertFalse(t._stick)

    def test_numbered_custom_and_repeated_names(self):
        t = self.open()
        for link, words in (("#2-usage", "2. Usage"), ("#extras", "Extra settings"), ("#notes-1", "Notes")):
            t._link_clicked(QUrl(link)); self.settle()
            self.assertEqual(self.top(t).replace("\u206a", ""), words, link)
        second = t.verticalScrollBar().value()
        t._link_clicked(QUrl("#notes")); self.settle()
        self.assertLess(t.verticalScrollBar().value(), second)

    def test_a_name_that_is_nowhere_leaves_the_view_alone(self):
        t = self.open()
        self.assertFalse(t.go_to_section("nowhere")); self.assertEqual(t.verticalScrollBar().value(), 0)


if __name__ == "__main__":
    unittest.main()
