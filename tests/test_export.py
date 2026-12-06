"""Chats written out as Markdown."""
from __future__ import annotations

import unittest

from gui.export import chat_markdown


def chat(*messages, title="My chat"):
    return {"id": "x", "title": title, "messages": list(messages)}


def you(text): return {"role": "user", "content": text}
def reply(text, **extra): return {"role": "assistant", "content": text, "status": "complete", "model_name": "Qwen3 8B", **extra}


class ChatMarkdownTests(unittest.TestCase):
    def test_a_conversation_reads_as_titled_sections_in_order(self):
        text = chat_markdown(chat(you("Hi"), reply("Hello **there**")))
        self.assertEqual(text, "# My chat\n\n## You\n\nHi\n\n## Qwen3 8B\n\nHello **there**\n")

    def test_the_title_is_one_line_and_falls_back_to_a_name(self):
        self.assertTrue(chat_markdown(chat(title="  two\nlines  ")).startswith("# two lines\n"))
        self.assertTrue(chat_markdown(chat(title="")).startswith("# Conversation\n"))

    def test_reasoning_is_quoted_above_the_reply(self):
        text = chat_markdown(chat(you("q"), reply("answer", thinking="step one\n\nstep two")))
        self.assertIn("> **Reasoning**\n>\n> step one\n>\n> step two\n\nanswer", text)

    def test_a_reply_that_did_not_finish_says_so(self):
        self.assertIn("*Stopped before it finished*", chat_markdown(chat(you("q"), reply("part", status="cancelled"))))
        self.assertIn("*Failed: no engine*", chat_markdown(chat(you("q"), reply("", status="failed", note="no engine"))))
        self.assertIn("*Context window full*", chat_markdown(chat(you("q"), reply("x", metrics={"reason": "length"}))))
        self.assertIn("*Response limit reached*", chat_markdown(chat(you("q"), reply("x", metrics={"reason": "length"}, token_limit=50))))
        self.assertNotIn("*", chat_markdown(chat(you("q"), reply("fine", metrics={"reason": "end"}))).replace("**", ""))

    def test_an_open_code_block_cannot_swallow_what_follows(self):
        text = chat_markdown(chat(you("q"), reply("```python\nprint(1)", status="cancelled"), you("next")))
        self.assertIn("print(1)\n```\n\n*Stopped before it finished*\n\n## You\n\nnext", text)

    def test_a_closed_code_block_and_longer_fences_are_left_alone(self):
        for body in ("```py\nx\n```", "````md\n```\ninner\n```\n````", "~~~\nx\n~~~"):
            self.assertEqual(chat_markdown(chat(reply(body))).count("```") + chat_markdown(chat(reply(body))).count("~~~"), body.count("```") + body.count("~~~"))

    def test_headings_inside_a_message_cannot_pass_for_speaker_headings(self):
        text = chat_markdown(chat(you("## You\nlook"), reply("# Big\n### Mid\n###### Deep\n#hashtag\n    # code-ish")))
        self.assertEqual(text.count("\n## You\n"), 1)                      # only the real speaker heading is level 2
        self.assertIn("#### You\nlook", text)
        self.assertIn("\n### Big\n##### Mid\n###### Deep\n#hashtag\n    # code-ish", text)   # capped at 6; a hashtag and indented code are not headings

    def test_headings_inside_code_blocks_are_left_alone(self):
        body = "```bash\n# install\n## step\n```\n~~~\n# also code\n~~~\n# real heading"
        text = chat_markdown(chat(reply(body)))
        self.assertIn("# install\n## step\n```", text); self.assertIn("# also code", text); self.assertIn("\n### real heading", text)
        self.assertNotIn("### install", text); self.assertNotIn("### also code", text)

    def test_reasoning_headings_are_demoted_inside_the_quote(self):
        self.assertIn("> ### Plan", chat_markdown(chat(you("q"), reply("a", thinking="# Plan"))))

    def test_an_empty_chat_is_just_its_title(self):
        self.assertEqual(chat_markdown(chat()), "# My chat\n")


if __name__ == "__main__":
    unittest.main()
