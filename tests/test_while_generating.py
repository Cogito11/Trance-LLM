"""CPU-only tests for what stays usable while a reply is being written, the thinking boxes, and the transcript's scroll bar.

No engine process is started; generation is mocked out (see FooterCase).
"""
import copy
import re
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QEvent, QObject, QPoint, Qt, QUrl
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QStyle, QStyleOptionSlider

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_message_footer import FooterCase, saved_chat, exchange  # noqa: E402
from gui.chat_store import ChatStore
from gui.widgets import BUBBLE_MARK, FOOTER_MARK, THINK_MARK, Transcript  # noqa: E402

THOUGHT = "First, the moon pulls on the ocean.\n\nSecond, there is a far-side bulge.\n\nLast, the sun adds a little."


def thinking_message(thinking=THOUGHT, **extra):
    return {"role": "assistant", "content": "", "status": "generating", "model_name": "Test", "thinking": thinking, **extra}


class ReplyingCase(FooterCase):
    def replying(self, chats):
        """A window whose open chat (the first one) has a reply being written into it."""
        w = self.window(chats)
        w.engine.loaded_model = "/unused-cpu-model.bin"; w._active_model_changed()
        w.composer.setPlainText("what next?"); w._send_chat()
        self.mock_generate.assert_called_once()
        self.assertTrue(w._busy and w.operation == "chat")
        return w


class ChatActionsWhileReplyingTests(ReplyingCase):
    def test_another_chat_can_be_renamed_copied_and_deleted_while_a_reply_is_written(self):
        w = self.replying([saved_chat("Open", 1), saved_chat("Other", 1), saved_chat("Spare", 1)])
        open_id = w.current_chat["id"]
        other, spare = (c["id"] for c in w.chats[1:])
        w._apply_rename(other, "Renamed")
        self.assertEqual(self.saved_titles(), ["Open", "Renamed", "Spare"])
        w._duplicate_chat(other)
        self.assertEqual(self.saved_titles(), ["Renamed (copy)", "Open", "Renamed", "Spare"])
        self.assertEqual(w.chats[0]["messages"], w.chats[2]["messages"])
        w._delete_chat(spare)
        self.assertEqual(self.saved_titles(), ["Renamed (copy)", "Open", "Renamed"])
        self.assertEqual(w.current_chat["id"], open_id); self.assertTrue(w._busy, "the reply carries on")
        self.mock_generate.assert_called_once(); self.assertEqual(w.chat_list.currentRow(), 1, "and the open chat is still the highlighted row")

    def test_the_chat_being_written_into_can_be_renamed_but_not_deleted(self):
        w = self.replying([saved_chat("Open", 1), saved_chat("Other", 1)])
        chat_id = w.current_chat["id"]
        w._apply_rename(chat_id, "Better name"); self.assertEqual(self.saved_titles(), ["Better name", "Other"])
        w._delete_chat(chat_id)
        self.assertEqual(self.saved_titles(), ["Better name", "Other"]); self.assertIs(w.current_chat, w.chats[0])
        self.assertIn("Stop the current response", w.statusBar().currentMessage())

    def test_the_menu_greys_out_only_delete_for_the_chat_being_written_into(self):
        from unittest.mock import patch
        from PySide6.QtWidgets import QMenu
        w = self.replying([saved_chat("Open", 1), saved_chat("Other", 1)])
        states = []
        class Menu(QMenu):
            def exec(menu, position=None, *args):
                states.append({a.text(): a.isEnabled() for a in menu.actions()}); return None
        with patch("gui.app.QMenu", Menu):
            w._show_chat_menu(w.chats[0]["id"], QPoint(0, 0)); w._show_chat_menu(w.chats[1]["id"], QPoint(0, 0))
        self.assertEqual(states[0], {"Show in folder": True, "Rename": True, "Duplicate": True, "Export": True, "Delete": False})
        self.assertEqual(states[1], {"Show in folder": True, "Rename": True, "Duplicate": True, "Export": True, "Delete": True})

    def test_duplicating_the_chat_being_written_into_leaves_out_the_unfinished_reply(self):
        w = self.replying([saved_chat("Open", 1)])
        w._delta("half an ans"); source = w.current_chat
        self.assertEqual([m.get("status") for m in source["messages"]], [None, "complete", None, "generating"])
        w._duplicate_chat(source["id"])
        duplicate = w.chats[0]
        self.assertEqual(duplicate["title"], "Open (copy)")
        self.assertEqual([m["content"] for m in duplicate["messages"]], ["question 1", "**answer** 1", "what next?"], "everything but the reply still being written")
        self.assertEqual(source["messages"][-1]["content"], "half an ans", "the original keeps writing it")
        w._delta("wer"); w._finished({"reason": "stop", "generated_tokens": 3, "elapsed_seconds": 1.0})
        self.assertEqual(w.current_chat["messages"][-1]["content"], "half an answer")
        self.assertEqual(w.chats[0]["messages"][-1]["content"], "what next?", "the copy is not touched when the reply finishes")
        self.assertEqual(ChatStore(self.state).load()[0][1]["messages"][-1]["content"], "half an answer")

    def test_the_chat_search_keeps_working_mid_reply(self):
        w = self.replying([saved_chat("Open", 1), saved_chat("Needle", 1)])
        self.assertTrue(w.chat_search.isEnabled()); w.chat_search.setText("needle"); self.settle()
        self.assertEqual([w.chat_list.item(i).isHidden() for i in range(2)], [True, False])

    def test_deleting_the_open_chat_while_a_model_loads_still_opens_another_chat(self):
        w = self.window([saved_chat("Open", 1), saved_chat("Other", 1)])
        from unittest.mock import patch, PropertyMock
        with patch.object(type(w.engine), "busy", new_callable=PropertyMock, return_value=True):
            w.operation = "load"; w._set_busy(True)
            w._delete_chat(w.current_chat["id"])
            self.assertEqual(w.current_chat["title"], "Other"); self.assertEqual(self.saved_titles(), ["Other"])
        w.operation = None; w._set_busy(False)


class ViewingOtherChatsTests(ReplyingCase):
    def test_background_reply_banner_shows_the_chat_title_and_clears_on_return(self):
        title = "Writing a guide to packaging the app on Linux"
        w = self.replying([saved_chat(title, 1), saved_chat("Reading", 1)])
        w._select_chat(1); self.settle()
        self.assertTrue(w.turn_bar.property("away"))
        self.assertTrue(w.turn_dot.isVisible())
        self.assertEqual(w.turn_info.text(), f"Generating in “{title}”")
        self.assertEqual(w.turn_bar.width(), w.composer_panel.width())
        self.assertTrue(w.view_reply.isVisible())
        w.view_reply.click(); self.settle()
        self.assertIs(w.current_chat, w.reply_chat)
        self.assertFalse(w.turn_bar.property("away"))
        self.assertFalse(w.turn_dot.isVisible())
        self.assertFalse(w.view_reply.isVisible())
        self.assertEqual(w.turn_info.objectName(), "muted")

    def test_another_chat_can_be_opened_while_the_reply_carries_on_in_its_own_chat(self):
        w = self.replying([saved_chat("Writing", 1), saved_chat("Reading", 2)])
        writing, reading = w.chats; w._delta("first words ")
        self.assertFalse(w.chat_list.selection_locked()); self.assertTrue(w.new_chat_button.isEnabled())
        w._select_chat(1)
        self.assertIs(w.current_chat, reading); self.assertIs(w.reply_chat, writing); self.assertTrue(w._busy)
        self.assertIn("question 2", w.transcript.toPlainText()); self.assertNotIn("first words", w.transcript.toPlainText())
        w._delta("more words"); self.assertEqual(writing["messages"][-1]["content"], "first words more words", "the text lands in the chat it is for")
        self.assertEqual(len(reading["messages"]), 4, "and nothing leaks into the chat that is open")
        w._select_chat(0); self.settle()
        self.assertIs(w.current_chat, writing); self.assertIn("first words more words", w.transcript.toPlainText())

    def test_a_reply_that_finishes_while_another_chat_is_open_is_saved_in_its_own_chat(self):
        w = self.replying([saved_chat("Writing", 1), saved_chat("Reading", 1)])
        writing, reading = w.chats; w._select_chat(1); w._delta("the whole answer")
        before = copy.deepcopy(reading["messages"])
        w._finished({"reason": "stop", "generated_tokens": 3, "elapsed_seconds": 1.0})
        self.assertFalse(w._busy); self.assertIsNone(w.reply_chat); self.assertIs(w.current_chat, reading)
        self.assertEqual((writing["messages"][-1]["content"], writing["messages"][-1]["status"]), ("the whole answer", "complete"))
        self.assertEqual(reading["messages"], before); self.assertIn("Finished replying in", w.statusBar().currentMessage()); self.assertIn("Writing", w.statusBar().currentMessage())
        self.assertEqual(ChatStore(self.state).load()[0][0]["messages"][-1]["content"], "the whole answer")
        self.assertEqual(w.composer.placeholderText(), "Enter a Message\u2026")

    def test_nothing_can_be_sent_from_another_chat_until_the_reply_is_stopped(self):
        w = self.replying([saved_chat("Writing", 1), saved_chat("Reading", 1)])
        w._select_chat(1); QTest.keyClicks(w.composer, "a question for this chat")
        self.assertFalse(w.composer.isReadOnly()); self.assertIn("Stop the response in \u201cWriting\u201d", w.composer.placeholderText())
        QTest.keyClick(w.composer, Qt.Key.Key_Return)
        self.mock_generate.assert_called_once(); self.assertEqual(len(w.chats[1]["messages"]), 2); self.assertEqual(w.composer.toPlainText(), "a question for this chat")
        self.assertIn("Stop the response in \u201cWriting\u201d to send a message here", w.statusBar().currentMessage())
        self.assertEqual(w.send_button.mode(), "stop")
        with patch.object(w.engine, "cancel") as cancel:
            w.send_button.click()                                # the button reads Stop: it stops the reply that is being written, in the other chat
        cancel.assert_called_once()

    def test_the_draft_in_each_chat_is_kept_while_another_chat_is_open(self):
        w = self.replying([saved_chat("Writing", 1), saved_chat("Reading", 1)])
        QTest.keyClicks(w.composer, "draft for writing"); w._select_chat(1)
        self.assertEqual(w.composer.toPlainText(), "", "the other chat starts with its own empty box")
        QTest.keyClicks(w.composer, "draft for reading"); w._select_chat(0)
        self.assertEqual(w.composer.toPlainText(), "draft for writing"); w._select_chat(1)
        self.assertEqual(w.composer.toPlainText(), "draft for reading")

    def test_messages_in_another_chat_can_be_branched_and_deleted_but_the_reply_chat_stays_locked(self):
        w = self.replying([saved_chat("Writing", 1), saved_chat("Reading", 2)])
        writing, reading = w.chats
        self.assertTrue(w.transcript._locked, "in the chat being written into, the buttons wait")
        w._message_action("delete", 0); self.assertEqual(len(writing["messages"]), 4)
        w._select_chat(1); self.assertFalse(w.transcript._locked)
        w._message_action("delete", 1); self.assertEqual(len(reading["messages"]), 3)
        w._message_action("branch", 0); self.assertTrue(w.current_chat["title"].endswith("(branch)")); self.assertTrue(w._busy)
        self.assertIs(w.reply_chat, writing); self.assertEqual(len(writing["messages"]), 4)

    def test_the_chat_being_written_into_is_marked_in_the_sidebar_until_it_is_done(self):
        from gui.widgets import REPLYING_ROLE
        w = self.replying([saved_chat("Writing", 1), saved_chat("Reading", 1)])
        marks = lambda: [w.chat_list.item(i).data(REPLYING_ROLE) for i in range(w.chat_list.count())]
        self.assertEqual(marks(), [True, False]); w._select_chat(1); self.assertEqual(marks(), [True, False], "the mark stays on the chat the reply is for")
        w._finished({"reason": "stop", "generated_tokens": 1, "elapsed_seconds": 0.1}); self.assertEqual(marks(), [False, False])

    def test_a_reply_in_a_temporary_chat_keeps_the_view_where_it_is_because_leaving_would_lose_it(self):
        w = self.window([saved_chat("Saved", 1)])
        w.engine.loaded_model = "/unused-cpu-model.bin"; w._active_model_changed()
        w._new_chat(temporary=True); w.composer.setPlainText("private question"); w._send_chat()
        self.assertTrue(w.chat_list.selection_locked()); self.assertFalse(w.new_chat_button.isEnabled())
        temporary = w.current_chat; w._select_chat(0); self.assertIs(w.current_chat, temporary)

    def test_a_new_chat_can_be_opened_mid_reply_but_nothing_can_be_sent_in_it(self):
        w = self.replying([saved_chat("Writing", 1)])
        writing = w.current_chat; w.new_chat_button.click()
        self.assertIsNot(w.current_chat, writing); self.assertEqual(w.current_chat["messages"], [])
        w.composer.setPlainText("hello"); w._send_chat(); self.mock_generate.assert_called_once(); self.assertEqual(w.current_chat["messages"], [])
        self.assertIs(w.reply_chat, writing)

    def test_deleting_the_chat_a_reply_is_going_into_stays_refused_from_another_chat(self):
        w = self.replying([saved_chat("Writing", 1), saved_chat("Reading", 1)])
        writing_id = w.chats[0]["id"]; w._select_chat(1); w._delete_chat(writing_id)
        self.assertEqual(self.saved_titles(), ["Writing", "Reading"]); self.assertIn("Stop the current response", w.statusBar().currentMessage())


class TypingWhileReplyingTests(ReplyingCase):
    def test_the_box_stays_editable_but_enter_and_send_do_not_send(self):
        w = self.replying([saved_chat("Open", 1)])
        self.assertFalse(w.composer.isReadOnly()); self.assertIn("Stop the response", w.composer.placeholderText())
        QTest.keyClicks(w.composer, "my next question"); self.assertEqual(w.composer.toPlainText(), "my next question")
        QTest.keyClick(w.composer, Qt.Key.Key_Return)
        self.mock_generate.assert_called_once()                     # still only the first request
        self.assertEqual(w.composer.toPlainText(), "my next question", "what was typed is kept")
        self.assertIn("Stop the current response", w.statusBar().currentMessage())
        self.assertEqual(len(w.current_chat["messages"]), 4)

    def test_the_draft_is_sent_once_the_reply_has_been_stopped_or_has_finished(self):
        w = self.replying([saved_chat("Open", 1)])
        QTest.keyClicks(w.composer, "follow-up")
        w._finished({"reason": "cancelled", "generated_tokens": 0, "elapsed_seconds": 0})       # Stop was pressed
        self.assertFalse(w._busy); self.assertEqual(w.composer.toPlainText(), "follow-up"); self.assertEqual(w.composer.placeholderText(), "Enter a Message\u2026")
        QTest.keyClick(w.composer, Qt.Key.Key_Return)
        self.assertEqual(self.mock_generate.call_count, 2); self.assertEqual(w.composer.toPlainText(), "")

    def test_the_box_is_still_locked_while_a_training_run_is_active(self):
        w = self.window(); w.training_active = True; w._set_busy(False)
        self.assertTrue(w.composer.isReadOnly()); w.training_active = False; w._set_busy(False)


class UnansweredMessagesTests(ReplyingCase):
    def test_a_question_left_without_a_reply_is_sent_together_with_the_next_one(self):
        w = self.window([saved_chat("Open", 2)])
        w.engine.loaded_model = "/unused-cpu-model.bin"; w._active_model_changed()
        del w.current_chat["messages"][3]                                  # the second reply was deleted
        w.composer.setPlainText("and another"); w._send_chat()
        sent = self.mock_generate.call_args.args[1]
        self.assertEqual([m["role"] for m in sent], ["user", "assistant", "user"], "the native engine needs strict alternation")
        self.assertEqual(sent[-1]["content"], "question 2\n\nand another")
        self.assertEqual([m["content"] for m in w.current_chat["messages"][-2:]], ["and another", ""], "the chat itself shows each message on its own")


class ThinkingBoxTests(FooterCase):
    def transcript(self, messages, width=760):
        t = Transcript(actions=True); t.resize(width, 460); t.show(); self.settle()
        t.render(messages); self.settle()
        return t

    def messages(self, **extra):
        return [{"role": "user", "content": "q"}, thinking_message(**extra)]

    def test_expanded_thinking_is_in_an_outlined_box_while_the_model_thinks(self):
        t = self.transcript(self.messages(thinking_open=True))
        text = t.toPlainText()
        for line in ("Thinking\u2026", "First, the moon", "Second, there is", "Last, the sun"): self.assertIn(line, text)
        self.assertEqual(len(t._thinks), 1)
        rect = next(t._think_rects()); view = t.viewport().rect()
        self.assertTrue(view.left() < rect.left() and rect.right() < view.right(), "the box sits inside the view")
        self.assertGreater(rect.height(), 60)

    def test_the_box_can_be_collapsed_and_opened_again_while_it_is_still_thinking(self):
        messages = self.messages(); messages[1]["thinking"] += "\nThen a fourth line."
        t = self.transcript(messages)
        self.assertFalse(t.thinking_opened(messages[1]))
        text = t.toPlainText()
        self.assertIn("Thinking\u2026", text); self.assertIn("Then a fourth line.", text, "the line being written is shown")
        self.assertNotIn("First, the moon", text); self.assertEqual(len(t._thinks), 1, "still outlined")
        t._link_clicked(QUrl("think:1"))
        self.assertIs(messages[1]["thinking_open"], True); self.assertIn("First, the moon", t.toPlainText())
        t._link_clicked(QUrl("think:1"))
        self.assertIs(messages[1]["thinking_open"], False)

    def lines_shown(self, t):
        """The preview's lines: everything in the box under its header."""
        rows = [row for row in re.split("[\u2028\n]", t.toPlainText()) if "word" in row]
        return rows

    def test_a_long_line_in_the_collapsed_box_goes_on_to_the_next_line(self):
        messages = self.messages(thinking_open=False, thinking=" ".join(f"word{i}" for i in range(20))); t = self.transcript(messages, width=420)
        rows = self.lines_shown(t)
        self.assertGreater(len(rows), 1); self.assertEqual(" ".join(rows).split(), [f"word{i}" for i in range(20)], "nothing is cut off")
        self.assertEqual(t.horizontalScrollBar().maximum(), 0)

    def test_the_collapsed_box_keeps_the_last_few_lines_and_stops_growing(self):
        messages = self.messages(thinking_open=False); t = self.transcript(messages, width=520)
        messages[1]["thinking"] += "\n\n" + "and then a very long final line about tides and moons and suns " * 12
        t.render(messages); self.settle()
        height = next(t._think_rects()).height()
        messages[1]["thinking"] += "and then a very long final line about tides and moons and suns " * 12 + "\n\nthe newest words"
        t.render(messages); self.settle()
        self.assertAlmostEqual(next(t._think_rects()).height(), height, delta=2)
        self.assertIn("the newest words", t.toPlainText()); self.assertNotIn("First, the moon", t.toPlainText())

    def test_the_preview_is_wrapped_again_when_the_view_is_resized(self):
        messages = self.messages(thinking_open=False, thinking="word " * 40); t = self.transcript(messages, width=900)
        wide = self.lines_shown(t)
        t.resize(480, 460); QTest.qWait(200); self.settle()
        self.assertGreater(len(self.lines_shown(t)), len(wide))

    def test_emoji_do_not_upset_the_wrapping(self):
        text = "\U0001F319 word " * 60
        t = Transcript(actions=True)
        lines = t._preview_lines(text, t._thinking_font(), 200)
        self.assertEqual(len(lines), 3); self.assertTrue(all(line.strip("\U0001F319 word") == "" for line in lines), lines)

    def test_a_finished_collapsed_block_is_just_its_header_with_room_below_it(self):
        messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "The answer", "status": "complete", "thinking": THOUGHT, "thinking_seconds": 9.0}]
        t = self.transcript(messages)
        self.assertEqual(t._thinks, []); self.assertIn("Thought for 9 s", t.toPlainText()); self.assertNotIn("First, the moon", t.toPlainText())
        document = t.document(); header = answer = None
        block = document.begin()
        while block.isValid():
            if "Thought for" in block.text(): header = t.document().documentLayout().blockBoundingRect(block)
            if block.text().startswith("The answer"): answer = t.document().documentLayout().blockBoundingRect(block)
            block = block.next()
        self.assertGreaterEqual(answer.top() - header.bottom(), 10, "space under the header, so the answer is not touching it")

    def test_opening_a_finished_block_puts_its_thinking_in_the_box_too(self):
        messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "The answer", "status": "complete", "thinking": THOUGHT, "thinking_seconds": 9.0}]
        t = self.transcript(messages)
        t._link_clicked(QUrl("think:1")); self.assertEqual(len(t._thinks), 1); self.assertIn("First, the moon", t.toPlainText())
        t._link_clicked(QUrl("think:1")); self.assertEqual(t._thinks, [])

    def test_a_choice_the_reader_made_is_kept_when_the_answer_starts(self):
        for choice in (True, False):
            messages = self.messages(thinking_open=choice); t = self.transcript(messages)
            messages[1].update(content="The answer", status="complete", thinking_seconds=3.0); t.render(messages); self.settle()
            self.assertEqual("First, the moon" in t.toPlainText(), choice)
        untouched = self.messages(); t = self.transcript(untouched)
        untouched[1].update(content="The answer", status="complete", thinking_seconds=3.0); t.render(untouched); self.settle()
        self.assertNotIn("First, the moon", t.toPlainText(), "left alone, it folds away when the answer starts, as before")

    def test_text_cannot_fake_a_box_and_the_marks_stay_off_the_clipboard(self):
        messages = [{"role": "user", "content": f"hi {THINK_MARK}"}, {"role": "assistant", "content": f"a{THINK_MARK}b", "status": "complete", "thinking": f"x{THINK_MARK}{FOOTER_MARK}{BUBBLE_MARK}y", "thinking_seconds": 2.0, "thinking_open": True}]
        t = self.transcript(messages)
        self.assertEqual(len(t._thinks), 1)
        t.selectAll(); data = t.createMimeDataFromSelection()
        for mark in (THINK_MARK, FOOTER_MARK, BUBBLE_MARK): self.assertNotIn(mark, data.text())

    def test_the_footer_and_bubble_of_later_messages_still_line_up_under_a_box(self):
        messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "The answer", "status": "complete", "thinking": THOUGHT, "thinking_seconds": 4.0, "thinking_open": True,
                                                       "metrics": {"generated_tokens": 5, "elapsed_seconds": 1.0, "tokens_per_second": 5.0}}] + exchange("q2", "a2")
        t = self.transcript(messages)
        self.assertEqual([i for i, _ in t._footers], [0, 1, 2, 3]); self.assertEqual(len(t._bubbles), 2)


class ScrollBarTests(FooterCase):
    """The scroll bar used to be hidden and shown again on every redraw; a hidden bar forgets it is being held."""

    def long_transcript(self):
        t = Transcript(actions=True); t.resize(760, 420); t.show(); self.settle()
        messages = []
        for n in range(8): messages += exchange(f"question {n}", ("A fairly long line of the answer goes here. " * 6 + "\n\n") * 3)
        messages += [{"role": "user", "content": "now"}, {"role": "assistant", "content": "partial", "status": "generating"}]
        t.follow_end(); t.render(messages); self.settle()
        return t, messages

    def handle(self, bar):
        option = QStyleOptionSlider(); bar.initStyleOption(option)
        return bar.style().subControlRect(QStyle.ComplexControl.CC_ScrollBar, option, QStyle.SubControl.SC_ScrollBarSlider, bar)

    def test_the_scroll_bar_is_not_hidden_and_shown_again_by_a_redraw(self):
        t, messages = self.long_transcript(); bar = t.verticalScrollBar(); self.assertTrue(bar.isVisible())
        seen = []
        class Spy(QObject):
            def eventFilter(self, _obj, event):
                if event.type() in (QEvent.Type.Hide, QEvent.Type.Show): seen.append(event.type())
                return False
        spy = Spy(); bar.installEventFilter(spy)
        for n in range(20): messages[-1]["content"] += f" more{n}"; t.render(messages)
        self.settle(); self.assertEqual(seen, [], "the bar stayed on screen through every redraw")

    def test_a_drag_survives_redraws_and_the_release_is_seen(self):
        t, messages = self.long_transcript(); bar = t.verticalScrollBar()
        start = self.handle(bar).center()
        QTest.mousePress(bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start)
        self.assertTrue(bar.isSliderDown())
        for step in range(1, 13):
            messages[-1]["content"] += " streaming"; t.render(messages)             # a redraw in the middle of the drag
            QTest.mouseMove(bar, QPoint(start.x(), start.y() - 12 * step)); QTest.qWait(15)
        dragged = bar.value()
        QTest.mouseRelease(bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(start.x(), start.y() - 144))
        self.assertFalse(bar.isSliderDown(), "the release was seen, so the bar is not left held")
        self.assertLess(dragged, bar.maximum() - 300, "the thumb followed the mouse the whole way")

    def test_a_short_chat_still_gets_no_scroll_bar_and_a_long_one_loses_it_when_it_shrinks(self):
        t, messages = self.long_transcript(); bar = t.verticalScrollBar()
        t.render(messages[:2]); self.settle(); self.assertFalse(bar.isVisible(), "pinning is only for the swap: a bar that is not needed goes away")
        self.assertEqual(t.verticalScrollBarPolicy(), Qt.ScrollBarPolicy.ScrollBarAsNeeded)


if __name__ == "__main__":
    unittest.main()
