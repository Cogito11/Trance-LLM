"""CPU-only tests for the single Send/Stop button and the footer under each reply: speed, Copy, Edit, Branch, Delete.

No engine process is started; generation is mocked out.
"""
import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QTextCursor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QToolTip

from gui.chat_store import ChatStore
from gui import theme
from gui.app import MainWindow
from gui.storage import completed_context, new_chat
from gui.widgets import FOOTER_MARK, STYLE, Transcript, reply_status

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qt_cleanup import destroy_windows  # noqa: E402


def metrics(tokens=612, seconds=14.3, speed=42.66, reason="stop"):
    return {"generated_tokens": tokens, "elapsed_seconds": seconds, "reason": reason, "tokens_per_second": speed}


def exchange(question, answer, **extra):
    return [{"role": "user", "content": question},
            {"role": "assistant", "content": answer, "status": "complete", "model_name": "Test model", "metrics": metrics(), **extra}]


def saved_chat(title="Black holes", exchanges=2):
    chat = new_chat("/unused-cpu-model.bin"); chat["title"] = title
    for n in range(exchanges): chat["messages"] += exchange(f"question {n + 1}", f"**answer** {n + 1}")
    return chat


class FooterCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setStyleSheet(STYLE)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="trance-footer-")
        self.state = Path(self.temp.name)
        self.patches = [patch("gui.app.latest_run", return_value=None), patch("gui.app.discover_gguf", return_value=[])]
        for p in self.patches: p.start()

    def tearDown(self):
        for w in getattr(self, "windows", []): w.operation = None; w.close()
        destroy_windows(); self.app.processEvents()
        sheet = theme.apply_palette(theme.DEFAULT_PALETTE)
        if self.app.styleSheet() != sheet: self.app.setStyleSheet(sheet)
        for p in self.patches: p.stop()
        self.temp.cleanup()

    # ---- helpers ---------------------------------------------------------------------------------------------------
    def window(self, chats=()):
        store = ChatStore(self.state)
        for chat in chats:
            store.save(chat, chats, [])
        w = MainWindow(state_dir=self.state, binary=Path("/unused-cpu-test-engine")); w.timer.stop()
        self.windows = getattr(self, "windows", []) + [w]
        p = patch.object(w.engine, "generate"); self.mock_generate = p.start(); self.addCleanup(p.stop)
        w.resize(1300, 860); w.show(); self.settle()
        return w

    def settle(self):
        for _ in range(2): QTest.qWait(30); self.app.processEvents()

    def parts(self, w, index):
        for i, parts in w.transcript._visible_footers():
            if i == index: return {name: (rect, tip, enabled) for name, rect, tip, enabled in parts}
        return {}

    def click(self, w, index, name):
        rect = self.parts(w, index)[name][0]
        QTest.mouseClick(w.transcript.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, rect.center().toPoint())
        self.settle()

    def busy(self, w, on=True):
        w.operation = "chat" if on else None
        w.reply_chat = w.current_chat if on else None
        w._set_busy(on)

    def saved_titles(self):
        return [c["title"] for c in ChatStore(self.state).load()[0]]


class SendStopButtonTests(FooterCase):
    def test_one_button_shows_an_arrow_until_a_reply_is_being_written(self):
        w = self.window()
        button = w.send_button
        self.assertEqual((button.mode(), button.text()), ("send", ""))
        self.assertFalse(button.icon().isNull()); self.assertEqual(button.accessibleName(), "Send message")
        self.assertFalse(hasattr(w, "stop_button"), "Stop is no longer a button of its own")

    def test_it_becomes_stop_with_a_square_while_a_reply_is_being_written_and_back_afterwards(self):
        w = self.window(); button = w.send_button
        send_icon = button.icon().pixmap(button.iconSize()).toImage()
        width = button.width()
        self.busy(w); self.settle()
        self.assertEqual((button.mode(), button.text()), ("stop", ""))
        self.assertTrue(button.isEnabled()); self.assertEqual(button.accessibleName(), "Stop response")
        self.assertNotEqual(button.icon().pixmap(button.iconSize()).toImage(), send_icon, "a different icon: the square")
        self.assertEqual(button.width(), width, "it does not change size when it changes job")
        self.busy(w, False); self.settle()
        self.assertEqual((button.mode(), button.text()), ("send", "")); self.assertTrue(button.isEnabled())

    def test_stop_stops_and_send_sends(self):
        w = self.window()
        w.engine.loaded_model = "/unused-cpu-model.bin"; w._active_model_changed()
        w.composer.setPlainText("hello")
        QTest.mouseClick(w.send_button, Qt.MouseButton.LeftButton)
        self.mock_generate.assert_called_once()
        self.assertEqual(w.send_button.mode(), "stop")
        with patch.object(w.engine, "cancel") as cancel:
            QTest.mouseClick(w.send_button, Qt.MouseButton.LeftButton)
            cancel.assert_called_once()
        self.mock_generate.assert_called_once()                    # clicking Stop did not send anything

    def test_it_cannot_send_while_a_model_loads_or_training_runs_and_only_a_chat_reply_turns_it_into_stop(self):
        w = self.window(); button = w.send_button
        w.operation = "load"; w._set_busy(True)
        self.assertEqual(button.mode(), "send"); self.assertFalse(button.isEnabled())
        w.operation = None; w._set_busy(False)
        w.training_active = True; w._set_busy(False)
        self.assertEqual(button.mode(), "send"); self.assertFalse(button.isEnabled())
        w.training_active = False; w._set_busy(False)
        self.assertTrue(button.isEnabled())

    def test_the_icon_follows_the_theme(self):
        w = self.window(); before = w.send_button.icon().pixmap(w.send_button.iconSize()).toImage()
        theme.apply_palette("white"); w.send_button.restyle()
        self.assertNotEqual(w.send_button.icon().pixmap(w.send_button.iconSize()).toImage(), before)


class FooterTests(FooterCase):
    def test_a_finished_message_ends_with_its_buttons_and_the_replys_speed_follows_them(self):
        w = self.window([saved_chat()])
        self.assertEqual([i for i, _ in w.transcript._footers], [0, 1, 2, 3], "your messages have a footer too")
        parts = self.parts(w, 1)
        self.assertEqual(list(parts), ["copy", "speaker", "edit", "branch", "delete", "speed"], "the speed comes after Delete")
        self.assertTrue(all(enabled for _, _, enabled in parts.values()))
        xs = [parts[name][0].left() for name in parts]; self.assertEqual(xs, sorted(xs), "left to right, in that order")
        between = parts["edit"][0].left() - parts["speaker"][0].right()
        apart = parts["speed"][0].left() - parts["delete"][0].right()
        self.assertLessEqual(abs(apart - between), 2, "the speed follows Delete at the buttons' own spacing, with no extra room")

    def test_a_users_text_is_centered_in_its_bubble(self):
        """The same gap above the capitals of the first line as below the descenders of the last one, and the same at the sides."""
        from PySide6.QtGui import QColor
        w = self.window([saved_chat(exchanges=1)]); t = w.transcript; self.settle()
        image = t.viewport().grab().toImage(); fill = QColor(theme.COLORS["bubble"])
        rect = next(iter(t._bubble_rects())); left, right = int(rect.left()) + 3, int(rect.right()) - 3
        top, bottom = int(rect.top()), int(rect.bottom())
        ink = [(x, y) for y in range(top + 3, bottom - 2) for x in range(left + 8, right - 8) if abs(QColor(image.pixel(x, y)).lightness() - fill.lightness()) > 40]
        self.assertTrue(ink)
        above = min(y for _, y in ink) - top; below = bottom - max(y for _, y in ink)
        self.assertLessEqual(abs(above - below), 2, f"{above}px above the text, {below}px below")
        side_left = min(x for x, _ in ink) - int(rect.left()); side_right = int(rect.right()) - max(x for x, _ in ink)
        self.assertLessEqual(abs(side_left - side_right), 4, f"{side_left}px left of the text, {side_right}px right of it")

    def test_a_bubble_stays_centered_with_a_wrapped_message(self):
        chat = saved_chat(exchanges=1); chat["messages"][0]["content"] = "a longer question that has to wrap over several lines " * 12
        w = self.window([chat]); t = w.transcript; self.settle()
        from PySide6.QtGui import QColor
        image = t.viewport().grab().toImage(); fill = QColor(theme.COLORS["bubble"])
        rect = next(iter(t._bubble_rects())); top, bottom = int(rect.top()), int(rect.bottom())
        ink = [y for y in range(top + 3, bottom - 2) for x in range(int(rect.left()) + 20, int(rect.right()) - 20) if abs(QColor(image.pixel(x, y)).lightness() - fill.lightness()) > 40]
        self.assertLessEqual(abs((min(ink) - top) - (bottom - max(ink))), 2)

    def test_a_transcript_that_is_scrolled_to_the_bottom_is_not_redrawn_while_nothing_changes(self):
        """Replacing the document makes the viewport resize itself; that used to queue another redraw, forever (the jitter at half a screen)."""
        w = self.window([saved_chat(exchanges=6)]); w.resize(768, 830); QTest.qWait(300)
        t = w.transcript; t.verticalScrollBar().setValue(t.verticalScrollBar().maximum()); QTest.qWait(300)
        renders = []; original = t.render; t.render = lambda *a, **k: (renders.append(1), original(*a, **k))[1]
        QTest.qWait(600)
        self.assertEqual(renders, [], "the transcript redrew itself with nothing to show")
        self.assertEqual(t.verticalScrollBar().value(), t.verticalScrollBar().maximum())

    def test_the_counter_shows_tokens_per_second_and_the_tokens_and_seconds_appear_on_hover(self):
        w = self.window([saved_chat()]); t = w.transcript
        self.assertEqual(t._speed_text(t._message(1)), ("42.7 tok/s", "612 tokens \u00b7 14.3 s"))
        self.assertNotIn("tok/s", t.toPlainText(), "the old line of text under the reply is gone")
        QToolTip.hideText()
        QTest.mouseMove(t.viewport(), self.parts(w, 1)["speed"][0].center().toPoint()); self.settle()
        self.assertTrue(QToolTip.isVisible()); self.assertEqual(QToolTip.text(), "612 tokens \u00b7 14.3 s")
        QTest.mouseMove(t.viewport(), self.parts(w, 1)["copy"][0].center().toPoint()); QTest.qWait(450)      # a hidden tip fades for 300 ms
        self.assertFalse(QToolTip.isVisible() and QToolTip.text() == "612 tokens \u00b7 14.3 s", "leaving the counter hides it")

    def test_speed_tooltip_separates_first_token_and_prompt_time(self):
        t = self.window([saved_chat()]).transcript
        m = dict(metrics(), first_token_seconds=1.25, prompt_seconds=1.02, evaluated_tokens=3072)
        label, detail = t._speed_text({"metrics": m})
        self.assertEqual(label, "42.7 tok/s")
        self.assertIn("First token in 1.25 s", detail)
        self.assertIn("Prompt processing took 1.02 s for 3,072 tokens", detail)

    def test_speed_falls_back_to_the_token_count_and_big_numbers_are_grouped(self):
        t = Transcript(actions=True)
        t.render([{"role": "assistant", "content": "x", "status": "complete", "metrics": metrics(1234, 2.0, None)}])
        self.assertEqual(t._speed_text(t._message(0)), ("1,234 tokens", "1,234 tokens \u00b7 2.0 s"))
        t.render([{"role": "assistant", "content": "x", "status": "complete", "metrics": metrics(8000, 2.0, 4000.0)}])
        self.assertEqual(t._speed_text(t._message(0))[0], "4,000.0 tok/s")
        t.render([{"role": "assistant", "content": "", "status": "cancelled", "metrics": metrics(0, 0.1, None, "cancelled")}])
        self.assertEqual(t._speed_text(t._message(0)), ("", ""), "nothing to count")

    def test_why_a_reply_ended_early_is_still_said(self):
        self.assertEqual(reply_status({"metrics": metrics(reason="cancelled")}), "stopped")
        self.assertEqual(reply_status({"metrics": metrics(reason="length"), "token_limit": 160}), "response limit reached")
        self.assertEqual(reply_status({"metrics": metrics(reason="length"), "token_limit": 0}), "context window full")
        self.assertEqual(reply_status({"metrics": metrics(), "edited": True}), "edited")
        self.assertEqual(reply_status({"metrics": metrics()}), "")
        chat = saved_chat(exchanges=1); chat["messages"][1]["metrics"] = metrics(reason="length"); chat["messages"][1]["token_limit"] = 160
        w = self.window([chat])
        self.assertEqual(self.parts(w, 1)["status"][1], "response limit reached")

    def test_replies_without_numbers_and_failed_replies_keep_their_note_as_text(self):
        old = exchange("old question", "an older answer"); del old[1]["metrics"]; old[1]["note"] = "12.0 tok/s \u00b7 5 tokens \u00b7 0.4s"
        failed = exchange("another", ""); failed[1].update(status="failed", note="The engine stopped unexpectedly"); del failed[1]["metrics"]
        chat = new_chat(); chat["title"] = "Mixed"; chat["messages"] = old + failed
        w = self.window([chat]); text = w.transcript.toPlainText()
        self.assertIn("12.0 tok/s", text); self.assertIn("The engine stopped unexpectedly", text)
        self.assertNotIn("speed", self.parts(w, 1)); self.assertIn("delete", self.parts(w, 1))
        self.assertNotIn("speed", self.parts(w, 3))
        self.assertFalse(self.parts(w, 3)["copy"][2], "nothing to copy in an empty reply")
        self.assertFalse(self.parts(w, 3)["edit"][2]); self.assertTrue(self.parts(w, 3)["delete"][2], "but it can still be deleted")

    def test_a_reply_has_no_footer_while_it_is_being_written(self):
        chat = saved_chat(exchanges=1); chat["messages"] += [{"role": "user", "content": "more"}, {"role": "assistant", "content": "par", "status": "generating"}]
        w = self.window([chat])
        w.current_chat["messages"][3]["status"] = "generating"; w.transcript.render(w.current_chat["messages"])    # (a saved one would have been marked interrupted on load)
        self.assertEqual([i for i, _ in w.transcript._footers], [0, 1], "nothing under the message being answered or under the reply being written")

    def test_the_comparison_pages_keep_the_plain_note(self):
        w = self.window(); view = w.compare_views[0]
        view.render([{"role": "assistant", "content": "answer", "status": "complete", "metrics": metrics(), "note": "42.7 tok/s \u00b7 612 tokens \u00b7 14.3s"}])
        self.assertEqual(view._footers, []); self.assertIn("42.7 tok/s \u00b7 612 tokens \u00b7 14.3s", view.toPlainText())

    def test_the_invisible_marker_never_reaches_the_clipboard(self):
        w = self.window([saved_chat()]); t = w.transcript
        self.assertIn(FOOTER_MARK, t.toPlainText()); t.selectAll()
        self.assertNotIn(FOOTER_MARK, t.createMimeDataFromSelection().text())

    def test_message_text_cannot_fake_a_footer(self):
        chat = saved_chat(exchanges=1); chat["messages"][1]["content"] = f"sneaky{FOOTER_MARK}text"
        w = self.window([chat])
        self.assertEqual([i for i, _ in w.transcript._footers], [0, 1]); self.assertEqual(w.transcript.toPlainText().count(FOOTER_MARK), 2)

    def test_buttons_are_disabled_while_a_reply_is_being_written_except_copy(self):
        w = self.window([saved_chat()])
        self.busy(w); self.settle()
        parts = self.parts(w, 1)
        self.assertTrue(parts["copy"][2])
        for name in ("edit", "branch", "delete"): self.assertFalse(parts[name][2], name); self.assertIn("available when", parts[name][1])
        before = copy.deepcopy(w.current_chat["messages"])
        for name in ("edit", "branch", "delete"): self.click(w, 1, name)
        self.assertFalse(w.edit_prompt.isVisible()); self.assertEqual(w.current_chat["messages"], before); self.assertEqual(len(w.chats), 1)
        w._message_action("delete", 1); w._message_action("branch", 1)          # and the window refuses even if asked another way
        self.assertEqual(w.current_chat["messages"], before); self.assertEqual(len(w.chats), 1)
        self.busy(w, False); self.settle()
        self.assertTrue(all(enabled for _, _, enabled in self.parts(w, 1).values()))

    def test_the_footer_follows_the_text_when_it_scrolls_and_wraps(self):
        w = self.window([saved_chat(exchanges=12)]); t = w.transcript
        bar = t.verticalScrollBar(); self.assertGreater(bar.maximum(), 0)
        bar.setValue(0); self.settle()
        first = {i: p["copy"][0].center().y() for i in (1, 3) for p in [self.parts(w, i)]}
        bar.setValue(60); self.settle()
        self.assertAlmostEqual(self.parts(w, 1)["copy"][0].center().y(), first[1] - 60, delta=1)
        visible = [i for i, _ in t._visible_footers()]; self.assertLess(len(visible), 12, "only what is on screen is laid out")
        w.resize(700, 860); self.settle(); self.assertTrue(self.parts(w, visible[0]))
        self.assertEqual(len(t._footers), 24, "one for every message, yours and the replies")


class CopyTests(FooterCase):
    def test_copy_puts_the_reply_text_on_the_clipboard_and_says_so(self):
        w = self.window([saved_chat()]); QGuiApplication.clipboard().setText("")
        self.click(w, 1, "copy")
        self.assertEqual(QGuiApplication.clipboard().text(), "**answer** 1", "the reply as the model wrote it, markdown and all")
        self.assertEqual(self.parts(w, 1)["copy"][1], "Copied"); self.assertEqual(self.parts(w, 3)["copy"][1], "Copy")
        w.transcript._forget_reply_copied(1)
        self.assertEqual(self.parts(w, 1)["copy"][1], "Copy")

    def test_copy_works_while_a_reply_is_being_written(self):
        w = self.window([saved_chat()]); self.busy(w); QGuiApplication.clipboard().setText("")
        self.click(w, 3, "copy"); self.assertEqual(QGuiApplication.clipboard().text(), "**answer** 2")


class EditTests(FooterCase):
    def test_edit_opens_the_reply_in_a_popup_and_save_replaces_it_everywhere(self):
        w = self.window([saved_chat()])
        self.click(w, 1, "edit")
        prompt = w.edit_prompt; self.assertTrue(prompt.isVisible()); self.assertEqual(prompt.input.toPlainText(), "**answer** 1")
        prompt.input.setPlainText("A better answer."); QTest.mouseClick(prompt.save_button, Qt.MouseButton.LeftButton); self.settle()
        self.assertFalse(prompt.isVisible())
        message = w.current_chat["messages"][1]
        self.assertEqual((message["content"], message["edited"]), ("A better answer.", True))
        self.assertEqual(ChatStore(self.state).load()[0][0]["messages"][1]["content"], "A better answer.")
        self.assertIn("A better answer.", w.transcript.toPlainText())
        self.assertEqual(self.parts(w, 1)["status"][1], "edited")
        self.assertEqual(message["metrics"]["generated_tokens"], 612, "the speed is still the original generation's")
        self.assertEqual(completed_context(w.current_chat["messages"])[1]["content"], "A better answer.", "later prompts use the edited text")

    def test_cancel_escape_and_an_unchanged_text_change_nothing(self):
        w = self.window([saved_chat()]); before = copy.deepcopy(w.current_chat["messages"])
        self.click(w, 1, "edit"); w.edit_prompt.input.setPlainText("typed but cancelled"); QTest.mouseClick(w.edit_prompt.cancel_button, Qt.MouseButton.LeftButton)
        self.click(w, 1, "edit"); w.edit_prompt.input.setPlainText("typed then escape"); QTest.keyClick(w.edit_prompt, Qt.Key.Key_Escape)
        self.click(w, 1, "edit"); QTest.mouseClick(w.edit_prompt.save_button, Qt.MouseButton.LeftButton)
        self.assertFalse(w.edit_prompt.isVisible()); self.assertEqual(w.current_chat["messages"], before)

    def test_a_reply_cannot_be_edited_down_to_nothing(self):
        w = self.window([saved_chat()]); self.click(w, 1, "edit")
        w.edit_prompt.input.setPlainText("   \n "); self.assertFalse(w.edit_prompt.save_button.isEnabled())
        QTest.keyClick(w.edit_prompt.input, Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
        self.assertTrue(w.edit_prompt.isVisible()); self.assertEqual(w.current_chat["messages"][1]["content"], "**answer** 1")

    def test_ctrl_enter_saves_and_plain_enter_adds_a_line(self):
        w = self.window([saved_chat()]); self.click(w, 1, "edit")
        w.edit_prompt.input.setPlainText("one"); w.edit_prompt.input.moveCursor(QTextCursor.MoveOperation.End)
        QTest.keyClick(w.edit_prompt.input, Qt.Key.Key_Return)
        self.assertTrue(w.edit_prompt.isVisible()); self.assertEqual(w.edit_prompt.input.toPlainText(), "one\n")
        w.edit_prompt.input.insertPlainText("two"); QTest.keyClick(w.edit_prompt.input, Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier); self.settle()
        self.assertFalse(w.edit_prompt.isVisible()); self.assertEqual(w.current_chat["messages"][1]["content"], "one\ntwo")

    def test_a_failed_history_write_leaves_the_reply_as_it_was(self):
        w = self.window([saved_chat()])
        self.click(w, 1, "edit"); w.edit_prompt.input.setPlainText("will not stick")
        with patch.object(w, "_save_chats", return_value=False): QTest.mouseClick(w.edit_prompt.save_button, Qt.MouseButton.LeftButton)
        message = w.current_chat["messages"][1]; self.assertEqual(message["content"], "**answer** 1"); self.assertNotIn("edited", message)

    def test_a_temporary_chat_can_be_edited_without_entering_history(self):
        w = self.window(); chat = saved_chat(exchanges=1); chat["temporary"] = True
        w.current_chat = chat; w._display_chat(); self.settle()
        self.click(w, 1, "edit"); w.edit_prompt.input.setPlainText("private edit"); QTest.mouseClick(w.edit_prompt.save_button, Qt.MouseButton.LeftButton)
        self.assertEqual(chat["messages"][1]["content"], "private edit"); self.assertEqual(ChatStore(self.state).load()[0], [])


class BranchTests(FooterCase):
    def test_branch_copies_the_chat_up_to_that_reply_into_a_new_chat_and_opens_it(self):
        original = saved_chat("Black holes", exchanges=3); w = self.window([original]); before = copy.deepcopy(original)
        self.click(w, 3, "branch")                                   # the second reply
        self.assertEqual([c["title"] for c in w.chats], ["Black holes (branch)", "Black holes"])
        branch = w.current_chat
        self.assertIs(branch, w.chats[0]); self.assertNotEqual(branch["id"], before["id"])
        self.assertEqual(branch["messages"], before["messages"][:4], "up to and including the reply that was branched")
        self.assertEqual(w.chat_list.currentRow(), 0); self.assertEqual(w.chat_title.text(), "Chat"); self.assertEqual(w.pages.currentIndex(), 0)
        self.assertEqual(self.saved_titles(), ["Black holes (branch)", "Black holes"])
        self.assertIn("answer 2", w.transcript.toPlainText()); self.assertNotIn("answer 3", w.transcript.toPlainText())
        self.assertEqual(w.chats[1]["messages"], before["messages"], "the original is untouched")

    def test_the_branch_is_a_real_copy_not_a_second_view_of_the_same_messages(self):
        w = self.window([saved_chat(exchanges=1)]); self.click(w, 1, "branch")
        w.current_chat["messages"][1]["content"] = "changed in the branch"
        self.assertEqual(w.chats[1]["messages"][1]["content"], "**answer** 1")
        self.assertEqual(w.current_chat["messages"][1]["metrics"], metrics())

    def test_the_branch_keeps_the_model_and_carries_on_from_there(self):
        w = self.window([saved_chat(exchanges=2)]); self.click(w, 1, "branch")
        self.assertEqual(w.current_chat["model"], "/unused-cpu-model.bin")
        w.engine.loaded_model = "/unused-cpu-model.bin"; w._active_model_changed()
        w.composer.setPlainText("a different follow-up"); QTest.mouseClick(w.send_button, Qt.MouseButton.LeftButton)
        context = self.mock_generate.call_args.args[1]
        self.assertEqual([m["content"] for m in context], ["question 1", "**answer** 1", "a different follow-up"])
        self.assertEqual(len(w.chats[1]["messages"]), 4, "the original has its own second exchange")

    def test_branching_again_numbers_the_titles_and_does_not_stack_suffixes(self):
        w = self.window([saved_chat("Black holes", exchanges=1)])
        self.click(w, 1, "branch"); self.assertEqual(w.current_chat["title"], "Black holes (branch)")
        self.click(w, 1, "branch"); self.assertEqual(w.current_chat["title"], "Black holes (branch 2)")
        w._select_chat(next(i for i, c in enumerate(w.chats) if c["title"] == "Black holes")); self.settle()
        self.click(w, 1, "branch"); self.assertEqual(w.current_chat["title"], "Black holes (branch 3)")
        self.assertEqual(len(w.chats), 4)

    def test_branching_a_temporary_chat_keeps_it_temporary(self):
        w = self.window([saved_chat("Saved one", exchanges=1)]); chat = saved_chat(exchanges=1); chat["temporary"] = True; chat["title"] = "Temporary chat"
        w.current_chat = chat; w._display_chat(); self.settle()
        self.click(w, 1, "branch")
        self.assertIsNot(w.current_chat, chat); self.assertTrue(w.current_chat["temporary"])
        self.assertEqual(w.current_chat["messages"], chat["messages"]); self.assertEqual(w.chat_title.text(), "Temporary Chat")
        self.assertEqual(self.saved_titles(), ["Saved one"], "nothing private reached the history file"); self.assertEqual(len(w.chats), 1)

    def test_a_failed_history_write_opens_no_branch(self):
        w = self.window([saved_chat(exchanges=1)]); original = w.current_chat
        with patch.object(w, "_save_chats", return_value=False): self.click(w, 1, "branch")
        self.assertIs(w.current_chat, original); self.assertEqual(len(w.chats), 1)

    def test_branching_leaves_what_you_typed_alone_in_the_other_chat_but_opens_the_branch_clean(self):
        w = self.window([saved_chat(exchanges=1)]); w.composer.setPlainText("half-written")
        self.click(w, 1, "branch"); self.assertEqual(w.composer.toPlainText(), "", "like opening any chat")


class DeleteTests(FooterCase):
    def test_the_first_click_only_arms_delete_and_the_second_removes_that_reply_and_nothing_else(self):
        w = self.window([saved_chat(exchanges=3)])
        before = copy.deepcopy(w.current_chat["messages"])
        self.click(w, 3, "delete")
        self.assertEqual(w.current_chat["messages"], before, "nothing yet")
        self.assertIn("Click again", self.parts(w, 3)["delete"][1])
        self.click(w, 3, "delete")
        self.assertEqual(w.current_chat["messages"], before[:3] + before[4:], "only the reply is gone: the question it answered stays")
        self.assertEqual(ChatStore(self.state).load()[0][0]["messages"], before[:3] + before[4:])
        self.assertEqual([i for i, _ in w.transcript._footers], [0, 1, 2, 3, 4]); self.assertNotIn("answer 2", w.transcript.toPlainText())
        self.assertIn("question 2", w.transcript.toPlainText())
        self.assertEqual(w.transcript._armed, -1)
    def test_a_reply_deleted_on_its_own_leaves_a_history_the_model_can_still_be_given(self):
        w = self.window([saved_chat(exchanges=3)])
        self.click(w, 1, "delete"); self.click(w, 1, "delete")
        self.assertEqual([m["content"] for m in completed_context(w.current_chat["messages"])],
                         ["question 1\n\nquestion 2", "**answer** 2", "question 3", "**answer** 3"], "an unanswered question is asked together with the next one")
    def test_armed_delete_disarms_by_itself(self):
        w = self.window([saved_chat()]); self.click(w, 1, "delete"); self.assertEqual(w.transcript._armed, 1)
        w.transcript._disarm(1); self.assertEqual(w.transcript._armed, -1); self.assertEqual(self.parts(w, 1)["delete"][1], "Delete this reply (the message it answers stays)")
        self.click(w, 1, "delete"); self.assertEqual(len(w.current_chat["messages"]), 4, "a click after it disarmed arms again instead of deleting")
    def test_arming_one_reply_does_not_delete_another(self):
        w = self.window([saved_chat()]); self.click(w, 1, "delete"); self.click(w, 3, "delete")
        self.assertEqual(len(w.current_chat["messages"]), 4); self.assertEqual(w.transcript._armed, 3)

    def test_deleting_the_last_message_deletes_the_chat_and_opens_the_next_one(self):
        w = self.window([saved_chat("Newest", exchanges=1), saved_chat("Older", exchanges=1)])
        self.assertEqual(w.current_chat["title"], "Newest")
        self.click(w, 1, "delete"); self.click(w, 1, "delete")
        self.assertEqual(len(w.chats), 2, "the question is still there, so the chat stays"); self.assertEqual(len(w.current_chat["messages"]), 1)
        self.click(w, 0, "delete"); self.click(w, 0, "delete")
        self.assertEqual([c["title"] for c in w.chats], ["Older"]); self.assertEqual(w.current_chat["title"], "Older")
        self.assertEqual(self.saved_titles(), ["Older"])
        for index in (1, 0): self.click(w, index, "delete"); self.click(w, index, "delete")
        self.assertEqual(w.chats, []); self.assertEqual(w.chat_title.text(), "New Chat"); self.assertEqual(ChatStore(self.state).load()[0], [])
    def test_deleting_every_message_of_a_temporary_chat_leaves_an_empty_temporary_chat(self):
        w = self.window(); chat = saved_chat(exchanges=1); chat["temporary"] = True
        w.current_chat = chat; w._display_chat(); self.settle()
        for index in (1, 0): self.click(w, index, "delete"); self.click(w, index, "delete")
        self.assertIs(w.current_chat, chat); self.assertEqual(chat["messages"], [])
        self.assertTrue(w.temporary_notice.isVisibleTo(w)); self.assertFalse(w.chat_menu_button.isVisibleTo(w))
    def test_a_failed_history_write_keeps_the_messages(self):
        w = self.window([saved_chat()]); before = copy.deepcopy(w.current_chat["messages"])
        self.click(w, 1, "delete")
        with patch.object(w, "_save_chats", return_value=False): self.click(w, 1, "delete")
        self.assertEqual(w.current_chat["messages"], before)

    def test_deleting_keeps_a_draft_you_were_typing(self):
        w = self.window([saved_chat()]); w.composer.setPlainText("draft")
        self.click(w, 1, "delete"); self.click(w, 1, "delete"); self.assertEqual(w.composer.toPlainText(), "draft")


class RegenerateTests(FooterCase):
    """Regenerate (on the newest reply) and Generate response (under a message of yours that nothing has answered)."""

    def loaded(self, chats):
        w = self.window(chats); w.engine.loaded_model = "/unused-cpu-model.bin"; w._active_model_changed(); self.settle()
        return w

    def test_only_the_newest_reply_gets_regenerate(self):
        w = self.window([saved_chat()])
        self.assertNotIn("regenerate", self.parts(w, 1)); self.assertIn("regenerate", self.parts(w, 3))
        self.assertNotIn("regenerate", self.parts(w, 0), "it belongs to replies, not to your messages")
        names = list(self.parts(w, 3)); self.assertEqual(names[:4], ["copy", "speaker", "regenerate", "edit"])

    def test_regenerate_replaces_the_reply_and_leaves_the_rest_of_the_chat(self):
        w = self.loaded([saved_chat()]); w.composer.setPlainText("a draft I have not sent")
        self.click(w, 3, "regenerate")
        messages = w.current_chat["messages"]
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user", "assistant"])
        self.assertEqual(messages[2]["content"], "question 2"); self.assertEqual(messages[3]["status"], "generating")
        self.assertEqual(messages[3]["content"], "", "the old answer is gone")
        self.mock_generate.assert_called_once()
        model, prompt, settings = self.mock_generate.call_args.args
        self.assertEqual(model, "/unused-cpu-model.bin"); self.assertIn("question 2", prompt[-1]["content"])
        self.assertNotIn("answer 2", str(prompt)); self.assertIn("answer** 1", str(prompt), "the earlier exchange is still the context")
        self.assertEqual(w.composer.toPlainText(), "a draft I have not sent", "the message box is left alone")

    def test_a_branch_ends_on_your_message_and_offers_generate_response(self):
        w = self.loaded([saved_chat()])
        w._message_action("branch", 2); self.settle()
        self.assertEqual(len(w.current_chat["messages"]), 3); self.assertEqual(w.current_chat["messages"][-1]["role"], "user")
        parts = self.parts(w, 2)
        self.assertIn("respond", parts); self.assertTrue(parts["respond"][2]); self.assertEqual(parts["respond"][1], "Generate a response to this message")
        self.assertNotIn("respond", self.parts(w, 0), "only the message nothing has answered")
        self.click(w, 2, "respond")
        messages = w.current_chat["messages"]
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user", "assistant"]); self.assertEqual(messages[-1]["status"], "generating")
        self.assertIn("question 2", self.mock_generate.call_args.args[1][-1]["content"])

    def test_the_button_is_clear_of_the_other_buttons(self):
        w = self.window([saved_chat(exchanges=1)]); w._message_action("delete", 1); self.settle()
        parts = self.parts(w, 0); pill = parts["respond"][0]
        self.assertLess(pill.right(), parts["copy"][0].left()); self.assertGreater(pill.width(), 100)
        self.assertLessEqual(parts["delete"][0].right(), w.transcript.viewport().width())

    def test_deleting_a_reply_brings_generate_response_back(self):
        w = self.window([saved_chat(exchanges=1)]); self.assertNotIn("respond", self.parts(w, 0))
        self.click(w, 1, "delete"); self.click(w, 1, "delete")
        self.assertEqual(len(w.current_chat["messages"]), 1); self.assertIn("respond", self.parts(w, 0))

    def test_neither_waits_for_nor_interrupts_a_running_reply(self):
        w = self.loaded([saved_chat()]); self.busy(w); self.settle()
        self.assertFalse(self.parts(w, 3).get("regenerate", (0, 0, False))[2])
        before = copy.deepcopy(w.current_chat["messages"]); w._message_action("regenerate", 3)
        self.assertEqual(w.current_chat["messages"], before); self.mock_generate.assert_not_called()
        self.busy(w, False); self.settle()
        self.assertTrue(self.parts(w, 3)["regenerate"][2])

    def test_another_chat_is_blocked_while_the_engine_is_busy_even_though_its_edit_buttons_are_free(self):
        w = self.loaded([saved_chat("A", 1), saved_chat("B", 1)])
        chat = w.current_chat; chat["messages"].pop(); w.transcript.render(chat["messages"]); self.settle()     # this one now ends on your message
        self.assertTrue(self.parts(w, 0)["respond"][2])
        w.operation = "chat"; w.reply_chat = next(c for c in w.chats if c is not chat); w._set_busy(True); self.settle()
        self.assertNotEqual(w.transcript._generation_blocked, "")
        self.assertFalse(self.parts(w, 0)["respond"][2]); self.assertIn("finished", self.parts(w, 0)["respond"][1])
        w._message_action("respond", 0); self.mock_generate.assert_not_called()
        self.busy(w, False)

    def test_without_a_model_it_says_so_and_changes_nothing(self):
        w = self.window([saved_chat()]); before = copy.deepcopy(w.current_chat["messages"])
        w._message_action("regenerate", 3)
        self.assertEqual(w.current_chat["messages"], before, "the reply is not thrown away when nothing can write another")
        self.assertIn("No model", w.statusBar().currentMessage()); self.mock_generate.assert_not_called()

    def test_an_older_message_cannot_be_regenerated_by_a_stale_click(self):
        w = self.loaded([saved_chat()]); before = copy.deepcopy(w.current_chat["messages"])
        w._message_action("regenerate", 1); w._message_action("respond", 0)
        self.assertEqual(w.current_chat["messages"], before); self.mock_generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()


class YourMessageTests(FooterCase):
    """Your own messages sit in a bubble and have the same four buttons as a reply."""

    def test_your_message_has_copy_edit_branch_and_delete_under_its_bubble_lined_up_on_the_right(self):
        w = self.window([saved_chat(exchanges=1)]); t = w.transcript
        parts = self.parts(w, 0)
        self.assertEqual(list(parts), ["copy", "speaker", "edit", "branch", "delete"])
        self.assertTrue(all(enabled for _, _, enabled in parts.values()))
        bubble = next(iter(t._bubble_rects())); reply = self.parts(w, 1)
        self.assertGreater(parts["copy"][0].top(), bubble.bottom() - 4, "below the bubble")
        self.assertAlmostEqual(parts["delete"][0].right(), bubble.right(), delta=10, msg="against the bubble's right edge")
        self.assertGreater(parts["copy"][0].left(), reply["copy"][0].left() + 200, "not where a reply's buttons are")

    def test_a_message_is_drawn_in_a_bubble_that_hugs_short_text_and_is_capped_when_long(self):
        short = saved_chat(exchanges=1); long_chat = saved_chat(exchanges=1); long_chat["messages"][0]["content"] = "word " * 200
        w = self.window([short]); t = w.transcript
        small = next(iter(t._bubble_rects())); room = t.viewport().width() - 56
        self.assertLess(small.width(), room * 0.5); self.assertAlmostEqual(small.right(), t.viewport().width() - 28, delta=2, msg="flush right")
        w = self.window([long_chat]); big = next(iter(w.transcript._bubble_rects())); room = w.transcript.viewport().width() - 56
        self.assertLessEqual(big.width(), room * 0.8 + 2); self.assertGreater(big.width(), room * 0.6)

    def test_the_bubble_follows_the_width_of_the_window(self):
        w = self.window([saved_chat(exchanges=1)]); t = w.transcript
        wide = next(iter(t._bubble_rects())).right()
        w.resize(900, 860); QTest.qWait(150); self.app.processEvents()
        self.assertEqual(t._bubble_width, t.viewport().width())
        self.assertAlmostEqual(next(iter(t._bubble_rects())).right(), t.viewport().width() - 28, delta=2); self.assertLess(t.viewport().width() - 28, wide)

    def test_the_replies_are_not_in_bubbles_and_the_marker_stays_off_the_clipboard(self):
        w = self.window([saved_chat(exchanges=2)]); t = w.transcript
        self.assertEqual(len(list(t._bubble_rects())), 2, "one for each of your messages")
        t.selectAll(); self.assertNotIn("\u2064", t.createMimeDataFromSelection().text())
        self.assertNotIn("YOU", t.toPlainText(), "the bubble replaces the role label")
        chat = saved_chat(exchanges=1); chat["messages"][0]["content"] = "sneaky\u2064text"
        w = self.window([chat]); self.assertEqual(w.transcript.toPlainText().count("\u2064"), 1)

    def test_a_message_has_no_buttons_while_its_reply_is_being_written(self):
        w = self.window([saved_chat(exchanges=1)])
        msgs = w.current_chat["messages"] + [{"role": "user", "content": "more"}, {"role": "assistant", "content": "par", "status": "generating"}]
        w.transcript.render(msgs); self.settle()
        self.assertEqual([i for i, _ in w.transcript._footers], [0, 1])

    def test_edit_changes_your_message_and_marks_it_edited_without_touching_the_reply(self):
        w = self.window([saved_chat(exchanges=1)]); reply = copy.deepcopy(w.current_chat["messages"][1])
        self.click(w, 0, "edit"); self.assertTrue(w.edit_prompt.isVisible()); self.assertEqual(w.edit_prompt.title.text(), "Edit message")
        w.edit_prompt.input.setPlainText("a better question"); w.edit_prompt.save_button.click(); self.settle()
        message = w.current_chat["messages"][0]
        self.assertEqual((message["content"], message.get("edited")), ("a better question", True))
        self.assertEqual(w.current_chat["messages"][1], reply)
        self.assertIn("edited", self.parts(w, 0)["status"][1]); self.assertEqual(ChatStore(self.state).load()[0][0]["messages"][0]["content"], "a better question")

    def test_branch_at_your_message_stops_at_that_message_and_leaves_its_reply_behind(self):
        w = self.window([saved_chat(exchanges=3)]); original = copy.deepcopy(w.current_chat["messages"])
        self.click(w, 2, "branch")
        self.assertEqual(w.current_chat["messages"], original[:3], "up to and including the message that was branched, not the reply it got"); self.assertEqual(len(w.chats), 2)
        self.assertTrue(w.current_chat["title"].endswith("(branch)"))
        self.assertNotIn("answer 2", w.transcript.toPlainText()); self.assertIn("question 2", w.transcript.toPlainText())
        self.assertEqual([m["role"] for m in completed_context(w.current_chat["messages"])], ["user", "assistant", "user"])
    def test_delete_at_your_message_removes_only_it_after_a_second_click(self):
        w = self.window([saved_chat(exchanges=3)]); before = copy.deepcopy(w.current_chat["messages"])
        self.click(w, 2, "delete"); self.assertEqual(w.current_chat["messages"], before, "the first click only arms it")
        self.assertIn("Click again", self.parts(w, 2)["delete"][1]); self.assertNotIn("reply", self.parts(w, 2)["delete"][1])
        self.click(w, 2, "delete")
        self.assertEqual(w.current_chat["messages"], before[:2] + before[3:], "its reply stays"); self.assertEqual(ChatStore(self.state).load()[0][0]["messages"], before[:2] + before[3:])
        self.assertIn("answer 2", w.transcript.toPlainText()); self.assertNotIn("question 2", w.transcript.toPlainText())
    def test_deleting_both_messages_of_the_only_exchange_deletes_the_chat(self):
        w = self.window([saved_chat(exchanges=1)])
        self.click(w, 0, "delete"); self.click(w, 0, "delete")
        self.assertEqual(len(w.chats), 1, "the reply is still there")
        self.click(w, 0, "delete"); self.click(w, 0, "delete")
        self.assertEqual(w.chats, [])
    def test_only_copy_works_on_your_message_while_a_reply_is_being_written(self):
        w = self.window([saved_chat()]); self.busy(w); self.settle()
        parts = self.parts(w, 0)
        self.assertTrue(parts["copy"][2])
        for name in ("edit", "branch", "delete"): self.assertFalse(parts[name][2], name)
        w._message_action("delete", 0); self.assertEqual(len(w.current_chat["messages"]), 4)

    def test_copy_puts_your_message_on_the_clipboard(self):
        w = self.window([saved_chat(exchanges=1)]); QGuiApplication.clipboard().clear()
        self.click(w, 0, "copy"); self.assertEqual(QGuiApplication.clipboard().text(), "question 1")
