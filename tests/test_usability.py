"""Offline interaction checks for the chat, training and comparison workflows."""
import unittest
from threading import Event
from unittest.mock import patch

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel
from gui import media, storage
from gui.comparisons import difference_markup, read_experiment
from gui.training_review import inspect_dataset, inspect_config, training_bytes
import test_gui_navigation as navigation


class UsabilityTests(unittest.TestCase):
    setUpClass = classmethod(navigation.ChatNavigationTests.setUpClass.__func__)
    setUp = navigation.ChatNavigationTests.setUp
    tearDown = navigation.ChatNavigationTests.tearDown
    load_mock = navigation.ChatNavigationTests.load_mock
    reply = navigation.ChatNavigationTests.reply

    def test_versions_survive_failure_and_only_selection_enters_prompt(self):
        w = self.window
        self.reply("start", "first answer")
        w._generate_reply(1)
        w._failed("Failed to load")
        w._message_action("previous_version", 1)
        m = w.current_chat["messages"][1]
        self.assertEqual(m["content"], "first answer")
        self.assertEqual(m["alternatives"][0]["status"], "failed")
        w._generate_reply(1)
        w._delta("third answer")
        w._finished({"reason": "end"})
        w._message_action("previous_version", 1)
        w._message_action("previous_version", 1)
        saved = w.chat_store.read_chat(w.current_chat["id"], w.chat_store.paths[w.current_chat["id"]])
        self.assertEqual(saved["messages"][1]["content"], "first answer")
        self.assertEqual(len(saved["messages"][1]["alternatives"]), 2)
        self.assertEqual(storage.completed_context(saved["messages"])[1]["content"], "first answer")
        self.assertIn("previous_version", [p[0] for _, parts in w.transcript._visible_footers() for p in parts])
        self.assertIn("old.wav", media.message_files({"alternatives": [{"audio": {"file": "old.wav"}}]}))

    def test_version_media_is_retained_until_deletion(self):
        w = self.window
        self.reply("listen")
        m = w.current_chat["messages"]
        first = media.store(w.chat_dir, b"first", "wav")
        m[1]["audio"] = dict(file=first, seconds=1)
        w._generate_reply(1)
        second = media.store(w.chat_dir, b"second", "wav")
        m[1]["audio"] = dict(file=second, seconds=1)
        w._delta("another reply")
        w._finished({"reason": "end"})
        w._collect_media()
        self.assertTrue(media.path_of(w.chat_dir, first))
        self.assertTrue(media.path_of(w.chat_dir, second))
        w._message_action("previous_version", 1)
        self.assertEqual(m[1]["audio"]["file"], first)
        w._message_action("delete", 1)
        self.assertIsNone(media.path_of(w.chat_dir, first))
        self.assertIsNone(media.path_of(w.chat_dir, second))

    def test_find_long_chat_and_shortcuts(self):
        w = self.window
        self.reply("unique seed", "sample")
        messages = w.current_chat["messages"]
        messages.extend([{"role": "user", "content": f"extra {n}"} for n in range(180)])
        messages.append({"role": "assistant", "content": "second seed", "status": "complete"})
        w.transcript.render(messages)
        self.app.processEvents()
        QTest.keyClick(w.composer, Qt.Key.Key_F, Qt.KeyboardModifier.ControlModifier)
        self.assertTrue(w.find_bar.isVisible())
        w.find_bar.query.setText("seed")
        w.find_bar.search()
        self.assertEqual(w.find_bar.count.text(), "1/2")
        self.assertTrue(w.transcript.extraSelections())
        w.find_bar.move_match(-1)
        self.assertEqual(w.find_bar.count.text(), "2/2")
        QTest.keyClick(w.find_bar.query, Qt.Key.Key_Escape)
        self.assertFalse(w.find_bar.isVisible())
        w._find_saved()
        self.assertTrue(w.chat_search.hasFocus())

    def test_floating_copy_and_jump(self):
        w = self.window
        code = "\n".join(f'print("x & y {i}")' for i in range(170))
        self.reply("python", "```python\n" + code + "\n```")
        self.app.processEvents()
        view = w.transcript
        bar = view.verticalScrollBar()
        bar.setValue(bar.maximum() // 2)
        self.assertTrue(view.latest.isVisible())
        self.assertTrue(view.floating_copy.isVisible())
        self.assertLessEqual(view.floating_copy.y(), 12)
        view.floating_copy.click()
        self.assertEqual(QApplication.clipboard().text().strip(), code)
        view.latest.click()
        self.assertEqual(bar.value(), bar.maximum())
        self.assertFalse(view.latest.isVisible())
        bar.setValue(0)
        self.assertFalse(view.floating_copy.isVisible())

    def test_jump_cancels_old_page_and_follows_stream(self):
        self.reply("seed")
        view = self.window.transcript
        messages = view.messages()
        messages.extend({"role": "assistant" if i % 2 else "user", "content": f"message {i} " * 20}
                        for i in range(210))
        messages[-1]["status"] = "generating"
        view.render(messages)
        view.jump_to(1)
        self.assertIsNotNone(view._end)
        bar = view.verticalScrollBar()
        bar.setValue(0)
        center = view.latest.mapTo(view, view.latest.rect().center())
        self.assertIs(view.childAt(center), view.latest)
        QTest.mouseClick(view.latest, Qt.MouseButton.LeftButton)
        QTest.qWait(100)
        self.assertIsNone(view._end)
        self.assertTrue(view._stick)
        self.assertEqual(bar.value(), bar.maximum())
        self.assertIn("message 209", view.toPlainText())
        messages[-1]["content"] += "next token " * 400
        with patch.object(view, "_replace_reply", wraps=view._replace_reply) as incremental:
            view.render(messages, streaming=True)
            incremental.assert_called_once()
        QTest.qWait(80)
        self.assertEqual(bar.value(), bar.maximum())
        self.assertFalse(view.latest.isVisible())
        bar.setValue(bar.maximum() // 2)
        QTest.mouseClick(view.latest, Qt.MouseButton.LeftButton)
        self.assertEqual(bar.value(), bar.maximum())

    def queue_click(self, action, n=0):
        self.app.processEvents()
        v = self.window.transcript
        key = list(v.queued_messages)[n]
        rect = next(rect for i, parts in v._visible_footers() if i == key
                    for name, rect, _, enabled in parts if action == name and enabled)
        QTest.mouseClick(v.viewport(), Qt.MouseButton.LeftButton, pos=rect.center().toPoint())

    def test_queue_success_edit_stop_and_failure(self):
        w = self.window
        self.load_mock()
        w.composer.setPlainText("first")
        w._send_chat()
        for text in ("second", "third", "remove"):
            w.composer.setPlainText(text)
            w.queue_button.click()
            self.assertFalse(w.composer.toPlainText())
        self.assertEqual(len(w.current_chat["messages"]), 2)
        self.assertEqual(len(w.transcript.queued_messages), 3)
        self.queue_click("queue_cancel", 2)
        w._delta("answer")
        w.transcript.render(w.current_chat["messages"], streaming=True)
        self.queue_click("queue_edit")
        self.assertTrue(w.queue_editor.isVisible())
        w.queue_editor.input.setPlainText("edited second")
        w.queue_editor.save_button.click()
        w.composer.setPlainText("independent draft")
        w.pending_files = [{"loading": True}]
        w._finished({"reason": "end"})
        self.app.processEvents()
        self.assertEqual(self.mock_generate.call_count, 2)
        self.assertEqual(w.current_chat["messages"][-2], {"role": "user", "content": "edited second"})
        self.assertEqual(w.composer.toPlainText(), "independent draft")
        self.assertTrue(w.pending_files)
        w.pending_files.clear()
        self.assertEqual(len(w.transcript.queued_messages), 1)
        w._finished({"reason": "cancelled"})
        self.app.processEvents()
        self.assertEqual(self.mock_generate.call_count, 2)
        self.queue_click("queue_resume")
        self.assertEqual(w.current_chat["messages"][-2]["content"], "third")
        w.composer.setPlainText("fourth")
        w.queue_button.click()
        w._failed("Offline")
        self.app.processEvents()
        self.assertEqual(self.mock_generate.call_count, 3)
        self.assertIn("Queue paused", w.transcript.toPlainText())
        self.queue_click("queue_cancel")
        self.assertFalse(w.transcript.queued_messages)

    def test_queue_sends_in_order_and_pauses_on_scope_change(self):
        w = self.window
        self.load_mock()
        w.composer.setPlainText("first")
        w._send_chat()
        for text in ("two", "three", "four"):
            w.composer.setPlainText(text)
            w.queue_button.click()
        w._engine_context[w.active_model] = 1024
        w._token_progress(12)
        w.context_label.clicked.emit()
        self.assertIn("Next queued message", [label.text() for label in w.context_popup.findChildren(QLabel)])
        self.assertGreater(w.context_popup.meter.value(), 0)
        self.assertIn(f"{w._current_context_usage()[0]} tokens", w.context_popup.last.text())
        w.context_popup.dismiss()
        for expected in ("two", "three"):
            w._delta("ok")
            w._finished({"reason": "end"})
            self.app.processEvents()
            self.assertEqual(w.current_chat["messages"][-2]["content"], expected)
        with patch.object(w.agent_tools, "approval_mode", return_value="changed"):
            w._finished({"reason": "end"})
            self.app.processEvents()
        self.assertEqual(self.mock_generate.call_count, 3)
        self.assertIn("Queue paused", w.transcript.toPlainText())
        self.assertIn("four", w.transcript.toPlainText())

    def test_finish_during_queue_edit_pauses_and_preserves_scheduled_rows(self):
        w = self.window
        self.load_mock()
        w.composer.setPlainText("first")
        w._send_chat()
        w.transcript.task_messages = {-2: dict(role="user", content="scheduled", note="Tomorrow")}
        w.composer.setPlainText("pending")
        w.queue_button.click()
        self.queue_click("queue_edit")
        w._finished({"reason": "end"})
        self.app.processEvents()
        self.assertEqual(self.mock_generate.call_count, 1)
        w.queue_editor.input.setPlainText("revised")
        w.queue_editor.save_button.click()
        self.assertIn("revised", w.transcript.toPlainText())
        self.assertIn("scheduled", w.transcript.toPlainText())
        self.assertIn("Queue paused", w.transcript.toPlainText())

    def test_context_settings_tools_and_send_key(self):
        w = self.window
        self.reply("test")
        w.context_label.clicked.emit()
        self.assertTrue(w.context_popup.isVisible())
        self.assertIs(w.context_popup.window(), w)
        self.assertIn("Draft", [label.text() for label in w.context_popup.findChildren(QLabel)])
        QTest.keyClick(w.context_popup.close_button, Qt.Key.Key_Escape)
        self.assertFalse(w.context_popup.isVisible())
        w._show_page(10)
        w._find_here()
        w.tools_page.search.setText("timeout")
        self.assertTrue(w.tools_page.timeout.isVisible())
        self.assertTrue(w.tools_page.shown["read_file"].isHidden())
        w.tools_page.search.setText("read files")
        self.assertTrue(w.tools_page.shown["read_file"].isVisible())
        w._show_page(5)
        w.settings_page.search.setText("bishop")
        self.assertFalse(w.settings_page.theme_grid.isVisible())
        self.assertTrue(w.settings_page.about_card.bishop_button.isVisible())
        self.assertFalse(hasattr(w.settings_page, "ctrl_enter"))
        w._show_page(0)
        w.composer.setPlainText("second")
        QTest.keyClick(w.composer, Qt.Key.Key_End)
        QTest.keyClick(w.composer, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
        self.assertEqual(w.composer.toPlainText(), "second\n")
        self.assertEqual(self.mock_generate.call_count, 1)
        QTest.keyClicks(w.composer, "line")
        QTest.keyClick(w.composer, Qt.Key.Key_Return)
        self.assertEqual(self.mock_generate.call_count, 2)
        self.assertEqual(w.current_chat["messages"][-2]["content"], "second\nline")
        w._finished({"reason": "end"})

    def test_picker_favorites_and_loading(self):
        w = self.window
        w.models = [{"path": "/a.bin", "parameters": 5000, "context_length": 512},
                    {"path": "/b.bin", "parameters": 1000, "context_length": 256}]
        w._open_model_picker()
        picker = w.model_picker
        picker.list.setCurrentRow(1)
        picker.favorite.click()
        picker.filter.setCurrentText("Favorites")
        self.assertEqual(picker.visible_paths(), ["/b.bin"])
        picker.dismiss()
        with patch.object(w.engine, "load"):
            w._load_model("/b.bin")
            self.assertTrue(w.load_timer.isActive())
            w._model_loaded({"model": "/b.bin"})
            self.assertFalse(w.load_timer.isActive())
            self.assertEqual(picker.recent, ["/b.bin"])

    def test_comparison_history_rerun_and_chat(self):
        w = self.window
        w.models = [{"path": "/a.bin", "parameters": 5000, "context_length": 512},
                    {"path": "/b.bin", "parameters": 1000, "context_length": 256}]
        w._show_page(1)
        w.compare_b.setCurrentIndex(2)
        w._swap_models()
        w.compare_prompt.setPlainText("hi")
        w._start_compare()
        for answer in ("A", "B"):
            w._delta(answer)
            w._finished({"reason": "end", "first_token_seconds": .05, "generated_tokens": 1})
            self.app.processEvents()
        w._prefer(1)
        path = next((w.chat_dir / "comparisons").glob("*.json"))
        record = read_experiment(path)
        self.assertEqual(record["preferred"], "B")
        w._open_comparison(record)
        self.assertIn("first token", w.result_labels[0][1].text())
        self.assertIn("<s>", difference_markup("apple", "pear"))
        w._repeat_comparison()
        self.assertEqual(self.mock_generate.call_count, 3)
        w._failed("test")
        w._open_comparison(record)
        with patch.object(w, "_load_model") as load:
            w._continue_comparison(1)
            load.assert_called_once_with("/a.bin")
        self.assertEqual(w.current_chat["messages"][1]["content"], "B")

    def test_training_chart_and_preview(self):
        w = self.window
        w._show_page(2)
        chart = w.chart
        chart.add({"step": 10, "train_loss": 2})
        chart.add({"step": 20, "train_loss": 1.5, "valid_loss": 1.8})
        chart.checkpoint(10)
        chart._zoom = (8, 15)
        chart.grab()
        QTest.mouseDClick(chart, Qt.MouseButton.LeftButton)
        self.assertEqual(chart._bounds(), (0, 20))
        path = self.state / "train.txt"
        path.write_text("<user>" + "x" * (262144-9) + "<assistant>hello<eot>")
        counts, issues, _ = inspect_dataset(path, Event())
        self.assertEqual((counts["<assistant>"], issues), (1, 0))
        path.write_text("<user>only")
        self.assertTrue(inspect_config({"train_data": str(path)}, Event())[0])
        config = dict(layers=1, embedding_dim=16, attention_heads=2, feed_forward_dim=32,
                      batch_size=1, context_length=32, vocab_size=259)
        self.assertGreater(training_bytes(dict(config, batch_size=2)), training_bytes(config))


    def test_search_excerpts_open_the_matching_turn(self):
        w = self.window
        self.reply("hello", "unique word here")
        w._new_chat()
        w.chat_search.setText("unique")
        w.chat_list.setCurrentRow(0)
        self.assertIn("unique", w.search_index.excerpts[w.current_chat["id"]][1])
        self.assertEqual(w.find_bar.count.text(), "1/1")
        self.assertTrue(w.transcript.extraSelections())

    def test_queue_never_migrates_to_another_chat(self):
        w = self.window
        self.reply("earlier")
        w._new_chat()
        w.composer.setPlainText("question")
        w._send_chat()
        w.composer.setPlainText("follow-up")
        w.queue_button.click()
        w._select_chat(1)
        self.assertTrue(w.view_reply.isVisible())
        self.assertFalse(w.transcript.queued_messages)
        w.view_reply.click()
        self.assertIn("follow-up", w.transcript.toPlainText())
        self.assertIn("Queue paused", w.transcript.toPlainText())
        self.assertFalse(w.composer.toPlainText())
        w._finished({"reason": "end"})
        self.app.processEvents()
        self.assertEqual(self.mock_generate.call_count, 2)

    def test_batch_keeps_sampling_and_saves_pairs_separately(self):
        w = self.window
        w.models = [{"path": name, "parameters": 5000, "context_length": 512}
                    for name in ("/a.bin", "/b.bin", "/c.bin")]
        w._show_page(1)
        w._batch = [("/a.bin", "/b.bin", "one"), ("/a.bin", "/c.bin", "two")]
        w._batch_total = 2
        w._batch_settings = w.sampling()
        w._advance_batch()
        for n in range(4):
            w._delta(f"reply {n}")
            w._finished({"reason": "end"})
            self.app.processEvents()
        self.assertFalse(w._busy)
        self.assertEqual(self.mock_generate.call_count, 4)
        rows = [read_experiment(path) for path in (w.chat_dir / "comparisons").glob("*.json")]
        self.assertCountEqual([r["prompt"] for r in rows], ["one", "two"])
        self.assertTrue(all(r["settings"] == w._batch_settings for r in rows))

    def test_training_preflight_blocks_unsupervised_data(self):
        import json
        w = self.window
        w._show_page(2)
        data = self.state / "data.txt"
        config = dict(vocab_size=259, context_length=32, embedding_dim=16, layers=1,
                      attention_heads=2, feed_forward_dim=64, batch_size=1, training_steps=20,
                      eval_interval=5, checkpoint_interval=0, learning_rate=.001, gradient_clip=1,
                      seed=4, train_data=str(data), output_model=str(self.state / "new.bin"))
        data.write_text("<user>hi")
        w.config_editor.setPlainText(json.dumps(config))
        with patch.object(w, "_launch_checked_training") as launch:
            w._start_training()
            QTest.qWait(50)
            launch.assert_not_called()
            self.assertIn("assistant", w.train_message.text())
            data.write_text("<user>hi<assistant>hello<eot>")
            w._start_training()
            QTest.qWait(50)
            launch.assert_called_once_with(config)
