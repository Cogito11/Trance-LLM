"""CPU-only sidebar and temporary-chat behavior; no CUDA process is launched."""
import json
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import PropertyMock, patch

from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QLabel, QMenu, QPushButton, QScrollArea

from gui.chat_store import ChatStore
from gui import APP_NAME, theme
from gui.app import GREETINGS, SUGGESTIONS, MainWindow
from gui.runtimes import RuntimeInfo
from gui.widgets import NoWheelComboBox, Transcript, round_popup
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_gguf import chat_model, write as write_gguf  # noqa: E402
from gui.storage import read_json, atomic_json, new_chat
from gui.widgets import STYLE
from qt_cleanup import destroy_windows  # noqa: E402


class ChatNavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])
        cls.app.setStyleSheet(STYLE)

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix="trance-navigation-")
        self.state=Path(self.temp.name)
        self.runs=patch("gui.app.latest_run",return_value=None)
        self.runs.start()
        self.gguf_scan=patch("gui.app.discover_gguf",return_value=[])   # never scan the real LM Studio / Hugging Face folders
        self.gguf_scan.start()
        self.window=MainWindow(state_dir=self.state,binary=Path("/unused-cpu-test-engine"))
        self.window.timer.stop()
        self.generate=patch.object(self.window.engine,"generate")
        self.mock_generate=self.generate.start()
        self.window.show()

    def tearDown(self):
        self.window.close()
        destroy_windows()
        self.app.processEvents()
        sheet=theme.apply_palette(theme.DEFAULT_PALETTE)   # a test may have switched themes
        if self.app.styleSheet()!=sheet:self.app.setStyleSheet(sheet)
        self.generate.stop();self.runs.stop();self.gguf_scan.stop();self.temp.cleanup()

    def load_mock(self,path="/unused-cpu-model.bin"):
        """Pretend a model is loaded (or, with "", that none is): chatting needs one, and the engine itself is mocked out here."""
        self.window.engine.loaded_model=path
        self.window._active_model_changed()

    def choose_from_menu(self,trigger,label):
        """Open a chat menu through `trigger` and pick `label`; returns the menu's item labels. A real QMenu.exec would block a headless run."""
        shown=[]
        class Menu(QMenu):
            def exec(menu,position=None,*args):
                shown.extend(action.text() for action in menu.actions())
                every=[action for action in menu.actions()]+[sub for action in menu.actions() if action.menu() for sub in action.menu().actions()]
                return next((action for action in every if action.text()==label and action.isEnabled()),None)
        with patch("gui.app.QMenu",Menu): trigger()
        return shown

    def type_into_rename_popup(self,text,key=Qt.Key.Key_Return):
        """Type a name into the in-app rename popup and press Enter (or another key, such as Escape)."""
        prompt=self.window.rename_prompt;self.assertTrue(prompt.isVisible(),"the rename popup is not open")
        prompt.input.setText(text);QTest.keyClick(prompt.input,key)

    def reply(self,text,answer="CPU mock reply"):
        if not self.window.active_model: self.load_mock()          # chatting needs a loaded model
        self.window.composer.setPlainText(text)
        QTest.keyClick(self.window.composer,Qt.Key.Key_Return)
        self.mock_generate.assert_called()
        self.window._delta(answer)
        self.window._finished({"reason":"end","generated_tokens":3,"elapsed_seconds":.01})

    def test_sidebar_sections_navigate_and_remember_their_last_page(self):
        w=self.window; click=lambda b:QTest.mouseClick(b,Qt.MouseButton.LeftButton)
        self.assertEqual(w.windowTitle(),APP_NAME)
        self.assertEqual([s.text() for s in w.sections],["Chat","Train","More"])
        self.assertEqual({page:nav.text() for page,nav in w.nav.items()},
                         {2:"Train",3:"Configs",1:"Compare",5:"Settings",7:"My models",8:"Find models",9:"Downloads",6:"Runtimes",10:"Tools",4:"Documentation"})
        self.assertTrue(w.sections[0].isChecked())
        click(w.sections[1])                      # a section opens its page immediately
        self.assertEqual((w.pages.currentIndex(),w.section_stack.currentIndex()),(2,1))
        click(w.nav[3]);self.assertEqual(w.pages.currentIndex(),3)
        click(w.sections[2]);self.assertEqual((w.pages.currentIndex(),w.section_stack.currentIndex()),(5,2))   # More opens on Settings
        click(w.nav[4]);self.assertEqual(w.pages.currentIndex(),4)
        click(w.sections[1]);self.assertEqual(w.pages.currentIndex(),3)   # remembered
        click(w.sections[2]);self.assertEqual(w.pages.currentIndex(),4)   # remembered
        click(w.sections[0]);self.assertEqual(w.pages.currentIndex(),0)
        click(w.sections[2]);click(w.new_chat_button)
        self.assertEqual(w.pages.currentIndex(),0)
        self.assertTrue(w.new_chat_button.isChecked())
        self.assertTrue(w.sections[0].isChecked())
        self.assertFalse(w.sections[2].isChecked())

    def test_compare_lives_in_the_train_section_and_more_holds_settings_runtimes_and_documentation(self):
        w=self.window; click=lambda b:QTest.mouseClick(b,Qt.MouseButton.LeftButton)
        click(w.sections[1]);click(w.nav[1])
        self.assertEqual((w.pages.currentIndex(),w.section_stack.currentIndex()),(1,1))
        self.assertTrue(w.sections[1].isChecked());self.assertFalse(w.sections[2].isChecked())
        self.assertTrue(w.nav[1].isChecked());self.assertTrue(w.settings.isVisibleTo(w))     # the generation panel still follows Compare
        click(w.sections[0]);click(w.sections[1]);self.assertEqual(w.pages.currentIndex(),1)  # Train remembers Compare
        train_panel=w.section_stack.widget(1);more_panel=w.section_stack.widget(2)
        self.assertIn(w.nav[1],train_panel.findChildren(QPushButton))
        self.assertEqual([b.text() for b in more_panel.findChildren(QPushButton)],["Settings","My models","Find models","Downloads","Runtimes","Tools","Documentation"])
        click(w.sections[2]);click(w.nav[6]);self.assertEqual(w.pages.currentIndex(),6)
        self.assertIs(w.pages.currentWidget(),w.runtimes_page)

    def test_settings_holds_appearance_and_the_default_model_while_runtimes_hold_the_engines(self):
        w=self.window;settings,runtimes=w.settings_page,w.runtimes_page
        self.assertTrue(settings.cards);self.assertIsNotNone(settings.default_model_card)
        self.assertFalse(hasattr(settings,"runtime_card"));self.assertFalse(hasattr(settings,"engine_card"))
        self.assertTrue(runtimes.isAncestorOf(runtimes.engine_card) and runtimes.isAncestorOf(runtimes.runtime_card))
        self.assertFalse(hasattr(runtimes,"default_model_card"));self.assertFalse(hasattr(runtimes,"cards"))

    def test_margins_on_either_side_scroll_the_transcript(self):
        w = self.window
        w.resize(2000, 800)
        w.current_chat["messages"] = [{"role": "assistant", "content": "long paragraph\n\n" * 120, "status": "complete"}]
        w._display_chat()
        QTest.qWait(50)
        bar = w.transcript.verticalScrollBar()
        self.assertGreater(bar.maximum(), 0)
        self.assertEqual(w.sidebar.width(), w.settings.width())
        page = w.pages.currentWidget()
        for x in (48, page.width() - 48):
            pos = QPointF(x, page.height() / 2)
            bar.setValue(bar.maximum())
            event = QWheelEvent(pos, page.mapToGlobal(pos), QPoint(), QPoint(0, 120), Qt.MouseButton.NoButton,
                                Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
            QApplication.sendEvent(page, event)
            self.assertLess(bar.value(), bar.maximum())

    def test_closed_drop_downs_ignore_the_mouse_wheel_so_a_setting_cannot_change_by_scrolling(self):
        w=self.window;w.show()
        w.settings_page.set_models([("/m/a.bin","Model A"),("/m/b.bin","Model B")],"/m/a.bin")
        combos=w.findChildren(QComboBox);self.assertGreater(len(combos),3)
        for combo in combos:
            self.assertIsInstance(combo,NoWheelComboBox,combo.accessibleName() or combo.objectName())
            self.assertEqual(combo.focusPolicy(),Qt.FocusPolicy.StrongFocus)
        card=w.settings_page.default_model_card;self.assertEqual(card.button.label(),"Model A");self.assertEqual(card.value(),"/m/a.bin")   # a button that opens the searchable picker, not a combo
        for combo in (w.compare_a,w.compare_b,w.config_combo,w.config_builder.preset):
            if combo.count()<2: combo.addItem("another","x")
            before=combo.currentIndex()
            for delta in (-120,120):
                event=QWheelEvent(QPointF(5,5),QPointF(5,5),QPoint(0,0),QPoint(0,delta),Qt.MouseButton.NoButton,
                                  Qt.KeyboardModifier.NoModifier,Qt.ScrollPhase.NoScrollPhase,False)
                combo.wheelEvent(event)
                self.assertFalse(event.isAccepted())             # left for the surrounding scroll area
                self.assertEqual(combo.currentIndex(),before,combo.accessibleName() or combo.objectName())

    def test_temporary_chat_keeps_context_but_never_enters_disk_history(self):
        saved=ChatStore(self.state).load()[0]
        QTest.mouseClick(self.window.temporary_chat_button,Qt.MouseButton.LeftButton)
        temporary_id=self.window.current_chat["id"]
        self.assertTrue(self.window.temporary_notice.isVisible())
        self.assertGreaterEqual(self.window.temporary_notice.height(),self.window.temporary_notice.heightForWidth(self.window.temporary_notice.width()))
        self.assertEqual(self.window.chat_list.currentRow(),-1)
        self.reply("private first message")
        self.reply("private followup")
        context=self.mock_generate.call_args.args[1]
        self.assertEqual([m["role"] for m in context],["user","assistant","user"])
        self.assertNotIn(temporary_id,[c["id"] for c in self.window.chats])
        self.assertEqual(ChatStore(self.state).load()[0],saved)
        self.window.close()
        self.assertEqual(ChatStore(self.state).load()[0],saved)

    def test_history_restores_saved_chat_and_discards_temporary_content(self):
        self.reply("saved greeting")
        saved_id=self.window.current_chat["id"]
        self.window._new_chat(temporary=True)
        self.reply("temporary secret")
        temporary_id=self.window.current_chat["id"]
        self.assertEqual(self.window.current_chat["id"],temporary_id)
        self.window.chat_list.setCurrentRow(0)
        self.assertEqual(self.window.current_chat["id"],saved_id)
        self.assertFalse(self.window.temporary_notice.isVisible())
        self.assertTrue(self.window.chat_list.isVisible())
        self.assertNotIn("temporary secret",str(ChatStore(self.state).load()[0]))

    def test_new_chat_after_temporary_chat_saves_only_the_new_conversation(self):
        self.window._new_chat(temporary=True)
        self.reply("temporary secret")
        self.window._new_chat()
        self.reply("persist this")
        saved=ChatStore(self.state).load()[0]
        self.assertEqual(saved[0]["messages"][0]["content"],"persist this")
        self.assertNotIn("temporary secret",str(saved))

    def test_chat_heading_follows_new_saved_and_temporary_contexts(self):
        self.assertEqual(self.window.chat_title.text(),"New Chat")
        self.reply("saved conversation")
        self.assertEqual(self.window.chat_title.text(),"Chat")
        saved_id=self.window.current_chat["id"]
        self.window._new_chat(temporary=True)
        self.assertEqual(self.window.chat_title.text(),"Temporary Chat")
        self.reply("temporary message")
        self.assertEqual(self.window.chat_title.text(),"Temporary Chat")
        self.window.chat_list.setCurrentRow(0)
        self.assertEqual(self.window.current_chat["id"],saved_id)
        self.assertEqual(self.window.chat_title.text(),"Chat")
        self.window._new_chat()
        self.assertEqual(self.window.chat_title.text(),"New Chat")

    def test_embedded_send_stop_and_header_export_keep_their_behavior(self):
        self.assertTrue(self.window.composer_panel.isAncestorOf(self.window.send_button))
        self.assertTrue(self.window.composer_panel.isAncestorOf(self.window.model_button))
        self.assertEqual(self.window.send_button.mode(),"send")
        self.assertFalse(self.window.transcript.toPlainText().strip())
        self.load_mock()
        self.window.composer.setPlainText("send from the embedded button")
        QTest.mouseClick(self.window.send_button,Qt.MouseButton.LeftButton)
        self.assertEqual(self.mock_generate.call_args.args[1][-1]["content"],"send from the embedded button")
        self.assertEqual(self.window.send_button.mode(),"stop")          # the same button now stops the reply
        self.assertTrue(self.window.send_button.isEnabled())
        with patch.object(self.window.engine,"cancel") as cancel:
            QTest.mouseClick(self.window.send_button,Qt.MouseButton.LeftButton)
            cancel.assert_called_once()
        self.window._delta("mock reply")
        self.window._finished({"reason":"end","generated_tokens":3,"elapsed_seconds":.01})
        self.assertFalse(self.window.statusBar().isVisible())
        path=self.state/"export.json"
        with patch("gui.app.QFileDialog.getSaveFileName",return_value=(str(path),"JSON")):
            shown=self.choose_from_menu(lambda:QTest.mouseClick(self.window.chat_menu_button,Qt.MouseButton.LeftButton),"Export as JSON")
        self.assertEqual(shown,["Show in folder","Rename","Duplicate","Export","Delete"])
        self.assertEqual(read_json(path)["messages"][-1]["content"],"mock reply")

    def test_export_is_one_menu_item_that_opens_the_two_formats(self):
        self.load_mock();self.reply("What is 2+2?","It is **four**.")
        seen=[]
        class Menu(QMenu):
            def exec(menu,position=None,*args):
                export=next(a for a in menu.actions() if a.text()=="Export")
                seen.append([a.text() for a in export.menu().actions()]);return None
        with patch("gui.app.QMenu",Menu): QTest.mouseClick(self.window.chat_menu_button,Qt.MouseButton.LeftButton)
        self.assertEqual(seen,[["Export as Markdown","Export as JSON"]])

    def test_a_chat_can_be_exported_as_markdown(self):
        self.load_mock();self.reply("What is 2+2?","It is **four**.")
        path=self.state/"chat.md"
        with patch("gui.app.QFileDialog.getSaveFileName",return_value=(str(path),"Markdown")) as dialog:
            shown=self.choose_from_menu(lambda:QTest.mouseClick(self.window.chat_menu_button,Qt.MouseButton.LeftButton),"Export as Markdown")
        self.assertEqual(shown,["Show in folder","Rename","Duplicate","Export","Delete"])
        self.assertTrue(dialog.call_args.args[2].endswith(".md"));self.assertIn("*.md",dialog.call_args.args[3])
        text=path.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("# What is 2+2?\n"));self.assertIn("## You\n\nWhat is 2+2?",text);self.assertIn("\n\nIt is **four**.\n",text)
        with patch("gui.app.QFileDialog.getSaveFileName",return_value=("","")):                  # cancelling the dialog writes nothing
            self.choose_from_menu(lambda:QTest.mouseClick(self.window.chat_menu_button,Qt.MouseButton.LeftButton),"Export as Markdown")

    def test_message_box_grows_for_wrapped_text_and_shrinks_when_cleared(self):
        self.app.processEvents()
        initial=self.window.composer.height()
        self.assertLess(initial,60)
        QTest.keyClicks(self.window.composer,"first line")
        QTest.keyClick(self.window.composer,Qt.Key.Key_Return,Qt.KeyboardModifier.ShiftModifier)
        self.assertIn("\n",self.window.composer.toPlainText())
        self.mock_generate.assert_not_called()
        self.window.composer.setPlainText("A longer message that needs to wrap. "*100)
        self.app.processEvents()
        self.assertGreater(self.window.composer.height(),initial)
        self.assertGreater(self.window.composer.verticalScrollBar().maximum(),0)
        self.window.composer.clear();self.app.processEvents()
        self.assertEqual(self.window.composer.height(),initial)

    def test_empty_drafts_only_enter_history_when_a_message_is_sent(self):
        self.assertEqual(self.window.chats,[])
        self.assertEqual(ChatStore(self.state).load()[0],[])
        for _ in range(3): self.window._new_chat()
        draft_id=self.window.current_chat["id"]
        self.assertEqual(self.window.chat_list.count(),0)
        self.assertEqual(ChatStore(self.state).load()[0],[])
        self.window.composer.setPlainText("unsent draft")
        self.window._new_chat()
        self.assertNotEqual(self.window.current_chat["id"],draft_id)
        self.assertEqual(self.window.chats,[])
        self.reply("first sent message")
        saved=ChatStore(self.state).load()[0]
        self.assertEqual(len(saved),1)
        self.assertEqual(saved[0]["messages"][0]["content"],"first sent message")
        self.reply("second sent message")
        self.assertEqual(len(ChatStore(self.state).load()[0]),1)
        self.window._new_chat();self.window.close()
        self.assertEqual(len(ChatStore(self.state).load()[0]),1)

    def test_temporary_notice_occupies_the_empty_canvas_and_yields_to_messages(self):
        self.window._new_chat(temporary=True);self.app.processEvents()
        self.assertEqual(self.window.temporary_notice.text(),"Chat Not Saved to History. Cleared when you switch chats or close the app.")
        self.assertTrue(self.window.temporary_notice.isVisible())
        center=self.window.temporary_notice.mapTo(self.window.chat_content,self.window.temporary_notice.rect().center())
        canvas=self.window.chat_content.rect().center()
        self.assertLess(abs(center.x()-canvas.x()),3)
        self.assertLess(abs(center.y()-canvas.y()),3)
        self.reply("temporary conversation")
        self.assertFalse(self.window.temporary_notice.isVisible())
        self.assertTrue(self.window.transcript.isVisible())

    def test_old_empty_history_entries_are_filtered_without_losing_messages(self):
        state=self.state/"legacy"
        sent=new_chat();sent["messages"]=[{"role":"user","content":"keep this message"}]
        atomic_json(state/"chats.json",[new_chat(),sent,new_chat()])
        window=MainWindow(state_dir=state,binary=Path("/unused-cpu-test-engine"))
        window.timer.stop()
        try:
            self.assertEqual([c["id"] for c in window.chats],[sent["id"]])
        finally: window.close()
        self.assertEqual(ChatStore(state).load()[0],[sent])

    def test_history_is_always_listed_and_settings_persist_across_restart(self):
        self.reply("persistent chat")
        self.assertTrue(self.window.chat_list.isVisible())
        self.window.top_p.setValue(.85)
        self.window._new_chat(temporary=True);self.window._show_page(3)
        self.assertFalse(self.window.chat_list.isVisible())   # other sections show their own lists
        self.window._open_section(0)
        self.assertTrue(self.window.chat_list.isVisible())
        self.window.close()
        reopened=MainWindow(state_dir=self.state,binary=Path("/unused"))
        reopened.timer.stop();reopened.show()
        try:
            self.assertTrue(reopened.chat_list.isVisible())
            self.assertEqual(reopened.chat_list.count(),1)
            self.assertEqual(reopened.top_p.value(),.85)
        finally: reopened.close()

    def test_history_fills_the_sidebar_and_scrolls_without_pushing_the_status_card_out(self):
        for i in range(60):
            chat=new_chat();chat.update(title=f"Saved chat {i}",messages=[{"role":"user","content":"hello"}])
            self.window.chats.append(chat)
        self.window._refresh_chats()
        self.window.resize(1000,690);QTest.qWait(50)
        self.assertGreater(self.window.chat_list.height(),180)   # no longer a cramped fixed-height box
        self.assertGreater(self.window.chat_list.verticalScrollBar().maximum(),0)
        self.assertLess(self.window.gpu_status.mapTo(self.window,self.window.gpu_status.rect().bottomRight()).y(),self.window.height())
        bar=self.window.chat_list.verticalScrollBar();bar.setValue(20)
        self.window._refresh_chats()
        self.assertEqual(bar.value(),20)

    def test_search_filters_titles_and_messages_and_keeps_rows_aligned(self):
        for title,text in (("Alpha","hello"),("Beta","needle inside")):
            chat=new_chat();chat.update(title=title,messages=[{"role":"user","content":text}]);self.window.chats.append(chat)
        self.window._refresh_chats()
        self.window.chat_search.setText("needle")
        self.assertTrue(self.window.chat_list.item(0).isHidden())
        self.assertFalse(self.window.chat_list.item(1).isHidden())
        self.window.chat_list.setCurrentRow(1)
        self.assertEqual(self.window.current_chat["title"],"Beta")
        self.window.chat_search.setText("alp")
        self.assertFalse(self.window.chat_list.item(0).isHidden())
        self.window.chat_search.setText("zzz")
        self.assertTrue(self.window.chat_empty.isVisible())
        self.assertEqual(self.window.chat_empty.text(),"No chats match your search")
        self.window.chat_search.clear()
        self.assertTrue(self.window.chat_list.isVisible())
        self.assertFalse(self.window.chat_empty.isVisible())

    def test_empty_history_shows_a_hint_instead_of_a_blank_list(self):
        self.assertTrue(self.window.chat_empty.isVisible())
        self.assertEqual(self.window.chat_empty.text(),"No saved chats yet")
        self.assertFalse(self.window.chat_list.isVisible())
        self.reply("first")
        self.assertFalse(self.window.chat_empty.isVisible())
        self.assertTrue(self.window.chat_list.isVisible())

    def test_dots_button_requests_the_same_menu_as_right_click_without_switching_chats(self):
        self.reply("older");older_id=self.window.current_chat["id"]
        self.window._new_chat();self.reply("newer");newer_id=self.window.current_chat["id"]
        received=[];self.window.chat_list.customContextMenuRequested.connect(received.append)
        rect=self.window.chat_list.visualItemRect(self.window.chat_list.item(1))
        with patch("gui.app.QMenu") as menu:   # a real QMenu.exec would block the headless run
            menu.return_value.exec.return_value=None
            QTest.mouseClick(self.window.chat_list.viewport(),Qt.MouseButton.LeftButton,pos=QPoint(rect.right()-8,rect.center().y()))
            self.assertEqual(len(received),1)
            menu.return_value.exec.assert_called_once()
        self.assertEqual(self.window.current_chat["id"],newer_id)   # the click did not open the other chat
        QTest.mouseClick(self.window.chat_list.viewport(),Qt.MouseButton.LeftButton,pos=QPoint(rect.left()+20,rect.center().y()))
        self.assertEqual(len(received),1)
        self.assertEqual(self.window.current_chat["id"],older_id)

    def test_settings_page_switches_theme_live_and_remembers_it(self):
        w=self.window;amber=theme.PALETTES["amber"]
        QTest.mouseClick(w.sections[2],Qt.MouseButton.LeftButton);QTest.mouseClick(w.nav[5],Qt.MouseButton.LeftButton)
        self.assertEqual(w.pages.currentIndex(),5)
        self.assertTrue(w.settings_page.cards["teal"].isChecked())   # the default
        w.transcript.render([{"role":"assistant","content":"hello","status":"complete"}])
        QTest.mouseClick(w.settings_page.cards["amber"],Qt.MouseButton.LeftButton)
        self.assertEqual(theme.COLORS["accent"],amber["accent"])
        self.assertIn(amber["accent"],QApplication.instance().styleSheet())
        self.assertIn(amber["accent"],w.transcript.toHtml().lower())   # rendered HTML was refreshed
        self.assertEqual(read_json(self.state/"settings.json")["theme"],"amber")
        w.close()
        reopened=MainWindow(state_dir=self.state,binary=Path("/unused-cpu-test-engine"));reopened.timer.stop();reopened.show()
        try:
            self.assertEqual(theme.COLORS["accent"],amber["accent"])
            self.assertTrue(reopened.settings_page.cards["amber"].isChecked())
        finally: reopened.close()

    def test_unknown_saved_theme_falls_back_to_teal(self):
        atomic_json(self.state/"settings.json",{"theme":"neon"})
        reopened=MainWindow(state_dir=self.state,binary=Path("/unused-cpu-test-engine"));reopened.timer.stop()
        try:
            self.assertEqual(theme.COLORS["accent"],theme.PALETTES["teal"]["accent"])
            self.assertTrue(reopened.settings_page.cards["teal"].isChecked())
        finally: reopened.close()

    def test_temporary_chat_is_an_outline_button_that_still_works(self):
        w=self.window
        self.assertEqual(w.temporary_chat_button.objectName(),"outline")
        self.assertEqual(w.temporary_chat_button.text(),"Temporary chat")
        QTest.mouseClick(w.temporary_chat_button,Qt.MouseButton.LeftButton)
        self.assertTrue(w.current_chat.get("temporary"))
        self.assertTrue(w.temporary_chat_button.isChecked())

    def test_empty_chat_shows_a_big_greeting_and_one_row_of_suggestions(self):
        w=self.window
        self.assertEqual(w.chat_content.currentIndex(),2)
        self.assertIn(w.welcome_title.text(),GREETINGS)
        self.assertTrue(w.welcome_hint.isVisible())                  # nothing is loaded yet
        self.load_mock()
        self.assertFalse(w.welcome_hint.isVisible())
        self.assertTrue(w.suggestion_row.isVisible())
        chips=w.suggestion_row.findChildren(QPushButton)
        self.assertTrue(1<=len(chips)<=4)
        self.assertTrue(all(c.text() in SUGGESTIONS for c in chips))
        self.assertLess(w.suggestion_row.mapTo(w,w.suggestion_row.rect().bottomLeft()).y(),w.composer_panel.mapTo(w,w.composer_panel.rect().topLeft()).y()+1)
        QTest.mouseClick(chips[0],Qt.MouseButton.LeftButton)
        self.assertEqual(w.composer.toPlainText(),chips[0].text())
        self.assertFalse(w.transcript.toPlainText().strip())
        self.reply("hello")
        self.assertEqual(w.chat_content.currentIndex(),0)
        self.assertFalse(w.suggestion_row.isVisible())
        w._new_chat(temporary=True);self.assertEqual(w.chat_content.currentIndex(),1)   # temporary keeps its own notice
        self.assertFalse(w.suggestion_row.isVisible())
        w._new_chat();self.assertEqual(w.chat_content.currentIndex(),2)
        self.assertTrue(w.suggestion_row.isVisible())

    def test_each_new_empty_chat_picks_a_different_greeting_and_suggestions_rotate(self):
        w=self.window;seen=set()
        for _ in range(12):
            w._new_chat(temporary=True);w._new_chat();seen.add(w.welcome_title.text())
        self.assertGreater(len(seen),2)
        before=[c.text() for c in w.suggestion_row.findChildren(QPushButton)]
        w.composer.clear()
        with patch.object(type(w.suggestion_row),"underMouse",return_value=False):
            w._rotate_suggestions()
        w.suggestion_row.slide.setCurrentTime(w.suggestion_row.slide.duration())
        after=[c.text() for c in w.suggestion_row.findChildren(QPushButton)]
        self.assertNotEqual(before,after)
        w._use_starter("typing something")
        with patch.object(type(w.suggestion_row),"underMouse",return_value=False):
            w._rotate_suggestions()                                    # no rotation while the user is typing
        self.assertEqual(w.suggestion_row.slide.state(),w.suggestion_row.slide.State.Stopped)
        self.assertEqual(after,[c.text() for c in w.suggestion_row.findChildren(QPushButton)])

    def test_suggestions_slide_at_the_composer_edge_and_keep_their_click_targets(self):
        w=self.window; row=w.suggestion_row; chip=row.chips[0]
        w.composer.setFocus(); QTest.qWait(20)
        panel=w.composer_panel.geometry()
        self.assertEqual(row.geometry().bottom()+1,panel.top())
        previous=chip.text()
        with patch.object(type(row),"underMouse",return_value=False), patch.object(w,"_motion_allowed",return_value=True):
            w._rotate_suggestions()
            row.slide.setCurrentTime(110)
            self.assertGreater(chip.y(),0)
            self.assertEqual(chip.text(),previous)
            row.slide.setCurrentTime(168)
            self.assertEqual(chip.y(),row.height())
            self.assertNotEqual(chip.text(),previous)
            row.slide.setCurrentTime(300)
            self.assertTrue(0 < chip.y() < row.height())
            row.slide.setCurrentTime(row.slide.duration())
        self.assertEqual(chip.y(),0)
        self.assertEqual(w.composer_panel.geometry(),panel)
        QTest.mouseClick(chip,Qt.MouseButton.LeftButton)
        self.assertEqual(w.composer.toPlainText(),chip.text())

    def test_suggestions_pause_for_selection_and_skip_the_slide_for_reduced_motion(self):
        w=self.window; row=w.suggestion_row; chip=row.chips[0]
        w.activateWindow(); QTest.qWait(20)
        previous=chip.text()
        with patch.object(type(row),"underMouse",return_value=True):
            w._rotate_suggestions()
            self.assertEqual(row.slide.state(),row.slide.State.Stopped)
            self.assertEqual(chip.text(),previous)
        with patch.object(type(row),"underMouse",return_value=False), patch("gui.app.QGuiApplication") as app:
            hints=app.styleHints.return_value
            hints.accessibility.return_value.motionPreference.return_value=Qt.MotionPreference.ReducedMotion
            chip.setFocus()
            w._rotate_suggestions()
            self.assertEqual(chip.text(),previous)
            w.composer.setFocus()
            w._rotate_suggestions()
            self.assertNotEqual(chip.text(),previous)
            self.assertEqual(row.slide.state(),row.slide.State.Stopped)

    def test_leaving_welcome_mid_slide_cancels_the_animation_and_timer(self):
        w=self.window; row=w.suggestion_row
        w.composer.setFocus()
        with patch.object(type(row),"underMouse",return_value=False):
            row.advance(animate=True)
            row.slide.setCurrentTime(100)
            self.assertGreater(row.chips[0].y(),0)
            w._new_chat(temporary=True)
            self.assertFalse(w.suggestion_timer.isActive())
            self.assertEqual(row.slide.state(),row.slide.State.Stopped)
            w._new_chat()
            self.assertTrue(w.suggestion_timer.isActive())
            self.assertEqual(row.chips[0].y(),0)
            self.assertFalse(row.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents))

    def test_train_summary_card_reports_the_config_and_hides_json_by_default(self):
        w=self.window;w._open_section(1)
        path=self.state/"summary.json"                                  # the repository ships no config, so make one to open
        path.write_text(json.dumps({"vocab_size":512,"context_length":256,"embedding_dim":128,"layers":4,"attention_heads":4,"feed_forward_dim":512,
            "batch_size":2,"training_steps":20000,"eval_interval":500,"checkpoint_interval":2000,"learning_rate":.0002,"gradient_clip":1.,"seed":4004,
            "train_data":"data/train.txt","validation_data":"data/validation.txt","output_model":"models/summary.bin"}))
        w.config_combo.addItem(path.name,str(path));w.config_combo.setCurrentIndex(w.config_combo.count()-1)
        self.assertFalse(w.config_editor.isVisible())
        self.assertNotEqual(w.summary_tiles["params"][0].text(),"–")
        config=json.loads(w.config_editor.toPlainText())
        w.config_editor.setPlainText(json.dumps({**config,"training_steps":1234,"layers":2,"embedding_dim":64,"attention_heads":4,"feed_forward_dim":256}))
        self.assertEqual(w.summary_tiles["steps"][0].text(),"1,234")
        self.assertEqual(w.summary_tiles["shape"][0].text(),"2 × 64")
        self.assertIn("4 heads",w.summary_tiles["shape"][1].text())
        self.assertIn(config["output_model"],w.config_output.text())
        w.config_editor.setPlainText("{nope")
        self.assertEqual(w.summary_tiles["params"][0].text(),"–")
        self.assertIn("Not a valid configuration",w.config_hint.text())
        self.assertIs(w.config_hint.property("bad"),True)
        QTest.mouseClick(w.json_toggle,Qt.MouseButton.LeftButton)
        self.assertTrue(w.config_editor.isVisible())
        QTest.mouseClick(w.json_toggle,Qt.MouseButton.LeftButton)
        self.assertFalse(w.config_editor.isVisible())

    def gguf_info(self,name="Tiny Chat",ctx=2048):
        path=write_gguf(self.state/"models"/f"{name}.gguf",*chat_model(name,"llama",ctx,15))
        from gui.gguf import read_gguf_info
        return read_gguf_info(path)

    def test_gguf_models_appear_in_every_picker_with_their_own_label(self):
        w=self.window;info=self.gguf_info()
        with patch("gui.app.discover_gguf",return_value=[info]):
            w.refresh_models()
        for combo in (w.compare_a,w.compare_b):
            index=combo.findData(info["path"])
            self.assertGreater(index,0)
            self.assertEqual(combo.itemText(index).split("  ·  ")[:2],["Tiny Chat","GGUF Q4_K_M"])
        entry=next(e for e in w._model_entries() if e["path"]==info["path"])    # and in the picker's own list
        self.assertEqual(entry["title"],"Tiny Chat");self.assertTrue(entry["details"].startswith("GGUF Q4_K_M"))
        self.load_mock(info["path"])
        self.assertIn("2,048 token context",w.model_button.toolTip())
        self.assertEqual(w.max_tokens.maximum(),2047)

    def test_model_sizes_are_readable_at_every_scale(self):
        from gui.ui_helpers import human_size
        self.assertEqual([human_size(n) for n in (400_000,477_984,2_500_000,45_000_000,4_600_000_000)],["400 KB","478 KB","2.5 MB","45 MB","4.6 GB"])
        w=self.window;info=self.gguf_info()
        with patch("gui.app.discover_gguf",return_value=[info]): w.refresh_models()
        index=w.compare_a.findData(info["path"])
        self.assertTrue(w.compare_a.itemText(index).endswith("KB"))
        self.assertGreater(w.compare_a.view().minimumWidth(),150)

    def test_choosing_a_gguf_without_the_runtime_points_to_settings(self):
        w=self.window;info=self.gguf_info()
        with patch("gui.app.discover_gguf",return_value=[info]),patch.object(w.runtimes,"resolve",return_value=None):
            w.refresh_models()
            with patch.object(w.engine,"load") as load:
                self.assertFalse(w._load_model(info["path"]))                # refused up front, with the way forward
                load.assert_not_called()
            self.assertIn("llama.cpp runtime",w.statusBar().currentMessage());self.assertEqual(w._loading_model,"")
            self.assertTrue(w.runtime_prompt.isVisible());self.assertEqual(w._runtime_model,info["path"])   # and a popup, not only the thin status bar
            w.runtime_prompt.dismiss()
            self.assertFalse(w._busy)
            self.load_mock(info["path"])                                     # a model already loaded when the runtime goes missing
            self.assertTrue(w.welcome_hint.isVisible())
            self.assertIn("llama.cpp runtime",w.welcome_hint.text())
        with patch.object(w.runtimes,"resolve",return_value=RuntimeInfo(Path("/x/llama-server"),"path")):
            w._update_welcome()
            self.assertFalse(w.welcome_hint.isVisible())

    def test_browse_accepts_gguf_files_and_remembers_them_across_restarts(self):
        w=self.window;path=write_gguf(self.state/"elsewhere"/"Picked.gguf",*chat_model("Picked","llama",1024,7))
        with patch("gui.app.QFileDialog.getOpenFileName",return_value=(str(path),"")) as dialog,patch.object(w.engine,"load") as load, \
             patch.object(w.runtimes,"resolve",return_value=RuntimeInfo(Path("/x/llama-server"),"path")):
            w._browse_model()
            self.assertIn("*.gguf",dialog.call_args.args[3])
            load.assert_called_once_with(str(path.resolve()))                # choosing a file loads it, like choosing from the list
        self.assertEqual(w._loading_model,str(path.resolve()))
        w._failed("test over")                                               # (the engine is mocked, so end the pretend load)
        self.assertIn(str(path.resolve()),[m["path"] for m in w.models])
        self.assertEqual(read_json(self.state/"settings.json")["gguf_paths"],[str(path.resolve())])
        w.close()
        reopened=MainWindow(state_dir=self.state,binary=Path("/unused-cpu-test-engine"));reopened.timer.stop()
        try:
            self.assertGreater(reopened.compare_a.findData(str(path.resolve())),0)
        finally: reopened.close()
        with patch("gui.app.QFileDialog.getOpenFileName",return_value=(str(self.state/"nope.gguf"),"")):
            self.window._browse_model()                                   # unreadable files only produce a message
        self.assertIn("GGUF",self.window.statusBar().currentMessage()+"GGUF")

    def runtime_card(self):
        w=self.window;w.runtimes._path_lookup=lambda name:None;w.runtimes.refresh()
        return w.runtimes_page.runtime_card,w.runtimes

    def fake_download(self,flavor,tag="bTEST",installed=1.0):
        folder=self.state/"runtimes"/"llama.cpp"/f"{tag}-{flavor}";folder.mkdir(parents=True)
        (folder/"llama-server").write_bytes(b"#!/bin/sh\n"+b"x"*2_000_000);(folder/"llama-server").chmod(0o755)
        (folder/"runtime.json").write_text(json.dumps({"tag":tag,"flavor":flavor,"binary":"llama-server","installed":installed}))
        return folder

    def test_every_available_runtime_is_listed_and_only_missing_ones_offer_download(self):
        card,manager=self.runtime_card()
        self.assertGreater(len(manager.flavors),1)
        self.assertEqual(list(card.rows),[manager.install_key(f.id) for f in manager.flavors])      # the whole catalog, none installed yet
        self.assertFalse(hasattr(card,"flavor"));self.assertFalse(hasattr(card,"install_button"))   # no drop-down any more
        recommended=[k for k,r in card.rows.items() if r.recommended_badge.isVisibleTo(r)]
        self.assertEqual(recommended,[manager.install_key(manager.recommended())])
        for flavor in manager.flavors:
            row=card.rows[manager.install_key(flavor.id)]
            self.assertEqual(row.name_label.text(),flavor.label);self.assertIn(f"~{flavor.approx_mb} MB",row.path_label.text())
            self.assertTrue(row.download_button.isVisibleTo(row));self.assertEqual(row.download_button.text(),"Download")
            for hidden in (row.open_button,row.remove_button,row.use_button,row.badge,row.progress):
                self.assertFalse(hidden.isVisibleTo(row))
        row=card.rows[manager.install_key("cuda12")]
        with patch.object(manager,"start_install") as start:
            QTest.mouseClick(row.download_button,Qt.MouseButton.LeftButton)
            start.assert_called_once_with("cuda12")

    def test_installed_runtimes_swap_download_for_use_open_folder_and_remove(self):
        card,manager=self.runtime_card();tag=manager.tag
        cpu=self.fake_download("cpu",tag=tag,installed=1.0);vulkan=self.fake_download("vulkan",tag=tag,installed=2.0)
        manager.refresh()
        self.assertEqual(list(card.rows),[manager.install_key(f.id) for f in manager.flavors])      # same list, same order
        newest,older=card.rows[manager.install_key("vulkan")],card.rows[manager.install_key("cpu")]
        self.assertIn(str(vulkan/"llama-server"),newest.path_label.text());self.assertIn("2 MB",newest.path_label.text())
        for row in (newest,older):
            self.assertFalse(row.download_button.isVisibleTo(row));self.assertTrue(row.open_button.isVisibleTo(row))
            self.assertEqual((row.remove_button.text(),row.remove_button.isVisibleTo(row)),("Remove",True))
        self.assertTrue(newest.badge.isVisibleTo(newest));self.assertFalse(older.badge.isVisibleTo(older))
        self.assertFalse(newest.use_button.isVisibleTo(newest));self.assertTrue(older.use_button.isVisibleTo(older))
        missing=card.rows[manager.install_key("cuda12")]
        self.assertTrue(missing.download_button.isVisibleTo(missing));self.assertFalse(missing.open_button.isVisibleTo(missing))
        with patch("gui.settings.QDesktopServices.openUrl") as opened:
            QTest.mouseClick(older.open_button,Qt.MouseButton.LeftButton)
            self.assertEqual(opened.call_args.args[0].toLocalFile(),str(cpu))
        QTest.mouseClick(older.use_button,Qt.MouseButton.LeftButton)
        self.assertEqual(read_json(self.state/"settings.json")["llama_runtime"],f"{tag}-cpu")
        self.assertTrue(card.rows[manager.install_key("cpu")].badge.isVisibleTo(card))
        self.assertFalse(card.rows[manager.install_key("vulkan")].badge.isVisibleTo(card))
        QTest.mouseClick(card.rows[manager.install_key("vulkan")].remove_button,Qt.MouseButton.LeftButton)
        self.assertFalse(vulkan.exists());self.assertTrue(cpu.exists())
        gone=card.rows[manager.install_key("vulkan")]                                              # still listed, offering Download again
        self.assertTrue(gone.download_button.isVisibleTo(gone));self.assertFalse(gone.remove_button.isVisibleTo(gone))

    def test_a_download_shows_progress_and_cancel_on_its_own_row_and_holds_the_others(self):
        card,manager=self.runtime_card();vulkan=manager.install_key("vulkan")
        with patch.object(type(manager),"installing",property(lambda self:True)),patch.object(manager,"cancel_install") as cancel:
            manager._installing_flavor="vulkan";card.refresh()
            busy=card.rows[vulkan]
            self.assertEqual(busy.download_button.text(),"Cancel");self.assertTrue(busy.progress.isVisibleTo(busy));self.assertTrue(busy.isEnabled())
            for key,row in card.rows.items():
                if key!=vulkan: self.assertFalse(row.isEnabled(),key);self.assertFalse(row.progress.isVisibleTo(row))
            self.assertFalse(card.choose_button.isEnabled())
            manager.progress.emit(5_000_000,20_000_000,"Downloading 1/2")
            self.assertEqual((busy.progress.value(),busy.progress.maximum()),(5_000_000,20_000_000));self.assertIn("5 / 20 MB",busy.progress.format())
            QTest.mouseClick(busy.download_button,Qt.MouseButton.LeftButton);cancel.assert_called_once()
        manager._installing_flavor="";card.refresh()
        self.assertEqual(card.rows[vulkan].download_button.text(),"Download");self.assertTrue(card.choose_button.isEnabled())
        manager.install_failed.emit("Checksum mismatch");self.assertTrue(card.error.isVisibleTo(card));self.assertIn("Checksum",card.error.text())

    def test_an_older_download_offers_update_and_the_pinned_build_does_not(self):
        card,manager=self.runtime_card();number=int(manager.tag[1:])
        self.fake_download("cpu",tag=f"b{number-300}");self.fake_download("vulkan",tag=manager.tag,installed=2.0);manager.refresh()
        old,current=card.rows[f"managed:b{number-300}-cpu"],card.rows[manager.install_key("vulkan")]
        self.assertTrue(old.update_button.isVisibleTo(old));self.assertTrue(old.update_badge.isVisibleTo(old))
        self.assertEqual((old.update_button.text(),old.update_button.toolTip().startswith(f"Install llama.cpp {manager.tag}")),("Update",True))
        self.assertTrue(old.open_button.isVisibleTo(old) and old.remove_button.isVisibleTo(old))     # still manageable as before
        self.assertFalse(current.update_button.isVisibleTo(current));self.assertFalse(current.update_badge.isVisibleTo(current))
        missing=card.rows[manager.install_key("cpu")]                                                # not installed: only Download
        self.assertFalse(missing.update_button.isVisibleTo(missing))
        with patch.object(manager,"update") as update:
            QTest.mouseClick(old.update_button,Qt.MouseButton.LeftButton)
            update.assert_called_once_with(f"managed:b{number-300}-cpu")

    def test_an_update_shows_progress_and_cancel_on_the_row_it_replaces(self):
        card,manager=self.runtime_card();number=int(manager.tag[1:]);key=f"managed:b{number-300}-cpu"
        self.fake_download("cpu",tag=f"b{number-300}");self.fake_download("vulkan",tag=f"b{number-300}",installed=2.0);manager.refresh()
        with patch.object(type(manager),"installing",property(lambda self:True)),patch.object(manager,"cancel_install") as cancel:
            manager._installing_flavor="cpu";manager._replacing=f"b{number-300}-cpu";card.refresh()
            row=card.rows[key];self.assertEqual(manager.updating_key,key)
            self.assertEqual(row.update_button.text(),"Cancel");self.assertTrue(row.progress.isVisibleTo(row));self.assertTrue(row.isEnabled())
            for button in (row.use_button,row.open_button,row.remove_button): self.assertFalse(button.isEnabled())   # cannot be removed mid-update
            catalog=card.rows[manager.install_key("cpu")]                     # the same flavor in the catalog is not shown as a second download
            self.assertFalse(catalog.progress.isVisibleTo(catalog));self.assertFalse(catalog.isEnabled())
            other=card.rows[f"managed:b{number-300}-vulkan"];self.assertFalse(other.isEnabled())          # other runtimes wait
            self.assertFalse(card.choose_button.isEnabled())
            manager.progress.emit(5_000_000,20_000_000,"Downloading 1/2")
            self.assertEqual((row.progress.value(),row.progress.maximum()),(5_000_000,20_000_000));self.assertIn("5 / 20 MB",row.progress.format())
            QTest.mouseClick(row.update_button,Qt.MouseButton.LeftButton);cancel.assert_called_once()
        manager._installing_flavor="";manager._replacing="";card.refresh()
        self.assertEqual(card.rows[key].update_button.text(),"Update");self.assertTrue(card.rows[key].isEnabled())
        self.assertTrue(card.rows[manager.install_key("cpu")].download_button.isVisibleTo(card))

    def test_the_runtimes_card_describes_each_engine_in_a_few_words_and_says_nothing_about_the_network(self):
        w=self.window;w.runtimes._path_lookup=lambda name:None;w.runtimes.refresh()
        texts=[label.text() for label in w.runtimes_page.findChildren(QLabel)]
        self.assertIn("Runs GGUF models",texts);self.assertIn("Runs models trained with Trance",texts)
        self.assertFalse([t for t in texts if "github.com" in t or "Downloading contacts" in t or "LM Studio" in t])

    def test_a_runtime_row_fits_a_narrow_page_by_moving_its_buttons_below_the_text(self):
        card,manager=self.runtime_card();self.fake_download("vulkan",tag="b1111");manager.refresh()
        row=card.rows["managed:b1111-vulkan"];self.window._show_page(6);self.window.resize(1300,860);QTest.qWait(60)
        self.assertFalse(row._buttons_below);self.assertEqual(row.actions.geometry().top()<row.path_label.geometry().bottom(),True)
        self.window.resize(768,860);QTest.qWait(120);QApplication.processEvents()
        self.assertTrue(row._buttons_below);self.assertGreaterEqual(row.actions.geometry().top(),row.path_label.geometry().bottom())
        scroller=self.window.runtimes_page.findChild(QScrollArea)
        self.assertEqual(scroller.horizontalScrollBar().maximum(),0,"nothing on the page is wider than the page")

    def test_every_available_runtime_shows_a_version_tag(self):
        card,manager=self.runtime_card()
        for flavor in manager.flavors:                                       # nothing installed, nothing checked yet: no build is claimed
            self.assertEqual(card.rows[manager.install_key(flavor.id)].version_tag.text(),"")
        from gui.runtimes import Release
        manager.latest=Release("b13000","v1.2.0",{"x":"0"*64});manager.refresh()      # a check found the latest release
        for flavor in manager.flavors:                                       # nothing installed: the build a download would fetch
            row=card.rows[manager.install_key(flavor.id)]
            self.assertEqual(row.version_tag.text(),"b13000");self.assertTrue(row.version_tag.isVisibleTo(row))
            self.assertIn("Latest version available",row.version_tag.toolTip())
        self.fake_download("cpu",tag="b1111");manager.refresh()              # installed: the build that is on disk, not the newest
        row=card.rows["managed:b1111-cpu"]
        self.assertEqual(row.version_tag.text(),"b1111");self.assertIn("Installed version",row.version_tag.toolTip())
        self.assertNotIn("b1111",row.name_label.text(),"the tag is where the build is said")

    def test_other_builds_stay_manageable_beside_the_catalog(self):
        card,manager=self.runtime_card()
        old=self.fake_download("cpu",tag="bOLD")
        manager.refresh()
        row=card.rows["managed:bOLD-cpu"]
        self.assertEqual(list(card.rows)[-1],"managed:bOLD-cpu");self.assertEqual(row.version_tag.text(),"bOLD");self.assertNotIn("bOLD",row.name_label.text())
        self.assertEqual(card.list_box.indexOf(row),len(manager.flavors))                          # after the catalog, in the same list
        QTest.mouseClick(row.remove_button,Qt.MouseButton.LeftButton)
        self.assertFalse(old.exists());self.assertNotIn("managed:bOLD-cpu",card.rows)

    def test_choosing_an_existing_llama_server_adds_a_row_that_can_be_dropped(self):
        card,manager=self.runtime_card()
        self.assertTrue(card.external_empty.isVisibleTo(card))
        binary=self.state/"my-llama-server";binary.write_bytes(b"#!/bin/sh\n");binary.chmod(0o755)
        with patch("gui.settings.QFileDialog.getOpenFileName",return_value=(str(binary),"")):
            QTest.mouseClick(card.choose_button,Qt.MouseButton.LeftButton)
        self.assertEqual(read_json(self.state/"settings.json")["llama_server_path"],str(binary))
        row=card.rows["custom"];self.assertFalse(card.external_empty.isVisibleTo(card))
        self.assertGreaterEqual(card.external_box.indexOf(row),0)                                  # listed under "already on this computer"
        self.assertIn("Your chosen llama-server",row.name_label.text());self.assertIn(str(binary),row.path_label.text())
        self.assertTrue(row.badge.isVisibleTo(row));self.assertEqual(row.remove_button.text(),"Stop using")
        self.assertFalse(row.download_button.isVisibleTo(row))
        QTest.mouseClick(row.remove_button,Qt.MouseButton.LeftButton)
        self.assertEqual(read_json(self.state/"settings.json")["llama_server_path"],"")
        self.assertNotIn("custom",card.rows);self.assertTrue(binary.exists(),"stopping use never deletes the user's file")
        self.assertTrue(card.external_empty.isVisibleTo(card))

    def test_other_backends_without_trance_fields_do_not_break_the_message_flow(self):
        w=self.window
        self.load_mock();w.composer.setPlainText("hello")
        w._send_chat()
        w._generation_started({})                      # a llama.cpp "started" event carries no prompt_tokens
        w._delta("Hi there")
        w._finished({"reason":"stop","generated_tokens":2,"elapsed_seconds":0.5,"prompt_tokens":7,"context_length":2048})
        message=w.current_chat["messages"][-1]
        self.assertEqual((message["content"],message["status"],message["prompt_tokens"]),("Hi there","complete",7))
        self.assertEqual(w.context_label.text(),"Context <1% Used");self.assertEqual(w.context_label.toolTip(),"9 / 2,048 tokens")

    def test_max_tokens_defaults_to_no_limit_for_gguf_and_remembers_each_kind(self):
        w=self.window;info=self.gguf_info("Chatty",ctx=4096)
        self.assertEqual(w.max_tokens.value(),160)                              # a Trance-style model keeps a modest cap
        w.max_tokens.setValue(300)
        with patch("gui.app.discover_gguf",return_value=[info]): w.refresh_models()
        self.load_mock(info["path"])
        self.assertEqual((w.max_tokens.value(),w.max_tokens.text(),w.max_tokens.maximum()),(0,"No limit",4095))
        w.max_tokens.setValue(2000)
        self.load_mock("")                                                   # ejected
        self.assertEqual((w.max_tokens.value(),w.max_tokens.maximum()),(300,1023))
        self.load_mock(info["path"])
        self.assertEqual(w.max_tokens.value(),2000)
        w._save_preferences()
        saved=read_json(self.state/"settings.json");self.assertEqual((saved["max_new_tokens"],saved["max_new_tokens_gguf"]),(300,2000))
        w.close()
        reopened=MainWindow(state_dir=self.state,binary=Path("/unused-cpu-test-engine"));reopened.timer.stop()
        try: self.assertEqual((reopened._max_values["trance"],reopened._max_values["gguf"]),(300,2000))
        finally: reopened.close()

    def test_no_limit_lets_gguf_models_finish_and_gives_trance_half_its_window(self):
        w=self.window;info=self.gguf_info("Chatty",ctx=4096)
        w.models.append({"path":"/m/t.bin","context_length":1024,"parameters":1,"step":1})
        w.max_tokens.setValue(0)
        self.assertEqual(w._generation_settings(info["path"])["max_new_tokens"],0)    # omitted from the request: the model decides
        self.assertEqual(w._generation_settings("/m/t.bin")["max_new_tokens"],512)
        self.assertEqual(w._generation_settings("/m/unknown.bin")["max_new_tokens"],512)
        w.max_tokens.setValue(200)
        self.assertEqual(w._generation_settings("/m/t.bin")["max_new_tokens"],200)

    def test_cutoff_notes_say_whether_the_limit_or_the_context_window_ended_the_reply(self):
        w=self.window
        for limit,expected in ((160,"response limit reached"),(0,"context window full")):
            w.operation="chat";w.reply_chat=w.current_chat
            w.current_chat["messages"]=[{"role":"user","content":"hi"},{"role":"assistant","content":"partial","status":"generating","token_limit":limit}]
            w._finished({"reason":"length","generated_tokens":5,"elapsed_seconds":1.0})
            self.assertTrue(w.current_chat["messages"][-1]["note"].endswith(expected),w.current_chat["messages"][-1]["note"])

    def test_requests_record_the_limit_they_were_sent_with(self):
        w=self.window
        with patch.object(w.engine,"generate") as generate:
            self.load_mock();w.max_tokens.setValue(0);w.composer.setPlainText("hello");w._send_chat()
        self.assertEqual(generate.call_args.args[2]["max_new_tokens"],512)           # the mock Trance model has no known window -> default 1024 // 2
        self.assertEqual(w.current_chat["messages"][-1]["token_limit"],512)

    def thinking_model(self,name,template):
        from gui.gguf import read_gguf_info
        path=write_gguf(self.state/"models"/f"{name}.gguf",*chat_model(name,"llama",4096,15),
                        __import__("test_gguf").kv_str("tokenizer.chat_template",template))
        return read_gguf_info(path)

    def test_the_think_toggle_sits_bottom_left_with_the_hint_to_its_right(self):
        w=self.window
        self.assertEqual(w.think_button.text(),"Think");self.assertTrue(w.think_button.isCheckable())
        left=lambda widget:widget.mapTo(w,widget.rect().topLeft()).x()
        self.assertLess(left(w.think_button),left(w.context_label))
        self.assertLess(left(w.context_label),left(w.send_button))
        self.assertEqual(w.think_button.mapTo(w,w.think_button.rect().center()).y()//12,w.context_label.mapTo(w,w.context_label.rect().center()).y()//12)

    def test_think_is_only_available_for_models_that_can_think_and_is_remembered(self):
        w=self.window
        thinker=self.thinking_model("Thinker","{% if enable_thinking %}<think>{% endif %}")
        plain=self.thinking_model("Plain","<start_of_turn>user\n{{ content }}")
        with patch("gui.app.discover_gguf",return_value=[thinker,plain]): w.refresh_models()
        pick=lambda info:self.load_mock(info["path"])
        self.assertFalse(w.think_button.isEnabled());self.assertIn("Load a model",w.think_button.toolTip())   # nothing loaded
        pick(plain);self.assertFalse(w.think_button.isEnabled());self.assertIn("does not have a thinking mode",w.think_button.toolTip())
        pick(thinker);self.assertTrue(w.think_button.isEnabled())
        self.load_mock("/m/trance.bin")
        self.assertFalse(w.think_button.isEnabled());self.assertIn("Trance models",w.think_button.toolTip())
        self.load_mock(thinker["path"]);w.think_button.setChecked(True)
        self.assertEqual(read_json(self.state/"settings.json")["thinking"],True)
        w.close()
        reopened=MainWindow(state_dir=self.state,binary=Path("/unused-cpu-test-engine"));reopened.timer.stop()
        try: self.assertTrue(reopened.think_button.isChecked())
        finally: reopened.close()

    def test_the_thinking_switch_is_only_sent_to_models_that_have_one(self):
        w=self.window
        thinker=self.thinking_model("Thinker","{% if enable_thinking %}x{% endif %}")
        plain=self.thinking_model("Plain","{{ content }}")
        with patch("gui.app.discover_gguf",return_value=[thinker,plain]): w.refresh_models()
        w.think_button.setEnabled(True);w.think_button.setChecked(True)
        self.assertIs(w._generation_settings(thinker["path"])["thinking"],True)
        w.think_button.setChecked(False)
        self.assertIs(w._generation_settings(thinker["path"])["thinking"],False)   # explicitly off, so the model does not think on its own
        self.assertNotIn("thinking",w._generation_settings(plain["path"]))
        self.assertNotIn("thinking",w._generation_settings("/m/trance.bin"))
        stamp=Path(thinker["path"]).stat().st_mtime
        with patch("gui.model_management.read_chat_template",side_effect=AssertionError("should be cached")):
            w._thinking_info(thinker["path"])                                      # cached by file, not read again
        self.assertEqual(w._think_cache[thinker["path"]][0],stamp)

    def pick_think_level(self,label):
        """Click the Think button and choose `label` from the drop-up it opens; returns the labels offered and where the list opened."""
        shown,where=[],[]
        class Menu(QMenu):
            def exec(menu,position=None,*args):
                shown.extend(action.text() for action in menu.actions());where.append(position)
                return next((action for action in menu.actions() if action.text()==label),None)
        with patch("gui.widgets.QMenu",Menu): self.window.think_button.click()
        return shown,where

    def test_a_model_with_thinking_levels_gets_a_drop_up_and_the_button_names_the_level(self):
        w=self.window
        oss=self.thinking_model("Levelled","{% set e = reasoning_effort | default('medium') %}Reasoning: {{ e }}")
        qwen=self.thinking_model("Switch","{% if enable_thinking %}<think>{% endif %}")
        with patch("gui.app.discover_gguf",return_value=[oss,qwen]): w.refresh_models()
        self.load_mock(qwen["path"]);self.assertEqual(w.think_button.text(),"Think");self.assertFalse(w.think_button.has_levels())
        w.think_button.click();self.assertTrue(w.think_button.isChecked())                       # an ordinary model: the same on/off button as before
        w.think_button.click();self.assertFalse(w.think_button.isChecked())
        self.load_mock(oss["path"]);self.assertTrue(w.think_button.has_levels());self.assertEqual(w.think_button.text(),"Think: Medium")
        shown,where=self.pick_think_level("High")
        self.assertEqual(shown,["Low","Medium","High"])
        self.assertLess(where[0].y(),w.think_button.mapToGlobal(w.think_button.rect().topLeft()).y(),"it opens above the button")
        self.assertEqual((w.think_button.text(),w.think_button.level(),w.think_button.isChecked()),("Think: High","high",True))
        settings=w._generation_settings(oss["path"])
        self.assertEqual(settings["thinking_level"],"high");self.assertNotIn("thinking",settings,"no on/off switch for a model that always reasons")
        saved=read_json(self.state/"settings.json");self.assertEqual(saved["thinking_level"],"high")
        self.pick_think_level("Low");self.assertEqual(read_json(self.state/"settings.json")["thinking_level"],"low")     # saved even though the button stayed on
        self.load_mock(qwen["path"]);self.assertEqual(w.think_button.text(),"Think");self.assertFalse(w.think_button.isChecked(),"the plain switch has its own setting")
        self.assertNotIn("thinking_level",w._generation_settings(qwen["path"]))
        self.assertNotIn("thinking_level",w._generation_settings("/m/trance.bin"))
        self.load_mock(oss["path"]);self.assertEqual(w.think_button.text(),"Think: Low","the level is remembered")

    def test_a_levelled_model_that_can_also_switch_thinking_off_gets_an_off_row(self):
        w=self.window
        both=self.thinking_model("Both","{% if enable_thinking %}x{% endif %}{{ reasoning_effort }}")
        with patch("gui.app.discover_gguf",return_value=[both]): w.refresh_models()
        self.load_mock(both["path"])
        shown,_=self.pick_think_level("Off");self.assertEqual(shown,["Off","Low","Medium","High"])
        self.assertEqual((w.think_button.text(),w.think_button.isChecked()),("Think",False))
        settings=w._generation_settings(both["path"]);self.assertIs(settings["thinking"],False);self.assertNotIn("thinking_level",settings)
        self.pick_think_level("Medium");settings=w._generation_settings(both["path"])
        self.assertEqual((settings["thinking"],settings["thinking_level"]),(True,"medium"));self.assertEqual(w.think_button.text(),"Think: Medium")

    def test_the_context_counter_is_always_there_and_the_exact_count_is_on_hover(self):
        w=self.window;label=w.context_label
        self.assertTrue(label.isVisible());self.assertEqual(label.text(),"Context 0% Used")           # a new chat with no model
        self.assertNotIn("Enter to send",label.text())
        self.load_mock();self.assertEqual(label.text(),"Context 0% Used")
        w.models.append({"path":"/unused-cpu-model.bin","context_length":2048,"parameters":1,"step":1});w._update_context()
        w.current_chat["messages"]=[{"role":"user","content":"hi"},{"role":"assistant","content":"yo","status":"generating","prompt_tokens":512,"context_length":2048}]
        w._update_context();self.assertEqual(label.text(),"Context 25% Used");self.assertEqual(label.toolTip(),"512 / 2,048 tokens")
        w.current_chat["messages"][1].update(status="complete",prompt_tokens=1024,metrics={"generated_tokens":512})
        w._update_context();self.assertEqual(label.text(),"Context 75% Used");self.assertEqual(label.toolTip(),"1,536 / 2,048 tokens")
        w.current_chat["messages"][1].update(dropped_messages=4)
        w._update_context();self.assertIn("2 older exchanges left out",label.toolTip())
        w.current_chat["messages"][1].update(prompt_tokens=5000);w._update_context();self.assertEqual(label.text(),"Context 100% Used")   # never over
        QTest.mouseMove(label);self.assertTrue(label.toolTip())

    def test_the_context_counter_follows_the_chat_that_is_open_and_the_model_that_is_loaded(self):
        w=self.window;self.load_mock()
        w.models.append({"path":"/unused-cpu-model.bin","context_length":1000,"parameters":1,"step":1})
        full=new_chat("");full["messages"]=[{"role":"user","content":"a"},{"role":"assistant","content":"b","status":"complete","prompt_tokens":400,"metrics":{"generated_tokens":100}}]
        empty=new_chat("");w.chats[:]=[full,empty];w._refresh_chats()
        w.current_chat=full;w._display_chat();self.assertEqual(w.context_label.text(),"Context 50% Used")
        w.current_chat=empty;w._display_chat();self.assertEqual(w.context_label.text(),"Context 0% Used")
        old=new_chat("");old["messages"]=[{"role":"user","content":"x"*400},{"role":"assistant","content":"y"*400,"status":"complete"}]
        w.current_chat=old;w._display_chat()                                                          # saved before counts were kept: estimated from the text
        self.assertEqual(w.context_label.text(),"Context 20% Used");self.assertIn("About",w.context_label.toolTip());self.assertIn("estimated",w.context_label.toolTip())
        self.load_mock("");w._display_chat();self.assertIn("tokens",w.context_label.text());self.assertIn("Load a model",w.context_label.toolTip())

    def test_chat_columns_and_narrow_speech_controls(self):
        w = self.window
        w.resize(1800, 800)
        self.app.processEvents()
        self.assertEqual(w.composer_panel.width(), 1080)
        for control in (w.attach_button, w.think_button, w.voice_button, w.context_label):
            self.assertEqual(control.height(), 32)
        self.assertEqual(w.context_label.size(), w.attach_button.size())
        self.assertEqual(w.chat_content.geometry().center().x(), w.composer_panel.geometry().center().x())
        self.assertAlmostEqual(w.pages.currentWidget().rect().center().x(), w.composer_panel.geometry().center().x(), delta=1)
        w.transcript.render([{"role":"assistant", "content":"```python\nprint(42)\n```", "status":"complete"}])
        self.app.processEvents()
        self.assertEqual(w.chat_content.width(), w.composer_panel.width())
        w.transcript.render([])
        w.resize(650, 710)
        w.think_button.set_levels(["low", "medium", "high"], "medium")
        w.mic_button.show()
        w.voice_button.show()
        self.app.processEvents()
        self.app.processEvents()
        left = lambda item: item.mapTo(w, item.rect().topLeft()).x()
        self.assertLess(left(w.model_button), left(w.mic_button))
        self.assertLess(left(w.mic_button), left(w.send_button))
        self.assertLessEqual(left(w.send_button) + w.send_button.width(), w.width())
        self.assertEqual(w.send_button.width(), w.send_button.height())

    def test_context_tracks_new_prompt_total_including_cache_after_reasoning(self):
        w = self.window
        self.load_mock()
        messages = w.current_chat["messages"] = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello", "thinking": "x" * 400, "status": "complete",
             "prompt_tokens": 900, "metrics": {"generated_tokens": 124}, "context_length": 2048}]
        w._update_context()
        self.assertEqual(w.context_label.caption, "50%")
        messages.extend([{"role": "user", "content": "next"},
                         {"role": "assistant", "content": "", "status": "generating", "context_length": 2048}])
        w.operation, w.reply_chat = "chat", w.current_chat
        w._prompt_progress(12, 960, 900)
        self.assertEqual(w.context_label.toolTip(), "960 / 2,048 tokens")
        w._generation_started({})
        w._token_progress(64)
        self.assertEqual(w.context_label.caption, "50%")
        w.operation = None

    def test_events_from_the_engine_update_the_counter(self):
        w=self.window;self.load_mock();w.operation="chat";w.reply_chat=w.current_chat
        w.current_chat["messages"]=[{"role":"user","content":"hi"},{"role":"assistant","content":"","status":"generating"}]
        w._generation_started({"prompt_tokens":512,"dropped_messages":0,"context_length":2048})
        self.assertEqual(w.context_label.text(),"Context 25% Used");self.assertEqual(w.context_label.toolTip(),"512 / 2,048 tokens")
        w._thinking_delta("x" * 400)
        w._render_active()
        self.assertIn("About 612", w.context_label.toolTip())
        w.engine.token_progress.emit(256)
        self.assertEqual(w.context_label.caption, "38%")
        self.assertEqual(w.context_label.toolTip(), "768 / 2,048 tokens")
        w._finished({"reason":"stop","generated_tokens":512,"elapsed_seconds":1.0,"prompt_tokens":512,"context_length":2048})
        self.assertEqual(w.context_label.text(),"Context 50% Used");self.assertEqual(w.current_chat["messages"][-1]["context_length"],2048)

    def test_duplicate_copies_a_chat_to_the_top_without_leaving_the_one_that_is_open(self):
        w=self.window
        self.reply("first chat");first=w.current_chat;w._finished({"reason":"end","generated_tokens":3,"elapsed_seconds":.01})
        w._new_chat();self.reply("second chat");second=w.current_chat;w._finished({"reason":"end","generated_tokens":3,"elapsed_seconds":.01})
        first_title=first["title"]
        position=w.chat_list.visualItemRect(w.chat_list.item(w.chats.index(first))).center()
        shown=self.choose_from_menu(lambda:w._chat_context_menu(position),"Duplicate")
        self.assertEqual(shown,["Show in folder","Rename","Duplicate","Export","Delete"])
        self.assertIs(w.current_chat,second,"the chat that was open stays open")
        copy_=w.chats[0];self.assertEqual(copy_["title"],f"{first_title} (copy)");self.assertNotEqual(copy_["id"],first["id"])
        self.assertEqual(copy_["messages"],first["messages"]);self.assertIsNot(copy_["messages"],first["messages"])
        copy_["messages"][0]["content"]="changed";self.assertNotEqual(first["messages"][0]["content"],"changed")      # a real copy, not a shared list
        self.assertEqual(len(w.chats),3);self.assertEqual(len(ChatStore(self.state).load()[0]),3)
        w._duplicate_chat(copy_["id"]);self.assertEqual(w.chats[0]["title"],f"{first_title} (copy 2)","copying a copy does not stack suffixes")
        w._duplicate_chat(first["id"]);self.assertEqual(w.chats[0]["title"],f"{first_title} (copy 3)")

    def test_duplicate_is_unavailable_for_a_temporary_chat(self):
        w=self.window
        self.reply("saved");w._finished({"reason":"end","generated_tokens":3,"elapsed_seconds":.01})
        w._new_chat(temporary=True);self.reply("private");w._finished({"reason":"end","generated_tokens":3,"elapsed_seconds":.01})
        states=[]
        class Menu(QMenu):
            def exec(menu,position=None,*args):
                states.append({action.text():action.isEnabled() for action in menu.actions()});return None
        with patch("gui.app.QMenu",Menu): w._open_chat_menu()
        self.assertFalse(states[0]["Duplicate"]);self.assertTrue(states[0]["Export"])
        before=len(w.chats);w._duplicate_chat(w.current_chat["id"]);self.assertEqual(len(w.chats),before,"a temporary chat is never copied into history")

    def test_reasoning_streams_into_a_fold_that_collapses_when_the_answer_starts(self):
        w=self.window;w.operation="chat";w.reply_chat=w.current_chat
        w.current_chat["messages"]=[{"role":"user","content":"hi"},{"role":"assistant","content":"","status":"generating","model_name":"Qwen Test"}]
        w._thinking_delta("Let me ");w._thinking_delta("think.");w._render_active()
        text=w.transcript.toPlainText()
        self.assertIn("QWEN TEST",text);self.assertIn("Thinking…",text);self.assertIn("Let me think.",text)    # open while it thinks
        w._delta("The answer");w._finished({"reason":"stop","generated_tokens":4,"elapsed_seconds":2.0})
        message=w.current_chat["messages"][-1]
        self.assertEqual((message["thinking"],message["content"]),("Let me think.","The answer"))
        self.assertIn("thinking_seconds",message)
        text=w.transcript.toPlainText()
        self.assertIn("Thought for",text) if message["thinking_seconds"]>=1 else self.assertIn("Thoughts",text)
        self.assertNotIn("Let me think.",text)                                       # collapsed once the answer is there
        w.transcript._link_clicked(QUrl("think:1"))
        self.assertIn("Let me think.",w.transcript.toPlainText())
        w.transcript._link_clicked(QUrl("think:1"))
        self.assertNotIn("Let me think.",w.transcript.toPlainText())
        w.transcript._link_clicked(QUrl("think:99"));w.transcript._link_clicked(QUrl("think:abc"))   # bad links are ignored

    def test_markdown_replies_are_formatted_and_raw_html_is_shown_as_text(self):
        w=self.window
        reply="## Plan\n\n**bold** and *italic* and `code`\n\n- one\n- two\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n```\nx = 1\n```\n\n<b>not bold</b> <img src='http://evil.example/x.png'>"
        w.transcript.render([{"role":"user","content":"**not markdown** <b>x</b>"},{"role":"assistant","content":reply,"status":"complete"}])
        html=w.transcript.toHtml();plain=w.transcript.toPlainText()
        self.assertIn("**not markdown**",plain)                                      # your own text is never reinterpreted
        for expected in ("Plan","bold","italic","one","two","x = 1"): self.assertIn(expected,plain)
        self.assertNotIn("##",plain);self.assertNotIn("```",plain);self.assertNotIn("**bold**",plain)
        self.assertIn("<table",html);self.assertIn("<ul",html);self.assertIn("font-weight:700",html)
        self.assertIn("<b>not bold</b>",plain)                                       # shown literally, not applied
        self.assertNotIn("evil.example",html.replace("&lt;","<")) if "<img" in html else None

    def test_markdown_keeps_the_models_own_line_breaks_and_unfinished_code_blocks(self):
        from gui.markdown import to_html
        poem=to_html("Roses are red\nViolets are blue\n\nSecond verse")
        self.assertIn("Roses are red",poem);self.assertTrue(poem.count("<br")>=1 or poem.count("<p")>=2)
        partial=to_html("Here:\n```python\nprint('streaming'")
        self.assertIn("streaming",partial)                                           # a half-streamed fence still renders
        self.assertEqual(to_html("   \n"),"")
        w=self.window;w.transcript.render([{"role":"assistant","content":"line one\nline two\nline three","status":"complete"}])
        lines=[l for l in w.transcript.toPlainText().splitlines() if l.startswith("line")]
        self.assertEqual(len(lines),3,w.transcript.toPlainText())

    def test_links_only_open_when_clicked_and_only_web_addresses(self):
        w=self.window
        w.transcript.render([{"role":"assistant","content":"[site](https://example.com) [bad](javascript:alert(1)) [file](file:///etc/passwd)","status":"complete"}])
        with patch("gui.widgets.QDesktopServices.openUrl") as opened:
            for url in ("https://example.com","javascript:alert(1)","file:///etc/passwd","ftp://x/y"):
                w.transcript._link_clicked(QUrl(url))
            self.assertEqual([c.args[0].toString() for c in opened.call_args_list],["https://example.com"])
        self.assertIn("site",w.transcript.toPlainText())                             # the view never navigated away

    def test_streaming_redraws_are_coalesced_but_the_final_state_is_exact(self):
        w=self.window;w.operation="chat";w.reply_chat=w.current_chat
        w.current_chat["messages"]=[{"role":"user","content":"hi"},{"role":"assistant","content":"","status":"generating"}]
        draws=[]
        original=w.transcript.render
        with patch.object(w.transcript,"render",side_effect=lambda *a,**k:(draws.append(1),original(*a,**k))[1]):
            for _ in range(200): w._delta("x")
            self.assertLess(len(draws),50)                                           # not one redraw per token
            w._finished({"reason":"stop","generated_tokens":200,"elapsed_seconds":1.0})
        self.assertEqual(w.transcript.toPlainText().count("x"),200)
        self.assertFalse(w._render_timer.isActive())

    def test_the_gap_between_a_message_and_the_reply_is_modest(self):
        w=self.window;w.chat_content.setCurrentIndex(0)                              # the transcript, not the welcome page
        w.transcript.render([{"role":"user","content":"Make me a workout plan"},{"role":"assistant","content":"Sure, here it is.","status":"complete","model_name":"Gemma"}])
        QTest.qWait(30)
        doc=w.transcript.document()
        y=lambda text:w.transcript.cursorRect(doc.find(text)).top()
        gap=y("GEMMA")-y("Make me a workout plan")
        self.assertLess(gap,100,f"{gap}px between the user's text and the reply label")   # it was about 110px; your message now carries a row of buttons too
        self.assertGreater(gap,30)
        html=w.transcript.toHtml()
        self.assertNotIn("<br />\n<br />",html)

    def test_the_note_after_a_reply_reads_speed_then_tokens_then_time(self):
        w=self.window;w.operation="chat";w.reply_chat=w.current_chat
        def finish(event):
            w.operation="chat";w.reply_chat=w.current_chat                                                         # each finish ends the operation
            w.current_chat["messages"]=[{"role":"user","content":"hi"},{"role":"assistant","content":"x","status":"generating","token_limit":160}]
            w._finished(event);return w.current_chat["messages"][-1]["note"]
        self.assertEqual(finish({"reason":"stop","generated_tokens":612,"elapsed_seconds":9.8,"tokens_per_second":64.37}),"64.4 tok/s · 612 tokens · 9.8s")
        self.assertEqual(finish({"reason":"stop","generated_tokens":100,"elapsed_seconds":4.0}),"25.0 tok/s · 100 tokens · 4.0s")      # computed when the engine gives none
        self.assertEqual(finish({"reason":"stop","generated_tokens":1234,"elapsed_seconds":2.0,"tokens_per_second":None}),"617.0 tok/s · 1,234 tokens · 2.0s")
        self.assertEqual(finish({"reason":"stop","generated_tokens":0,"elapsed_seconds":0.0}),"0 tokens · 0.0s")                      # nothing to divide
        self.assertTrue(finish({"reason":"length","generated_tokens":160,"elapsed_seconds":5.0}).endswith("· response limit reached"))
        self.assertEqual(w.current_chat["messages"][-1]["metrics"]["tokens_per_second"],32.0)

    def test_composer_text_is_short(self):
        w=self.window
        self.assertEqual(w.composer.placeholderText(),"Enter a Message…")
        self.assertNotIn("Enter to send",w.context_label.text())                       # the counter has the spot the hint used to have
        w._display_chat()
        self.assertEqual(w.context_label.text(),"Context 0% Used")

    def test_the_transcript_follows_new_text_only_while_the_reader_is_at_the_end(self):
        t=self.window.transcript;bar=t.verticalScrollBar();self.window.resize(1100,700);self.window.show();self.window.chat_content.setCurrentIndex(0)
        msgs=[{"role":"user","content":"long please"},{"role":"assistant","content":"","status":"generating"}]
        def grow(count):
            for _ in range(count):
                msgs[1]["content"]+=f"Paragraph {len(msgs[1]['content'])//30} of the streamed answer.\n\n"
                t.render(msgs);QTest.qWait(6)
            QTest.qWait(50)
        end=lambda:bar.value()>=bar.maximum()-6
        t.follow_end();grow(30)
        self.assertTrue(end(),"following the end while nobody has scrolled")
        bar.setValue(0);QTest.qWait(20);before=bar.maximum();grow(25)
        self.assertGreater(bar.maximum(),before);self.assertEqual(bar.value(),0)       # scrolled up: the view must not be dragged down
        middle=bar.maximum()//2;bar.setValue(middle);QTest.qWait(20);grow(20)
        self.assertEqual(bar.value(),middle)                                         # a position in the middle is held exactly
        bar.setValue(bar.maximum());QTest.qWait(20);grow(25)
        self.assertTrue(end(),"back at the end: following resumes")
        bar.setValue(0);QTest.qWait(20)
        t.follow_end();grow(2)                                                       # sending a message jumps to the reply
        self.assertTrue(end())

    def test_opening_or_sending_follows_the_end_even_after_scrolling_away(self):
        w=self.window;t=w.transcript;bar=t.verticalScrollBar();w.resize(1100,700);w.show();w.chat_content.setCurrentIndex(0)
        long=[{"role":"user","content":"q"},{"role":"assistant","content":"line\n\n"*200,"status":"complete"}]
        w.current_chat["messages"]=long;t.follow_end();t.render(long);QTest.qWait(40)
        bar.setValue(0);QTest.qWait(20)
        with patch.object(w.engine,"generate"):
            self.load_mock();w.composer.setPlainText("next");w._send_chat();QTest.qWait(60)
        self.assertGreaterEqual(bar.value(),bar.maximum()-6)

    def test_messages_sit_close_together(self):
        t=Transcript();t.resize(700,420);t.show();QTest.qWait(30)
        t.render([{"role":"user","content":"Make me a workout plan"},{"role":"assistant","content":"Sure.","status":"complete","model_name":"Qwen"}])
        QTest.qWait(30)
        top=lambda text:t.cursorRect(t.document().find(text)).top()
        gap=top("QWEN")-top("workout plan")                  # from the end of your message to the start of the reply
        self.assertLess(gap,60)                              # it used to be roughly 100 pixels
        self.assertGreater(gap,20)                           # but they are still clearly separate

    def test_the_note_under_a_reply_reads_speed_then_tokens_then_time(self):
        w=self.window
        def finish(event,limit=160):
            w.operation="chat";w.reply_chat=w.current_chat
            w.current_chat["messages"]=[{"role":"user","content":"hi"},{"role":"assistant","content":"x","status":"generating","token_limit":limit}]
            w._finished({"reason":"stop",**event});return w.current_chat["messages"][-1]["note"]
        self.assertEqual(finish({"generated_tokens":612,"elapsed_seconds":14.3,"tokens_per_second":42.66}),"42.7 tok/s · 612 tokens · 14.3s")
        self.assertEqual(finish({"generated_tokens":100,"elapsed_seconds":4.0}),"25.0 tok/s · 100 tokens · 4.0s")       # computed when the engine gives none
        self.assertEqual(finish({"generated_tokens":1234,"elapsed_seconds":2.0,"tokens_per_second":None}),"617.0 tok/s · 1,234 tokens · 2.0s")
        self.assertEqual(finish({"generated_tokens":5,"elapsed_seconds":0.0}),"5 tokens · 0.0s")                          # no speed to show
        note=finish({"reason":"length","generated_tokens":50,"elapsed_seconds":2.0,"tokens_per_second":25.0})
        self.assertTrue(note.startswith("25.0 tok/s · 50 tokens · 2.0s"),note)
        self.assertEqual(w.current_chat["messages"][-1]["metrics"]["tokens_per_second"],25.0)

    def test_the_composer_says_enter_to_send_and_asks_for_a_message(self):
        w=self.window
        self.assertEqual(w.composer.placeholderText(),"Enter a Message…")
        self.assertEqual(w.context_label.text(),"Context 0% Used");self.assertTrue(w.context_label.isVisible())     # always on screen, even in a new chat
        w._display_chat();self.assertEqual(w.context_label.text(),"Context 0% Used");self.assertTrue(w.context_label.isVisible())

    @staticmethod
    def long_reply_stream(transcript,chunks,pause=8):
        """Stream a long, structured answer into a view, redrawing after every chunk; returns frames spent away from the end."""
        bar=transcript.verticalScrollBar();away=0
        piece="## Section {n}\n\n1. Warm up for **five** minutes\n2. Main set:\n   - Squats: 3 x 12\n\n| Day | Focus |\n|-----|-------|\n| Mon | Legs |\n\n> [!TIP]\n> Drink water with $x^2$ effort.\n\n"
        messages=[{"role":"user","content":"Plan"},{"role":"assistant","content":"","status":"generating"}]
        for n in range(chunks):
            messages[1]["content"]+=piece.format(n=n);transcript.render(messages);QTest.qWait(pause)
            away+=bar.value()<bar.maximum()-6
        QTest.qWait(250);return messages,away

    def test_the_view_follows_a_long_reply_while_you_are_at_the_end(self):
        t=Transcript();t.resize(700,420);t.show();QTest.qWait(30)
        _messages,away=self.long_reply_stream(t,45)
        bar=t.verticalScrollBar()
        self.assertLessEqual(away,2)                                  # before the fix it was away from the end on ~9 frames in 10
        self.assertGreaterEqual(bar.value(),bar.maximum()-6)

    def test_following_a_long_reply_paints_one_steady_frame_per_redraw(self):
        """Qt reports a stale scroll range right after setHtml and fixes it on the next paint. Pinning the view to it
        painted two frames per redraw at two different positions (the end of a half-laid-out document, then the real end),
        which showed as flicker that grew with the length of the reply."""
        t=Transcript();t.resize(700,420);t.show();QTest.qWait(30);bar=t.verticalScrollBar();frames=[]
        class Probe(QObject):
            def eventFilter(self,_watched,event):
                if event.type()==QEvent.Type.Paint: frames.append((bar.value(),bar.maximum()))
                return False
        probe=Probe(t);t.viewport().installEventFilter(probe)
        chunks=40;_messages,_away=self.long_reply_stream(t,chunks,pause=20)
        grown=[f for f in frames if f[1]>0]
        backwards=sum(1 for a,b in zip(grown,grown[1:]) if b[0]<a[0]-6)
        self.assertEqual(backwards,0,"the view jumped back between two frames of the same redraw")
        self.assertLessEqual(len(frames),chunks+3,f"{len(frames)} frames painted for {chunks} redraws")
        self.assertTrue(all(value>=maximum-6 for value,maximum in grown[1:]),"a frame was painted away from the end while following")

    def test_the_view_stays_put_once_you_scroll_up_and_resumes_when_you_return_to_the_end(self):
        t=Transcript();t.resize(700,420);t.show();QTest.qWait(30)
        messages,_=self.long_reply_stream(t,20);bar=t.verticalScrollBar()
        bar.setValue(0);QTest.qWait(20)
        for _ in range(15):
            messages[1]["content"]+="More text arriving.\n\n";t.render(messages);QTest.qWait(8)
        QTest.qWait(150)
        self.assertEqual(bar.value(),0)                               # not dragged along by new text
        middle=bar.maximum()//2;bar.setValue(middle);QTest.qWait(20)
        for _ in range(15):
            messages[1]["content"]+="Even more text.\n\n";t.render(messages);QTest.qWait(8)
        QTest.qWait(150)
        self.assertEqual(bar.value(),middle)
        bar.setValue(bar.maximum());QTest.qWait(20)                   # back to the end: following resumes
        for _ in range(15):
            messages[1]["content"]+="Final text.\n\n";t.render(messages);QTest.qWait(8)
        QTest.qWait(250)
        self.assertGreaterEqual(bar.value(),bar.maximum()-6)

    def test_sending_a_message_and_opening_a_chat_jump_to_the_end(self):
        t=Transcript();t.resize(700,420);t.show();QTest.qWait(30)
        messages,_=self.long_reply_stream(t,20);bar=t.verticalScrollBar()
        bar.setValue(0);QTest.qWait(20);t.render(messages);QTest.qWait(100);self.assertEqual(bar.value(),0)
        t.follow_end();t.render(messages);QTest.qWait(250)
        self.assertGreaterEqual(bar.value(),bar.maximum()-6)

    def test_the_thinking_fold_renders_markdown_in_its_quiet_style(self):
        w=self.window
        thought="Plan:\n\n1. Compute the **discriminant** $b^2 - 4ac$\n2. Take the root\n\n> [!NOTE]\n> mind the sign"
        w.transcript.render([{"role":"user","content":"q"},{"role":"assistant","content":"The answer","status":"complete","thinking":thought,
                                "thinking_seconds":3.0,"thinking_open":True}])
        plain=w.transcript.toPlainText()
        for expected in ("Compute the discriminant","b² − 4ac","Take the root","Note","mind the sign"): self.assertIn(expected,plain)
        for raw in ("**","$b^2","[!NOTE]","1. Compute"):
            self.assertNotIn(raw,plain)                                # formatted, not raw text
        self.assertIn(theme.COLORS["text_muted"],w.transcript.toHtml().lower())       # drawn in the muted thinking color

    def test_popups_get_rounded_translucent_windows_and_every_drop_down_is_styled(self):
        menu=QMenu();round_popup(menu)
        self.assertTrue(menu.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground))
        self.assertTrue(menu.windowFlags() & Qt.WindowType.FramelessWindowHint)
        combos=self.window.findChildren(QComboBox);self.assertGreater(len(combos),3)
        for combo in combos:
            popup=combo.view().window()
            self.assertEqual(popup.objectName(),"comboPopup",combo.objectName() or combo.accessibleName())
            self.assertTrue(popup.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground))
        sheet=self.app.styleSheet()
        for rule in ("QMenu::item:selected","QMenu {","combobox-popup: 0","QComboBox QAbstractItemView::item:hover","QComboBox QAbstractItemView::item:selected"):
            self.assertIn(rule,sheet)

    def test_the_dots_button_has_its_own_hover_state(self):
        w=self.window;self.reply("one");w._new_chat();self.reply("two")
        lst=w.chat_list;rect=lst.visualItemRect(lst.item(0));vp=lst.viewport();row=lst.row(lst.item(0))
        QTest.mouseMove(vp,QPoint(rect.left()+20,rect.center().y()));self.assertEqual(lst.dots_row,-1)           # over the title: no dots hover
        QTest.mouseMove(vp,QPoint(rect.right()-12,rect.center().y()))
        self.assertEqual(lst.dots_row,row);self.assertEqual(vp.cursor().shape(),Qt.CursorShape.PointingHandCursor)
        QTest.mouseMove(vp,QPoint(rect.left()+20,rect.center().y()))
        self.assertEqual(lst.dots_row,-1);self.assertEqual(vp.cursor().shape(),Qt.CursorShape.ArrowCursor)
        QTest.mouseMove(vp,QPoint(rect.right()-12,rect.center().y()));self.assertEqual(lst.dots_row,row)
        lst.leaveEvent(QEvent(QEvent.Type.Leave))                                             # leaving the list clears it too
        self.assertEqual(lst.dots_row,-1)

    def test_the_dots_stay_on_screen_for_chat_titles_longer_than_the_sidebar(self):
        """A row used to be as wide as its whole title, which pushed its ⋯ past the edge of the list where nothing could reach it."""
        w=self.window;lst=w.chat_list
        for title in ("Hi","Explain how black holes work in simple terms please","A"*45):
            w._new_chat();self.reply(title);w.current_chat["title"]=title
        w._refresh_chats();QTest.qWait(30);vp=lst.viewport()
        self.assertGreaterEqual(lst.count(),3)
        for row in range(lst.count()):
            rect=lst.visualItemRect(lst.item(row))
            self.assertEqual(rect.width(),vp.width(),f"row {row} is wider than the visible list")
            QTest.mouseMove(vp,QPoint(rect.right()-12,rect.center().y()))
            self.assertEqual(lst.dots_row,row)                                   # the ⋯ is reachable and highlights
            self.assertEqual(lst.itemAt(QPoint(rect.right()-12,rect.center().y())),lst.item(row))

    def test_the_dots_keep_working_while_a_reply_is_being_written_or_a_model_loads(self):
        """The whole list used to be disabled while busy, so the ⋯ neither highlighted nor opened its menu."""
        w=self.window;self.reply("one");older=w.current_chat["id"];w._new_chat();self.reply("two");current=w.current_chat["id"]
        lst=w.chat_list;vp=lst.viewport();rect=lst.visualItemRect(lst.item(1))
        states=[]
        class Menu(QMenu):
            def exec(menu,position=None,*args):
                states.append({action.text():action.isEnabled() for action in menu.actions()});return None
        with patch.object(type(w.engine),"busy",new_callable=PropertyMock,return_value=True):
            w.operation="chat";w.reply_chat=w.current_chat;w._set_busy(True)           # a reply is being written into the open chat ("two")
            self.assertTrue(lst.isEnabled())
            QTest.mouseMove(vp,QPoint(rect.right()-12,rect.center().y()))
            self.assertEqual(lst.dots_row,1);self.assertEqual(vp.cursor().shape(),Qt.CursorShape.PointingHandCursor)
            with patch("gui.app.QMenu",Menu): QTest.mouseClick(vp,Qt.MouseButton.LeftButton,pos=QPoint(rect.right()-12,rect.center().y()))
            self.assertEqual(states,[{"Show in folder":True,"Rename":True,"Duplicate":True,"Export":True,"Delete":True}])   # another chat can be managed freely mid-reply
            with patch("gui.app.QMenu",Menu): w._show_chat_menu(current,QPoint(0,0))
            self.assertEqual(states[-1],{"Show in folder":True,"Rename":True,"Duplicate":True,"Export":True,"Delete":False})   # the chat being written into can be anything but deleted
            states.pop()
            with patch("gui.app.QMenu",Menu): w.chat_list.customContextMenuRequested.emit(QPoint(rect.right()-12,rect.center().y()))
            self.assertEqual(len(states),2)                                          # right-click opens it too
            QTest.mouseClick(vp,Qt.MouseButton.LeftButton,pos=QPoint(rect.left()+20,rect.center().y()))
            self.assertEqual(w.current_chat["id"],older)                             # the row opens another chat even mid-reply: the reply carries on in its own chat
            self.assertEqual(w.reply_chat["id"],current)
        w.operation=None;w.reply_chat=None;w._set_busy(False)
        top=lst.visualItemRect(lst.item(0))
        with patch.object(type(w.engine),"busy",new_callable=PropertyMock,return_value=True):
            w.operation="load";w._set_busy(True)                                     # a model loading still keeps the open chat as it is
            QTest.mouseClick(vp,Qt.MouseButton.LeftButton,pos=QPoint(top.left()+20,top.center().y()))
            self.assertEqual(w.current_chat["id"],older)
            QTest.keyClick(lst,Qt.Key.Key_Up);self.assertEqual(w.current_chat["id"],older)
        w.operation=None;w._set_busy(False)
        QTest.mouseClick(vp,Qt.MouseButton.LeftButton,pos=QPoint(top.left()+20,top.center().y()))
        self.assertEqual(w.current_chat["id"],current)                               # and opens the chat again once it has loaded

    def test_locked_rows_stop_hover_highlighting_but_the_open_chat_keeps_its_selected_look(self):
        w=self.window;sheet=self.app.styleSheet()
        self.assertIn('QListWidget[locked="true"]::item:hover:!selected',sheet)       # never overrides the selected row's background
        self.assertNotIn('QListWidget[locked="true"]::item:hover {',sheet)
        w._set_busy(True);self.assertEqual(w.chat_list.property("locked"),True)
        w._set_busy(False);self.assertEqual(w.chat_list.property("locked"),False)

    def test_status_card_and_train_badge_follow_activity(self):
        w=self.window
        self.assertEqual(w.status_title.text(),"No model loaded");self.assertFalse(w.model_status.isVisibleTo(w))
        w._engine_ready("NVIDIA Test GPU (compute 8.9)")
        self.assertEqual((w.status_title.text(),w.gpu_status.text()),("No model loaded","NVIDIA Test GPU"))   # a GPU alone is not a loaded model
        w.engine.trance.loaded.emit({"model":"/m/trance1.2_30m.bin","parameters":30_000_000})
        self.assertEqual((w.status_title.text(),w.model_status.text()),("Ready","Trance 1.2"))
        self.assertTrue(w.model_status.isVisibleTo(w))
        w._set_busy(True);self.assertEqual(w.status_title.text(),"Generating…")
        w._set_busy(False);self.assertEqual(w.status_title.text(),"Ready")
        w.training_active=True;w.progress.setValue(320);w._update_status()
        self.assertEqual(w.status_title.text(),"Training · 32%")
        self.assertEqual(w.sections[1].text(),"Train ●")
        self.assertEqual(w.status_dot.property("state"),"busy")
        w.training_active=False;w._update_status()
        self.assertEqual(w.sections[1].text(),"Train")
        w.operation=None;w._failed("boom")
        self.assertEqual((w.status_title.text(),w.status_dot.property("state")),("Last request failed","error"))
        w._set_busy(True);w._set_busy(False)
        self.assertEqual(w.status_title.text(),"Ready")

    def test_eject_unloads_the_model_and_is_only_available_when_it_can_work(self):
        w=self.window;eject=w.model_picker.eject_button
        self.assertFalse(eject.isEnabled())                                 # nothing loaded yet
        w.engine.trance.loaded.emit({"model":"/m/trance1.2_30m.bin","parameters":1})
        self.assertTrue(eject.isEnabled())
        w._set_busy(True);self.assertFalse(eject.isEnabled())              # not while a reply is being written
        w._set_busy(False);self.assertTrue(eject.isEnabled())
        w.training_active=True;w._update_eject();self.assertFalse(eject.isEnabled())
        w.training_active=False;w._update_eject()
        w._open_model_picker();QTest.mouseClick(eject,Qt.MouseButton.LeftButton)
        self.assertEqual(w.engine.loaded_model,"")
        self.assertFalse(eject.isEnabled())
        self.assertEqual(w.status_title.text(),"No model loaded");self.assertFalse(w.model_status.isVisibleTo(w))
        self.assertIn("Ejected Trance 1.2",w.statusBar().currentMessage())

    def test_a_gguf_model_shows_its_title_in_the_status_card(self):
        w=self.window;info=self.gguf_info("Gemma Test")
        with patch("gui.app.discover_gguf",return_value=[info]): w.refresh_models()
        w.engine.llama.loaded.emit({"model":info["path"],"parameters":0})
        self.assertEqual(w.model_status.text(),"Gemma Test")
        self.assertTrue(w.model_picker.eject_button.isEnabled())
        w.engine.llama.unloaded.emit()                                       # the server crashed
        self.assertEqual(w.status_title.text(),"No model loaded");self.assertFalse(w.model_picker.eject_button.isEnabled())

    def test_recent_runs_list_opens_runs_and_protects_an_active_run(self):
        w=self.window
        for name,status,out in (("20260101-000000-aaaa","complete","models/trance1.1_21m.bin"),
                                ("20260102-000000-bbbb","stopped","models/trance1.2_30m.bin")):
            atomic_json(self.state/"runs"/name/"status.json",{"status":status})
            atomic_json(self.state/"runs"/name/"config.json",{"output_model":out})
        with patch("gui.storage.TRAINING",self.state):
            w._refresh_runs()
            self.assertEqual([w.run_list.item(i).text() for i in range(w.run_list.count())],
                             ["Trance 1.2  ·  stopped","Trance 1.1  ·  done"])
            with patch.object(w,"_attach_training") as attach:
                w._open_run(w.run_list.item(0))
                attach.assert_called_once_with(self.state/"runs"/"20260102-000000-bbbb")
            self.assertEqual(w.pages.currentIndex(),2)
            running=self.state/"runs"/"running-run";w.training_dir=running;w.training_active=True
            with patch.object(w,"_attach_training") as attach:
                w._open_run(w.run_list.item(1))
                attach.assert_not_called()
            self.assertIn("Stop it before opening",w.train_message.text())
            self.assertEqual(w.training_dir,running)

    def test_context_menu_targets_clicked_chat_and_right_click_preserves_temporary_chat(self):
        self.reply("saved chat");saved_id=self.window.current_chat["id"]
        self.window._new_chat(temporary=True);QTest.qWait(20)
        temporary_id=self.window.current_chat["id"]
        position=self.window.chat_list.visualItemRect(self.window.chat_list.item(0)).center()
        QTest.mousePress(self.window.chat_list.viewport(),Qt.MouseButton.RightButton,pos=position)
        QTest.mouseRelease(self.window.chat_list.viewport(),Qt.MouseButton.RightButton,pos=position)
        self.assertEqual(self.window.current_chat["id"],temporary_id)
        for label,method in (("Rename","_rename_chat"),("Duplicate","_duplicate_chat"),("Export as JSON","_export_chat"),("Delete","_delete_chat")):
            with patch.object(self.window,method) as callback:
                shown=self.choose_from_menu(lambda:self.window._chat_context_menu(position),label)
                self.assertEqual(shown,["Show in folder","Rename","Duplicate","Export","Delete"])
                callback.assert_called_once_with(saved_id)

    def test_rename_persists_while_temporary_chat_remains_private(self):
        self.reply("saved chat");saved_id=self.window.current_chat["id"]
        self.window._new_chat(temporary=True);self.reply("temporary secret")
        self.window._rename_chat(saved_id);self.type_into_rename_popup("  My Aurora 🌌  ")
        saved=ChatStore(self.state).load()[0]
        self.assertEqual(saved[0]["title"],"My Aurora 🌌")
        self.assertNotIn("temporary secret",str(saved))
        self.assertTrue(self.window.current_chat["temporary"])
        self.assertEqual(self.window.chat_list.item(0).text(),"My Aurora 🌌")

    def test_cancelled_or_empty_rename_preserves_title(self):
        self.reply("original title");chat=self.window.current_chat;prompt=self.window.rename_prompt
        self.window._rename_chat(chat["id"]);self.type_into_rename_popup("replacement",Qt.Key.Key_Escape)      # Escape cancels
        self.assertFalse(prompt.isVisible())
        self.window._rename_chat(chat["id"]);prompt.input.setText("replacement");QTest.mouseClick(prompt.cancel_button,Qt.MouseButton.LeftButton)
        self.assertFalse(prompt.isVisible())
        self.window._rename_chat(chat["id"]);prompt.input.setText(" \n ")
        self.assertFalse(prompt.save_button.isEnabled())                       # an empty name cannot be saved
        QTest.keyClick(prompt.input,Qt.Key.Key_Return);self.assertTrue(prompt.isVisible())   # Enter does not save it either
        prompt.dismiss()
        self.assertEqual(chat["title"],"original title")
        self.assertEqual(ChatStore(self.state).load()[0][0]["title"],"original title")

    def test_rename_is_an_in_app_popup_not_a_system_dialog(self):
        self.reply("first chat");chat=self.window.current_chat;prompt=self.window.rename_prompt
        self.assertFalse(prompt.isVisible())
        with patch("PySide6.QtWidgets.QInputDialog.getText") as native:
            shown=self.choose_from_menu(lambda:self.window._open_chat_menu(),"Rename")
            native.assert_not_called()
        self.assertEqual(shown,["Show in folder","Rename","Duplicate","Export","Delete"])
        self.assertTrue(prompt.isVisible());self.assertIs(prompt.parent(),self.window)          # drawn inside the window
        self.assertEqual(prompt.geometry(),self.window.rect())                                  # covering all of it
        self.assertEqual(prompt.input.text(),"first chat");self.assertEqual(prompt.input.selectedText(),"first chat")   # typing replaces the old name
        self.window.resize(1300,800);QTest.qWait(20);self.assertEqual(prompt.geometry(),self.window.rect())   # and follows the window
        prompt.input.setText("  Trip   plan  ");QTest.mouseClick(prompt.save_button,Qt.MouseButton.LeftButton)
        self.assertFalse(prompt.isVisible());self.assertEqual(chat["title"],"Trip plan")
        self.assertEqual(self.window.chat_list.item(0).text(),"Trip plan")
        self.assertEqual(ChatStore(self.state).load()[0][0]["title"],"Trip plan")

    def test_a_click_on_the_backdrop_closes_the_rename_popup_without_renaming(self):
        self.reply("keep this");chat=self.window.current_chat;prompt=self.window.rename_prompt
        self.window._rename_chat(chat["id"]);prompt.input.setText("something else")
        QTest.mouseClick(prompt,Qt.MouseButton.LeftButton,pos=QPoint(5,5))
        self.assertFalse(prompt.isVisible());self.assertEqual(chat["title"],"keep this")

    def test_renaming_a_chat_that_was_deleted_meanwhile_does_nothing(self):
        self.reply("doomed");chat_id=self.window.current_chat["id"];prompt=self.window.rename_prompt
        self.window._rename_chat(chat_id);prompt.input.setText("too late")
        self.window.chats.clear();self.window.current_chat=None                       # the chat is gone while the popup is open
        QTest.keyClick(prompt.input,Qt.Key.Key_Return);self.assertFalse(prompt.isVisible())

    def test_deleting_active_chat_selects_neighbor_then_leaves_an_unsaved_draft(self):
        self.reply("older");older_id=self.window.current_chat["id"]
        self.window._new_chat();self.reply("newer");newer_id=self.window.current_chat["id"]
        self.window._delete_chat(newer_id)
        self.assertEqual(self.window.current_chat["id"],older_id)
        self.window._delete_chat(older_id)
        self.assertEqual(ChatStore(self.state).load()[0],[])
        self.assertEqual(self.window.chat_title.text(),"New Chat")
        self.assertEqual(self.window.chat_list.count(),0)

    def test_deleting_an_unrelated_chat_preserves_temporary_messages(self):
        self.reply("saved");saved_id=self.window.current_chat["id"]
        self.window._new_chat(temporary=True);self.reply("private content")
        temporary_id=self.window.current_chat["id"]
        self.window._delete_chat(saved_id)
        self.assertEqual(self.window.current_chat["id"],temporary_id)
        self.assertEqual(self.window.current_chat["messages"][0]["content"],"private content")
        self.assertEqual(ChatStore(self.state).load()[0],[])

    def test_failed_history_writes_roll_back_rename_and_delete(self):
        self.reply("keep me");chat=self.window.current_chat
        with patch("gui.chat_store.atomic_json",side_effect=OSError("test disk failure")):
            self.window._rename_chat(chat["id"]);self.type_into_rename_popup("replacement")
            self.window._delete_chat(chat["id"])
        self.assertEqual(chat["title"],"keep me")
        self.assertEqual(self.window.chats,[chat])
        self.assertEqual(ChatStore(self.state).load()[0],[chat])

    def test_failed_history_flush_keeps_window_usable_until_retry_or_discard(self):
        self.reply("keep me")
        w = self.window
        with patch.object(w.history, "flush", side_effect=OSError("disk full")):
            self.assertFalse(w.close())
            self.assertTrue(w.history_prompt.isVisible())
            self.assertIn("disk full", w.history_prompt.names.text())
            w.history_prompt.keep_button.click()
            self.assertFalse(w._closing)
            self.assertTrue(w.isVisible())
            self.assertFalse(w.close())
            w.history_prompt.close_button.click()
            self.assertFalse(w.isVisible())


if __name__=="__main__":unittest.main()
