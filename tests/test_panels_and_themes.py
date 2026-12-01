"""The Black and White themes, and the Chat screen's hideable side panels and narrower minimum width.

CPU-only: no engine process is started.
"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QPushButton

from gui import theme
from gui.app import MainWindow
from gui.settings import ThemePreview
from gui.storage import atomic_json, new_chat, read_json
from gui.widgets import STYLE, ReflowRow

PAGES = ("chat", "compare", "training", "configs", "docs", "settings", "runtimes", "my models", "find models")
HALF_OF_1920 = 960


def _luminance(color: str) -> float:
    channels = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(a: str, b: str) -> float:
    high, low = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


class ThemeDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def tearDown(self):
        theme.apply_palette("teal")

    def test_black_and_white_join_the_original_three(self):
        self.assertEqual(list(theme.PALETTES), ["teal", "indigo", "amber", "black", "white"])
        self.assertEqual(set(theme.PALETTE_INFO), set(theme.PALETTES))
        self.assertEqual(theme.DEFAULT_PALETTE, "teal")

    def test_every_palette_is_a_complete_set_of_tokens(self):
        reference = set(theme.PALETTES["teal"])
        for name, palette in theme.PALETTES.items():
            self.assertEqual(set(palette), reference, name)
        # every token reaches the live colors, so a palette can change anything the app paints
        for name in theme.PALETTES:
            theme.apply_palette(name)
            for token, value in theme.PALETTES[name].items(): self.assertEqual(theme.COLORS[token], value, (name, token))

    def test_switching_back_leaves_nothing_of_the_previous_theme(self):
        theme.apply_palette("white"); theme.apply_palette("teal")
        self.assertEqual(theme.COLORS, theme.PALETTES["teal"])

    def test_the_original_themes_are_unchanged(self):
        teal = theme.PALETTES["teal"]
        for token, value in (("base", "#070b14"), ("surface", "#0e1624"), ("accent", "#4fd1c5"), ("text", "#e6edf7"),
                             ("selection", "#2b4a7a"), ("overlay", "rgba(3, 6, 12, 0.68)"), ("table_header", teal["raised"]), ("table_edge", "")):
            self.assertEqual(teal[token], value, token)

    def test_black_is_dark_and_white_is_light_and_both_are_grayscale(self):
        self.assertLess(_luminance(theme.PALETTES["black"]["base"]), 0.01)
        self.assertGreater(_luminance(theme.PALETTES["white"]["base"]), 0.95)
        for name in ("black", "white"):
            palette = theme.PALETTES[name]
            for token in ("base", "surface", "raised", "control", "hover", "pressed", "border", "border_strong", "border_hover",
                          "text", "text_muted", "text_subtle", "text_disabled", "accent", "accent_hi", "accent_2", "on_accent",
                          "selected_bg", "selection"):
                r, g, b = (palette[token][i:i + 2] for i in (1, 3, 5))
                self.assertEqual(r, g, (name, token)); self.assertEqual(g, b, (name, token))

    def test_text_is_readable_in_every_theme(self):
        for name, p in theme.PALETTES.items():
            for surface in ("base", "surface", "raised", "control"):
                self.assertGreaterEqual(contrast(p["text"], p[surface]), 7, (name, "text", surface))
                self.assertGreaterEqual(contrast(p["text_muted"], p[surface]), 4.5, (name, "text_muted", surface))
            self.assertGreaterEqual(contrast(p["on_accent"], p["accent"]), 4.5, (name, "button text"))
            self.assertGreaterEqual(contrast(p["accent"], p["base"]), 4.5, (name, "accent"))
            for status in ("danger", "info", "success", "warning", "important"):
                self.assertGreaterEqual(contrast(p[status], p["base"]), 4.5, (name, status))
                self.assertGreaterEqual(contrast(p[status], p["control"]), 4.5, (name, status, "on code blocks"))

    def test_every_palette_builds_a_complete_stylesheet_with_arrows_that_exist(self):
        for name in theme.PALETTES:
            sheet = theme.apply_palette(name)
            self.assertNotIn("{accent", sheet); self.assertNotIn("{base", sheet)
            self.assertIn(theme.PALETTES[name]["base"], sheet)
            self.assertIn(theme.PALETTES[name]["overlay"], sheet)
            for direction in ("down", "up"):
                self.assertTrue((theme.ASSETS / f"arrow_{direction}{theme.COLORS['arrows']}.svg").exists(), (name, direction))

    def test_qt_palette_follows_the_theme(self):
        from PySide6.QtGui import QPalette
        for name in ("white", "black", "teal"):
            theme.apply_palette(name); palette = theme.build_palette(); p = theme.PALETTES[name]
            self.assertEqual(palette.color(QPalette.ColorRole.Window).name(), p["base"])
            self.assertEqual(palette.color(QPalette.ColorRole.Text).name(), p["text"])
            self.assertEqual(palette.color(QPalette.ColorRole.Highlight).name(), p["selection"])

    def test_theme_previews_are_painted_in_their_own_colors(self):
        for name, light in (("white", True), ("black", False), ("teal", False)):
            preview = ThemePreview(name); preview.resize(200, 58)
            image = preview.grab().toImage()
            corner = image.pixelColor(190, 8)                       # the content area, away from every bar
            self.assertEqual(corner.name(), theme.PALETTES[name]["base"], name)
            self.assertEqual(corner.lightness() > 128, light, name)


class WindowCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setStyleSheet(STYLE)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="trance-panels-")
        self.state = Path(self.temp.name)
        self.patches = [patch("gui.app.latest_run", return_value=None), patch("gui.app.discover_gguf", return_value=[])]
        for p in self.patches: p.start()
        self.windows = []

    def tearDown(self):
        for window in self.windows: window.close()
        self.app.processEvents()
        for p in reversed(self.patches): p.stop()
        sheet = theme.apply_palette("teal")
        self.app.setPalette(theme.build_palette())
        if self.app.styleSheet() != sheet: self.app.setStyleSheet(sheet)
        self.temp.cleanup()

    def window(self, preferences=None, width=1300, height=800):
        if preferences is not None: atomic_json(self.state / "settings.json", preferences)
        w = MainWindow(state_dir=self.state, binary=Path("/unused-cpu-test-engine")); w.timer.stop()
        w.resize(width, height); w.show(); self.windows.append(w); self.settle()
        return w

    def settle(self):
        for _ in range(2): QTest.qWait(30); self.app.processEvents()

    def chat(self, w, *, temporary=False):
        chat = new_chat(w.active_model)
        chat["messages"] = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi there", "status": "complete"}]
        if temporary: chat["temporary"] = True
        w.current_chat = chat; w._display_chat(); w._show_page(0); self.settle()
        return chat

    def drag_narrower(self, w, to=300, step=20):
        """Shrink the window a little at a time, as dragging its edge does, and let it settle after every step."""
        for width in range(w.width(), to - 1, -step):
            w.resize(width, w.height()); QTest.qWait(10); self.app.processEvents()
        self.settle()

    def drag_wider(self, w, to, step=20):
        for width in range(w.width(), to + 1, step):
            w.resize(width, w.height()); QTest.qWait(10); self.app.processEvents()
        self.settle()


class ThemeSwitchingTests(WindowCase):
    def pick(self, w, name):
        w._show_page(5); self.settle()
        QTest.mouseClick(w.settings_page.cards[name], Qt.MouseButton.LeftButton); self.settle()

    def test_the_settings_page_has_a_card_for_every_theme(self):
        w = self.window()
        self.assertEqual(list(w.settings_page.cards), list(theme.PALETTES))
        self.assertTrue(w.settings_page.cards["teal"].isChecked())

    def test_choosing_white_repaints_the_whole_app_and_is_remembered(self):
        from PySide6.QtGui import QPalette
        w = self.window(); white = theme.PALETTES["white"]
        w.transcript.render([{"role": "assistant", "content": "hello **there**", "status": "complete"}])
        self.pick(w, "white")
        self.assertTrue(w.settings_page.cards["white"].isChecked())
        self.assertEqual(theme.COLORS["base"], white["base"])
        self.assertIn(white["base"], self.app.styleSheet())
        self.assertEqual(self.app.palette().color(QPalette.ColorRole.Window).name(), white["base"])
        self.assertIn(white["text"], w.transcript.toHtml().lower())           # rendered chat text was refreshed too
        self.assertEqual(read_json(self.state / "settings.json")["theme"], "white")
        w.close()
        reopened = self.window()
        self.assertEqual(theme.COLORS["base"], white["base"]); self.assertTrue(reopened.settings_page.cards["white"].isChecked())

    def test_choosing_black_then_teal_restores_everything(self):
        w = self.window()
        self.pick(w, "black"); self.assertEqual(theme.COLORS["base"], "#000000")
        self.pick(w, "teal"); self.assertEqual(theme.COLORS, theme.PALETTES["teal"])
        self.assertIn(theme.PALETTES["teal"]["base"], self.app.styleSheet())
        self.assertNotIn("#000000;", self.app.styleSheet().split("QMainWindow")[0] if "QMainWindow" in self.app.styleSheet() else "")

    def test_the_window_itself_is_painted_with_the_theme_surface(self):
        w = self.window()
        for name in ("white", "black"):
            self.pick(w, name); w._show_page(0); self.settle()
            image = w.grab().toImage()
            self.assertEqual(image.pixelColor(w.width() - 5, 5).name(), theme.PALETTES[name]["surface"])        # the generation panel
            self.assertEqual(image.pixelColor(w.sidebar.width() + 3, w.height() - 5).name(), theme.PALETTES[name]["base"])   # the page
            self.assertEqual(image.pixelColor(5, w.height() - 5).name(), theme.PALETTES[name]["surface"])       # the sidebar

    def test_theme_cards_reflow_instead_of_overflowing(self):
        w = self.window(); w._show_page(5); self.settle()
        grid = w.settings_page.theme_grid
        self.assertEqual(grid.columns(), 3)
        self.drag_narrower(w, 700); self.settle()
        self.assertEqual(grid.columns(), 2)
        scroll = w.settings_page.findChildren(__import__("PySide6.QtWidgets", fromlist=["QScrollArea"]).QScrollArea)[0]
        self.assertFalse(scroll.horizontalScrollBar().isVisible())           # nothing hangs off the side


class PanelToggleTests(WindowCase):
    def test_both_panels_start_visible_with_a_button_for_each(self):
        w = self.window(); self.chat(w)
        self.assertTrue(w.sidebar.isVisibleTo(w) and w.settings.isVisibleTo(w))
        self.assertTrue(w.sidebar_toggle.isVisibleTo(w) and w.settings_toggle.isVisibleTo(w))
        self.assertTrue(w.sidebar_toggle.is_open() and w.settings_toggle.is_open())

    def test_the_buttons_sit_where_they_were_asked_for(self):
        w = self.window(); self.chat(w)
        x = lambda widget: widget.mapTo(w, widget.rect().topLeft()).x()
        self.assertLess(x(w.sidebar_toggle) + w.sidebar_toggle.width(), x(w.chat_title))            # left of the heading
        self.assertGreater(x(w.settings_toggle), x(w.chat_menu_button) + w.chat_menu_button.width() - 1)   # right of the ⋯ menu
        self.assertGreater(x(w.settings_toggle) + w.settings_toggle.width(), w.pages.mapTo(w, w.pages.rect().topRight()).x() - 31)
        top = lambda widget: widget.mapTo(w, widget.rect().topLeft()).y()
        self.assertEqual(top(w.sidebar_toggle), top(w.settings_toggle))                              # one row

    def test_the_sidebar_button_hides_and_shows_the_sidebar(self):
        w = self.window(); self.chat(w)
        QTest.mouseClick(w.sidebar_toggle, Qt.MouseButton.LeftButton); self.settle()
        self.assertFalse(w.sidebar.isVisibleTo(w)); self.assertTrue(w.settings.isVisibleTo(w))
        self.assertFalse(w.sidebar_toggle.is_open()); self.assertIn("Show", w.sidebar_toggle.toolTip())
        self.assertTrue(w.sidebar_toggle.isVisibleTo(w), "the way back must stay on screen")
        QTest.mouseClick(w.sidebar_toggle, Qt.MouseButton.LeftButton); self.settle()
        self.assertTrue(w.sidebar.isVisibleTo(w)); self.assertTrue(w.sidebar_toggle.is_open()); self.assertIn("Hide", w.sidebar_toggle.toolTip())

    def test_the_generation_button_hides_and_shows_the_generation_panel(self):
        w = self.window(); self.chat(w)
        QTest.mouseClick(w.settings_toggle, Qt.MouseButton.LeftButton); self.settle()
        self.assertFalse(w.settings.isVisibleTo(w)); self.assertTrue(w.sidebar.isVisibleTo(w))
        self.assertTrue(w.settings_toggle.isVisibleTo(w), "the way back stays at the top right")
        self.assertFalse(w.settings_toggle.is_open())
        QTest.mouseClick(w.settings_toggle, Qt.MouseButton.LeftButton); self.settle()
        self.assertTrue(w.settings.isVisibleTo(w))

    def test_the_chat_gets_the_room_a_hidden_panel_gives_up(self):
        w = self.window(); self.chat(w); before = w.pages.width()
        QTest.mouseClick(w.sidebar_toggle, Qt.MouseButton.LeftButton); self.settle()
        self.assertEqual(w.pages.width(), before + 230)
        QTest.mouseClick(w.settings_toggle, Qt.MouseButton.LeftButton); self.settle()
        self.assertEqual(w.pages.width(), before + 230 + 264)

    def test_hidden_panels_are_remembered_across_restarts(self):
        w = self.window(); self.chat(w)
        QTest.mouseClick(w.sidebar_toggle, Qt.MouseButton.LeftButton); QTest.mouseClick(w.settings_toggle, Qt.MouseButton.LeftButton)
        saved = read_json(self.state / "settings.json")
        self.assertIs(saved["hide_sidebar"], True); self.assertIs(saved["hide_generation"], True)
        w.close()
        again = self.window()
        self.assertFalse(again.sidebar.isVisibleTo(again)); self.assertFalse(again.settings.isVisibleTo(again))
        self.assertFalse(again.sidebar_toggle.is_open()); self.assertFalse(again.settings_toggle.is_open())
        QTest.mouseClick(again.sidebar_toggle, Qt.MouseButton.LeftButton)
        self.assertIs(read_json(self.state / "settings.json")["hide_sidebar"], False)

    def test_other_settings_survive_hiding_a_panel(self):
        w = self.window(preferences={"theme": "amber", "temperature": 0.3}); self.chat(w)
        QTest.mouseClick(w.sidebar_toggle, Qt.MouseButton.LeftButton)
        saved = read_json(self.state / "settings.json")
        self.assertEqual((saved["theme"], saved["temperature"], saved["hide_sidebar"]), ("amber", 0.3, True))

    def test_the_sidebar_can_be_hidden_on_every_screen_and_the_generation_panel_on_chat_and_compare(self):
        w = self.window(preferences={"hide_sidebar": True, "hide_generation": True}); self.chat(w)
        self.assertFalse(w.sidebar.isVisibleTo(w))
        for index in (5, 2, 3, 4, 6, 7, 8):
            w._show_page(index); self.settle()
            self.assertFalse(w.sidebar.isVisibleTo(w), f"page {index} follows the hidden sidebar")
            self.assertFalse(w.settings.isVisibleTo(w))
        w._show_page(1); self.settle()
        self.assertFalse(w.sidebar.isVisibleTo(w)); self.assertFalse(w.settings.isVisibleTo(w), "Compare follows the hidden generation panel too")
        self.assertTrue(w.compare_settings_toggle.isVisibleTo(w), "and keeps the way back on screen")
        w._show_page(0); self.settle()
        self.assertFalse(w.sidebar.isVisibleTo(w)); self.assertFalse(w.settings.isVisibleTo(w))

    def test_compare_has_its_own_generation_button_at_the_right_end_of_its_heading_row(self):
        w = self.window(); self.chat(w); w._show_page(1); self.settle()
        toggle = w.compare_settings_toggle; heading = w.pages.widget(1).findChild(QLabel, "title")
        self.assertTrue(toggle.isVisibleTo(w)); self.assertTrue(toggle.is_open()); self.assertTrue(w.settings.isVisibleTo(w))
        self.assertGreater(toggle.mapTo(w, toggle.rect().topLeft()).x(), heading.mapTo(w, heading.rect().topRight()).x())
        self.assertGreater(toggle.mapTo(w, toggle.rect().topRight()).x(), w.pages.mapTo(w, w.pages.rect().topRight()).x() - 31, "against the right edge")
        top = lambda widget: widget.mapTo(w, widget.rect().topLeft()).y()
        self.assertEqual(top(w.page_toggles[0]), top(toggle), "one row with the sidebar button")
        before = w.pages.width()
        QTest.mouseClick(toggle, Qt.MouseButton.LeftButton); self.settle()
        self.assertFalse(w.settings.isVisibleTo(w)); self.assertFalse(toggle.is_open()); self.assertIn("Show", toggle.toolTip())
        self.assertTrue(toggle.isVisibleTo(w)); self.assertEqual(w.pages.width(), before + 264, "Compare gets the room")
        self.assertTrue(w.sidebar.isVisibleTo(w), "the sidebar is a separate choice")
        QTest.mouseClick(toggle, Qt.MouseButton.LeftButton); self.settle()
        self.assertTrue(w.settings.isVisibleTo(w)); self.assertTrue(toggle.is_open()); self.assertIn("Hide", toggle.toolTip())

    def test_chat_and_compare_share_one_generation_panel_choice_which_is_remembered(self):
        w = self.window(); self.chat(w)
        QTest.mouseClick(w.settings_toggle, Qt.MouseButton.LeftButton); self.settle()
        w._show_page(1); self.settle()
        self.assertFalse(w.settings.isVisibleTo(w)); self.assertFalse(w.compare_settings_toggle.is_open())
        QTest.mouseClick(w.compare_settings_toggle, Qt.MouseButton.LeftButton); self.settle()
        w._show_page(0); self.settle()
        self.assertTrue(w.settings.isVisibleTo(w)); self.assertTrue(w.settings_toggle.is_open())
        w._show_page(1); QTest.mouseClick(w.compare_settings_toggle, Qt.MouseButton.LeftButton)
        self.assertIs(read_json(self.state / "settings.json")["hide_generation"], True)
        w.close(); again = self.window(); again._show_page(1); self.settle()
        self.assertFalse(again.settings.isVisibleTo(again)); self.assertFalse(again.compare_settings_toggle.is_open())

    def test_the_generation_shortcut_works_on_compare_and_nowhere_else(self):
        w = self.window(); self.chat(w); w._show_page(1); self.settle()
        w._toggle_pane("right"); self.settle(); self.assertFalse(w.settings.isVisibleTo(w))
        w._toggle_pane("right"); self.settle(); self.assertTrue(w.settings.isVisibleTo(w))
        w._show_page(2); self.settle(); before = w.settings.isVisibleTo(w); w._toggle_pane("right"); self.settle()
        self.assertEqual(w.settings.isVisibleTo(w), before); self.assertFalse(before)

    def test_every_screen_has_a_sidebar_button_left_of_its_heading_that_hides_and_shows_the_sidebar(self):
        w = self.window(); self.chat(w)
        self.assertEqual(len(w.page_toggles), w.pages.count() - 1, "one button for each screen but Chat, which has its own")
        for index in range(1, w.pages.count()):
            w._show_page(index); self.settle()
            toggle = w.page_toggles[index - 1]
            heading = w.pages.widget(index).findChild(QLabel, "title")
            self.assertTrue(toggle.isVisibleTo(w), f"page {index}")
            self.assertLess(toggle.mapTo(w, toggle.rect().topRight()).x(), heading.mapTo(w, heading.rect().topLeft()).x() + 1, f"page {index}: left of the heading")
            self.assertTrue(w.sidebar.isVisibleTo(w) and toggle.is_open())
            QTest.mouseClick(toggle, Qt.MouseButton.LeftButton); self.settle()
            self.assertFalse(w.sidebar.isVisibleTo(w), f"page {index}"); self.assertFalse(toggle.is_open())
            self.assertTrue(toggle.isVisibleTo(w), f"page {index}: the way back must stay on screen")
            self.assertIn("Show", toggle.toolTip())
            QTest.mouseClick(toggle, Qt.MouseButton.LeftButton); self.settle()
            self.assertTrue(w.sidebar.isVisibleTo(w), f"page {index}"); self.assertTrue(toggle.is_open())

    def test_the_choice_follows_you_from_screen_to_screen_and_is_remembered(self):
        w = self.window(); self.chat(w); w._show_page(5); self.settle()
        QTest.mouseClick(w.page_toggles[4], Qt.MouseButton.LeftButton); self.settle()
        for index in (4, 2, 0, 7):
            w._show_page(index); self.settle()
            self.assertFalse(w.sidebar.isVisibleTo(w), f"page {index}")
            self.assertFalse((w.sidebar_toggle if index == 0 else w.page_toggles[index - 1]).is_open())
        self.assertIs(read_json(self.state / "settings.json")["hide_sidebar"], True)
        w.close(); again = self.window(); self.chat(again); again._show_page(6); self.settle()
        self.assertFalse(again.sidebar.isVisibleTo(again)); self.assertFalse(again.page_toggles[5].is_open())
        QTest.mouseClick(again.page_toggles[5], Qt.MouseButton.LeftButton); self.settle()
        self.assertTrue(again.sidebar.isVisibleTo(again))

    def test_keyboard_shortcuts_toggle_the_sidebar_anywhere_and_the_generation_panel_on_chat_only(self):
        w = self.window(); self.chat(w)
        left, right = w._pane_shortcuts
        self.assertEqual((left.key().toString(), right.key().toString()), ("Ctrl+B", "Ctrl+Shift+B"))
        left.activated.emit(); right.activated.emit(); self.settle()
        self.assertFalse(w.sidebar.isVisibleTo(w)); self.assertFalse(w.settings.isVisibleTo(w))
        w._show_page(5); self.settle(); right.activated.emit(); self.settle()
        self.assertIs(w.preferences.get("hide_generation"), True, "the generation panel is not toggled off the chat screen")
        self.assertFalse(w.sidebar.isVisibleTo(w))
        left.activated.emit(); self.settle()
        self.assertTrue(w.sidebar.isVisibleTo(w)); self.assertIs(w.preferences.get("hide_sidebar"), False)

    def test_the_buttons_have_names_for_screen_readers_that_follow_the_state(self):
        w = self.window(); self.chat(w)
        self.assertEqual(w.sidebar_toggle.accessibleName(), "Hide sidebar"); self.assertEqual(w.settings_toggle.accessibleName(), "Hide generation settings")
        QTest.mouseClick(w.sidebar_toggle, Qt.MouseButton.LeftButton)
        self.assertEqual(w.sidebar_toggle.accessibleName(), "Show sidebar")

    def test_a_running_chat_is_not_disturbed_by_hiding_panels(self):
        w = self.window(); chat = self.chat(w); w.composer.setPlainText("draft in progress")
        QTest.mouseClick(w.sidebar_toggle, Qt.MouseButton.LeftButton); QTest.mouseClick(w.settings_toggle, Qt.MouseButton.LeftButton)
        self.assertIs(w.current_chat, chat); self.assertEqual(w.composer.toPlainText(), "draft in progress")


class NarrowWindowTests(WindowCase):
    def test_the_old_1240_pixel_minimum_is_gone(self):
        w = self.window(); self.chat(w)
        self.drag_narrower(w, 300)
        self.assertLess(w.width(), 1240)

    def test_chat_with_every_panel_showing_fits_half_of_a_1920_screen(self):
        w = self.window(); self.chat(w)
        w.resize(HALF_OF_1920, w.height()); self.settle()
        self.assertEqual(w.width(), HALF_OF_1920)
        self.assertTrue(w.sidebar.isVisibleTo(w) and w.settings.isVisibleTo(w), "960 px has room for both panels and a page")
        self.drag_narrower(w, 300)                                                   # narrower than that, only the generation panel gives way
        self.assertLessEqual(w.width(), HALF_OF_1920)
        self.assertTrue(w.sidebar.isVisibleTo(w)); self.assertFalse(w.settings.isVisibleTo(w))

    def test_hiding_panels_lowers_the_minimum_step_by_step(self):
        floors = {}
        for left, right in ((False, False), (False, True), (True, False), (True, True)):
            w = self.window(preferences={"hide_sidebar": left, "hide_generation": right}); self.chat(w)
            self.drag_narrower(w, 200); floors[(left, right)] = w.width(); w.close()
        # The generation panel gives way instead of holding the window wide, so it never raises the minimum: only the sidebar does.
        self.assertEqual(floors[(False, False)], floors[(False, True)], "an open generation panel does not raise the minimum")
        self.assertEqual(floors[(True, False)], floors[(True, True)])
        self.assertLessEqual(floors[(False, True)], 700)
        self.assertLessEqual(floors[(True, True)], 460)
        self.assertLess(floors[(True, True)], floors[(False, True)])

    def test_every_screen_can_be_narrowed_to_half_a_1920_screen(self):
        w = self.window(preferences={"hide_sidebar": False})
        for index, name in enumerate(PAGES):
            w._show_page(index); self.settle(); self.drag_narrower(w, 300)
            self.assertLessEqual(w.width(), HALF_OF_1920, name)
            w.resize(1300, w.height()); self.settle()

    def test_snapping_straight_to_half_a_screen_is_not_held_back_by_the_wide_layout(self):
        """Snapping jumps to the target size in one step, so the minimum cannot depend on how the window got there."""
        for preferences, target in (({}, HALF_OF_1920), ({"hide_generation": True}, 700), ({"hide_sidebar": True, "hide_generation": True}, 450)):
            for index, name in enumerate(PAGES):
                w = self.window(preferences=preferences); self.chat(w)
                w.engine.loaded_model = "/unused-cpu-model.bin"; w._active_model_changed(); w._show_page(index); self.settle()
                goal = target if name == "chat" else HALF_OF_1920          # the other pages always show the sidebar
                w.resize(goal, w.height()); self.settle()
                self.assertEqual(w.width(), goal, (preferences, name))

    def test_every_screen_has_the_same_minimum_size(self):
        """Chat, Compare, Train, Configs, Documentation and every More page: one minimum width, one minimum height."""
        for preferences in ({}, {"hide_generation": True}, {"hide_sidebar": True}):
            w = self.window(preferences=preferences); sizes = {}
            for index, name in enumerate(PAGES):
                w._show_page(index); self.settle(); sizes[name] = (w.minimumWidth(), w.minimumHeight())
            self.assertEqual(len(set(sizes.values())), 1, (preferences, sizes)); w.close()

    def test_every_screen_snaps_to_half_of_a_1536_screen_with_every_panel_open(self):
        """1920 px at 125% scaling is 1536 px wide, and half of that is 768: below the old minimum of Settings (770) and of Chat with both sidebars (914)."""
        for index, name in enumerate(PAGES):
            w = self.window(); self.chat(w); w._show_page(index); self.settle()
            w.resize(768, w.height()); self.settle()
            self.assertEqual(w.width(), 768, name)
            self.assertLessEqual(w.minimumWidth(), 700, name); w.close()

    def test_the_generation_panel_steps_aside_when_the_window_is_narrow_and_comes_back_when_it_is_wide(self):
        w = self.window(); self.chat(w); w.resize(1300, 860); self.settle()
        self.assertTrue(w.settings.isVisibleTo(w))
        w.resize(768, 860); self.settle()
        self.assertFalse(w.settings.isVisibleTo(w), "no room for it beside the page")
        self.assertGreaterEqual(w.pages.width(), 420)
        self.assertIsNot(w.preferences.get("hide_generation"), True, "the saved choice is left alone")
        w.resize(1300, 860); self.settle()
        self.assertTrue(w.settings.isVisibleTo(w))

    def test_asking_for_the_generation_panel_in_a_narrow_window_says_why_it_is_not_there(self):
        w = self.window(); self.chat(w); w.resize(768, 860); self.settle()
        w._toggle_pane("right"); self.settle()
        self.assertFalse(w.settings.isVisibleTo(w)); self.assertIsNot(w.preferences.get("hide_generation"), True)
        self.assertIn("wider", w.statusBar().currentMessage())

    def test_a_page_wider_than_the_window_allows_scrolls_sideways_instead_of_holding_the_window_wide(self):
        w = self.window(); self.chat(w); w._show_page(2); self.settle()                         # Train: the widest page
        w.resize(w.minimumWidth(), w.height()); self.settle()
        self.assertEqual(w.width(), w.minimumWidth())
        scroller = w.pages.currentWidget().parentWidget().parentWidget()
        self.assertGreater(scroller.horizontalScrollBar().maximum(), 0)

    def test_the_header_keeps_one_row_with_the_model_controls_centered_when_there_is_room(self):
        w = self.window(); self.chat(w)
        self.assertFalse(w._header_stacked)
        controls = w.model_controls.mapTo(w, w.model_controls.rect().center()).x()
        page = w.pages.mapTo(w, w.pages.rect().center()).x()
        self.assertLessEqual(abs(controls - page), 2)
        middle = lambda widget: widget.mapTo(w, widget.rect().center()).y()
        self.assertLessEqual(abs(middle(w.model_controls) - middle(w.chat_title)), 2)          # one row, vertically centered

    def test_a_narrow_header_puts_the_model_controls_on_a_row_of_their_own_and_every_button_stays_reachable(self):
        w = self.window(preferences={"hide_sidebar": True, "hide_generation": True}); self.chat(w, temporary=True)
        w.engine.loaded_model = "/unused-cpu-model.bin"; w._active_model_changed(); self.settle()
        self.drag_narrower(w, 200)
        self.assertTrue(w._header_stacked)
        below = lambda widget: widget.mapTo(w, widget.rect().topLeft()).y()
        self.assertGreater(below(w.model_controls), below(w.chat_title) + w.chat_title.height() - 1)
        for widget in (w.sidebar_toggle, w.chat_title, w.save_chat_button, w.chat_menu_button, w.settings_toggle, w.model_controls, w.eject_button):
            self.assertTrue(widget.isVisibleTo(w)); corner = widget.mapTo(w, widget.rect().bottomRight())
            self.assertLessEqual(corner.x(), w.width()); self.assertGreaterEqual(widget.mapTo(w, widget.rect().topLeft()).x(), 0)
        self.assertGreaterEqual(w.chat_title.width(), w.chat_title.minimumSizeHint().width())   # the heading may be shortened with an ellipsis, never pushed off the row
        header = w.chat_header
        self.assertLessEqual(header.minimumSize().width(), w.pages.width() - 60)

    def test_the_header_goes_back_to_one_row_when_the_window_grows(self):
        w = self.window(); self.chat(w)
        self.drag_narrower(w, 300); self.assertTrue(w._header_stacked)
        self.drag_wider(w, 1300); self.assertFalse(w._header_stacked)

    def test_the_header_does_not_flicker_between_arrangements_while_dragging(self):
        w = self.window(preferences={"hide_sidebar": True, "hide_generation": True}); self.chat(w); flips = []        # no panel appearing or going: it would move the page's width by itself
        previous = w._header_stacked
        for width in list(range(1300, 500, -4)) + list(range(500, 1300, 4)):
            w.resize(width, w.height()); QTest.qWait(2); self.app.processEvents()
            if w._header_stacked != previous: flips.append(width); previous = w._header_stacked
        self.assertEqual(len(flips), 2, flips)                                                  # once narrower, once wider

    def test_only_the_page_being_shown_sets_the_minimum_width(self):
        w = self.window(); self.chat(w)
        w._show_page(0); self.settle(); chat_min = w.pages.minimumSizeHint().width()
        training = w.pages.widget(2).minimumSizeHint().width()
        self.assertLessEqual(chat_min, training)
        w.drag = None
        self.drag_narrower(w, 300); narrow_chat = w.width()
        w._show_page(2); self.settle(); self.drag_narrower(w, 300)
        self.assertLess(w.width(), 1000)
        self.assertLessEqual(narrow_chat, HALF_OF_1920)

    def test_welcome_screen_and_suggestions_do_not_hold_the_window_wide(self):
        w = self.window(preferences={"hide_sidebar": True, "hide_generation": True})
        w._new_chat(); self.settle(); self.assertTrue(w._welcome_active)
        self.drag_narrower(w, 200)
        self.assertLessEqual(w.width(), 460)
        self.assertTrue(w.welcome_title.wordWrap())

    def test_the_composer_stays_usable_at_the_narrowest_width(self):
        w = self.window(preferences={"hide_sidebar": True, "hide_generation": True}); self.chat(w)
        self.drag_narrower(w, 200)
        for widget in (w.think_button, w.send_button, w.composer):
            self.assertTrue(widget.isVisibleTo(w))
            self.assertLessEqual(widget.mapTo(w, widget.rect().bottomRight()).x(), w.width())


class ReflowRowTests(WindowCase):
    def row(self):
        row = ReflowRow([QPushButton("Open run folder"), QPushButton("Resume checkpoint")], [QPushButton("Stop && save checkpoint"), QPushButton("Start training")])
        return row

    def test_one_row_when_wide_and_two_when_narrow(self):
        row = self.row(); row.resize(900, 40); row.show(); self.settle()
        buttons = row.findChildren(QPushButton)
        ys = {b.mapTo(row, b.rect().topLeft()).y() for b in buttons}
        self.assertFalse(row.is_stacked()); self.assertEqual(len(ys), 1)
        for width in range(900, 300, -20): row.resize(width, 40); self.app.processEvents()
        self.assertTrue(row.is_stacked())
        first, last = buttons[0], buttons[-1]
        self.assertLess(first.mapTo(row, first.rect().topLeft()).y(), last.mapTo(row, last.rect().topLeft()).y())
        self.assertGreater(last.mapTo(row, last.rect().bottomRight()).x(), row.width() - 20)       # the second group stays right-aligned
        for width in range(300, 900, 20): row.resize(width, 40); self.app.processEvents()
        self.assertFalse(row.is_stacked())
        row.close()

    def test_wide_rows_match_the_old_single_row_spacing(self):
        row = self.row(); row.resize(900, 40); row.show(); self.settle()
        a, b = row.findChildren(QPushButton)[:2]
        gap = b.mapTo(row, b.rect().topLeft()).x() - (a.mapTo(row, a.rect().topLeft()).x() + a.width())
        self.assertEqual(gap, 16)                                                                   # the pages' own spacing
        row.close()


if __name__ == "__main__":
    unittest.main()
