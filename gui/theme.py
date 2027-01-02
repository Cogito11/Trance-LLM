"""Single source of truth for the desktop app's colors and stylesheet.

Every color the app shows is a token in COLORS, and a palette is a *complete* set of those tokens: surfaces, lines,
text, accents, status colors, text selection, the dimmed backdrop behind pop-ups and the arrow icons. Switching
palette replaces all of them, so a palette can be dark or light and the whole app follows. Widgets read colors from
COLORS at paint time, never from literals.

Teal, Indigo and Amber share one near-black blue base and differ in their accents; Black and White are neutral,
true dark and light modes. "System default" is not a palette of its own: it is whichever of Black and White matches
the operating system's light or dark setting, and it follows that setting while the app is open (see `resolve`).
"""
from __future__ import annotations

from pathlib import Path

# The near-black blue base shared by the colored themes.
_NAVY = {
    # Surfaces, darkest to lightest
    "base": "#070b14",
    "surface": "#0e1624",
    "raised": "#141e30",
    "table_header": "#141e30",
    # Extra CSS for table and code-block borders. Qt bevels them by default, which vanishes on white.
    "table_edge": "",
    "control": "#101a2a",
    "hover": "#1b2840",
    "pressed": "#233453",
    # Lines
    "border": "#1f2b40",
    "border_strong": "#2c3d5a",
    "border_hover": "#4a6490",
    # Text
    "text": "#e6edf7",
    "text_muted": "#8294ab",
    "text_subtle": "#9db0c9",
    "text_disabled": "#4f6079",
    # Status and callout colors (also used for syntax colouring in code blocks)
    "danger": "#f87171",
    "info": "#5ea4ff",
    "success": "#4ade9a",
    "warning": "#f2b45a",
    "important": "#a78bfa",
    # Text selection, and the dimmed backdrop behind pop-ups
    "selection": "#2b4a7a",
    "selection_text": "#ffffff",
    "overlay": "rgba(3, 6, 12, 0.68)",
    # The bubble behind your own messages. On the colored themes it is a quiet slate rather than a tint of the accent,
    # so it sits back from the replies instead of competing with them; Black and White (see `_complete`) keep their gray.
    "bubble": "#172135",
    "bubble_border": "#25324b",
    # Which arrow icons (gui/assets/arrow_*<suffix>.svg) read well on this palette's controls
    "arrows": "",
}

_TEAL = {
    "accent": "#4fd1c5", "accent_hi": "#7ae0d6", "accent_2": "#7da2ff",
    "accent_wash": "rgba(79, 209, 197, 0.10)", "selected_bg": "#0f2b2c", "on_accent": "#04201d",
    "accent_disabled": "#1b4543", "accent_disabled_text": "#6c9390",
}
_INDIGO = {
    "accent": "#8b9bff", "accent_hi": "#aab5ff", "accent_2": "#4fd1c5",
    "accent_wash": "rgba(139, 155, 255, 0.12)", "selected_bg": "#1a2146", "on_accent": "#0b1030",
    "accent_disabled": "#2a3166", "accent_disabled_text": "#8089b8",
}
_AMBER = {
    "accent": "#f2b45a", "accent_hi": "#f7c97f", "accent_2": "#6aa9ff",
    "accent_wash": "rgba(242, 180, 90, 0.10)", "selected_bg": "#2b2110", "on_accent": "#241705",
    "accent_disabled": "#4a3a1d", "accent_disabled_text": "#9a8760",
}

# Black and White carry no hue: the interface is grayscale and only status colors (ready, busy, errors, code
# syntax) stay colored, so they remain readable. "status_ok" and "status_busy" are the dots and badges that say
# whether the engine is ready or working; the colored themes simply reuse their accents for them.
_BLACK = {
    "base": "#000000", "surface": "#0a0a0a", "raised": "#141414", "table_header": "#141414", "table_edge": "", "control": "#0e0e0e",
    "hover": "#1c1c1c", "pressed": "#282828",
    "border": "#202020", "border_strong": "#333333", "border_hover": "#666666",
    "text": "#f5f5f5", "text_muted": "#8c8c8c", "text_subtle": "#b8b8b8", "text_disabled": "#5a5a5a",
    "accent": "#ffffff", "accent_hi": "#d6d6d6", "accent_2": "#9e9e9e",
    "accent_wash": "rgba(255, 255, 255, 0.08)", "selected_bg": "#1f1f1f", "on_accent": "#000000",
    "accent_disabled": "#2b2b2b", "accent_disabled_text": "#6e6e6e",
    "danger": "#ff6b6b", "info": "#6cb0ff", "success": "#4ade80", "warning": "#f5b84c", "important": "#b69cff",
    "selection": "#4a4a4a", "selection_text": "#ffffff", "overlay": "rgba(0, 0, 0, 0.72)", "arrows": "_gray",
    "status_ok": "#4ade80", "status_busy": "#6cb0ff",
}
_WHITE = {
    "base": "#ffffff", "surface": "#f6f6f6", "raised": "#ffffff", "table_header": "#efefef", "table_edge": "border-style:solid;", "control": "#efefef",
    "hover": "#e8e8e8", "pressed": "#dcdcdc",
    "border": "#e3e3e3", "border_strong": "#d0d0d0", "border_hover": "#9a9a9a",
    "text": "#111111", "text_muted": "#6b6b6b", "text_subtle": "#444444", "text_disabled": "#a8a8a8",
    "accent": "#111111", "accent_hi": "#3a3a3a", "accent_2": "#7a7a7a",
    "accent_wash": "rgba(0, 0, 0, 0.06)", "selected_bg": "#e6e6e6", "on_accent": "#ffffff",
    "accent_disabled": "#c9c9c9", "accent_disabled_text": "#8e8e8e",
    "danger": "#c0261b", "info": "#1862c4", "success": "#176f36", "warning": "#a04a08", "important": "#6d28d9",
    "selection": "#cfcfcf", "selection_text": "#111111", "overlay": "rgba(17, 17, 17, 0.38)", "arrows": "_ink",
    "status_ok": "#15803d", "status_busy": "#1a6fd4",
}


def _complete(palette: dict) -> dict:
    """Fill the tokens a palette leaves out: the status dots follow the accents unless the palette says otherwise, and
    the bubble behind your messages is the palette's own selected gray."""
    return {**palette, "status_ok": palette.get("status_ok", palette["accent"]),
            "status_busy": palette.get("status_busy", palette["accent_2"]),
            "bubble": palette.get("bubble", palette["selected_bg"]),
            "bubble_border": palette.get("bubble_border", palette["border_strong"])}


# Every palette is a full set of tokens. To add a theme, add an entry here and to PALETTE_INFO; a card for it
# appears on the Settings page.
PALETTES = {
    "teal": _complete({**_NAVY, **_TEAL}),
    "indigo": _complete({**_NAVY, **_INDIGO}),
    "amber": _complete({**_NAVY, **_AMBER}),
    "black": _complete(_BLACK),
    "white": _complete(_WHITE),
}
PALETTE_INFO = {
    "teal": ("Teal", "Calm and cool. The default."),
    "indigo": ("Indigo", "Cooler and a little more formal."),
    "amber": ("Amber", "Warm and distinctive."),
    "black": ("Black", "Dark mode. True black with white accents."),
    "white": ("White", "Light mode. Clean white with black accents."),
}

# The choices the Settings page offers: every palette, then "System default" last. Only the palettes hold colors;
# "system" is resolved to one of them by `resolve`.
SYSTEM = "system"
THEMES = (*PALETTES, SYSTEM)
THEME_INFO = {SYSTEM: ("System default", "Black or White, to match your system\u2019s light or dark setting."), **PALETTE_INFO}
DEFAULT_PALETTE = "teal"


def system_scheme() -> str:
    """"white" when the operating system is in light mode, otherwise "black". A system that does not say (some Linux
    setups, a headless run) gets Black, which is also how the app looked before this theme existed."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication
    if QGuiApplication.instance() is None: return "black"
    return "white" if QGuiApplication.styleHints().colorScheme() == Qt.ColorScheme.Light else "black"


def resolve(name: str) -> str:
    """The palette a theme name stands for: itself, or for "system" the one that matches the system setting. An unknown
    name falls back to the default theme."""
    if name == SYSTEM: return system_scheme()
    return name if name in PALETTES else resolve(DEFAULT_PALETTE)


ASSETS = Path(__file__).resolve().parent / "assets"

# The live colors. apply_palette() rewrites them in place, so `from .theme import COLORS as C` always sees the
# current theme.
COLORS = dict(PALETTES[resolve(DEFAULT_PALETTE)])
C = COLORS


def _url(name: str) -> str:
    # Forward slashes and quotes keep paths with spaces working in Qt styles.
    return '"' + (ASSETS / name).as_posix() + '"'


def build_stylesheet() -> str:
    c = dict(C)
    c["arrow_down"] = _url(f"arrow_down{C['arrows']}.svg")
    c["arrow_up"] = _url(f"arrow_up{C['arrows']}.svg")
    c["check"] = _url(f"check{C['arrows']}.svg")
    c["grad_progress"] = ("qlineargradient(x1:0,y1:0,x2:1,y2:0,"
                          f"stop:0 {C['accent']},stop:1 {C['accent_2']})")
    return _TEMPLATE.format(**c)


_TEMPLATE = """
QWidget {{ background: {base}; color: {text}; font-family: 'DejaVu Sans'; font-size: 13px; }}
QMainWindow {{ background: {base}; }}
QFrame#sidebar {{ background: {surface}; border-right: 1px solid {border}; }}
QFrame#settings {{ background: {surface}; border-left: 1px solid {border}; }}
QLabel {{ background: transparent; }}
QLabel#brand {{ color: {accent}; font-size: 24px; font-weight: 700; letter-spacing: 3px; }}
QLabel#brandAccent {{ color: {accent_2}; font-size: 20px; font-weight: 700; letter-spacing: 1px; }}
QLabel#title {{ font-size: 25px; font-weight: 600; }}
QLabel#muted {{ color: {text_muted}; font-size: 12px; }}
QLabel#eyebrow {{ color: {accent}; font-size: 11px; font-weight: 600; letter-spacing: 1px; }}
QFrame#sidebar QLabel#eyebrow {{ color: {text_muted}; }}
QLabel#parameter {{ font-size: 12px; font-weight: 600; }}
QLabel#parameterDescription {{ color: {text_muted}; font-size: 12px; }}
QLabel#temporaryNotice {{ color: {text_muted}; font-size: 14px; }}
QLabel#composerHint {{ color: {text_muted}; font-size: 11px; }}
QScrollArea#generationScroll {{ background: transparent; border: none; }}
QScrollArea#formScroll {{ background: transparent; border: none; }}
QScrollArea#pageScroll {{ background: transparent; border: none; }}
QWidget#generationContent {{ background: {surface}; }}
QWidget#setupPage, QWidget#generationGroup, QWidget#settingRow {{ background: transparent; }}
QLabel#parameter:disabled {{ color: {text_disabled}; }}
QLabel#settingsScope {{ color: {text_muted}; font-size: 12px; }}
QFrame#settingsHelp {{ background: transparent; border: none; border-top: 1px solid {border}; }}
QFrame#settingsSection {{ background: transparent; border: 1px solid {border_strong}; border-radius: 12px; }}
QFrame#settingsSection QWidget#settingsSectionHeader, QFrame#settingsSection QWidget#settingsSectionBody {{ background: transparent; border: none; }}
QWidget#settingsSectionHeader:focus {{ background: {hover}; border-radius: 10px; }}
QSlider {{ background: transparent; }}
QSlider::groove:horizontal {{ height: 4px; background: {border_strong}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {accent}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {accent}; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }}
QSlider::handle:horizontal:hover {{ background: {accent_hi}; }}
QSlider::sub-page:horizontal:disabled {{ background: {text_disabled}; }}
QSlider::handle:horizontal:disabled {{ background: {text_disabled}; }}
QPushButton#linkButton {{ background: transparent; border: none; color: {accent}; padding: 2px 4px; font-size: 12px; }}
QPushButton#linkButton:hover {{ color: {accent_hi}; }}
QPushButton#linkButton:disabled {{ color: {text_disabled}; }}
QPushButton#readingSkip {{ background: {raised}; border: 1px solid {border_strong}; border-radius: 14px; padding: 0; font-size: 12px; font-weight: 600; color: {text}; }}
QPushButton#readingSkip:focus {{ border-color: {border_hover}; }}
QPushButton#readingSkip:hover {{ background: {accent_wash}; border-color: {accent}; color: {accent}; }}
QPushButton#readingSkip:pressed {{ background: {accent}; border-color: {accent}; color: {on_accent}; }}
QFrame#turnBar {{ background: transparent; border: none; }}
QFrame#turnBar[away="true"] {{ background: {surface}; border: 1px solid {border_hover}; border-radius: 12px; }}
QWidget#turnDot {{ background: {accent}; border-radius: 4px; }}
QLabel#turnInfo {{ color: {text}; font-size: 14px; font-weight: 600; }}
QPushButton#viewReply {{ background: {accent_wash}; color: {accent}; border: 1px solid {accent}; font-weight: 600; padding: 7px 12px; border-radius: 8px; }}
QPushButton#viewReply:hover, QPushButton#viewReply:focus {{ background: {accent}; color: {on_accent}; }}
QPushButton#viewReply:pressed {{ background: {accent_hi}; color: {on_accent}; }}
QFrame#composerPanel {{ background: {surface}; border: 1px solid {border_strong}; border-radius: 12px; }}
QWidget#responseControls {{ background: transparent; }}
QPlainTextEdit#messageInput {{ background: transparent; border: none; padding: 4px; }}
QPushButton {{ background: {raised}; border: 1px solid {border_strong}; padding: 10px 16px; border-radius: 7px; }}
QPushButton:hover {{ background: {hover}; border-color: {border_hover}; }}
QPushButton:pressed {{ background: {pressed}; }}
QPushButton:disabled {{ color: {text_disabled}; background: {control}; border-color: {border}; }}
QPushButton#primary {{ background: {accent}; color: {on_accent}; border: none; font-weight: 700; }}
QPushButton#primary[roundSend="true"] {{ padding: 0; border-radius: 18px; }}
QPushButton#primary:hover {{ background: {accent_hi}; }}
QPushButton#primary:disabled {{ background: {accent_disabled}; color: {accent_disabled_text}; }}
QPushButton#dangerButton {{ color: {danger}; border: 1px solid {danger}; font-weight: 700; }}
QPushButton#nav {{ text-align: left; background: transparent; border: none; border-left: 3px solid transparent; border-radius: 0 7px 7px 0; padding: 12px 12px 12px 10px; color: {text_subtle}; }}
QPushButton#nav:hover {{ background: {hover}; color: {text}; }}
QPushButton#nav:checked {{ background: {accent_wash}; color: {accent}; border-left: 3px solid {accent}; font-weight: 600; }}
QPushButton[compact="true"] {{ padding: 8px 10px; font-size: 12px; }}
QPushButton#dropdown {{ background: {control}; border: 1px solid {border_strong}; border-radius: 8px; padding: 0px; text-align: left; }}
QPushButton#dropdown:hover {{ background: {hover}; border-color: {border_hover}; }}
QPushButton#dropdown:pressed {{ background: {pressed}; }}
QPushButton#dropdown:focus {{ border-color: {accent}; }}
QPushButton#dropdown:disabled {{ background: {control}; border-color: {border}; }}
QPushButton#menuButton {{ padding: 0px; font-size: 20px; font-weight: 700; color: {text_subtle}; }}
QPushButton#menuButton:hover {{ color: {text}; }}
QPushButton#paneToggle {{ padding: 0px; }}
QPushButton#iconButton {{ background: transparent; border: none; border-radius: 7px; padding: 0px; color: {text_muted}; font-size: 14px; }}
QPushButton#iconButton:hover {{ background: {hover}; color: {text}; }}
QFrame#modalOverlay {{ background: {overlay}; border: none; }}
QFrame#modalCard {{ background: {surface}; border: 1px solid {border_strong}; border-radius: 14px; }}
QLabel#instanceNotice {{ background: {surface}; color: {text}; border: 1px solid {accent}; border-radius: 10px; padding: 12px 18px; font-weight: 600; }}
QLabel#modalTitle {{ font-size: 17px; font-weight: 700; }}
QListWidget#modelList::item {{ padding: 0px; }}
QComboBox, QSpinBox, QDoubleSpinBox {{ background: {control}; border: 1px solid {border_strong}; border-radius: 6px; padding: 8px; }}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{ border-color: {accent}; }}
QLineEdit {{ background: {control}; border: 1px solid {border_strong}; border-radius: 6px; padding: 8px; }}
QComboBox {{ padding-right: 26px; combobox-popup: 0; }}
QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: center right; width: 26px; border: none; }}
QComboBox::down-arrow {{ image: url({arrow_down}); width: 10px; height: 6px; }}
QSpinBox, QDoubleSpinBox {{ padding-right: 22px; }}
QSpinBox::up-button, QDoubleSpinBox::up-button {{ subcontrol-origin: border; subcontrol-position: top right; width: 20px; border: none; border-left: 1px solid {border}; border-top-right-radius: 6px; background: transparent; }}
QSpinBox::down-button, QDoubleSpinBox::down-button {{ subcontrol-origin: border; subcontrol-position: bottom right; width: 20px; border: none; border-left: 1px solid {border}; border-bottom-right-radius: 6px; background: transparent; }}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover, QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{ background: {hover}; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url({arrow_up}); width: 9px; height: 5px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url({arrow_down}); width: 9px; height: 5px; }}
QFrame#comboPopup {{ background: transparent; border: none; }}
QComboBox QAbstractItemView {{ background: {raised}; border: 1px solid {border_strong}; border-radius: 10px; padding: 6px; outline: none; selection-background-color: transparent; }}
QComboBox QAbstractItemView::item {{ padding: 8px 12px; margin: 1px 0px; border-radius: 6px; min-height: 20px; color: {text_subtle}; }}
QComboBox QAbstractItemView::item:hover {{ background: {hover}; color: {text}; }}
QComboBox QAbstractItemView::item:selected {{ background: {selected_bg}; color: {accent}; }}
QMenu {{ background: {raised}; border: 1px solid {border_strong}; border-radius: 10px; padding: 6px; }}
QMenu::item {{ padding: 8px 28px 8px 14px; margin: 1px 0px; border-radius: 6px; color: {text_subtle}; }}
QMenu::item:selected {{ background: {hover}; color: {text}; }}
QMenu::item:disabled {{ color: {text_disabled}; }}
QMenu::separator {{ height: 1px; background: {border}; margin: 5px 8px; }}
QPlainTextEdit, QTextBrowser {{ background: {surface}; border: 1px solid {border_strong}; border-radius: 7px; padding: 10px; selection-background-color: {selection}; selection-color: {selection_text}; }}
QTextBrowser#transcript {{ background: {base}; border: none; padding: 0; }}
QTextBrowser#articleReader {{ background: {surface}; border: 1px solid {border_strong}; padding: 18px; font-size: 14px; }}
QTabWidget::pane {{ border: 1px solid {border_strong}; border-radius: 6px; }}
QTabBar::tab {{ background: {control}; color: {text_subtle}; padding: 12px 16px; border-bottom: 2px solid transparent; }}
QTabBar::tab:hover {{ color: {text}; }}
QTabBar::tab:selected {{ background: {raised}; color: {accent}; border-bottom: 2px solid {accent}; }}
QTreeWidget {{ background: {surface}; border: 1px solid {border_strong}; border-radius: 6px; outline: none; selection-background-color: {selected_bg}; }}
QTreeWidget::item {{ padding: 10px 4px; }}
QTreeWidget::item:hover {{ background: {hover}; }}
QTreeWidget::item:selected {{ background: {selected_bg}; color: {accent}; }}
QListWidget {{ background: transparent; border: none; outline: none; }}
QListWidget::item {{ padding: 11px 8px; border-radius: 6px; color: {text_subtle}; }}
QListWidget::item:hover {{ background: {hover}; }}
QListWidget[locked="true"]::item:hover:!selected {{ background: transparent; }}
QListWidget::item:selected {{ background: {accent_wash}; color: {text}; }}
QListWidget#workspaceList {{ background: {control}; border: 1px solid {border}; border-radius: 8px; padding: 4px; }}
QListWidget#workspaceList::item {{ padding: 7px 8px; }}
QProgressBar {{ background: {control}; border: none; border-radius: 6px; min-height: 12px; text-align: center; }}
QProgressBar::chunk {{ background: {grad_progress}; border-radius: 6px; }}
QStatusBar {{ background: {surface}; color: {text_muted}; }}
QSplitter::handle {{ background: {border}; width: 1px; }}
QToolTip {{ background: {raised}; color: {text}; border: 1px solid {border_strong}; padding: 6px; }}
QPushButton#outline {{ background: transparent; border: 1px dashed {border_hover}; border-radius: 7px; color: {text_subtle}; padding: 10px 16px; text-align: center; }}
QPushButton#outline:hover {{ border-color: {accent}; color: {accent}; background: transparent; }}
QPushButton#outline:checked {{ border: 1px dashed {accent}; color: {accent}; background: transparent; }}
QPushButton#outline:disabled {{ border-color: {border}; color: {text_disabled}; background: transparent; }}
QPushButton#link {{ background: transparent; border: none; color: {accent}; text-align: left; padding: 4px 2px; font-size: 12px; font-weight: 600; }}
QPushButton#link:hover {{ color: {accent_hi}; background: transparent; }}
QFrame#statTile {{ background: {control}; border: 1px solid {border}; border-radius: 9px; }}
QLabel#statValue {{ font-size: 20px; font-weight: 700; }}
QLabel#statLabel {{ color: {text_muted}; font-size: 11px; }}
QLabel#configHint {{ color: {accent}; font-size: 12px; }}
QLabel#configHint[bad="true"] {{ color: {danger}; }}
QLabel#welcomeTitle {{ font-size: 40px; font-weight: 700; }}
QLabel#welcomeText {{ color: {text_muted}; font-size: 14px; }}
QLabel#welcomeHint {{ color: {accent}; font-size: 12px; font-weight: 600; }}
QPushButton#chip {{ background: {surface}; border: 1px solid {border_strong}; border-radius: 10px; padding: 12px 14px; text-align: left; color: {text_subtle}; }}
QPushButton#chip:hover, QPushButton#chip:focus {{ border-color: {accent}; color: {text}; background: {accent_wash}; }}
QPushButton#themeCard {{ background: {surface}; border: 1px solid {border_strong}; border-radius: 12px; text-align: left; padding: 0; }}
QPushButton#themeCard:hover {{ border-color: {border_hover}; background: {surface}; }}
QPushButton#questionChoice {{ background: {control}; border: 1px solid {border}; padding: 0; }}
QPushButton#questionChoice:hover {{ border-color: {border_hover}; }}
QPushButton#questionChoice:checked {{ background: {accent_wash}; border-color: {accent}; }}
QPushButton#themeCard:checked {{ border: 2px solid {accent}; background: {accent_wash}; }}
QLabel#themeName {{ font-size: 15px; font-weight: 700; }}
QFrame#setupDivider {{ background: {border}; border: none; }}
QFrame#settingsCard, QFrame#aboutCard {{ background: {surface}; border: 1px solid {border_strong}; border-radius: 12px; }}
QFrame#homeLocation, QPushButton#homeFolder {{ background: {base}; border: 1px solid {border}; border-radius: 10px; }}
QLabel#homePath {{ font-size: 14px; font-weight: 600; }}
QPushButton#homeFolder {{ padding: 0; }}
QPushButton#homeFolder:hover, QPushButton#homeFolder:focus {{ background: {accent_wash}; border-color: {accent}; }}
QPushButton#homeFolder:pressed {{ background: {pressed}; }}
QLabel#folderName {{ color: {accent}; font-size: 14px; font-weight: 600; }}
QLabel#folderSize {{ font-size: 12px; font-weight: 600; }}
QFrame#aboutRule {{ background: {border}; border: none; }}
QLabel#aboutName {{ font-size: 19px; font-weight: 700; }}
QLabel#aboutLabel {{ color: {text_muted}; font-size: 13px; }}
QLabel#aboutValue {{ color: {text}; font-size: 13px; }}
QFrame#runtimeRow {{ background: {control}; border: 1px solid {border}; border-radius: 10px; }}
QLabel#toolColumn {{ color: {accent}; font-size: 12px; font-weight: 600; }}
QLabel#rowName {{ font-weight: 600; }}
QLineEdit#findSearch {{ padding: 10px 12px; font-size: 14px; border-radius: 8px; }}
QLabel#findHeading {{ font-size: 18px; font-weight: 700; }}
QLabel#findNotice {{ background: {control}; color: {warning}; border: 1px solid {border_strong}; border-radius: 8px; padding: 8px 10px; font-size: 12px; }}
QLabel#findMessage {{ color: {text_subtle}; }}
QLabel#findMessage[kind="no"] {{ color: {danger}; }}
QLabel#fit {{ font-size: 11px; color: {text_muted}; }}
QLabel#fit[kind="gpu"] {{ color: {success}; }}
QLabel#fit[kind="ram"] {{ color: {warning}; }}
QLabel#fit[kind="no"] {{ color: {danger}; }}
QFrame#findWelcome {{ background: {surface}; border: 1px solid {border}; border-radius: 12px; }}
QPushButton#familyChip {{ border-radius: 15px; padding: 7px 16px; }}
QListWidget#resultList::item, QListWidget#resultList::item:hover, QListWidget#resultList::item:selected {{ background: transparent; padding: 0px; }}
QScrollArea#detailScroll {{ background: {surface}; border: 1px solid {border}; border-radius: 12px; padding: 3px 2px; }}
QCheckBox#filterCheck {{ background: transparent; spacing: 7px; color: {text_subtle}; font-size: 12px; }}
QCheckBox#filterCheck::indicator {{ width: 13px; height: 13px; background: {control}; border: 1px solid {border_hover}; border-radius: 4px; }}
QCheckBox#filterCheck::indicator:checked {{ background: {accent}; border: 1px solid {accent}; image: url({check}); }}
QCheckBox#filterCheck:focus {{ color: {text}; }}
QCheckBox#filterCheck::indicator:focus {{ border-color: {accent}; }}
QWidget#detailContent, QWidget#plain {{ background: transparent; }}
QSplitter#findSplit::handle {{ background: transparent; }}
QFrame#bestPick {{ background: {accent_wash}; border: 1px solid {accent}; border-radius: 10px; }}
QFrame#fileRow {{ background: {control}; border: 1px solid {border}; border-radius: 9px; }}
QFrame#fileRow QProgressBar {{ min-height: 6px; max-height: 6px; }}
QFrame#downloadBar {{ background: {raised}; border: 1px solid {border_strong}; border-radius: 10px; }}
QFrame#downloadBar QProgressBar {{ min-height: 6px; max-height: 6px; }}
QLabel#badge {{ background: {accent_wash}; color: {accent}; border-radius: 9px; padding: 2px 9px; font-size: 11px; font-weight: 600; }}
QLabel#versionTag {{ background: transparent; color: {text_muted}; border: 1px solid {border_strong}; border-radius: 9px; padding: 1px 8px; font-size: 11px; }}
QPushButton#thinkToggle {{ background: transparent; border: 1px solid {border_strong}; border-radius: 16px; padding: 0 14px; color: {text_muted}; font-size: 13px; font-weight: 600; }}
QPushButton#thinkToggle:hover {{ border-color: {border_hover}; color: {text}; background: transparent; }}
QPushButton#thinkToggle:checked {{ border-color: {accent}; color: {accent}; background: {accent_wash}; }}
QPushButton#thinkToggle:disabled {{ border-color: {border}; color: {text_disabled}; background: transparent; }}
QFrame#segBar {{ background: {control}; border: 1px solid {border}; border-radius: 9px; }}
QPushButton#seg {{ background: transparent; border: 1px solid transparent; border-radius: 7px; padding: 7px 4px; color: {text_muted}; font-weight: 600; font-size: 12px; }}
QPushButton#seg:hover {{ color: {text}; }}
QPushButton#seg:checked {{ background: {raised}; border: 1px solid {border_strong}; color: {accent}; }}
QPushButton#seg[running="true"] {{ color: {status_busy}; }}
QFrame#sidebarRule {{ background: {border}; border: none; }}
QWidget#sidebarPanel, QStackedWidget#sectionStack {{ background: transparent; }}
QPushButton#ghost {{ background: transparent; border: 1px solid transparent; border-radius: 7px; color: {text_muted}; text-align: left; padding: 7px 10px; font-size: 12px; }}
QPushButton#ghost:hover {{ background: {hover}; color: {text}; }}
QPushButton#ghost:checked {{ background: {accent_wash}; color: {accent}; }}
QPushButton#ghost:disabled {{ color: {text_disabled}; background: transparent; border-color: transparent; }}
QLineEdit#chatSearch {{ padding: 7px 10px; border-radius: 8px; font-size: 12px; }}
QListWidget#runList::item {{ padding: 8px 8px; }}
QFrame#statusCard {{ background: {control}; border: 1px solid {border}; border-radius: 9px; }}
QLabel#statusTitle {{ font-weight: 600; font-size: 12px; }}
QLabel#statusModel {{ color: {text_subtle}; font-size: 11px; }}
QLabel#statusDot {{ font-size: 11px; color: {text_disabled}; }}
QLabel#statusDot[state="ok"] {{ color: {status_ok}; }}
QLabel#statusDot[state="busy"] {{ color: {status_busy}; }}
QLabel#statusDot[state="error"] {{ color: {danger}; }}
QScrollBar:vertical {{ background: transparent; width: 9px; }}
QScrollBar::handle:vertical {{ background: {border_strong}; border-radius: 4px; min-height: 24px; }}
QScrollBar::handle:vertical:hover {{ background: {border_hover}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 9px; }}
QScrollBar::handle:horizontal {{ background: {border_strong}; border-radius: 4px; min-width: 24px; }}
QScrollBar::handle:horizontal:hover {{ background: {border_hover}; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
"""

def build_palette():
    """A Qt palette made from the current colors.

    The style sheet paints almost everything, but text selection in a line edit, placeholder text, the controls in
    Qt's own dialogs and anything else it does not mention take their colors from the palette, so it follows the
    theme too (otherwise a dark theme keeps the light default and a light one keeps the dark).

    Link colors are deliberately left alone: Qt writes them into the HTML it produces, and gui/markdown.py finds and
    replaces its default blue with the accent.
    """
    from PySide6.QtGui import QColor, QPalette
    role, group = QPalette.ColorRole, QPalette.ColorGroup
    palette = QPalette()
    for r, token in ((role.Window, "base"), (role.WindowText, "text"), (role.Base, "surface"), (role.AlternateBase, "raised"),
                     (role.Text, "text"), (role.Button, "raised"), (role.ButtonText, "text"), (role.BrightText, "text"),
                     (role.ToolTipBase, "raised"), (role.ToolTipText, "text"), (role.PlaceholderText, "text_muted"),
                     (role.Highlight, "selection"), (role.HighlightedText, "selection_text")):
        palette.setColor(r, QColor(C[token]))
    for r in (role.WindowText, role.Text, role.ButtonText):
        palette.setColor(group.Disabled, r, QColor(C["text_disabled"]))
    return palette


def apply_palette(name: str) -> str:
    """Switch the shared COLORS to a theme (a palette name, or "system") and return the matching stylesheet."""
    COLORS.update(PALETTES[resolve(name)])
    return build_stylesheet()


STYLE = build_stylesheet()
