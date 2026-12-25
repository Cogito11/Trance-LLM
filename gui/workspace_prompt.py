"""The workspace popups: choosing a chat's folder, looking after the folders, and what to do with a deleted chat's files.

They only ask and report; the window does the work. A row is ``{"name", "title", "detail", "current"}``; ``name`` is
"" for the row that stands for a chat's own folder before it exists, and "/" for a folder chosen elsewhere.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QAbstractItemView, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QPushButton, QVBoxLayout

from .modal import ModalOverlay


def _button(text: str, slot, name: str = "") -> QPushButton:
    button = QPushButton(text)
    if name: button.setObjectName(name)
    button.setCursor(Qt.CursorShape.PointingHandCursor); button.setAutoDefault(False)
    button.clicked.connect(lambda _checked=False: slot())
    return button


def _text(name: str = "") -> QLabel:
    label = QLabel(); label.setWordWrap(True); label.setTextFormat(Qt.TextFormat.PlainText)       # titles and folder names are data
    if name: label.setObjectName(name)
    return label


class WorkspacePrompt(ModalOverlay):
    """``ask`` picks a folder for one chat; ``manage`` lists them all, to open, export or delete."""
    picked = Signal(str, str)              # chat id, folder name ("" for the chat's own)
    create_requested = Signal(str, str)    # chat id, the name typed
    folder_requested = Signal(str)         # chat id: choose a folder elsewhere on the computer
    open_requested = Signal(str, str)      # chat id ("" when managing), folder name ("" for the chat's current folder)
    export_requested = Signal(list)        # folder names
    delete_requested = Signal(list)        # folder names, already confirmed

    CARD_WIDTH, CARD_HEIGHT = 620, 560

    def __init__(self, parent):
        super().__init__(parent)
        self.chat_id, self.managing, self._armed, self._rows = "", False, False, []
        box = QVBoxLayout(self.card); box.setContentsMargins(24, 22, 24, 20); box.setSpacing(10)
        self.title = _text("modalTitle"); box.addWidget(self.title)
        self.intro = _text("muted"); box.addWidget(self.intro)
        self.list = QListWidget(); self.list.setObjectName("workspaceList"); self.list.setAccessibleName("Workspace folders")
        self.list.setTextElideMode(Qt.TextElideMode.ElideMiddle); self.list.setWordWrap(False)
        self.list.itemSelectionChanged.connect(self._selection_changed)
        self.list.itemDoubleClicked.connect(lambda _item: None if self.managing else self._use())
        box.addWidget(self.list, 1)
        self.empty = _text("muted"); self.empty.setText("There are no workspace folders yet."); box.addWidget(self.empty)
        create = QHBoxLayout(); create.setSpacing(8)
        self.name_edit = QLineEdit(); self.name_edit.setPlaceholderText("Name for a new workspace"); self.name_edit.setMaxLength(60)
        self.name_edit.returnPressed.connect(self._create)
        self.create_button = _button("Create and use", self._create)
        create.addWidget(self.name_edit, 1); create.addWidget(self.create_button); box.addLayout(create)
        self.note = _text("muted"); box.addWidget(self.note)
        row = QHBoxLayout(); row.setSpacing(8)
        self.folder_button = _button("Choose a folder\u2026", lambda: self._ask_folder())
        self.open_button = _button("Open folder", self._open)
        self.export_button = _button("Export\u2026", lambda: self.export_requested.emit(self.selected()))
        self.delete_button = _button("Delete", self._delete, "dangerButton")
        self.cancel_button = _button("Cancel", self.dismiss)
        self.use_button = _button("Use this workspace", self._use, "primary")
        for widget in (self.folder_button, self.open_button, self.export_button, self.delete_button): row.addWidget(widget)
        row.addStretch(1); row.addWidget(self.cancel_button); row.addWidget(self.use_button); box.addLayout(row)

    def _fill(self, rows: list[dict]):
        self._rows = rows
        self.list.clear()
        for row in rows:
            item = QListWidgetItem(f"{row['title']}{'   \u2713 in use by this chat' if row.get('current') else ''}\n{row['detail']}")
            item.setData(Qt.ItemDataRole.UserRole, row["name"]); item.setToolTip(row["title"])
            self.list.addItem(item)
            if row.get("current"): self.list.setCurrentItem(item)
        self.list.setVisible(bool(rows)); self.empty.setVisible(not rows)
        self._selection_changed()

    def ask(self, chat_id: str, chat_title: str, rows: list[dict], note: str = ""):
        self.chat_id, self.managing = chat_id, False
        self.title.setText(f"Workspace for \u201c{chat_title}\u201d")
        self.intro.setText("The folder the workspace tools and attached files use. Pick one below, start a new one, or choose a folder "
                           "anywhere on your computer. Switching keeps both folders as they are.")
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.name_edit.clear()
        for widget in (self.name_edit, self.create_button, self.folder_button, self.use_button): widget.setVisible(True)
        for widget in (self.export_button, self.delete_button): widget.setVisible(False)
        self.cancel_button.setText("Cancel")
        self.note.setText(note); self.note.setVisible(bool(note))
        self._fill(rows)
        self.open(); self.list.setFocus()

    def manage(self, rows: list[dict]):
        self.chat_id, self.managing = "", True
        self.title.setText("Workspaces")
        self.intro.setText("The folders inside Workspace. Select one or more to open, export as a zip or delete. Folders you chose "
                           "elsewhere on your computer are not listed, and the app never deletes them.")
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        for widget in (self.name_edit, self.create_button, self.folder_button, self.use_button): widget.setVisible(False)
        for widget in (self.export_button, self.delete_button): widget.setVisible(True)
        self.cancel_button.setText("Close")
        self.note.setText(""); self.note.setVisible(False)
        self._fill(rows)
        self.open(); self.list.setFocus()

    def selected(self) -> list[str]:
        return [item.data(Qt.ItemDataRole.UserRole) for item in self.list.selectedItems()]

    def _selection_changed(self):
        chosen = self.selected()
        self._armed = False
        self.delete_button.setText("Delete"); self.export_button.setEnabled(bool(chosen)); self.delete_button.setEnabled(bool(chosen))
        self.use_button.setEnabled(len(chosen) == 1)
        self.open_button.setEnabled(not self.managing or len(chosen) == 1)
        if self.managing: self.note.setVisible(False)

    def _use(self):
        chosen = self.selected()
        if len(chosen) != 1 or self.isHidden(): return
        self._close(); self.picked.emit(self.chat_id, chosen[0])

    def _create(self):
        if self.managing or self.isHidden() or not self.name_edit.text().strip(): return
        self._close(); self.create_requested.emit(self.chat_id, self.name_edit.text().strip())

    def _ask_folder(self):
        self._close(); self.folder_requested.emit(self.chat_id)

    def _open(self):
        chosen = self.selected()
        self.open_requested.emit(self.chat_id, chosen[0] if len(chosen) == 1 else "")

    def _delete(self):
        chosen = self.selected()
        if not chosen: return
        if not self._armed:                     # the first click says what would go; the second does it
            self._armed = True
            used = [row for row in self._rows if row["name"] in chosen and row.get("used")]
            warning = f" {len(used)} of them {'is' if len(used) == 1 else 'are'} still used by a chat." if used else ""
            self.note.setText(f"This permanently deletes {len(chosen)} folder{'s' if len(chosen) != 1 else ''} and every file inside.{warning} It cannot be undone.")
            self.note.setVisible(True)
            self.delete_button.setText("Delete permanently")
            return
        self.delete_requested.emit(chosen)


class ChatDeletePrompt(ModalOverlay):
    """Deleting a chat that has files: keep them or not."""
    decided = Signal(str, bool)             # chat id, whether its files go too

    CARD_WIDTH, CARD_HEIGHT = 560, 300

    def __init__(self, parent):
        super().__init__(parent)
        self.chat_id = ""
        box = QVBoxLayout(self.card); box.setContentsMargins(24, 22, 24, 20); box.setSpacing(12)
        self.title = _text("modalTitle"); box.addWidget(self.title)
        self.summary = _text(); box.addWidget(self.summary)
        self.note = _text("muted"); box.addWidget(self.note)
        box.addStretch(1)
        row = QHBoxLayout(); row.setSpacing(8)
        self.cancel_button = _button("Cancel", self.dismiss)
        self.keep_button = _button("Delete chat, keep files", lambda: self._decide(False))
        self.delete_button = _button("Delete chat and files", lambda: self._decide(True), "dangerButton")
        row.addWidget(self.cancel_button); row.addStretch(1); row.addWidget(self.keep_button); row.addWidget(self.delete_button); box.addLayout(row)

    def ask(self, chat_id: str, title: str, folder: str, files: str):
        self.chat_id = chat_id
        self.title.setText(f"Delete \u201c{title}\u201d?")
        self.summary.setText(f"Its workspace, Workspace/{folder}, holds {files}.")
        self.note.setText("Keep them to carry on in another chat, or export them later from Settings. Deleting them cannot be undone.")
        self.open()
        self.cancel_button.setFocus()

    def _decide(self, files_too: bool):
        if self.isHidden(): return
        self._close()
        self.decided.emit(self.chat_id, files_too)
