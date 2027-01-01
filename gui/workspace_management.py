"""Chat workspace selection, management and export."""
from __future__ import annotations

import os
from functools import partial
from pathlib import Path
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QFontDatabase, QGuiApplication
from .presented_files import presented_files, checked_file, save_files
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout
from .modal import ModalOverlay
from .library import format_size
from . import storage
from .workspace import (
    Workspace, WorkspaceError, create_workspace, delete_workspace, export_workspaces, folder_for,
    folder_problem, list_workspaces, own_folder
)


def _resolve_workspace(base, name, external, protected):
    if external:
        problem = folder_problem(external, protected)
        if problem: raise WorkspaceError(problem)
        return Workspace.at(external)
    return Workspace(base, name)


class SourcePreview(ModalOverlay):
    """Read-only text view for scripts and other files with executable associations."""
    CARD_WIDTH, CARD_HEIGHT = 820, 640

    def __init__(self, parent):
        super().__init__(parent)
        box = QVBoxLayout(self.card)
        box.setContentsMargins(20, 14, 20, 20)
        row = QHBoxLayout()
        self.name = QLabel()
        self.name.setTextFormat(Qt.TextFormat.PlainText)
        self.name.setWordWrap(True)
        row.addWidget(self.name, 1)
        close = QPushButton("Close")
        close.clicked.connect(self.dismiss)
        row.addWidget(close)
        box.addLayout(row)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        box.addWidget(self.text)
        self.closed.connect(self.text.clear)

    def preview(self, name, text):
        self.name.setText(name)
        self.text.setPlainText(text)
        self.open()
        self.text.setFocus()


class WorkspaceManagementMixin:
    def _protected_folders(self) -> list[Path]:
        """What may never be handed to a model as a workspace: the app's settings, home and program folders."""
        return [self.state_dir, storage.ROOT, Path(__file__).resolve().parents[1]]

    def _workspace_opener(self, chat):
        """Snapshot paths on the UI thread. Check the folder again on each actual access."""
        external = str(chat.get("workspace_path") or "")
        return partial(_resolve_workspace, self.workspace_dir, "" if external else folder_for(chat),
                       external, self._protected_folders() if external else ())

    def _workspace_of(self, chat) -> Workspace:
        return self._workspace_opener(chat)()

    def _workspace_name(self, chat) -> tuple[str, str]:
        """(what to call the chat's workspace, where it is)."""
        external = chat.get("workspace_path")
        if external: return str(external), str(external)
        folder = folder_for(chat)
        return f"Workspace/{folder}", str(self.workspace_dir / folder)

    def refresh_workspace_label(self):
        chat = self.current_chat
        if chat and (chat.get("workspace") or chat.get("workspace_path")):
            name, path = self._workspace_name(chat)
            self.agent_tools.set_folder(name.removeprefix("Workspace/"), path)        # the caption above it already says so
        else: self.agent_tools.set_folder("")

    def _open_folder(self, folder: Path):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _presented_action(self, index, number, action):
        chat = self.current_chat
        if not chat or not 0 <= index < len(chat["messages"]): return
        entries = presented_files(chat["messages"][index])
        if not 0 <= number < len(entries): return
        opener = self._workspace_opener(dict(chat))
        item = entries[number]
        try:
            workspace = opener()
            path = checked_file(workspace, item)
            if action == "copy":
                QGuiApplication.clipboard().setText(str(path))
                self.statusBar().showMessage("Copied file path", 3000)
            elif action == "folder":
                self._open_folder(path.parent)
            elif action == "open":
                # Opening a script, shortcut or application may execute it.
                allowed = {".pdf", ".docx", ".xlsx", ".pptx", ".txt", ".md", ".csv", ".json",
                           ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".wav", ".mp3", ".mp4"}
                if path.suffix.lower() not in allowed or (os.name != "nt" and path.stat().st_mode & 0o111):
                    try:
                        if item["size"] > 1 << 20: raise WorkspaceError("Too large to preview")
                        text = workspace.read(item["path"])
                    except WorkspaceError:
                        self._open_folder(path.parent)
                        self.statusBar().showMessage("Opened the folder so you can choose how to open this file.", 6000)
                        return
                    if not hasattr(self, "source_preview"):
                        self.source_preview = SourcePreview(self)
                        self.source_preview.setGeometry(self.rect())
                    self.source_preview.preview(path.name, text)
                elif not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
                    raise WorkspaceError(f"Could not open {path.name}.")
            elif action in ("save", "all"):
                if self.jobs.pending("save-presented"):
                    self.statusBar().showMessage("A file is already being saved.")
                    return
                multiple = action == "all"
                if multiple: destination = QFileDialog.getExistingDirectory(self, "Save all files")
                else: destination = QFileDialog.getSaveFileName(self, "Save a copy", path.name)[0]
                if not destination: return
                work = partial(save_files, opener, entries if multiple else [item], Path(destination), multiple)
                self.jobs.submit("save-presented", work, lambda text: self.statusBar().showMessage(text, 6000))
        except (WorkspaceError, OSError) as exc:
            self.statusBar().showMessage(str(exc), 8000)

    def _open_workspace(self, chat=None):
        chat = chat or self.current_chat
        if not chat: return
        try:
            workspace = self._workspace_of(chat)
            if not workspace.external: workspace.root.mkdir(parents=True, exist_ok=True)
        except (WorkspaceError, OSError) as error:
            self.statusBar().showMessage(f"Could not open the folder: {error}"); return
        self._open_folder(workspace.root)
        self.refresh_workspace_label()

    def _workspace_users(self, folder: str, excluding=None) -> list[dict]:
        """The chats, other than ``excluding``, that work in Workspace/``folder``."""
        chats, _keep = self._media_in_use()
        # Ignoring case, as Windows and macOS do: "Proj" and "proj" are one folder there, and nothing shared may be deleted.
        return [c for c in chats if c is not excluding and str(c.get("workspace") or "").casefold() == folder.casefold() and not c.get("workspace_path")]

    def _folder_details(self, files: int, size: int) -> str:
        return f"{files:,} file{'s' if files != 1 else ''}, {format_size(size)}" if files else "empty"

    def _workspace_rows(self, folders, chat=None) -> list[dict]:
        current = chat.get("workspace") if chat and not chat.get("workspace_path") else None
        rows = []
        users = {}
        for item in self._media_in_use()[0]:
            if item.get("workspace") and not item.get("workspace_path"):
                users.setdefault(item["workspace"].casefold(), []).append(item.get("title") or "Conversation")
        for found in folders:
            titles = users.get(found["name"].casefold(), [])
            used = ""
            if titles: used = f" \u00b7 used by \u201c{titles[0]}\u201d" + (f" and {len(titles) - 1} more" if len(titles) > 1 else "")
            else: used = " \u00b7 no chat uses it"
            rows.append({"name": found["name"], "title": found["name"], "detail": self._folder_details(found["files"], found["bytes"]) + used,
                         "used": bool(titles), "current": found["name"] == current})
        if chat is not None:
            if chat.get("workspace_path"):
                rows.insert(0, {"name": "/", "title": str(chat["workspace_path"]), "detail": "a folder on your computer", "used": True, "current": True})
            if not any(own_folder(chat, row["name"]) for row in rows):
                rows.insert(1 if chat.get("workspace_path") else 0,
                            {"name": "", "title": "This chat\u2019s own folder", "detail": "made when it is first needed", "used": False,
                             "current": not chat.get("workspace_path") and not chat.get("workspace_chosen")})
        return rows

    def _workspace_locked(self, chat) -> bool:
        """A folder is not swapped under a reply that is being written."""
        if chat is not None and chat is self.reply_chat and (self.engine.busy or self._busy):
            self.statusBar().showMessage("Wait for the reply to finish before changing its workspace"); return True
        return False

    def _choose_workspace(self):
        chat = self.current_chat
        if not chat or self._workspace_locked(chat): return
        def show(folders):
            if chat is self.current_chat and not self._workspace_locked(chat):
                self.workspace_prompt.ask(chat["id"], chat.get("title") or "Conversation", self._workspace_rows(folders, chat))
        self.jobs.submit("workspace-picker", partial(list_workspaces, self.workspace_dir), show, grace=0.005)

    def _set_workspace(self, chat, *, name: str = "", path: str = ""):
        """Point a chat at another folder: ``path`` elsewhere, ``name`` inside Workspace, or neither for its own."""
        previous = {key: chat[key] for key in ("workspace", "workspace_chosen", "workspace_path") if key in chat}
        for key in previous: chat.pop(key)
        if path: chat["workspace_path"] = path
        elif name:
            chat["workspace"] = name
            if not own_folder(chat, name): chat["workspace_chosen"] = True
        if any(c is chat for c in self.chats) and not self._save_chats(chat):
            for key in ("workspace", "workspace_chosen", "workspace_path"): chat.pop(key, None)
            chat.update(previous); return
        self.agent_tools.reset_approval(chat["id"])
        self.refresh_workspace_label()
        shown = self._workspace_name(chat)[0] if path or name else "its own folder"
        self.statusBar().showMessage(f"This chat now works in {shown}. File changes will ask for approval")

    def _workspace_picked(self, chat_id, name):
        chat = self._chat_by_id(chat_id)
        if chat is None or self._workspace_locked(chat): return
        current = "/" if chat.get("workspace_path") else chat.get("workspace", "")
        if name == current: return
        if name and not (self.workspace_dir / name).is_dir():
            self.statusBar().showMessage("That folder is no longer there"); return
        self._set_workspace(chat, name=name)

    def _workspace_created(self, chat_id, wanted):
        chat = self._chat_by_id(chat_id)
        if chat is None or self._workspace_locked(chat): return
        try: name = create_workspace(self.workspace_dir, wanted)
        except (WorkspaceError, OSError) as error: self.statusBar().showMessage(str(error)); return
        self._set_workspace(chat, name=name)

    def _workspace_folder_requested(self, chat_id):
        chat = self._chat_by_id(chat_id)
        if chat is None or self._workspace_locked(chat): return
        path = QFileDialog.getExistingDirectory(self, "Choose a folder for this chat to work in", str(chat.get("workspace_path") or Path.home()))
        if path: self._use_external_folder(chat, path)

    def _use_external_folder(self, chat, path):
        real = Path(path).resolve()
        if real.parent == self.workspace_dir.resolve():           # one of ours, picked through the file dialog
            self._set_workspace(chat, name=real.name); return
        problem = folder_problem(path, self._protected_folders())
        if problem: self.statusBar().showMessage(problem); return
        self._set_workspace(chat, path=str(real))

    def _workspace_open_requested(self, chat_id, name):
        if name and name != "/": self._open_folder(self.workspace_dir / name); return
        chat = self._chat_by_id(chat_id) if chat_id else None
        if chat: self._open_workspace(chat)
        else: self._open_folder(self.workspace_dir)

    # -- the folders as a whole (Settings)
    def _refresh_workspace_summary(self):
        self.jobs.submit("workspace-summary", partial(list_workspaces, self.workspace_dir),
                         self._show_workspace_summary, grace=0.005)

    def _show_workspace_summary(self, found):
        files, size = sum(f["files"] for f in found), sum(f["bytes"] for f in found)
        self.settings_page.workspaces_card.set_summary(
            f"{len(found)} folder{'s' if len(found) != 1 else ''} holding {self._folder_details(files, size) if files else 'no files'}." if found else "")

    def _manage_workspaces(self):
        def show(folders):
            if self.pages.currentIndex() == 5:
                self.workspace_prompt.manage(self._workspace_rows(folders))
        self.jobs.submit("workspace-picker", partial(list_workspaces, self.workspace_dir), show, grace=0.005)

    def _export_workspaces(self, names):
        if not names: return
        suggested = Path.home() / (f"{names[0]}.zip" if len(names) == 1 else "workspaces.zip")
        target, _ = QFileDialog.getSaveFileName(self, "Export workspaces", str(suggested), "Zip archive (*.zip)")
        if not target: return
        if not target.lower().endswith(".zip"): target += ".zip"
        if self.jobs.pending(("export", target)):
            self.statusBar().showMessage(f"An export to {target} is already running")
            return
        def finished(count):
            self.statusBar().showMessage(f"Exported {count:,} file{'s' if count != 1 else ''} to {target}")
        self.jobs.submit(("export", target), partial(export_workspaces, self.workspace_dir, list(names), Path(target)),
                         finished, grace=0.005)

    def _delete_workspaces(self, names):
        replying = str(self.reply_chat.get("workspace") or "").casefold() if self.reply_chat is not None and (self.engine.busy or self._busy) else ""
        deleted, problem = 0, ""
        for name in names:
            if name.casefold() == replying: problem = f"{name} is in use by the reply being written."; continue
            try: delete_workspace(self.workspace_dir, name); deleted += 1
            except WorkspaceError as error: problem = str(error)
        self.statusBar().showMessage(problem or f"Deleted {deleted} workspace folder{'s' if deleted != 1 else ''}")
        self._manage_workspaces()
        self._refresh_workspace_summary()

    def _copy_workspace(self, source, target):
        """A branched or duplicated chat gets its own folder, holding a copy of the files as they are now. A chat that
        works in a folder the person picked keeps working there, and so does its copy."""
        for key in ("workspace", "workspace_chosen", "workspace_path"): target.pop(key, None)
        if source.get("workspace_path"): target["workspace_path"] = source["workspace_path"]; return
        if not source.get("workspace"): return
        name = folder_for(source)
        if source.get("workspace_chosen"): target.update(workspace=name, workspace_chosen=True); return
        try:
            old = Workspace(self.workspace_dir, name)
            if old.list_files()[0]:
                old.copy_to(Workspace(self.workspace_dir, folder_for(target)))
        except (WorkspaceError, OSError) as error:
            self.statusBar().showMessage(f"The new chat starts with an empty workspace: {error}")
