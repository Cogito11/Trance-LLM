"""Sidebar presentation, folder operations and menus."""
from __future__ import annotations

from PySide6.QtCore import Qt, QPoint, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QListWidgetItem
from . import chat_order
from .conversation_list import EXCERPT_ROLE, DEPTH_ROLE, KIND_ROLE, OPEN_ROLE, REPLYING_ROLE
from .widgets import round_popup


class ChatSidebarMixin:
    def _refresh_chats(self):
        scroll = self.chat_list.verticalScrollBar().value()
        searching = bool(self.chat_search.text().strip())
        self.chat_list.draggable = not searching
        self._filter_active = False
        self.chat_list.blockSignals(True); self.chat_list.clear()
        self._chat_items, self._folder_items, self._reply_item = {}, {}, None
        for kind, thing, extra in chat_order.rows(self.chats, self.folders, expand_all=searching):
            if kind == "section":
                item = QListWidgetItem(extra); key = thing
                item.setFlags(Qt.ItemFlag.NoItemFlags)
            elif kind == "folder":
                item = QListWidgetItem(thing["name"]); key = thing["id"]
                item.setToolTip(str(self.chat_store.dirs[key]))
                item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                item.setData(OPEN_ROLE, thing["open"] or searching)
                item.setData(DEPTH_ROLE, extra)
                self._folder_items[key] = item
            else:
                title = thing.get("title", "Conversation")
                item = QListWidgetItem(title); item.setToolTip(title); key = thing["id"]
                item.setData(DEPTH_ROLE, extra)
                self._chat_items[key] = item
            item.setData(Qt.ItemDataRole.UserRole, key); item.setData(KIND_ROLE, kind)
            item.setData(REPLYING_ROLE, False)
            self.chat_list.addItem(item)
        self.chat_list.blockSignals(False)
        self._sync_chat_selection()
        self._mark_replying(self._replying_chat_id())
        self.chat_list.verticalScrollBar().setValue(scroll)
        self._apply_chat_filter()
        self.chat_list.sync_hover()

    def _sync_chat_selection(self):
        active = self.current_chat["id"] if self.current_chat else None
        self.chat_list.blockSignals(True)
        self.chat_list.setCurrentItem(self._chat_items.get(active))
        self.chat_list.blockSignals(False)

    def _mark_replying(self, replying):
        """Show the reply indicator on the chat or the first visible ancestor."""
        item = self._chat_items.get(replying)
        if replying and item is None:
            chat = self._chat_by_id(replying)
            parent = chat.get("sidebar_folder") if chat else None
            parents = {f["id"]: f["parent"] for f in self.folders}
            while parent and item is None:
                item = self._folder_items.get(parent)
                parent = parents.get(parent)
        if self._reply_item is not item:
            if self._reply_item: self._reply_item.setData(REPLYING_ROLE, False)
            if item: item.setData(REPLYING_ROLE, True)
            self._reply_item = item

    def _search_chats(self, text):
        # Rebuild only when entering or leaving a search that expands closed folders.
        searching = bool(text.strip())
        if searching != self._filter_active and any(not f["open"] for f in self.folders):
            self._refresh_chats()
        else:
            self.chat_list.draggable = not searching
            self._apply_chat_filter()

    def _apply_chat_filter(self):
        query = self.chat_search.text().strip().casefold()
        if query:
            matches = self.search_index.start(query, self.chats)
        else:
            self.search_index.cancel()
            matches = None
        self._show_chat_matches(matches)

    def _show_chat_matches(self, matches):
        query = matches is not None
        if not query and not self._filter_active:
            visible = bool(self.chat_list.count())
        else:
            visible = False
            ancestors = []
            for row in range(self.chat_list.count()):
                item = self.chat_list.item(row)
                kind = item.data(KIND_ROLE)
                if kind != "chat":
                    item.setHidden(bool(query))
                    ancestors = ancestors[:item.data(DEPTH_ROLE)] if kind == "folder" else []
                    ancestors.append(item)
                    continue
                key = item.data(Qt.ItemDataRole.UserRole)
                excerpt = self.search_index.excerpts.get(key)
                item.setData(EXCERPT_ROLE, excerpt[1] if excerpt else None)
                match = not query or key in matches
                item.setHidden(not match)
                if match:
                    visible = True
                    depth = item.data(DEPTH_ROLE)
                    for parent in ancestors[:depth or 1]:
                        parent.setHidden(False)
            if not query: visible = bool(self.chat_list.count())
        self._filter_active = bool(query)
        self.search_progress.setVisible(self.search_index.searching)
        self.chat_empty.setText("" if self.search_index.searching else "No chats match your search" if query else "No saved chats yet")
        self.chat_list.setVisible(visible); self.chat_empty.setVisible(not visible)

    # ---- sidebar folders and dragging -------------------------------------------------------------------------------

    def _row_selected(self, row):
        item = self.chat_list.item(row)
        if item is None or item.data(KIND_ROLE) != "chat": return
        index = next((i for i, c in enumerate(self.chats) if c["id"] == item.data(Qt.ItemDataRole.UserRole)), None)
        if index is not None:
            self._select_chat(index)
            self._jump_search_result(item)

    def _jump_search_result(self, item):
        if not self._filter_active or not self.current_chat: return
        key = item.data(Qt.ItemDataRole.UserRole)
        if key != self.current_chat["id"] or key not in self.search_index.excerpts: return
        self.find_bar.open()
        self.find_bar.query.setText(self.chat_search.text().strip())
        self.find_bar.search()
        if not self.find_bar.hits: self.transcript.jump_to(self.search_index.excerpts[key][0])

    def _organise(self, change):
        chats, folders = list(self.chats), [dict(f) for f in self.folders]
        parents = {c["id"]: c.get("sidebar_folder") for c in chats}
        try:
            change()
            self.chat_store.organise(self.chats, self.folders)
        except (OSError, ValueError) as exc:
            self.chats[:], self.folders[:] = chats, folders
            for chat in chats: chat_order.place(chat, parents[chat["id"]])
            self.statusBar().showMessage(f"Could not update folders: {exc}")
            return False
        self._refresh_chats()
        return True

    def _toggle_folder(self, folder_id):
        folder = next((f for f in self.folders if f["id"] == folder_id), None)
        if folder is None: return
        folder["open"] = not folder["open"]
        try:
            self.chat_store.save_order(self.chats, self.folders)
        except OSError as exc:
            folder["open"] = not folder["open"]
            self.statusBar().showMessage(f"Could not save folder state: {exc}")
            return
        self._refresh_chats()

    def _chat_dropped(self, chat_id, kind, key, below):
        folder, beside, after = "", "", kind == "end"
        if kind == "folder":
            folder = key
        elif kind == "chat":
            target = next((c for c in self.chats if c["id"] == key), None)
            if not target: return
            folder, beside, after = target.get("sidebar_folder", ""), key, below
        self._organise(lambda: chat_order.move_chat(self.chats, chat_id, folder, beside, after))

    def _folder_dropped(self, folder_id, beside, after):
        self._organise(lambda: chat_order.move_folder(self.folders, folder_id, beside, after))

    def _ask_new_folder(self, parent=""):
        self.rename_prompt.ask(f"newfolder:{parent}", "", heading="New subfolder" if parent else "New folder",
                               placeholder="Folder name", save="Create")

    def _show_folder_menu(self, folder_id, position):
        folder = next((f for f in self.folders if f["id"] == folder_id), None)
        if folder is None: return
        menu = self._chat_menu()
        create = menu.addAction("New subfolder")
        rename = menu.addAction("Rename folder")
        remove = menu.addAction("Delete folder"); remove.setToolTip("Move its chats and subfolders up one level")
        menu.setToolTipsVisible(True)
        action = menu.exec(position)
        menu.deleteLater()
        if action == create: self._ask_new_folder(folder_id)
        elif action == rename:
            self.rename_prompt.ask(f"folder:{folder_id}", folder["name"], heading="Rename folder", placeholder="Folder name")
        elif action == remove: self._delete_folder(folder_id)

    def _delete_folder(self, folder_id):
        def change():
            parent = next(f["parent"] for f in self.folders if f["id"] == folder_id)
            for chat in self.chats:
                if chat.get("sidebar_folder") == folder_id: chat_order.place(chat, parent)
            for folder in self.folders:
                if folder["parent"] == folder_id: folder["parent"] = parent
            self.folders[:] = [f for f in self.folders if f["id"] != folder_id]
        if self._organise(change): self.statusBar().showMessage("Folder deleted. Its contents moved up one level.")

    def _name_folder(self, request, name):
        kind, key = request.split(":", 1)
        folder = next((f for f in self.folders if f["id"] == key), None)
        if key and not folder: return
        def change():
            if kind == "folder":
                folder["name"] = name
            else:
                self.folders.append(chat_order.new_folder(name, key))
                if folder: folder["open"] = True
        self._organise(change)

    def _chat_context_menu(self, position):
        item = self.chat_list.itemAt(position)
        if item is None or item.data(KIND_ROLE) == "section": return
        show = self._show_folder_menu if item.data(KIND_ROLE) == "folder" else self._show_chat_menu
        show(item.data(Qt.ItemDataRole.UserRole), self.chat_list.viewport().mapToGlobal(position))

    def _open_chat_menu(self):
        if self.current_chat: self._show_chat_menu(self.current_chat["id"], anchor=self.chat_menu_button)

    def _show_chat_menu(self, chat_id, position=None, *, anchor=None):
        """The one chat menu, shared by the sidebar's right-click and ⋯ and the header's ⋯."""
        menu = self._chat_menu()
        chat = next((c for c in self.chats if c["id"] == chat_id), None)          # None: a temporary chat
        show = menu.addAction("Show in folder")
        rename = menu.addAction("Rename")
        duplicate = menu.addAction("Duplicate")
        export_menu = menu.addMenu("Export"); round_popup(export_menu)        # the two formats open to the side
        export_markdown = export_menu.addAction("Export as Markdown")
        export_json = export_menu.addAction("Export as JSON")
        delete = menu.addAction("Delete")
        menu.setToolTipsVisible(True)
        if chat is None:                               # a temporary chat is never saved, so it has nothing to copy into history
            for entry in (duplicate, show):
                entry.setEnabled(False); entry.setToolTip("Temporary chats are not saved. Use Save Chat first")
        if chat_id == self._replying_chat_id():       # the chat a reply is being written into can still be renamed and copied, but not deleted
            delete.setEnabled(False); delete.setToolTip("Stop the response before deleting this chat")
        if anchor is not None:                       # drop down under the button, right edges aligned
            position = anchor.mapToGlobal(QPoint(anchor.width() - menu.sizeHint().width(), anchor.height() + 4))
        export_menu.setToolTipsVisible(True)
        action = menu.exec(position)
        menu.deleteLater()
        if action is None: return
        if action == show:
            path = self.chat_store.paths.get(chat_id)
            if not path or not path.is_file() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent))):
                self.statusBar().showMessage("Could not open the folder for this chat.")
        elif action == rename: self._rename_chat(chat_id)
        elif action == duplicate: self._duplicate_chat(chat_id)
        elif action == export_markdown: self._export_chat(chat_id, "markdown")
        elif action == export_json: self._export_chat(chat_id)
        elif action == delete: self._delete_chat(chat_id)
