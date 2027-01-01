"""Chat navigation, editing, lifecycle and export."""
from __future__ import annotations

import copy
import re
from pathlib import Path
import time
import uuid
from PySide6.QtCore import Qt
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import QFileDialog
from .export import chat_markdown
from .context_usage import invalidate
from .storage import atomic_json, atomic_text, new_chat
from .workspace import WorkspaceError, delete_workspace, folder_for, measure, rename_folder
from .conversation_list import KIND_ROLE


class ChatActionsMixin:
    def _navigation_locked(self):
        """Whether opening another chat has to wait. A reply being written into a saved chat does not stop you looking at
        other chats: it carries on where it is. (A temporary chat is only in memory, so leaving it would lose the reply.)
        Loading a model or running a comparison still keep the open chat as it is."""
        if not (self.engine.busy or self._busy): return False
        return not (self.operation == "chat" and self.reply_chat is not None and not self.reply_chat.get("temporary"))

    def _viewing_reply(self):
        """Whether the open chat is the one a reply is being written into."""
        return self.reply_chat is not None and self.current_chat is self.reply_chat

    def _actions_locked(self):
        """Edit, Branch and Delete on messages wait only while the reply they could disturb is being written: other chats are free."""
        if not (self.engine.busy or self._busy): return False
        return not (self.operation == "chat" and self.reply_chat is not None and not self._viewing_reply())

    def _new_chat(self, *, temporary=False, force=False):
        if self._navigation_locked() and not force:
            self.statusBar().showMessage("Stop the current response before starting a new conversation"); return
        chat = new_chat(self.active_model)
        if temporary: chat.update(temporary=True,title="Temporary chat")
        self.current_chat=chat
        self._display_chat()

    def _swap_draft(self):
        """Put away what was typed in the chat that was open and bring back what was typed in the one that is open now."""
        previous, text = self._draft_chat_id, self.composer.toPlainText()
        if previous is not None:
            if text.strip(): self._drafts[previous] = text
            else: self._drafts.pop(previous, None)
            if self.pending_images: self._draft_images[previous] = self.pending_images
            else: self._draft_images.pop(previous, None)
            if self.pending_files: self._draft_files[previous] = self.pending_files
            else: self._draft_files.pop(previous, None)
            if self.pending_memos: self._draft_memos[previous] = self.pending_memos
            else: self._draft_memos.pop(previous, None)
        self._draft_chat_id = self.current_chat["id"] if self.current_chat else None
        self.pending_images = self._draft_images.pop(self._draft_chat_id, []) if self._draft_chat_id else []
        self.pending_files = self._draft_files.pop(self._draft_chat_id, []) if self._draft_chat_id else []
        self.pending_memos = self._draft_memos.pop(self._draft_chat_id, [])
        self._refresh_strip()
        self.composer.setPlainText(self._drafts.pop(self._draft_chat_id, "") if self._draft_chat_id else "")
        self.composer.moveCursor(QTextCursor.MoveOperation.End)

    def _generation_block_reason(self):
        """Why Regenerate and Generate response cannot be used right now (they need the engine to themselves), or \"\"."""
        if self.training_active: return "wait for training to finish"
        if not (self.engine.busy or self._busy): return ""
        return {"chat": "available when the current reply has finished", "load": "wait for the model to finish loading"}.get(self.operation, "wait for the current task to finish")

    def _update_composer_hint(self):
        generating = self._busy and self.operation == "chat" and self.reply_chat is not None
        caps = self.abilities
        if not generating: text = "Enter the text to be spoken\u2026" if self.active_model and caps["audio_out"] and not caps["text_out"] else "Enter a Message\u2026"
        elif self._viewing_reply(): text = "Stop the response or queue a follow-up\u2026"
        else: text = f"Stop the response in \u201c{self._reply_title()}\u201d to send a message\u2026"
        self.composer.setPlaceholderText(text)

    def _reply_title(self):
        title = (self.reply_chat or {}).get("title") or "Conversation"
        return title if len(title) <= 28 else title[:27] + "\u2026"

    def _refresh_reply_marks(self):
        """Everything that depends on which chat is open while a reply is being written into one of them."""
        self.transcript.set_actions_locked(self._actions_locked())
        self.transcript.set_generation_blocked(self._generation_block_reason())
        self._update_composer_hint()
        self._refresh_turn()
        self._mark_replying(self._replying_chat_id())
        self.chat_list.viewport().update()

    def _display_chat(self):
        self.find_bar.close_search()
        if self._draft_chat_id != self.current_chat["id"]:
            self._queue_scope = None
        self._sync_queue(render=False)
        self.speech.cancel()
        self.tools.select_chat(self.current_chat["id"])
        self.agent_tools.select_chat(self.current_chat["id"])
        self._tool_count_changed()
        self.refresh_workspace_label()
        previous = self._temporary_id
        self._temporary_id = self.current_chat["id"] if self.current_chat.get("temporary") else None
        self._sync_chat_selection(); self._swap_draft()
        if previous and previous != self._temporary_id:
            self.clocks.remove_chat(previous)
            self._queues.pop(previous, None)
            self._drafts.pop(previous, None)
            self._draft_images.pop(previous, None)
            self._draft_files.pop(previous, None)
            self._draft_memos.pop(previous, None)
            self._collect_media()
        self._refresh_reply_marks()
        self.clocks.mark_read(self.current_chat["id"])
        self.clocks.sync_messages(render=False)
        self.transcript.follow_end()                  # opening a chat shows its latest messages
        self.transcript.render(self.current_chat.get("messages",[]))
        self._show_chat_content()
        self._update_context()
        self._show_page(0)

    def _replying_chat_id(self):
        """The id of the chat a reply is being written into right now, or None. That chat cannot be deleted until the reply is done."""
        if self._busy and self.operation == "chat" and self.reply_chat is not None: return self.reply_chat["id"]
        return None

    def _chat_by_id(self, chat_id):
        """A saved chat, or the open chat when it is a temporary one (those never enter self.chats)."""
        chat = next((chat for chat in self.chats if chat["id"] == chat_id),None)
        if chat is None and self.current_chat and self.current_chat["id"] == chat_id: chat = self.current_chat
        return self._open_history_chat(chat) if chat is not None else None

    def _open_history_chat(self, chat):
        try:
            return self.history.open(chat, (self.current_chat, self.reply_chat))
        except (OSError, ValueError) as error:
            problem = f"Could not open conversation: {error}"
            self.chat_store.problems.append(problem)
            self.statusBar().showMessage(problem)
            return None

    def _rename_chat(self, chat_id):
        chat = self._chat_by_id(chat_id)
        if chat is None: return
        self.rename_prompt.ask(chat_id, chat.get("title","Conversation"))        # an in-app popup; _apply_rename finishes the job

    def _apply_rename(self, chat_id, title):
        if chat_id.startswith(("folder:", "newfolder:")): self._name_folder(chat_id, title); return
        chat = self._chat_by_id(chat_id)           # looked up again: the popup does not block, so the chat may have changed meanwhile
        if chat is None: return
        problem = self._set_chat_title(chat, title)
        if problem: self.statusBar().showMessage(problem)

    def _set_chat_title(self, chat, title) -> str:
        """Name a chat, moving its workspace folder to match. Returns what went wrong, or "" when nothing did."""
        previous = {key: chat[key] for key in ("title", "named", "workspace") if key in chat}
        problem, folder = "", None
        chosen = chat.get("workspace_path") or chat.get("workspace_chosen")
        if not chosen and (chat.get("workspace") or (self.workspace_dir / folder_for(dict(chat))).is_dir()) \
                and not self._workspace_users(folder_for(dict(chat)), excluding=chat):
            folder = folder_for(chat)
            try: rename_folder(self.workspace_dir, chat, title)
            except WorkspaceError as error: problem = f"The workspace folder kept its old name. {error}"
        chat["title"], chat["named"] = title, True
        # A temporary chat has no history entry yet; it keeps the new name for when it is saved.
        if any(c is chat for c in self.chats) and not self._save_chats(chat):
            moved = chat.get("workspace")
            if folder and moved != folder and (self.workspace_dir / moved).is_dir():
                try: (self.workspace_dir / moved).rename(self.workspace_dir / folder)
                except OSError: previous["workspace"] = moved             # it stays where it went, so the chat must follow it
            for key in ("title", "named", "workspace"): chat.pop(key, None)
            chat.update(previous)
            problem = "The new name could not be saved."
        self._refresh_chats(); self.refresh_workspace_label()
        return problem

    def _delete_chat(self, chat_id, *, files=None):
        """Delete a chat. ``files`` says whether its workspace folder goes too; None asks first if there is anything in it."""
        if chat_id == self._replying_chat_id() or (self.flow.chats.active and chat_id == self.flow.chats.active.chat_id):
            self.statusBar().showMessage("Stop the current response before deleting this chat"); return
        index = next((i for i,chat in enumerate(self.chats) if chat["id"] == chat_id),None)
        doomed = self._chat_by_id(chat_id)
        if doomed is None: return
        folder = self._removable_folder(doomed)
        if folder and files is None:
            count, size, _newest = measure(self.workspace_dir / folder)
            if count:
                self.chat_delete_prompt.ask(chat_id, doomed.get("title") or "Conversation", folder, self._folder_details(count, size)); return
        if index is None:
            if self.current_chat and self.current_chat["id"] == chat_id and self.current_chat.get("temporary"):
                self._new_chat(force=True)           # a temporary chat is only in memory: deleting it discards it
                if files and folder: self._delete_chat_folder(folder)
            return
        neighbor = self._neighbor_of(chat_id)
        deleted = self.chats.pop(index)
        if not self._save_chats(deleted=chat_id):
            self.chats.insert(index,deleted)
            return
        self.clocks.remove_chat(chat_id)
        self._queues.pop(chat_id, None)
        self._refresh_chats()
        self._drafts.pop(chat_id, None); self._draft_images.pop(chat_id, None); self._draft_files.pop(chat_id, None)
        self._draft_memos.pop(chat_id, None)
        if self._draft_chat_id == chat_id: self._draft_chat_id = None
        if self.current_chat and self.current_chat["id"] == chat_id:
            if self.chats:
                target = next((i for i, c in enumerate(self.chats) if c["id"] == neighbor), min(index, len(self.chats) - 1))
                self._select_chat(target, force=True)
            if self.current_chat is deleted:
                self._new_chat(force=True)
        self._collect_media()
        if files and folder: self._delete_chat_folder(folder)
        elif deleted.get("workspace") and not deleted.get("workspace_path") and (self.workspace_dir / folder_for(deleted)).is_dir():
            self.statusBar().showMessage(f"Chat deleted. Its files are still in Workspace/{folder_for(deleted)}")

    def _neighbor_of(self, chat_id):
        """The chat listed just after this one in the sidebar, or just before it: what to open once it is gone."""
        listed = [self.chat_list.item(row).data(Qt.ItemDataRole.UserRole) for row in range(self.chat_list.count())
                  if self.chat_list.item(row).data(KIND_ROLE) == "chat" and not self.chat_list.item(row).isHidden()]
        if chat_id not in listed: return None
        at = listed.index(chat_id)
        return listed[at + 1] if at + 1 < len(listed) else listed[at - 1] if at else None

    def _removable_folder(self, chat) -> str:
        """The folder in Workspace that could go with this chat: one it uses that no other chat does, else ""."""
        if chat.get("workspace_path") or not chat.get("workspace"): return ""
        folder = folder_for(chat)
        if self._workspace_users(folder, excluding=chat) or not (self.workspace_dir / folder).is_dir(): return ""
        return folder

    def _delete_chat_folder(self, folder):
        try: delete_workspace(self.workspace_dir, folder)
        except WorkspaceError as error: self.statusBar().showMessage(f"Chat deleted, but not all of its files: {error}"); return
        self.statusBar().showMessage(f"Chat deleted, along with Workspace/{folder}")

    # ---- the buttons under a message: Edit, Branch, Delete, Regenerate and Generate response (Copy is handled by the transcript itself) --

    def _message_action(self, action, index):
        chat = self.current_chat
        if action.startswith("queue_"):
            self._queue_action(action, index)
            return
        if action == "speaker": self.speech.read_aloud(index); return
        if index < -1:
            self.clocks.task_action(-index - 1, action)
            return
        if action == "save_audio": self._save_audio(index); return           # copying a file out changes nothing, so it works while a reply is written
        if not chat or self._actions_locked(): return                   # in the chat a reply is being written into, these wait until it has finished
        messages = chat["messages"]
        if not 0 <= index < len(messages) or messages[index].get("role") not in ("user", "assistant"): return
        if action in ("previous_version", "next_version"):
            original = messages[index]
            choices = self._response_choices(original)
            target = original.get("version_index", 0) + (1 if action == "next_version" else -1)
            if not 0 <= target < len(choices): return
            selected = choices.pop(target)
            messages[index] = dict(selected, alternatives=choices, version_index=target)
            changed = invalidate(messages, index + 1)
            if not chat.get("temporary") and not self._save_chats(chat):
                for version in changed: version.pop("context_stale")
                messages[index] = original
                return
            self.speech.message_changed(original)
            self.transcript.render(messages)
            self._update_context()
            if self._filter_active: self._apply_chat_filter()
            return
        if action == "compare":
            self._compare_message(index)
            return
        if action in ("regenerate", "respond"): self._generate_reply(index); return
        if action == "edit": self.edit_prompt.ask(chat["id"], index, messages[index].get("content",""), yours=messages[index]["role"] == "user")
        elif action == "branch": self._branch_chat(index)
        elif action == "delete": self._delete_message(index)

    @staticmethod
    def _response_choices(message):
        # The current version stays in the ordinary message slot, so only it enters prompts.
        choices = list(message.get("alternatives", []))
        active = {k: v for k, v in message.items() if k not in ("alternatives", "version_index")}
        choices.insert(message.get("version_index", 0), active)
        return choices

    def _apply_edit(self, chat_id, index, text):
        chat = self._chat_by_id(chat_id)           # looked up again: the popup does not block, so the chat may have changed meanwhile
        if chat is None or not 0 <= index < len(chat["messages"]): return
        message = chat["messages"][index]
        if message.get("role") not in ("user", "assistant") or message.get("status") == "generating": return
        self.speech.message_changed(message)
        previous = (message.get("content",""), message.get("edited"))
        message["content"], message["edited"] = text, True
        records = message.get("tools") or []
        offsets = [record.get("at", 0) for record in records]
        activity = message.get("activity")
        for record in records: record["at"] = 0
        if activity:
            # Edited text replaces all output spans. The original thoughts and calls keep their order.
            message["activity"] = [s for s in activity if s["kind"] != "content"]
            message["activity"].append({"kind": "content", "start": 0, "end": len(text)})
        changed = invalidate(chat["messages"], index)
        if any(c is chat for c in self.chats) and not self._save_chats(chat):
            for version in changed: version.pop("context_stale")
            message["content"] = previous[0]
            for record, at in zip(records, offsets): record["at"] = at
            if activity: message["activity"] = activity
            if previous[1] is None: message.pop("edited", None)
            else: message["edited"] = previous[1]
            return
        if self._filter_active: self._apply_chat_filter()
        if chat is self.current_chat:
            self.transcript.render(chat["messages"])
            self._update_context()

    def _suffixed_title(self, title, word):
        """\"Title (word)\", or \"Title (word 2)\" and so on when that name is taken; doing it to a copy does not stack suffixes."""
        base = re.sub(rf" \({word}(?: \d+)?\)$", "", title) or "Conversation"
        taken = {chat.get("title") for chat in self.chats}
        name, number = f"{base} ({word})", 1
        while name in taken:
            number += 1; name = f"{base} ({word} {number})"
        return name

    def _branch_title(self, title):
        return self._suffixed_title(title, "branch")

    def _duplicate_chat(self, chat_id):
        """Copy a saved chat, whole, to the top of the history as "Title (copy)". The open chat stays open.
        A reply that is still being written is not copied: it is not finished, and the original goes on filling it in."""
        source = self._chat_by_id(chat_id)
        if source is None or source.get("temporary"): return
        duplicate = copy.deepcopy({**source, "messages": [m for m in source["messages"] if m.get("status") != "generating"]})
        duplicate["id"] = uuid.uuid4().hex
        duplicate["created_at"] = time.time()
        duplicate["title"] = self._suffixed_title(source.get("title", "Conversation"), "copy")
        self._copy_workspace(source, duplicate)
        self.chats.insert(0, duplicate)
        if not self._save_chats(duplicate):
            self.chats.pop(0); return
        self._refresh_chats()
        self.statusBar().showMessage(f"Duplicated as \u201c{duplicate['title']}\u201d")

    def _branch_chat(self, index):
        """Copy the open chat, up to and including the message at `index`, into a new chat and open it."""
        source = self.current_chat
        branch = new_chat(source.get("model",""))
        branch["messages"] = copy.deepcopy(source["messages"][:index + 1])
        if source.get("sidebar_folder"): branch["sidebar_folder"] = source["sidebar_folder"]
        if source.get("temporary"):                  # a private chat stays private: its branch is temporary too and never enters history
            branch.update(temporary=True, title="Temporary chat")
        else:
            branch["title"] = self._branch_title(source.get("title","Conversation"))
            if source.get("named"): branch["named"] = True
        self._copy_workspace(source, branch)
        if not branch.get("temporary"):
            self.chats.insert(0, branch)
            if not self._save_chats(branch):
                self.chats.pop(0); return
            self._refresh_chats()
        self.current_chat = branch
        self._display_chat()

    def _delete_message(self, index):
        """Delete the message at `index` and nothing else: the reply it answered, or the message it was a reply to, stays."""
        chat = self.current_chat; messages = chat["messages"]
        if len(messages) == 1 and not chat.get("temporary"):
            self._delete_chat(chat["id"]); return    # nothing else would be left, so the whole chat goes
        removed = messages.pop(index)
        self.speech.message_changed(removed)
        changed = invalidate(messages, index)
        if any(c is chat for c in self.chats) and not self._save_chats(chat):
            for version in changed: version.pop("context_stale")
            messages.insert(index, removed); return
        self._update_context()
        self.transcript.render(messages); self._show_chat_content(); self._update_chat_actions()
        if self._filter_active: self._apply_chat_filter()
        self._collect_media()

    def _save_temporary_chat(self):
        """Turn the open temporary chat into a normal chat: it joins the history and the sidebar."""
        chat = self.current_chat
        if not chat or not chat.get("temporary") or not chat.get("messages"): return
        previous = chat.get("title","")
        chat.pop("temporary", None)
        if previous in ("", "Temporary chat", "New conversation"):       # not renamed: name it from the first message, like any chat
            first = next((m.get("content","") for m in chat["messages"] if m.get("role") == "user"), "")
            chat["title"] = " ".join(first.split())[:45] or "Conversation"
        self.chats.insert(0, chat)
        if not self._save_chats(chat):               # could not write the history: stay temporary
            self.chats.pop(0); chat["temporary"] = True; chat["title"] = previous
            return
        self._temporary_id = None
        for item in self.clocks.items.values():
            if item.chat_id == chat["id"]: item.temporary = False
        self.clocks._refresh()
        if not (self._busy and self.reply_chat is chat) and any(m.get("images") or m.get("files") for m in chat["messages"]):
            self._save_attachments(chat); self._save_chats(chat)
        self._refresh_chats(); self._show_page(0)

    def _select_chat(self,index,*,force=False):
        if index < 0 or index >= len(self.chats): return
        if self._navigation_locked() and not force:
            self._refresh_chats(); return
        chat = self._open_history_chat(self.chats[index])
        if chat is None:
            self._sync_chat_selection()
            return
        self.current_chat = chat
        self._display_chat()

    def _save_chats(self, chat=None, *, deleted=None):
        """Persist just the edited conversation. Retry failed saves on backup and close."""
        try:
            if deleted is not None:
                self.history.delete(deleted)
            elif chat is not None:
                self.history.save(chat, (self.current_chat, self.reply_chat))
            else:
                self.history.flush((self.current_chat, self.reply_chat))
            return True
        except (OSError, ValueError) as error:
            self.statusBar().showMessage(f"Could not save history: {error}")
            return False

    def _export_chat(self, chat_id=None, kind="json"):
        chat = self._chat_by_id(chat_id) if chat_id else self.current_chat
        if not chat: return
        name = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "-", chat.get("title","")).strip(" .-") or "conversation"
        suffix, types = (".md", "Markdown (*.md)") if kind == "markdown" else (".json", "JSON (*.json)")
        path,_=QFileDialog.getSaveFileName(self,"Export conversation",name+suffix,types)
        if path:
            try:
                if kind == "markdown": atomic_text(Path(path),chat_markdown(chat))
                else: atomic_json(Path(path),chat)
            except OSError as error: self.statusBar().showMessage(str(error))
