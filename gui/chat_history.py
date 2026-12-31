"""Conversation lifetime and persistence, independent of the window and Qt."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

from .activity import steps_for
from .chat_store import ChatStore
from .media import message_files


class ChatHistory:
    def __init__(self, root: Path, capacity=8):
        self.store = ChatStore(root)
        self.chats, self.folders = self.store.load(lazy=True)
        self._recent = OrderedDict()
        self._capacity = capacity
        self._unsaved = set()
        self._expanded = {}
        for chat in self.chats:
            # Interrupted replies and imports can already have bodies at startup.
            for message in chat.get("messages", []):
                if message.get("status") == "generating":
                    self._unsaved.add(chat["id"])
                    message.update(status="cancelled", note="Interrupted when the application closed")
                    for record in message.get("tools") or []:
                        if record.get("status") == "pending":
                            record["status"] = "cancelled"
            if "messages" in chat:
                self._touch(chat, ())

    def _touch(self, chat, protected):
        key = chat["id"]
        if key not in self.store.paths:
            return
        self._recent[key] = chat
        self._recent.move_to_end(key)
        if len(self._recent) <= self._capacity:
            return
        for other, item in list(self._recent.items()):
            if item is chat or other in self._unsaved or any(item is c for c in protected):
                continue
            # Opening a reasoning or tool disclosure is session state. Preserve those
            # choices without retaining the actual reasoning or tool payloads.
            expanded = {}
            for i, message in enumerate(item.pop("messages")):
                for key in ("thinking_open", "work_open"):
                    if key in message: expanded[i, key, None] = message[key]
                for key in ("tools", "activity"):
                    for j, step in enumerate(message.get(key) or []):
                        if isinstance(step, dict) and "open" in step:
                            expanded[i, key, j] = step["open"]
            if expanded:
                self._expanded[other] = expanded
            del self._recent[other]
            if len(self._recent) <= self._capacity:
                break

    def open(self, chat, protected=()):
        self.store.hydrate(chat)
        for (index, key, number), opened in self._expanded.pop(chat["id"], {}).items():
            if index >= len(chat["messages"]): continue
            message = chat["messages"][index]
            if number is None:
                message[key] = opened
            else:
                if key == "activity" and not message.get(key):
                    message[key] = steps_for(message)
                if number < len(message.get(key) or []):
                    message[key][number]["open"] = opened
        self._touch(chat, protected)
        return chat

    def unopened_media(self):
        for chat in self.chats:
            if "messages" not in chat:
                yield from self.store.summaries[chat["id"]]["files"]

    def saved_media(self):
        """Check authoritative references, including the last durable version of a failed edit."""
        for key, path in self.store.paths.items():
            for message in self.store.read_chat(key, path)["messages"]:
                yield from message_files(message)

    def save(self, chat, protected=()):
        if chat.get("temporary") or chat.get("messages") == []:
            return
        key = chat["id"]
        self._unsaved.add(key)
        self.store.save(chat, self.chats, self.folders)
        self._unsaved.discard(key)
        self._touch(chat, protected)

    def delete(self, key):
        self.store.delete(key, self.chats, self.folders)
        self._unsaved.discard(key)
        self._recent.pop(key, None)
        self._expanded.pop(key, None)

    def flush(self, protected=()):
        """Retry failed writes before backup or shutdown and checkpoint the rebuildable cache."""
        first_error = None
        for item in self.chats:
            if item["id"] in self._unsaved or item["id"] not in self.store.paths:
                try:
                    self.save(item, protected)
                except (OSError, ValueError) as error:
                    if first_error is None: first_error = error
        if first_error is not None: raise first_error
        if self.store.index_dirty:
            self.store.save_order(self.chats, self.folders)
