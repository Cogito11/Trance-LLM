"""Sidebar tree and drag ordering, independent of Qt and disk layout."""
from __future__ import annotations

from collections import defaultdict
import uuid

FOLDER, CHATS = "folder", "chats"


def new_folder(name: str, parent: str = "") -> dict:
    return {"id": uuid.uuid4().hex, "name": name, "open": True, "parent": parent}


def rows(chats, folders, *, expand_all=False):
    """Folders before chats at each level. Each row carries its indentation depth."""
    children, members = defaultdict(list), defaultdict(list)
    for folder in folders:
        children[folder.get("parent", "")].append(folder)
    for chat in chats:
        members[chat.get("sidebar_folder", "")].append(chat)

    def visit(parent, depth):
        for folder in children[parent]:
            yield FOLDER, folder, depth
            if folder["open"] or expand_all:
                yield from visit(folder["id"], depth + 1)
        if not parent and folders:
            yield "section", CHATS, "CHATS"
        for chat in members[parent]:
            yield "chat", chat, depth

    return list(visit("", 0))


def place(chat, folder_id):
    if folder_id:
        chat["sidebar_folder"] = folder_id
    else:
        chat.pop("sidebar_folder", None)


def move_chat(chats, chat_id, folder_id="", beside="", after=False):
    chat = next((c for c in chats if c["id"] == chat_id), None)
    if chat is None or beside == chat_id:
        return
    place(chat, folder_id)
    members = [c for c in chats if c is not chat and c.get("sidebar_folder", "") == folder_id]
    if members:
        target = next((c for c in members if c["id"] == beside), members[-1] if after else members[0])
        chats.remove(chat)
        chats.insert(chats.index(target) + after, chat)


def move_folder(folders, folder_id, beside, after):
    """Drop on the middle of a folder to nest, on an edge to reorder, or on CHATS to return to root."""
    by_id = {f["id"]: f for f in folders}
    moving, target = by_id[folder_id], by_id.get(beside)
    if moving is target:
        return
    parent = "" if not target else beside if after is None else target.get("parent", "")
    ancestor = parent
    while ancestor:
        if ancestor == folder_id:
            raise ValueError("A folder cannot be moved into one of its subfolders.")
        ancestor = by_id[ancestor].get("parent", "")
    moving["parent"] = parent
    folders.remove(moving)
    if target and after is not None:
        folders.insert(folders.index(target) + after, moving)
    else:
        folders.append(moving)
        if target:
            target["open"] = True
