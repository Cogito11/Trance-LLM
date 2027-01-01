"""Cancellable, in-memory full-text search. Only the worker accesses the text cache."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import sys
from threading import Event

from PySide6.QtCore import QObject, Signal, Slot


class ChatSearch(QObject):
    matches = Signal(object)
    _finished = Signal(object, object)
    CACHE_BYTES = 32 * 1024 * 1024

    def __init__(self, store, parent):
        super().__init__(parent)
        self._store = store
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chat-search")
        self._cache = OrderedDict()
        self._bytes = 0
        self._cancel = Event()
        self._future = None
        self.searching = False
        self.excerpts = {}
        self._finished.connect(self._accept)

    def cancel(self):
        self.searching = False
        self.excerpts = {}
        self._cancel.set()
        if self._future is not None:
            self._future.cancel()

    def close(self):
        self.cancel()
        self._pool.shutdown(wait=False, cancel_futures=True)

    @staticmethod
    def _excerpt(query, messages):
        for index, text in enumerate(messages):
            at = text.casefold().find(query)
            if at >= 0:
                start = max(0, at - 12)
                return index, ("…" if start else "") + " ".join(text[start:at+90].split())

    def start(self, query, chats):
        """Return title and small in-memory matches immediately. Snapshot mutable inputs on the GUI thread."""
        self.cancel()
        store = self._store
        hits, requests = set(), []
        budget = 64 * 1024
        for chat in chats:
            key = chat["id"]
            if query in chat.get("title", "").casefold():
                hits.add(key)
            elif "messages" in chat:
                content = tuple(m.get("content", "") for m in chat["messages"])
                budget -= sum(map(len, content))
                if budget >= 0:
                    excerpt = self._excerpt(query, content)
                    if excerpt:
                        self.excerpts[key] = excerpt
                        hits.add(key)
                else:
                    requests.append((key, None, None, content))
            else:
                requests.append((key, store.paths[key], tuple(store.summaries[key]["signature"]), None))
        if requests:
            self._cancel = Event()
            self.searching = True
            self._future = self._pool.submit(self._search, self._cancel, query, requests, hits.copy(), self.excerpts.copy())
        return hits

    def _indexed(self, key, path, signature):
        cached = self._cache.get(key)
        if cached and cached[0] == signature:
            self._cache.move_to_end(key)
            return cached[1]
        chat = self._store.read_chat(key, path)
        texts = tuple(m.get("content", "") for m in chat["messages"])
        size = sys.getsizeof(texts) + sum(map(sys.getsizeof, texts))
        if cached:
            self._bytes -= self._cache.pop(key)[2]
        if size <= self.CACHE_BYTES:
            while self._bytes + size > self.CACHE_BYTES:
                self._bytes -= self._cache.popitem(last=False)[1][2]
            self._cache[key] = signature, texts, size
            self._bytes += size
        return texts

    def _search(self, cancel, query, requests, hits, excerpts):
        # Use cache hits before loading misses. Otherwise a history larger than the
        # cache can evict every hit just before we reach it on each keystroke.
        requests.sort(key=lambda request: request[0] not in self._cache)
        for key, path, signature, content in requests:
            if cancel.is_set():
                return
            try:
                texts = self._indexed(key, path, signature) if path else content
                excerpt = self._excerpt(query, texts)
                if excerpt:
                    excerpts[key] = excerpt
                    hits.add(key)
            except (OSError, ValueError):
                continue  # The file may have moved while we were reading it.
        if not cancel.is_set():
            try:
                self._finished.emit(cancel, (hits, excerpts))
            except RuntimeError:
                pass  # The window was destroyed during shutdown.

    @Slot(object, object)
    def _accept(self, cancel, result):
        if not cancel.is_set():
            hits, self.excerpts = result
            self.searching = False
            self.matches.emit(hits)
