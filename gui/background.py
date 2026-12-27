"""Window-owned I/O jobs. Each key delivers only its most recent result on the GUI thread."""
from concurrent.futures import ThreadPoolExecutor, wait
from functools import partial
from threading import Event

from PySide6.QtCore import QObject, Signal, Slot


class BackgroundJobs(QObject):
    completed = Signal(object, object)

    def __init__(self, parent):
        super().__init__(parent)
        self._pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="library")
        self._pending = {}
        self.completed.connect(self._deliver)

    def pending(self, key):
        return key in self._pending

    def cancel(self, key):
        previous = self._pending.pop(key, None)
        if previous:
            previous[2].set()
            previous[0].cancel()

    def submit(self, key, work, apply, *, grace=0, cancellable=False):
        """Allow a short, bounded fast path for small local lists before showing a partial UI."""
        self.cancel(key)
        cancelled = Event()
        future = self._pool.submit(work, cancelled) if cancellable else self._pool.submit(work)
        self._pending[key] = future, apply, cancelled
        if grace and wait([future], timeout=grace).done:
            self._deliver(key, future)
        else:
            future.add_done_callback(partial(self._notify, key))

    def _notify(self, key, future):
        try:
            self.completed.emit(key, future)
        except RuntimeError:
            pass  # The window has already been destroyed.

    @Slot(object, object)
    def _deliver(self, key, future):
        current = self._pending.get(key)
        if not current or current[0] is not future:
            return
        del self._pending[key]
        try:
            result = future.result()
        except Exception as exc:
            self.parent().statusBar().showMessage(str(exc))
            return
        current[1](result)

    def close(self):
        for key in list(self._pending):
            self.cancel(key)
        self._pool.shutdown(wait=False, cancel_futures=True)
