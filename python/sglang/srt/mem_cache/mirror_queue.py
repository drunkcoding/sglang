"""Ordered, bounded background mirror queue.

A single background worker thread invokes ``copy_batch(payloads)`` in FIFO
order. The callback contract is that it returns only once every payload in the
batch has landed at the host. Versions are assigned by ``submit`` starting at
1; ``host_version`` is an ordered watermark that advances only after a whole
batch callback returned successfully, so an error never publishes a partial
watermark. Pure stdlib, no torch dependency.
"""

import threading
from collections import deque

__all__ = ["MirrorQueue"]


class MirrorQueue:
    """Bounded FIFO queue that mirrors payloads to host on one background thread.

    ``submit`` never blocks: it either accepts the payload (returning the next
    integer version starting at 1) or fails closed with ``BufferError`` when
    ``max_pending`` accepted-but-not-yet-landed payloads (queued plus
    in-flight) are outstanding. If ``copy_batch`` raises, the queue is
    poisoned: the worker stops, the watermark does not move, queued payloads
    are released, and ``wait``, ``submit`` and ``close`` raise a
    ``RuntimeError`` whose ``__cause__`` is the original callback error.
    """

    def __init__(self, copy_batch, *, max_pending=32, batch_size=8):
        if not callable(copy_batch):
            raise TypeError("copy_batch must be callable")
        if (
            isinstance(max_pending, bool)
            or not isinstance(max_pending, int)
            or max_pending < 1
        ):
            raise ValueError("max_pending must be a positive integer")
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer")
        self._copy_batch = copy_batch
        self._max_pending = max_pending
        self._batch_size = batch_size
        self._cond = threading.Condition()
        self._queue = deque()
        self._submitted_version = 0
        self._host_version = 0
        self._pending = 0
        self._closed = False
        self._error = None
        self._thread = threading.Thread(
            target=self._worker, name="mirror-queue-worker", daemon=True
        )
        self._thread.start()

    @property
    def submitted_version(self):
        with self._cond:
            return self._submitted_version

    @property
    def host_version(self):
        with self._cond:
            return self._host_version

    @property
    def pending(self):
        with self._cond:
            return self._pending

    def _raise_if_failed(self):
        # Caller holds self._cond.
        if self._error is not None:
            raise RuntimeError("MirrorQueue worker failed") from self._error

    def submit(self, payload):
        """Accept a payload without blocking and return its version."""
        with self._cond:
            self._raise_if_failed()
            if self._closed:
                raise RuntimeError("MirrorQueue is closed")
            if self._pending >= self._max_pending:
                raise BufferError(
                    f"MirrorQueue capacity exceeded: {self._pending} pending "
                    f"(max_pending={self._max_pending})"
                )
            self._submitted_version += 1
            version = self._submitted_version
            self._pending += 1
            self._queue.append((version, payload))
            self._cond.notify_all()
            return version

    def wait(self, version):
        """Block the calling consumer until ``version`` has landed at host."""
        if isinstance(version, bool) or not isinstance(version, int):
            raise TypeError("version must be an integer")
        with self._cond:
            if version < 0 or version > self._submitted_version:
                raise ValueError(
                    f"version {version} is outside 0..{self._submitted_version}"
                )
            while self._host_version < version:
                self._raise_if_failed()
                self._cond.wait()

    def close(self):
        """Reject new submits, drain accepted work, join the worker.

        Idempotent. Raises the poisoned-queue error (with the callback error
        as ``__cause__``) after the worker has been joined.
        """
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._thread.join()
        self._copy_batch = None  # Break the owner -> queue -> bound callback cycle.
        with self._cond:
            self._raise_if_failed()

    def _worker(self):
        while True:
            with self._cond:
                while not self._queue and not self._closed:
                    self._cond.wait()
                if not self._queue:
                    return
                batch = []
                while self._queue and len(batch) < self._batch_size:
                    batch.append(self._queue.popleft())
            versions = [version for version, _ in batch]
            payloads = [payload for _, payload in batch]
            batch = None
            try:
                self._copy_batch(payloads)
            except BaseException as exc:
                # Drop our references so the failed batch is not retained.
                payloads = None
                with self._cond:
                    self._error = exc
                    self._queue.clear()
                    self._cond.notify_all()
                return
            payloads = None
            with self._cond:
                self._host_version = versions[-1]
                self._pending -= len(versions)
                self._cond.notify_all()
