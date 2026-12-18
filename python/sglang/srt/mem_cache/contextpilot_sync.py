"""Native ContextPilot cache eviction synchronization for SGLang radix caches.

Tracks request-ID (``rid``) to cache node associations and asynchronously
reports evicted request IDs to the ContextPilot index server via
``POST {index_url}/evict``.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import urllib.error
import urllib.request
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

ENV_CONTEXTPILOT_INDEX_URL = "CONTEXTPILOT_INDEX_URL"
_HEALTH_CHECK_PREFIX = "HEALTH_CHECK"


def _default_post_evict(index_url: str, request_ids: list[str], timeout: float) -> None:
    payload = json.dumps({"request_ids": request_ids}).encode("utf-8")
    req = urllib.request.Request(
        f"{index_url}/evict",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        resp.read()


class ContextPilotEvictionSync:
    """Tracks ``rid <-> node_handle`` mappings and pushes eviction batches.

    Designed for SGLang ``UnifiedRadixCache`` (where ``node_handle`` is
    ``NodeId: int``) and ``RadixCache`` (where ``node_handle`` is
    ``TreeNode.id: int``).

    When ``index_url`` is unset or ``is_primary_rank`` is ``False``, the
    tracker stays disabled and all hot-path methods are fast no-ops.
    """

    def __init__(
        self,
        index_url: Optional[str] = None,
        *,
        is_primary_rank: bool = True,
        timeout: float = 1.0,
        sender: Optional[Callable[[str, list[str]], None]] = None,
        async_dispatch: bool = True,
    ) -> None:
        raw_url = (
            os.environ.get(ENV_CONTEXTPILOT_INDEX_URL)
            if index_url is None
            else index_url
        )
        self._index_url: Optional[str] = raw_url.rstrip("/") if raw_url else None
        self._is_primary_rank: bool = is_primary_rank
        self._timeout: float = timeout
        self._sender: Optional[Callable[[str, list[str]], None]] = sender
        self._async_dispatch: bool = async_dispatch

        self._node_to_rids: dict[Any, set[str]] = {}
        self._rid_to_node: dict[str, Any] = {}
        self._eviction_buffer: set[str] = set()
        self._callback: Optional[Callable[[set[str]], None]] = None

        self._queue: queue.Queue[Optional[list[str]]] = queue.Queue()
        self._worker: Optional[threading.Thread] = None
        self._worker_lock = threading.Lock()
        self._closed = False

    @property
    def enabled(self) -> bool:
        return self._is_primary_rank and (
            self._index_url is not None or self._callback is not None
        )

    @property
    def index_url(self) -> Optional[str]:
        return self._index_url

    def set_eviction_callback(
        self, callback: Optional[Callable[[set[str]], None]]
    ) -> None:
        """Override the eviction handler (useful for tests or custom sinks)."""
        self._callback = callback

    def record_request(self, rid: Optional[str], node_handle: Any) -> None:
        """Bind ``rid`` to ``node_handle``, replacing any previous binding."""
        if not self.enabled or not rid or node_handle is None:
            return
        rid_str = str(rid)
        if rid_str.startswith(_HEALTH_CHECK_PREFIX):
            return

        prev_node = self._rid_to_node.get(rid_str)
        if prev_node == node_handle:
            return
        if prev_node is not None:
            prev_rids = self._node_to_rids.get(prev_node)
            if prev_rids is not None:
                prev_rids.discard(rid_str)
                if not prev_rids:
                    del self._node_to_rids[prev_node]

        self._rid_to_node[rid_str] = node_handle
        rids = self._node_to_rids.get(node_handle)
        if rids is None:
            self._node_to_rids[node_handle] = {rid_str}
        else:
            rids.add(rid_str)

    def begin_evict(self) -> None:
        """Start collecting evicted request IDs for a cache eviction cycle."""
        if not self.enabled:
            return
        self._eviction_buffer.clear()

    def on_node_evicted(self, node_handle: Any) -> None:
        """Record that ``node_handle`` has been evicted from device cache."""
        if not self.enabled or node_handle is None:
            return
        rids = self._node_to_rids.pop(node_handle, None)
        if not rids:
            return
        for rid in rids:
            if self._rid_to_node.get(rid) == node_handle:
                del self._rid_to_node[rid]
            self._eviction_buffer.add(rid)

    def end_evict(self) -> list[str]:
        """Flush buffered evicted request IDs to the ContextPilot server."""
        if not self.enabled or not self._eviction_buffer:
            return []

        evicted = [
            rid
            for rid in self._eviction_buffer
            if not rid.startswith(_HEALTH_CHECK_PREFIX)
        ]
        self._eviction_buffer.clear()
        if not evicted:
            return []

        if self._callback is not None:
            try:
                self._callback(set(evicted))
            except Exception as exc:
                logger.warning("[ContextPilot] Eviction callback failed: %s", exc)
            return evicted

        if self._index_url is not None:
            if self._async_dispatch:
                self._enqueue(evicted)
            else:
                self._dispatch_batch(evicted)
        return evicted

    def reset(self) -> None:
        """Clear all tracked request-to-node associations."""
        self._node_to_rids.clear()
        self._rid_to_node.clear()
        self._eviction_buffer.clear()

    def get_tracked_request_ids(self) -> set[str]:
        return set(self._rid_to_node.keys())

    def is_request_in_cache(self, rid: str) -> bool:
        return rid in self._rid_to_node

    def get_request_node(self, rid: str) -> Any:
        return self._rid_to_node.get(rid)

    def flush(self, timeout: float = 5.0) -> None:
        """Block until all queued async eviction batches have been sent."""
        if self._worker is None:
            return
        done = threading.Event()
        self._queue.join()
        done.set()
        done.wait(timeout=timeout)

    def close(self, timeout: float = 2.0) -> None:
        """Stop the background worker thread after draining pending batches."""
        with self._worker_lock:
            if self._closed:
                return
            self._closed = True
            worker = self._worker
            if worker is not None:
                self._queue.put(None)
        if worker is not None and worker.is_alive():
            worker.join(timeout=timeout)

    def _ensure_worker(self) -> None:
        if self._worker is not None:
            return
        with self._worker_lock:
            if self._worker is None and not self._closed:
                self._worker = threading.Thread(
                    target=self._worker_loop,
                    name="contextpilot-evict-sync",
                    daemon=True,
                )
                self._worker.start()

    def _enqueue(self, request_ids: list[str]) -> None:
        if self._closed:
            return
        self._ensure_worker()
        self._queue.put(request_ids)

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                batch = list(item)
                # Coalesce any immediately queued batches into one HTTP call.
                extra_tasks = 0
                stop_after = False
                while True:
                    try:
                        nxt = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    extra_tasks += 1
                    if nxt is None:
                        stop_after = True
                        break
                    batch.extend(nxt)
                try:
                    self._dispatch_batch(batch)
                finally:
                    for _ in range(extra_tasks):
                        self._queue.task_done()
                if stop_after:
                    return
            finally:
                self._queue.task_done()

    def _dispatch_batch(self, request_ids: list[str]) -> None:
        if not self._index_url or not request_ids:
            return
        deduped = list(dict.fromkeys(request_ids))
        try:
            logger.debug(
                "[ContextPilot] Syncing eviction for %d request(s) to %s",
                len(deduped),
                self._index_url,
            )
            if self._sender is not None:
                self._sender(self._index_url, deduped)
            else:
                _default_post_evict(self._index_url, deduped, self._timeout)
        except Exception as exc:
            logger.warning("[ContextPilot] Eviction sync failed: %s", exc)
