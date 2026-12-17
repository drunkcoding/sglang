"""Append-only, request-scoped Qwen4 KV backup for eager inference.

GPU slots must remain immutable and owned until retirement. A version counts
forward submissions, not tokens: a chunked prefill can append many rows.
The only producer-side CUDA operations are a metadata snapshot and a fence.
The background worker owns compaction, native all-layer copies and completion.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from threading import RLock

import torch

from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool
from sglang.srt.mem_cache.mirror_queue import MirrorQueue
from sglang.srt.mem_cache.pool_host.layerwise import (
    DEFAULT_QWEN_ROWS,
    _device_row_view,
)


class _AppendPool:
    """One native HiCache allocation with a private HiSparse reservation."""

    def __init__(self, name, sources, capacity):
        self.sources = sources
        views = [_device_row_view(src, name) for src in sources]
        first, width = views[0]
        if any(v.shape != first.shape or v.device != first.device for v, _ in views):
            raise ValueError(f"inconsistent {name} buffers")
        self.rows = []
        self.seen = set()
        self.table = torch.full((1, capacity), -1, dtype=torch.long, device="cpu")
        self.lens = torch.zeros(1, dtype=torch.long, device="cpu")
        self.pool = DeepSeekV4PagedHostPool(
            pool_name=f"eventual_{name}",
            device_buffers=[v for v, _ in views],
            item_bytes=width,
            num_host_pages=capacity,
            slot_page_size=1,
            layout="layer_first",
            page_aligned_only=True,
        )
        try:
            reserved = self.pool.alloc_paged_token_slots(
                self.table, self.lens, 0, 0, capacity
            )
            # Fresh private pools normally allocate a dense prefix. Keep
            # the indexed fallback for fragmented HiSparse reservations.
            self.dense = torch.equal(reserved, torch.arange(capacity))
            self.dest = reserved.to(first.device)
        except BaseException:
            self.close()
            raise

    def append(self, rows, device_rows=None):
        if not rows:
            return
        start = len(self.rows)
        end = start + len(rows)
        if end > self.dest.numel():
            raise BufferError("host KV reservation exhausted")
        if min(rows) < 0 or max(rows) >= self.sources[0].shape[0]:
            raise ValueError("invalid source row")
        if len(set(rows)) != len(rows) or not self.seen.isdisjoint(rows):
            raise ValueError("eventual mirror requires append-only GPU slots")
        if device_rows is None:
            device_rows = torch.tensor(rows, dtype=torch.long, device=self.dest.device)
        self.pool.backup_from_device_all_layer(
            None, self.dest[start:end], device_rows, "kernel"
        )
        self.rows.extend(rows)
        self.seen.update(rows)

    def snapshot(self, layer, count):
        # Return independent CPU storage so read results survive pool teardown.
        source = self.sources[layer]
        storage = self.pool.data_refs[layer]
        data = (
            storage[:count].clone()
            if self.dense
            else storage.index_select(0, self.table[0, :count])
        )
        return data.view(source.dtype).reshape((count,) + tuple(source.shape[1:]))

    def close(self):
        self.pool.release_paged_token_slots(self.table, self.lens, 0)
        self.pool.destroy()


@dataclass(frozen=True)
class _RequestBinding:
    mirror: EventualKVHostPool
    req_pool_idx: int
    generation: int
    request_id: str


class EventualKVHostPool:
    """Single-producer mirror. Reads never expose a partially copied version."""

    def __init__(
        self,
        pool,
        *,
        capacity=DEFAULT_QWEN_ROWS,
        max_pending=32,
        on_drain=None,
        batch_delay_s=0.0,
        coalesce_until_full=False,
    ):
        self.layers = tuple(sorted(pool.full_attention_layer_id_mapping))
        self.ratio = pool.qsa_compress_ratio
        if not self.layers or self.ratio <= 0 or capacity <= 0:
            raise ValueError("invalid Qwen4 mirror geometry")
        offsets = [pool.full_attention_layer_id_mapping[layer] for layer in self.layers]
        buffers = dict(
            k=pool.full_kv_pool.k_buffer,
            v=pool.full_kv_pool.v_buffer,
            index=pool.qsa_compressed_k_buffer_pool,
        )
        groups = {name: [group[i] for i in offsets] for name, group in buffers.items()}
        self.device = groups["k"][0].device
        # Layer-first K and V use identical physical token indices. Treat
        # equal-layout V layers as a second bank in the same pointer table,
        # so one HiCache launch and one reservation serve both components.
        if all(
            k.shape == v.shape and k.dtype == v.dtype
            for k, v in zip(groups["k"], groups["v"])
        ):
            groups["k"].extend(groups.pop("v"))
        self._stream = torch.cuda.Stream(device=self.device)
        self._lock = RLock()
        self._read_lock = RLock()
        self._closed = False
        self._on_drain = on_drain
        self._capacity = capacity
        self._tokens = 0
        self._prefix = [(0, 0)]
        # One consumer owns this staging area. Reuse pinned storage for the
        # decode metadata instead of allocating pageable CPU tensors per step.
        self._decode_meta = {
            dtype: torch.empty((2, 1), dtype=dtype, pin_memory=True)
            for dtype in (torch.int32, torch.int64)
        }
        self._pools = {}
        try:
            for name, sources in groups.items():
                if any(src.device != self.device for src in sources):
                    raise ValueError("Qwen4 mirror spans multiple devices")
                limit = (
                    capacity
                    if name != "index"
                    else (capacity + self.ratio - 1) // self.ratio
                )
                self._pools[name] = _AppendPool(name, sources, limit)
            self._queue = MirrorQueue(
                self._copy_batch,
                max_pending=max_pending,
                batch_size=min(4, max_pending),
                batch_delay_s=batch_delay_s,
                coalesce_until_full=coalesce_until_full,
            )
        except BaseException:
            for allocated in self._pools.values():
                allocated.close()
            raise

    def bind_request(self, req_pool, row, generation, request_id):
        """Bind before first forward. RequestRetirer owns the release fence."""
        with self._lock:
            if self._closed or self.submitted_version or getattr(self, "_bound", False):
                raise RuntimeError("mirror must be fresh and unbound")
            bindings = vars(req_pool).setdefault("kv_host_mirror_bindings", {})
            if bindings or not 0 <= row < len(req_pool.req_generation):
                raise RuntimeError("expected a single unbound request row")
            if int(req_pool.req_generation[row]) != generation:
                raise RuntimeError("stale request generation")
            binding = _RequestBinding(self, row, generation, request_id)
            bindings[row] = binding
            self._bound = True
            return binding

    @property
    def submitted_version(self):
        return self._queue.submitted_version

    @property
    def host_version(self):
        return self._queue.host_version

    def submit(self, slots, positions):
        """Call on the producing stream after the final KV write."""
        with self._lock:
            if self._closed:
                raise RuntimeError("mirror closed")
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("eventual mirror requires eager execution")
            for tensor in (slots, positions):
                if (
                    tensor.device != self.device
                    or tensor.dtype not in (torch.int32, torch.int64)
                    or tensor.ndim != 1
                    or tensor.numel() == 0
                ):
                    raise ValueError("expected nonempty CUDA slot and position vectors")
            if positions.numel() != slots.numel():
                raise ValueError("mismatched position count")
            if self._tokens + slots.numel() > self._capacity:
                raise BufferError("request exceeds mirror capacity")
            snapshot = torch.stack((slots, positions))
            ready = torch.cuda.current_stream(self.device).record_event()
            # Dispatch decode immediately unless coalescing was opted into.
            # Prefill always bypasses the coalescing timer.
            version = self._queue.submit((ready, snapshot), flush=slots.numel() > 1)
            self._tokens += slots.numel()
            return version

    @torch.inference_mode()
    def _copy_batch(self, batch):
        with torch.cuda.device(self.device), torch.cuda.stream(self._stream):
            try:
                for ready, snapshot in batch:
                    self._stream.wait_event(ready)
                    snapshot.record_stream(self._stream)
                # Keep the same owned snapshot for validation and dispatch.
                packed = (
                    batch[0][1]
                    if len(batch) == 1
                    else torch.cat([s for _, s in batch], dim=1)
                )
                if packed.shape[1] == 1:
                    meta = self._decode_meta[packed.dtype]
                    meta.copy_(packed, non_blocking=True)
                    self._stream.synchronize()
                    slots, positions = meta.tolist()
                else:
                    slots, positions = packed.cpu().tolist()
                device_rows = packed[0].long()
                total, compressed = self._prefix[-1]
                if positions != list(range(total, total + len(slots))):
                    raise ValueError(
                        "expected contiguous request positions starting at zero"
                    )
                indices = []
                cursor = 0
                for _, snapshot in batch:
                    end = cursor + snapshot.shape[1]
                    indices.extend(
                        slot // self.ratio
                        for slot, pos in zip(slots[cursor:end], positions[cursor:end])
                        if (pos + 1) % self.ratio == 0 and slot // self.ratio > 0
                    )
                    self._prefix.append((total + end, compressed + len(indices)))
                    cursor = end
                self._pools["k"].append(slots, device_rows)
                if "v" in self._pools:
                    self._pools["v"].append(slots, device_rows)
                self._pools["index"].append(indices)
            finally:
                # Even on a partial enqueue, never let teardown free live pages.
                self._stream.synchronize()

    def wait(self, version):
        """Explicit consumer fence. Never called by the producer."""
        self._queue.wait(version)

    def source_slots(self, version):
        with self._read_lock:
            if self._closed or not 1 <= version <= self.host_version:
                raise RuntimeError("requested version is not ready")
            return tuple(self._pools["k"].rows[: self._prefix[version][0]])

    def read(self, layer, version):
        with self._read_lock:
            if self._closed:
                raise RuntimeError("mirror closed")
            if not 1 <= version <= self.host_version:
                raise RuntimeError("requested version is not ready")
            full, index = self._prefix[version]
            offset = self.layers.index(layer)
            k = self._pools["k"]
            v = self._pools.get("v")
            outputs = {
                "k": k.snapshot(offset, full),
                "v": (
                    v.snapshot(offset, full)
                    if v is not None
                    else k.snapshot(offset + len(self.layers), full)
                ),
            }
            if index:
                outputs["index"] = self._pools["index"].snapshot(offset, index)
            return outputs

    def close(self):
        """Drain before the request retirer permits device slot reuse."""
        with self._lock, self._read_lock:
            if self._closed:
                return
            try:
                start = time.perf_counter()
                self._queue.close()
                self.drain_ms = (time.perf_counter() - start) * 1000
                if self._on_drain is not None:
                    self._on_drain(self)
            finally:
                self._stream.synchronize()
                for pool in self._pools.values():
                    pool.close()
                self._on_drain = None
                self._closed = True


def prepare_bound_step(bindings, req_pool, batch):
    """Retain original views before attention-DP padding can replace them.

    The isolated Qwen4 path admits one non-padded request per attention rank.
    Legacy layerwise bindings are driven by the attention and FFN hooks.
    """
    if batch.forward_mode.is_idle():
        return
    for row, binding in bindings.items():
        mirror = binding.mirror
        if not isinstance(mirror, EventualKVHostPool):
            continue
        rids = batch.rids
        if not rids or len(rids) != 1 or len(bindings) != 1:
            raise RuntimeError("eventual mirror requires one real request per rank")
        cpu_rows = getattr(batch, "req_pool_indices_cpu", None)
        if cpu_rows is not None and (len(cpu_rows) != 1 or int(cpu_rows[0]) != row):
            raise RuntimeError("stale eventual mirror request row")
        if (
            binding.req_pool_idx != row
            or binding.request_id != rids[0]
            or binding.generation != int(req_pool.req_generation[row])
        ):
            raise RuntimeError("stale eventual mirror binding")
        if (
            batch.kv_host_mirror is not None
            or batch.spec_info is not None
            or not (batch.forward_mode.is_extend() or batch.forward_mode.is_decode())
        ):
            raise RuntimeError("expected plain eager Qwen4 forward")
        return mirror, batch.out_cache_loc, batch.positions
