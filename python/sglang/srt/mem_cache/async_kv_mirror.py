"""Per-layer host KV mirror backed by native HiCache host-pool rows.

Every host byte read through :class:`AsyncKVHostPool` belongs to an existing
native ``layer_first`` ``DeepSeekV4PagedHostPool``.  The pool's own
``alloc_paged_token_slots`` reserves one native row per unseen physical device
row for the request; ``publish`` only queues the native
``backup_rows_per_layer`` copy on the mirror's copy stream.  No standalone
pinned buffer and no gathered GPU tensor is created.

Ownership and injection
-----------------------
* Pass ``bindings={layer: {component: (native_pool, host_layer)}}`` (or flat
  ``{(layer, component): (native_pool, host_layer)}`` / ``NativeLayerBinding``)
  to mirror plan components into supplied native pools.  A changed source
  stride/layout needs a new binding; an unchanged shape may rebind a new
  source tensor to the same host slot ids.
* With ``bindings=None`` a bounded factory creates native pools lazily once per
  component/row layout for isolated benchmarks.  ``max_rows`` (or ``capacity``)
  overrides its row bound.
* ``close()`` is idempotent: it drains side-stream work, then releases the
  request's native rows through ``release_paged_token_slots`` exactly once.  It
  refuses to release while a ``read()`` context is active.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping
from contextlib import contextmanager

import torch

from sglang.srt.mem_cache.memory_pool_host import (
    DeepSeekV4PagedHostPool,
    backup_kv_rows_per_layer,
    prepare_backup_kv_rows_per_layer,
)
from sglang.srt.mem_cache.pool_host.layerwise import LayerwiseHostOwner

__all__ = ["AsyncKVHostPool", "all_layers_hidden"]


def all_layers_hidden(slack: Mapping[int, float], expected_layers) -> bool:
    """Whether ``slack`` shows every expected layer hidden behind compute.

    ``slack`` must cover exactly ``expected_layers`` (no missing and no extra
    layer, including the last one) and every entry must be a finite,
    non-negative number of milliseconds.
    """
    expected = list(expected_layers)
    if not expected or not isinstance(slack, Mapping):
        return False
    if len(slack) != len(expected) or set(slack) != set(expected):
        return False
    for layer in expected:
        value = slack[layer]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        if not math.isfinite(value) or value < 0:
            return False
    return True


def _typed_host_view(raw: torch.Tensor, dtype: torch.dtype, shape) -> torch.Tensor:
    if dtype == torch.uint8:
        return raw.reshape(shape)
    return raw.view(dtype).reshape(shape)


class _ReadContext:
    """Single-use guard holding a finished layer's host rows for reading."""

    __slots__ = ("_pool", "_layer", "_generation", "_used", "_active")

    def __init__(self, pool, layer, generation):
        self._pool = pool
        self._layer = layer
        self._generation = generation
        self._used = False
        self._active = False

    def __enter__(self):
        pool = self._pool
        with pool._lock:
            if self._used or self._active:
                raise RuntimeError("read() context is single-use")
            self._used = True
            pool._ensure_usable()
            if pool._generation != self._generation:
                raise RuntimeError("stale read() context: plan was replaced")
            actions = pool._actions.get(self._layer)
            if actions is None:
                raise RuntimeError(f"stale layer {self._layer}")
            if pool._state == "active":
                status = pool._status.get(self._layer)
                if status not in ("published", "ended"):
                    raise RuntimeError("read() requires finish() or a published layer")
                event = pool._copy_events.get(self._layer)
                if event is not None and not event.query():
                    raise RuntimeError(f"layer {self._layer} is not ready")
            elif pool._state != "finished":
                raise RuntimeError("read() requires finish()")
            outputs = pool._collect_outputs(self._layer)
            pool._readers += 1
            self._active = True
            return outputs

    def __exit__(self, *exc):
        if self._active:
            with self._pool._lock:
                self._pool._readers -= 1
                self._active = False
        return False


class AsyncKVHostPool:
    """Native-row host KV mirror with dedicated copy stream and timing events."""

    def __init__(
        self,
        plan,
        bindings=None,
        *,
        max_rows=None,
        capacity=None,
        req_pool_idx=0,
    ):
        if max_rows is not None and capacity is not None and max_rows != capacity:
            raise ValueError("pass either max_rows or capacity, not both")
        if max_rows is None:
            max_rows = capacity
        self._lock = threading.RLock()
        self._poisoned, self._poison_error = False, None
        self._readers, self._state = 0, "init"
        self._closed = False
        self._generation = 0
        self._device, self._copy_stream = None, None
        self._layers, self._layer_set = [], set()
        self._actions, self._sources, self._indices = {}, {}, {}
        self._prebound_fused_kv = {}
        self._publish_components = {}
        self._status, self._producer_streams = {}, {}
        self._start_events, self._end_events, self._copy_events = {}, {}, {}
        self._last_copy_event = None
        self._last_end_events = {}
        self._last_early_start_events = {}
        self._early_layers = set()
        self._early_status = {}
        self._early_start_events, self._early_done_events = {}, {}
        self._compressed_timing = {}
        parsed, device = self._inspect_plan(plan)
        self._device = device
        self._copy_stream = torch.cuda.Stream(device=device)
        self._owner = LayerwiseHostOwner(
            device,
            bindings=bindings,
            max_rows=max_rows,
            req_pool_idx=req_pool_idx,
        )
        try:
            self._apply_plan(parsed)
        except BaseException:
            self._owner.close()
            raise

    @staticmethod
    def _inspect_plan(plan):
        if not isinstance(plan, Mapping) or not plan:
            raise ValueError("plan must be a non-empty mapping")
        parsed, device = {}, None
        for layer, comps in plan.items():
            if not isinstance(layer, int) or isinstance(layer, bool):
                raise ValueError(f"layer key must be int, got {layer!r}")
            if not isinstance(comps, Mapping) or not comps:
                raise ValueError(f"layer {layer} must have non-empty components")
            parsed[layer] = {}
            for comp, pair in comps.items():
                if not isinstance(comp, str):
                    raise ValueError(f"bad component key {comp!r}")
                if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                    raise ValueError(f"component {comp!r} must be (source, indices)")
                src, idx = pair
                if not isinstance(src, torch.Tensor) or not isinstance(
                    idx, torch.Tensor
                ):
                    raise ValueError(f"component {comp!r} must hold tensors")
                if not src.is_cuda or not idx.is_cuda:
                    raise ValueError(f"component {comp!r} must be CUDA tensors")
                if src.dim() < 1:
                    raise ValueError(f"component {comp!r} source has no dim 0")
                if idx.dim() != 1 or idx.dtype != torch.int64 or idx.numel() == 0:
                    raise ValueError(
                        f"component {comp!r} indices must be non-empty 1D int64"
                    )
                if src.device != idx.device:
                    raise ValueError(f"component {comp!r} device mismatch")
                if device is None:
                    device = src.device
                elif src.device != device:
                    raise ValueError("all plan tensors must be on one CUDA device")
                parsed[layer][comp] = (
                    src,
                    idx,
                    (idx.shape[0],) + tuple(src.shape[1:]),
                    src.dtype,
                )
        return parsed, device

    def _apply_plan(self, parsed, bindings=None):
        actions = self._owner.prepare(parsed, bindings)
        sources, indices = {}, {}
        for layer, comps in parsed.items():
            sources[layer] = {}
            indices[layer] = {}
            for comp, (src, idx, _shape, _dtype) in comps.items():
                sources[layer][comp] = src
                indices[layer][comp] = idx
        self._layers = list(parsed)
        self._layer_set = set(self._layers)

        def events(old):
            return {
                layer: (
                    old[layer] if layer in old else torch.cuda.Event(enable_timing=True)
                )
                for layer in self._layers
            }

        # Factory-mode single-row K/V pairs keep immutable row transfer
        # arguments for the whole step: validate once in _apply_plan, then
        # launch the already-bound native fused copy without re-checking in
        # the timed publish path.  Explicit and general plans stay on the
        # unchanged per-publication path.
        prebound = {}
        for layer in self._layers:
            pair = self._fused_kv_action_pair_from(actions, layer, ["k", "v"])
            if pair is None:
                continue
            action_k, action_v = pair
            if action_k.source_override is None or action_v.source_override is None:
                continue
            prepared = prepare_backup_kv_rows_per_layer(
                action_k.pool,
                action_k.host_layer,
                action_k.source_override,
                action_v.pool,
                action_v.host_layer,
                action_v.source_override,
                action_k.host_rows,
                action_k.device_rows,
            )
            if prepared is not None:
                # Deduplicate shared index tensors and skip zero-copy view
                # source_override (shares CUDA storage with action.source).
                record_tensors = [action_k.host_rows, action_k.device_rows]
                if action_v.host_rows is not action_k.host_rows:
                    record_tensors.append(action_v.host_rows)
                record_tensors.append(action_k.source)
                if action_v.source is not action_k.source:
                    record_tensors.append(action_v.source)
                prebound[layer] = (prepared, tuple(record_tensors))
        self._actions = actions
        self._prebound_fused_kv = prebound
        self._sources, self._indices = sources, indices
        self._status = {layer: "pending" for layer in self._layers}
        self._producer_streams = {layer: None for layer in self._layers}
        self._start_events = events(self._start_events)
        self._end_events = events(self._end_events)
        self._copy_events = events(self._copy_events)
        self._last_copy_event = None
        self._last_end_events = {}
        self._last_early_start_events = {}
        # Only Qwen4-style plans carrying the full k/v/index triple use the
        # two-stage early compressed-index path; every other plan (including
        # DeepSeek-V4.1) keeps publishing all components at publish() time.
        self._early_layers = {
            layer
            for layer, comps in parsed.items()
            if {"k", "v", "index"} <= set(comps)
        }
        self._publish_components = {
            layer: (
                tuple(comp for comp in actions[layer] if comp != "index")
                if layer in self._early_layers
                else tuple(actions[layer])
            )
            for layer in self._layers
        }
        self._early_status = {layer: "pending" for layer in self._early_layers}
        self._early_start_events = self._early_timing_events(
            self._early_start_events, self._early_layers
        )
        self._early_done_events = self._early_timing_events(
            self._early_done_events, self._early_layers
        )
        self._compressed_timing = {}
        self._generation += 1
        self._state = "active"

    @staticmethod
    def _early_timing_events(old, layers):
        return {
            layer: (
                old[layer] if layer in old else torch.cuda.Event(enable_timing=True)
            )
            for layer in layers
        }

    def _ensure_usable(self):
        if self._closed:
            raise RuntimeError("AsyncKVHostPool is closed")
        if self._poisoned:
            raise RuntimeError(f"AsyncKVHostPool is poisoned: {self._poison_error}")

    def _poison(self, exc):
        if not self._poisoned:
            self._poisoned = True
            self._poison_error = f"{type(exc).__name__}: {exc}"

    @contextmanager
    def _guard(self):
        try:
            yield
        except Exception as exc:
            self._poison(exc)
            raise

    @staticmethod
    def _refuse_capture():
        check = getattr(torch.cuda, "is_current_stream_capturing", None)
        if check is not None and check():
            raise RuntimeError("AsyncKVHostPool refuses CUDA graph capture")

    def _producer_stream(self):
        return torch.cuda.current_stream(self._device)

    def _fused_kv_action_pair(self, layer, components):
        """Return ``(k_action, v_action)`` when one native K/V launch is safe.

        Only a decode single-row mapping is fused: identical ``device_rows``
        objects, identical one-entry host-row tuples, plain native pools and
        equal row widths.  Anything else (including longer extend mappings)
        takes the unchanged per-component path.
        """
        return self._fused_kv_action_pair_from(self._actions, layer, components)

    @staticmethod
    def _fused_kv_action_pair_from(all_actions, layer, components):
        if len(components) != 2:
            return None
        comp_a, comp_b = components
        if not ((comp_a == "k" and comp_b == "v") or (comp_a == "v" and comp_b == "k")):
            return None
        actions = all_actions.get(layer)
        if not actions or "k" not in actions or "v" not in actions:
            return None
        action_k = actions["k"]
        action_v = actions["v"]
        if action_k.device_rows is not action_v.device_rows:
            return None
        host_k = action_k.host_rows_cpu
        host_v = action_v.host_rows_cpu
        # Decode maps one row; comparing single-entry tuples keeps extend off
        # this path without repeated large tuple comparisons.
        if len(host_k) != 1 or len(host_v) != 1 or host_k != host_v:
            return None
        if (
            type(action_k.pool) is not DeepSeekV4PagedHostPool
            or type(action_v.pool) is not DeepSeekV4PagedHostPool
        ):
            return None
        if action_k.pool.item_bytes != action_v.pool.item_bytes:
            return None
        return action_k, action_v

    def has_early_layer(self, layer) -> bool:
        """Fast check for whether ``layer`` has early compressed-K work."""
        return layer in self._early_layers

    def _enqueue_copy(self, layer, components):
        """Queue native row copies for ``components`` on the single copy stream."""
        copy_stream = self._copy_stream
        with torch.cuda.stream(copy_stream):
            if (
                len(components) == 2
                and (
                    (components[0] == "k" and components[1] == "v")
                    or (components[0] == "v" and components[1] == "k")
                )
                and layer in self._prebound_fused_kv
            ):
                prepared, record_tensors = self._prebound_fused_kv[layer]
                for tensor in record_tensors:
                    tensor.record_stream(copy_stream)
                prepared()
                return
            layer_actions = self._actions[layer]
            for comp in components:
                action = layer_actions[comp]
                action.host_rows.record_stream(copy_stream)
                action.device_rows.record_stream(copy_stream)
                action.source.record_stream(copy_stream)
                if action.source_override is not None:
                    action.source_override.record_stream(copy_stream)
            fused = self._fused_kv_action_pair(layer, components)
            if fused is not None:
                action_k, action_v = fused
                if backup_kv_rows_per_layer(
                    action_k.pool,
                    action_k.host_layer,
                    action_k.source_override,
                    action_v.pool,
                    action_v.host_layer,
                    action_v.source_override,
                    action_k.host_rows,
                    action_k.device_rows,
                ):
                    return
            for comp in components:
                action = layer_actions[comp]
                action.pool.backup_rows_per_layer(
                    action.host_rows,
                    action.device_rows,
                    action.host_layer,
                    source=action.source_override,
                )

    def publish_compressed_k(self, layer):
        """Copy only Qwen4 compressed ``index`` rows right after compression.

        Valid layers without the ``k``/``v``/``index`` triple (e.g.
        DeepSeek-V4.1 or a Qwen4 step without completed groups) are a no-op.
        The early start event is recorded on the current producer stream and
        only the side copy stream waits on it; no producer sync or wait is
        added.  The early done event is recorded after the index copy and the
        remaining components are published later by :meth:`publish`.
        """
        with self._lock:
            self._ensure_usable()
            try:
                self._refuse_capture()
                if self._state != "active":
                    raise RuntimeError("publish_compressed_k() requires active step")
                if layer not in self._layer_set:
                    raise RuntimeError(f"stale layer {layer}")
                if layer not in self._early_layers:
                    return
                if self._early_status[layer] != "pending":
                    raise RuntimeError(
                        f"duplicate publish_compressed_k for layer {layer}"
                    )
                producer = self._producer_stream()
                early_start = self._early_start_events[layer]
                early_done = self._early_done_events[layer]
                early_start.record(producer)
                self._copy_stream.wait_event(early_start)
                self._enqueue_copy(layer, ("index",))
                early_done.record(self._copy_stream)
                self._last_early_start_events[producer.cuda_stream] = early_start
                self._last_copy_event = early_done
                self._early_status[layer] = "copied"
            except Exception as exc:
                self._poison(exc)
                raise

    def publish(self, layer):
        """Queue remaining native per-layer row backups on the copy stream."""
        with self._lock:
            self._ensure_usable()
            try:
                self._refuse_capture()
                if self._state != "active":
                    raise RuntimeError("publish() requires active step")
                if layer not in self._layer_set:
                    raise RuntimeError(f"stale layer {layer}")
                if self._status[layer] != "pending":
                    raise RuntimeError(f"duplicate publish for layer {layer}")
                if layer in self._early_layers and self._early_status[layer] != "copied":
                    raise RuntimeError(
                        f"missing early compressed-K publish for layer {layer}"
                    )
                components = self._publish_components[layer]
                producer = self._producer_stream()
                start_event = self._start_events[layer]
                copy_event = self._copy_events[layer]
                start_event.record(producer)
                self._copy_stream.wait_event(start_event)
                self._enqueue_copy(layer, components)
                copy_event.record(self._copy_stream)
                self._last_copy_event = copy_event
                self._producer_streams[layer] = producer.cuda_stream
                self._status[layer] = "published"
            except Exception as exc:
                self._poison(exc)
                raise

    def mark_layer_end(self, layer):
        """Record layer end on producer stream with no wait or sync."""
        with self._lock:
            self._ensure_usable()
            try:
                self._refuse_capture()
                if self._state != "active":
                    raise RuntimeError("mark_layer_end() needs active step")
                if layer not in self._layer_set:
                    raise RuntimeError(f"stale layer {layer}")
                status = self._status[layer]
                if status == "pending":
                    raise RuntimeError(f"missing publish for layer {layer}")
                if status == "ended":
                    raise RuntimeError(f"duplicate mark_layer_end for layer {layer}")
                producer = self._producer_stream()
                stream_id = producer.cuda_stream
                if stream_id != self._producer_streams[layer]:
                    raise RuntimeError(
                        f"mark_layer_end for layer {layer} must use the "
                        "publish producer stream"
                    )
                end_event = self._end_events[layer]
                end_event.record(producer)
                self._last_end_events[stream_id] = end_event
                self._status[layer] = "ended"
            except Exception as exc:
                self._poison(exc)
                raise

    def layer_ready(self, layer):
        """Whether ``layer``'s queued native copy has completed (non-blocking)."""
        with self._lock:
            if self._closed or self._poisoned:
                return False
            if layer not in self._layer_set:
                raise RuntimeError(f"stale layer {layer}")
            if self._state == "finished":
                return True
            if self._status.get(layer) not in ("published", "ended"):
                return False
            event = self._copy_events.get(layer)
            return True if event is None else bool(event.query())

    def _collect_outputs(self, layer):
        outputs = {}
        for comp, action in self._actions[layer].items():
            storage = action.pool.data_refs[action.host_layer]
            rows = action.host_rows_cpu
            count = len(rows)
            contiguous = count > 0 and rows == tuple(range(rows[0], rows[0] + count))
            if contiguous:
                raw = storage[rows[0] : rows[0] + count]
            else:
                index_cpu = torch.tensor(rows, dtype=torch.int64)
                raw = torch.index_select(storage, 0, index_cpu)
            outputs[comp] = _typed_host_view(raw, action.dtype, action.shape)
        return outputs

    def finish(self):
        """Validate all layers, synchronize end/copy events, return slack ms."""
        with self._lock:
            self._ensure_usable()
            try:
                self._refuse_capture()
                if self._state != "active":
                    raise RuntimeError("finish() requires active step")
                missing = [
                    layer for layer in self._layers if self._status[layer] != "ended"
                ]
                if missing:
                    raise RuntimeError(f"cannot finish: incomplete layers {missing}")
                # Synchronize only the tail event per stream; CUDA stream order
                # guarantees all earlier events on the same stream are complete.
                for end_event in self._last_end_events.values():
                    end_event.synchronize()
                for stream_id, early_start in self._last_early_start_events.items():
                    if stream_id not in self._last_end_events:
                        early_start.synchronize()
                if self._last_copy_event is not None:
                    self._last_copy_event.synchronize()
                slack = {}
                compressed = {}
                for layer in self._layers:
                    end_event = self._end_events[layer]
                    copy_event = self._copy_events[layer]
                    slack[layer] = copy_event.elapsed_time(end_event)
                    if layer in self._early_layers:
                        early_start = self._early_start_events[layer]
                        early_done = self._early_done_events[layer]
                        compressed[layer] = {
                            "start_to_publish_ms": early_start.elapsed_time(
                                self._start_events[layer]
                            ),
                            "done_to_layer_end_ms": early_done.elapsed_time(end_event),
                            "copy_ms": early_start.elapsed_time(early_done),
                        }
                self._sources.clear()
                self._indices.clear()
                self._compressed_timing = compressed
                self._state = "finished"
                return slack
            except Exception as exc:
                self._poison(exc)
                raise

    @property
    def compressed_timing_ms(self):
        """Per-layer early compressed-index timings after :meth:`finish`.

        Only two-stage (``k``/``v``/``index``) layers of the current step are
        present: ``start_to_publish_ms`` (early start to main publish start),
        ``done_to_layer_end_ms`` (early copy done to layer end, i.e. the early
        slack) and ``copy_ms`` (early index copy duration).  Empty before
        ``finish()`` and on steps without early layers.
        """
        with self._lock:
            return {
                layer: dict(values) for layer, values in self._compressed_timing.items()
            }

    def read(self, layer):
        """Return a single-use context yielding native host row views."""
        with self._lock:
            self._ensure_usable()
            actions = self._actions.get(layer)
            if actions is None:
                raise RuntimeError(f"stale layer {layer}")
            if self._state == "active":
                status = self._status.get(layer)
                if status not in ("published", "ended"):
                    raise RuntimeError("read() requires finish() or a published layer")
                event = self._copy_events.get(layer)
                if event is not None and not event.query():
                    raise RuntimeError(f"layer {layer} is not ready")
            elif self._state != "finished":
                raise RuntimeError("read() requires finish()")
            return _ReadContext(self, layer, self._generation)

    def begin_step(self, plan, bindings=None):
        """Start a new step, keeping native row reservations across steps."""
        with self._lock:
            self._ensure_usable()
            if self._readers > 0:
                raise RuntimeError("cannot begin_step() while readers are active")
            if self._state != "finished":
                raise RuntimeError("cannot begin_step() while a step is active")
            with self._guard():
                self._refuse_capture()
                parsed, device = self._inspect_plan(plan)
                if device != self._device:
                    raise ValueError(
                        "begin_step() plan must use the pool's CUDA device"
                    )
                self._apply_plan(parsed, bindings)

    def close(self):
        """Drain side-stream work, then release native rows exactly once."""
        with self._lock:
            if self._closed:
                return
            if self._readers > 0:
                raise RuntimeError("cannot close() while readers are active")
            try:
                if self._copy_stream is not None:
                    self._copy_stream.synchronize()
            except Exception as exc:
                self._poison(exc)
                raise
            try:
                self._owner.close()
            except Exception as exc:
                self._poison(exc)
                raise
            self._sources.clear()
            self._indices.clear()
            self._prebound_fused_kv.clear()
            self._publish_components.clear()
            self._actions.clear()
            self._status.clear()
            self._producer_streams.clear()
            self._last_copy_event = None
            self._last_end_events.clear()
            self._last_early_start_events.clear()
            self._early_status.clear()
            self._compressed_timing.clear()
            self._state = "closed"
            self._closed = True
