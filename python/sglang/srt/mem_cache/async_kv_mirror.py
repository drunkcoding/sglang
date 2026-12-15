"""Standalone per-layer pinned-host KV mirror for CUDA producer streams."""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping
from contextlib import contextmanager

import torch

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


class _ReadContext:
    """Single-use guard holding a finished layer's host buffers for reading."""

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
            if pool._state != "finished":
                raise RuntimeError("read() requires finish()")
            outputs = pool._outputs.get(self._layer)
            if outputs is None:
                raise RuntimeError(f"stale layer {self._layer}")
            pool._readers += 1
            self._active = True
            return dict(outputs)

    def __exit__(self, *exc):
        if self._active:
            with self._pool._lock:
                self._pool._readers -= 1
                self._active = False
        return False


class AsyncKVHostPool:
    """Preallocated pinned host KV mirror with dedicated copy stream and timing events."""

    def __init__(self, plan):
        self._lock = threading.RLock()
        self._poisoned, self._poison_error = False, None
        self._readers, self._state = 0, "init"
        self._generation = 0
        self._device, self._copy_stream = None, None
        self._layers, self._layer_set = [], set()
        self._outputs, self._sources, self._indices = {}, {}, {}
        self._status, self._producer_streams = {}, {}
        self._start_events, self._end_events, self._copy_events = {}, {}, {}
        parsed, device = self._inspect_plan(plan)
        self._device = device
        self._copy_stream = torch.cuda.Stream(device=device)
        self._apply_plan(parsed)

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

    def _apply_plan(self, parsed):
        outputs, sources, indices = {}, {}, {}
        for layer, comps in parsed.items():
            outputs[layer], sources[layer], indices[layer] = {}, {}, {}
            for comp, (src, idx, shape, dtype) in comps.items():
                old = self._outputs.get(layer, {}).get(comp)
                reuse = (
                    old is not None and tuple(old.shape) == shape and old.dtype == dtype
                )
                outputs[layer][comp] = (
                    old
                    if reuse
                    else torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
                )
                sources[layer][comp], indices[layer][comp] = src, idx
        self._layers = list(parsed)
        self._layer_set = set(self._layers)

        def events(old):
            return {
                layer: (
                    old[layer] if layer in old else torch.cuda.Event(enable_timing=True)
                )
                for layer in self._layers
            }

        self._outputs, self._sources, self._indices = outputs, sources, indices
        self._status = {layer: "pending" for layer in self._layers}
        self._producer_streams = {layer: None for layer in self._layers}
        self._start_events = events(self._start_events)
        self._end_events = events(self._end_events)
        self._copy_events = events(self._copy_events)
        self._generation += 1
        self._state = "active"

    def _ensure_usable(self):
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

    def publish(self, layer):
        """Record start on producer, then queue gather and nonblocking D2H on copy stream."""
        with self._lock:
            self._ensure_usable()
            with self._guard():
                self._refuse_capture()
                if self._state != "active":
                    raise RuntimeError("publish() requires active step")
                if layer not in self._layer_set:
                    raise RuntimeError(f"stale layer {layer}")
                if self._status[layer] != "pending":
                    raise RuntimeError(f"duplicate publish for layer {layer}")
                producer = self._producer_stream()
                self._start_events[layer].record(producer)
                self._copy_stream.wait_event(self._start_events[layer])
                with torch.cuda.stream(self._copy_stream):
                    for comp, host in self._outputs[layer].items():
                        src = self._sources[layer][comp]
                        idx = self._indices[layer][comp]
                        gathered = torch.index_select(src, 0, idx)
                        host.copy_(gathered, non_blocking=True)
                        src.record_stream(self._copy_stream)
                        idx.record_stream(self._copy_stream)
                self._copy_events[layer].record(self._copy_stream)
                self._producer_streams[layer] = producer.cuda_stream
                self._status[layer] = "published"

    def mark_layer_end(self, layer):
        """Record layer end on producer stream with no wait or sync."""
        with self._lock:
            self._ensure_usable()
            with self._guard():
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
                if producer.cuda_stream != self._producer_streams[layer]:
                    raise RuntimeError(
                        f"mark_layer_end for layer {layer} must use the "
                        "publish producer stream"
                    )
                self._end_events[layer].record(producer)
                self._status[layer] = "ended"

    def finish(self):
        """Validate all layers, synchronize end/copy events, return signed slack ms."""
        with self._lock:
            self._ensure_usable()
            with self._guard():
                self._refuse_capture()
                if self._state != "active":
                    raise RuntimeError("finish() requires active step")
                missing = [
                    layer for layer in self._layers if self._status[layer] != "ended"
                ]
                if missing:
                    raise RuntimeError(f"cannot finish: incomplete layers {missing}")
                slack = {}
                for layer in self._layers:
                    end_event = self._end_events[layer]
                    copy_event = self._copy_events[layer]
                    end_event.synchronize()
                    copy_event.synchronize()
                    slack[layer] = copy_event.elapsed_time(end_event)
                self._sources.clear()
                self._indices.clear()
                self._state = "finished"
                return slack

    def read(self, layer):
        """Return a single-use context manager yielding finished host component tensors."""
        with self._lock:
            self._ensure_usable()
            if self._state != "finished":
                raise RuntimeError("read() requires finish()")
            if layer not in self._outputs:
                raise RuntimeError(f"stale layer {layer}")
            return _ReadContext(self, layer, self._generation)

    def begin_step(self, plan):
        """Start a new step, reusing persistent buffers when shape/dtype match."""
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
                self._apply_plan(parsed)
