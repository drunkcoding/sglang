"""Opt-in eager benchmark adapter binding the per-layer KV host mirror.

Benchmark only. Wrap an isolated deployment copy of ``ModelRunner.forward``
with ``@observe_forward``; unset/empty ``KV_PROBE_DIR`` is a transparent
baseline. Supported scope: plain unpadded eager TP on CUDA for Qwen4 QSA and
DeepSeek-V4.1 pools in a 4- or 8-GPU cell with attention DP
(``attn_dp_size`` 1, 2, 4 or 8, ``dp_size=1``), with no independent DP
replicas, draft, speculative decoding, CUDA graphs, CP, DCP or PP.
"""

from __future__ import annotations

import functools
import json
import math
import os
import time
import weakref
from collections.abc import Mapping

import torch

from sglang.srt.mem_cache.async_kv_mirror import AsyncKVHostPool, all_layers_hidden
from sglang.srt.mem_cache.kv_mirror_plan import deepseek_v41_plan, qwen4_plan

__all__ = ["observe_forward"]

_MISSING = object()
_RUNNERS = weakref.WeakKeyDictionary()
_MIRROR_BINDINGS_ATTR = "kv_host_mirror_bindings"
_WORLD_RANKS = (4, 8)
_ADP_SIZES = (1, 2, 4, 8)


class _MirrorBinding:
    """Opt-in mirror ownership stored on ``ReqToTokenPool`` for release."""

    __slots__ = ("mirror", "req_pool_idx", "generation", "request_id")

    def __init__(self, mirror, req_pool_idx, generation, request_id):
        self.mirror = mirror
        self.req_pool_idx = int(req_pool_idx)
        self.generation = int(generation)
        self.request_id = request_id


class _RunnerState:
    __slots__ = (
        "mirror",
        "binding",
        "pool",
        "request_id",
        "verified_phases",
        "index_verified",
        "fallback_step",
        "extend_target",
    )

    def __init__(self):
        self.mirror = None
        self.binding = None
        self.pool = None
        self.request_id = None
        self.verified_phases = set()
        self.index_verified = False
        self.fallback_step = 0
        self.extend_target = None


def _unsupported(message: str) -> RuntimeError:
    return RuntimeError(f"kv_host_mirror probe unsupported: {message}")


def _dist_rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return int(torch.distributed.get_rank())
    return 0


def _state_for(runner) -> _RunnerState:
    state = _RUNNERS.get(runner)
    if state is None:
        state = _RunnerState()
        _RUNNERS[runner] = state
    return state


def _request_target(runner, batch, *, extend_target=None):
    """Return the single real request's (id, pool row, generation, pool)."""
    rids = getattr(batch, "rids", None)
    if rids is None:
        reqs = getattr(batch, "reqs", None)
        if isinstance(reqs, (list, tuple)) and len(reqs) == 1:
            rids = [getattr(reqs[0], "rid", None)]
    if not isinstance(rids, (list, tuple)) or len(rids) != 1:
        raise _unsupported("exactly one real request per batch is supported")
    request_id = rids[0]
    if isinstance(request_id, bool) or not isinstance(request_id, (str, int)):
        raise _unsupported("missing real request id")
    pool = getattr(runner, "req_to_token_pool", None)
    generation_tensor = getattr(pool, "req_generation", None)
    if pool is None or not torch.is_tensor(generation_tensor):
        raise _unsupported("missing req_to_token_pool.req_generation")
    if extend_target is not None:
        rid, row, generation, owner = extend_target
        if (
            rid != request_id
            or owner is not pool
            or generation_tensor.is_cuda
            or int(generation_tensor[row]) != generation
        ):
            raise _unsupported("stale decode request target")
        return extend_target
    indices = getattr(batch, "req_pool_indices_cpu", None)
    if not torch.is_tensor(indices) or indices.numel() == 0:
        indices = getattr(batch, "req_pool_indices", None)
    if not torch.is_tensor(indices) or indices.numel() != 1:
        raise _unsupported("exactly one req_pool_index is required")
    try:
        req_pool_idx = int(indices.detach().flatten()[0].to("cpu").item())
    except (TypeError, ValueError, RuntimeError) as exc:
        raise _unsupported("invalid req_pool_index") from exc
    if req_pool_idx < 0 or req_pool_idx >= int(generation_tensor.shape[0]):
        raise _unsupported("req_pool_index out of range")
    cell = generation_tensor[req_pool_idx]
    generation = int(cell.item()) if hasattr(cell, "item") else int(cell)
    return request_id, req_pool_idx, generation, pool


def _bindings_map(pool):
    return vars(pool).get(_MIRROR_BINDINGS_ATTR)


def _binding_is_active(state) -> bool:
    if state.binding is None or state.pool is None:
        return False
    bindings = _bindings_map(state.pool)
    return bool(bindings and bindings.get(state.binding.req_pool_idx) is state.binding)


def _reset_request_state(state) -> None:
    state.mirror = None
    state.binding = None
    state.pool = None
    state.request_id = None
    state.verified_phases.clear()
    state.index_verified = False


def _close_and_detach(state):
    """Close the mirror and clear its opt-in binding; return a close error."""
    mirror = state.mirror
    binding = state.binding
    pool = state.pool
    closed = True
    close_exc = None
    if mirror is not None:
        try:
            mirror.close()
        except BaseException as exc:
            closed = False
            close_exc = exc
    if closed and binding is not None and pool is not None:
        bindings = _bindings_map(pool)
        if bindings is not None and bindings.get(binding.req_pool_idx) is binding:
            bindings.pop(binding.req_pool_idx, None)
    _reset_request_state(state)
    return close_exc


def _ensure_mirror(
    state,
    request_id,
    req_pool_idx,
    generation,
    pool,
    plan,
    *,
    profile=False,
    eventual_factory=None,
):
    if state.mirror is not None and not _binding_is_active(state):
        if state.request_id == request_id:
            raise _unsupported("mirror was released before the request ended")
        _reset_request_state(state)
    if state.mirror is None:
        bindings = _bindings_map(pool)
        if bindings is None:
            bindings = {}
            setattr(pool, _MIRROR_BINDINGS_ATTR, bindings)
        if req_pool_idx in bindings:
            raise _unsupported(
                f"conflicting kv_host_mirror owner on req row {req_pool_idx}"
            )
        mirror_cls = _ProfileKVHostPool if profile else AsyncKVHostPool
        mirror = (
            eventual_factory()
            if eventual_factory is not None
            else mirror_cls(plan, req_pool_idx=req_pool_idx)
        )
        if eventual_factory is not None:
            try:
                binding = mirror.bind_request(
                    pool, req_pool_idx, generation, request_id
                )
            except BaseException:
                mirror.close()
                raise
        else:
            binding = _MirrorBinding(mirror, req_pool_idx, generation, request_id)
            bindings[req_pool_idx] = binding
        state.mirror = mirror
        state.binding = binding
        state.pool = pool
        state.request_id = request_id
        return mirror
    binding = state.binding
    if (
        state.request_id != request_id
        or binding is None
        or binding.req_pool_idx != req_pool_idx
        or binding.generation != generation
        or state.pool is not pool
    ):
        raise _unsupported("request changed before mirror release")
    mirror = state.mirror
    if eventual_factory is None:
        mirror.begin_step(plan)
    return mirror


def _plan_has_index(plan) -> bool:
    return any("index" in comps for comps in plan.values())


_EARLY_TIMING_KEYS = ("start_to_publish_ms", "done_to_layer_end_ms", "copy_ms")


def _plan_early_layers(plan) -> list[int]:
    """Layers planned for the two-stage Qwen4 early compressed-index copy."""
    return sorted(
        layer for layer, comps in plan.items() if {"k", "v", "index"} <= set(comps)
    )


def _early_hidden(early_ms, expected_layers) -> bool:
    """Whether every planned early layer has finite, non-negative telemetry."""
    if not expected_layers:
        return isinstance(early_ms, Mapping) and not early_ms
    if not isinstance(early_ms, Mapping) or set(early_ms) != set(expected_layers):
        return False
    for layer in expected_layers:
        values = early_ms.get(layer)
        if not isinstance(values, Mapping):
            return False
        if set(values) != set(_EARLY_TIMING_KEYS):
            return False
        for key in _EARLY_TIMING_KEYS:
            value = values[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return False
            if not math.isfinite(value) or value < 0:
                return False
    return True


def _early_record(early_ms, expected_layers) -> dict:
    record = {}
    if not expected_layers or not isinstance(early_ms, Mapping):
        return record
    for layer in expected_layers:
        values = early_ms.get(layer)
        if not isinstance(values, Mapping):
            continue
        entry = {}
        for key in _EARLY_TIMING_KEYS:
            value = values.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            if not math.isfinite(value):
                continue
            entry[key] = float(value)
        record[str(layer)] = entry
    return record


def _phase(batch) -> str | None:
    mode = getattr(batch, "forward_mode", None)
    if mode is None:
        raise _unsupported("missing forward_mode")
    if mode.is_idle():
        return None
    if mode.is_decode():
        return "decode"
    if mode.is_extend():
        return "extend"
    raise _unsupported(f"forward mode {mode!r}")


def _check_spec(runner, batch) -> None:
    for source in (
        getattr(runner, "spec_algorithm", None),
        getattr(batch, "spec_algorithm", None),
    ):
        if source is not None and not (hasattr(source, "is_none") and source.is_none()):
            raise _unsupported("speculative decoding")
    if getattr(batch, "spec_info", None) is not None:
        raise _unsupported("speculative decoding")


def _parallel_config():
    try:
        from sglang.srt.runtime_context import get_parallel
    except ImportError as exc:
        raise _unsupported("parallel context unavailable") from exc
    return get_parallel()


def _parallel_int(parallel, name, *, optional=False, default=None):
    try:
        value = getattr(parallel, name)
    except (AttributeError, ValueError, RuntimeError) as exc:
        if optional:
            return default
        raise _unsupported(f"parallel {name} unavailable: {exc}") from exc
    if value is None and optional:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise _unsupported(f"parallel {name} invalid: {value!r}")
    return value


def _parallel_info(parallel):
    """Validate the observed layout and return widths, ranks and global rank."""
    tp_size = _parallel_int(parallel, "tp_size")
    dp_size = _parallel_int(parallel, "dp_size")
    attn_dp_size = _parallel_int(parallel, "attn_dp_size")
    attn_tp_size = _parallel_int(parallel, "attn_tp_size")
    attn_cp_size = _parallel_int(parallel, "attn_cp_size")
    attn_dcp_size = _parallel_int(parallel, "attn_dcp_size")
    pp_size = _parallel_int(parallel, "pp_size")
    ep_size = _parallel_int(parallel, "ep_size", optional=True, default=1)
    moe_ep_size = _parallel_int(parallel, "moe_ep_size", optional=True, default=ep_size)
    for name, value in (
        ("tp_size", tp_size),
        ("dp_size", dp_size),
        ("attn_dp_size", attn_dp_size),
        ("attn_tp_size", attn_tp_size),
        ("attn_cp_size", attn_cp_size),
        ("attn_dcp_size", attn_dcp_size),
        ("pp_size", pp_size),
        ("ep_size", ep_size),
        ("moe_ep_size", moe_ep_size),
    ):
        if value <= 0:
            raise _unsupported(f"{name}={value}")
    for name, value in (
        ("attn_cp_size", attn_cp_size),
        ("attn_dcp_size", attn_dcp_size),
        ("pp_size", pp_size),
    ):
        if value != 1:
            raise _unsupported(f"{name}={value}")
    if tp_size not in _WORLD_RANKS or tp_size % attn_dp_size:
        raise _unsupported(f"tp_size={tp_size} != {_WORLD_RANKS}")
    if dp_size != 1:
        raise _unsupported(
            f"independent DP replicas are unsupported (dp_size={dp_size})"
        )
    if attn_dp_size not in _ADP_SIZES:
        raise _unsupported(f"attn_dp_size={attn_dp_size} not in {list(_ADP_SIZES)}")
    if attn_tp_size != tp_size // attn_dp_size:
        raise _unsupported(
            f"attn_tp_size={attn_tp_size} != tp_size // attn_dp_size="
            f"{tp_size // attn_dp_size}"
        )
    if ep_size > tp_size or tp_size % ep_size:
        raise _unsupported(f"ep_size={ep_size} invalid for tp_size={tp_size}")
    if tp_size % moe_ep_size:
        raise _unsupported(f"moe_ep_size={moe_ep_size} invalid for tp_size={tp_size}")

    tp_rank = _parallel_int(parallel, "tp_rank")
    if not 0 <= tp_rank < tp_size:
        raise _unsupported(f"tp_rank={tp_rank} out of range for tp_size={tp_size}")
    attn_dp_rank = _parallel_int(parallel, "attn_dp_rank")
    attn_tp_rank = _parallel_int(parallel, "attn_tp_rank")
    if not 0 <= attn_dp_rank < attn_dp_size:
        raise _unsupported(
            f"attn_dp_rank={attn_dp_rank} out of range for attn_dp_size={attn_dp_size}"
        )
    if not 0 <= attn_tp_rank < attn_tp_size:
        raise _unsupported(
            f"attn_tp_rank={attn_tp_rank} out of range for attn_tp_size={attn_tp_size}"
        )
    # Attention-local TP validation: ranks are laid out (attn_dp, attn_tp)
    # with attn_tp changing fastest inside the TP cell.
    if (
        attn_dp_rank != tp_rank // attn_tp_size
        or attn_tp_rank != tp_rank % attn_tp_size
    ):
        raise _unsupported(
            "attention rank layout mismatch: "
            f"tp_rank={tp_rank}, attn_dp_rank={attn_dp_rank}, "
            f"attn_tp_rank={attn_tp_rank}, attn_dp_size={attn_dp_size}, "
            f"attn_tp_size={attn_tp_size}"
        )

    try:
        raw_dp_rank = getattr(parallel, "dp_rank")
    except (AttributeError, ValueError, RuntimeError) as exc:
        raise _unsupported(f"parallel dp_rank unavailable: {exc}") from exc
    if raw_dp_rank is not None and (
        isinstance(raw_dp_rank, bool) or not isinstance(raw_dp_rank, int)
    ):
        raise _unsupported(f"parallel dp_rank invalid: {raw_dp_rank!r}")
    if attn_dp_size > 1:
        # The DP-attention controller publishes the attention-DP group id as
        # the scheduler's dp_rank even with dp_size=1; it is not a replica id.
        if raw_dp_rank != attn_dp_rank:
            raise _unsupported(
                f"dp_rank={raw_dp_rank!r} != attn_dp_rank={attn_dp_rank} "
                f"for attention-DP layout attn_dp_size={attn_dp_size}"
            )
    elif raw_dp_rank not in (None, 0):
        raise _unsupported(
            f"dp_rank={raw_dp_rank!r}: independent DP replicas are unsupported"
        )

    group = attn_dp_rank
    return {
        "rank": tp_rank,
        "tp_rank": tp_rank,
        "dp_rank": raw_dp_rank,
        "attn_dp_rank": attn_dp_rank,
        "attn_tp_rank": attn_tp_rank,
        "group": group,
        "widths": {
            "tp_size": tp_size,
            "dp_size": dp_size,
            "attn_dp_size": attn_dp_size,
            "attn_tp_size": attn_tp_size,
            "ep_size": ep_size,
            "moe_ep_size": moe_ep_size,
        },
    }


def _check_parallel(runner, batch):
    if getattr(runner, "is_draft_worker", False):
        raise _unsupported("draft worker")
    _check_spec(runner, batch)
    parallel = _parallel_config()
    return _parallel_info(parallel)


def _check_no_capture(runner) -> None:
    if not torch.cuda.is_available():
        raise _unsupported("CUDA is unavailable")
    capture_check = getattr(torch.cuda, "is_current_stream_capturing", None)
    if capture_check is not None and capture_check():
        raise _unsupported("CUDA graph capture")
    if getattr(runner, "in_cuda_graph_capture", False):
        raise _unsupported("CUDA graph capture")


def _extend_lens_tensor(extend_seq_lens, device) -> torch.Tensor:
    if torch.is_tensor(extend_seq_lens):
        return extend_seq_lens.to(device=device, dtype=torch.long).flatten()
    try:
        return torch.tensor(list(extend_seq_lens), dtype=torch.long, device=device)
    except (TypeError, ValueError) as exc:
        raise _unsupported("invalid extend_seq_lens") from exc


def _check_plain_unpadded(batch, phase: str, slots: torch.Tensor) -> None:
    positions = getattr(batch, "positions", None)
    if not torch.is_tensor(positions) or positions.numel() != slots.numel():
        raise _unsupported("padded batch or missing positions")
    req_pool_indices = getattr(batch, "req_pool_indices", None)
    if not torch.is_tensor(req_pool_indices):
        raise _unsupported("missing req_pool_indices")
    req_pool_indices = req_pool_indices.flatten()
    if phase == "decode":
        if req_pool_indices.numel() != slots.numel():
            raise _unsupported("padded or multi-token decode batch")
        return
    extend_seq_lens = getattr(batch, "extend_seq_lens", None)
    if extend_seq_lens is None:
        raise _unsupported("extend batch missing extend_seq_lens")
    repeats = _extend_lens_tensor(extend_seq_lens, req_pool_indices.device)
    if repeats.numel() != req_pool_indices.numel():
        raise _unsupported("extend_seq_lens/req_pool_indices mismatch")
    if int(repeats.sum().item()) != slots.numel():
        raise _unsupported("padded extend batch")


def _page_size(value, name: str) -> int:
    try:
        page_size = int(value)
    except (TypeError, ValueError) as exc:
        raise _unsupported(f"invalid {name}") from exc
    if page_size <= 0:
        raise _unsupported(f"invalid {name}")
    return page_size


def _build_plan(runner, batch, phase: str, slots: torch.Tensor) -> dict:
    pool = getattr(runner, "token_to_kv_pool", None)
    if pool is None:
        raise _unsupported("missing token_to_kv_pool")

    if (
        getattr(pool, "full_attention_layer_id_mapping", None) is not None
        or getattr(pool, "qsa_compress_ratio", None) is not None
    ):
        # Qwen4 group-ending compaction needs logical positions; use
        # batch.positions, never MRoPE positions. Built once per forward here,
        # outside layer timing; the compaction may synchronize the device.
        positions = getattr(batch, "positions", None)
        if not torch.is_tensor(positions) or positions.numel() != slots.numel():
            raise _unsupported("Qwen4 QSA plan requires batch.positions")
        positions = positions.long().flatten().to(slots.device)
        try:
            return qwen4_plan(pool, slots, positions)
        except ValueError as exc:
            raise _unsupported(f"Qwen4 QSA plan: {exc}") from exc

    if (
        getattr(pool, "stage_layer_ids", None) is not None
        or getattr(pool, "layer_mapping", None) is not None
    ):
        page_size = _page_size(getattr(pool, "page_size", None), "pool.page_size")
        full_pages = torch.unique(slots // page_size)
        window = getattr(pool, "request_window", None)
        if window is not None:
            state = getattr(window, "state", None)
            swa_page_size = _page_size(
                getattr(state, "page_size", None), "request_window.state.page_size"
            )
            req_pool_indices = batch.req_pool_indices.long().flatten()
            req_pool_indices = req_pool_indices.to(slots.device)
            if phase == "extend":
                repeats = _extend_lens_tensor(batch.extend_seq_lens, slots.device)
                if repeats.numel() != req_pool_indices.numel():
                    raise _unsupported("extend_seq_lens/req_pool_indices mismatch")
                req_ids = torch.repeat_interleave(
                    req_pool_indices, repeats, output_size=slots.numel()
                )
            else:
                req_ids = req_pool_indices
            positions = batch.positions.long().flatten().to(slots.device)
            if req_ids.numel() != slots.numel() or positions.numel() != slots.numel():
                raise _unsupported("unpadded batch required for request window")
            rows = window.row_loc(req_ids, positions)
            if not torch.is_tensor(rows):
                raise _unsupported("request_window.row_loc must return a tensor")
            swa_pages = torch.unique(rows.long() // swa_page_size)
        else:
            swa_pool = getattr(pool, "swa_kv_pool", None)
            if swa_pool is None:
                raise _unsupported("missing SWA backing pool")
            swa_page_size = _page_size(
                getattr(swa_pool, "page_size", None), "swa_kv_pool.page_size"
            )
            translated = pool.translate_loc_from_full_to_swa(slots)
            swa_pages = torch.unique(translated.long() // swa_page_size)
        try:
            return deepseek_v41_plan(pool, full_pages, swa_pages)
        except ValueError as exc:
            raise _unsupported(f"DeepSeek-V4.1 plan: {exc}") from exc

    raise _unsupported(f"unrecognized KV pool {type(pool).__name__}")


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)


def _verify_host_rows(mirror: AsyncKVHostPool, plan: dict) -> None:
    for layer, components in plan.items():
        with mirror.read(layer) as outputs:
            if set(outputs) != set(components):
                raise RuntimeError(
                    f"kv_host_mirror verification failed: layer {layer} components"
                )
            for name, (source, indices) in components.items():
                expected = torch.index_select(source, 0, indices)
                actual_bits = _bits(outputs[name])
                expected_bits = _bits(expected)
                if actual_bits.numel() != expected_bits.numel() or not torch.equal(
                    actual_bits, expected_bits
                ):
                    raise RuntimeError(
                        "kv_host_mirror verification failed: "
                        f"layer {layer} component {name} is not bitwise equal"
                    )


def _plan_bytes(plan: dict) -> int:
    total = 0
    for components in plan.values():
        for source, indices in components.values():
            row_elems = math.prod(int(dim) for dim in source.shape[1:])
            total += int(indices.numel()) * row_elems * int(source.element_size())
    return total


def _log_jsonl(probe_dir: str, record: dict) -> None:
    os.makedirs(probe_dir, exist_ok=True)
    path = os.path.join(probe_dir, f"rank{record['rank']}.jsonl")
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


_PROFILE_MS_KEYS = (
    "plan",
    "owner",
    "early",
    "publish",
    "end",
    "enqueue",
    "fused",
    "finish",
    "ready_to_copy_max",
)
_PROFILE_COUNT_KEYS = (
    "publish_count",
    "end_count",
    "early_count",
    "fused_count",
)
_PAIRED_ARMS = ("warmup", "a1", "b1", "b2", "a2")
_PROFILE_ARM = "profile"
_NS_PER_MS = 1_000_000.0


def _ms_from_ns(elapsed_ns) -> float:
    value = max(0, int(elapsed_ns))
    return value / _NS_PER_MS


def _nonnegative_ms(value) -> float:
    if not math.isfinite(value) or value < 0:
        raise RuntimeError("invalid profile timing")
    return float(value)


class _ProfileTimers:
    """Per-step ``perf_counter_ns`` accumulators for the profile arm only."""

    __slots__ = (
        "plan_ns",
        "early_ns",
        "publish_ns",
        "end_ns",
        "enqueue_ns",
        "fused_ns",
        "publish_count",
        "end_count",
        "early_count",
        "fused_count",
    )

    def __init__(self):
        self.reset()

    def reset(self):
        self.plan_ns = 0
        self.early_ns = 0
        self.publish_ns = 0
        self.end_ns = 0
        self.enqueue_ns = 0
        self.fused_ns = 0
        self.publish_count = 0
        self.end_count = 0
        self.early_count = 0
        self.fused_count = 0

    def set_plan(self, elapsed_ns):
        self.plan_ns = max(0, int(elapsed_ns))

    def add_early(self, elapsed_ns):
        self.early_ns += max(0, int(elapsed_ns))
        self.early_count += 1

    def add_publish(self, elapsed_ns):
        self.publish_ns += max(0, int(elapsed_ns))
        self.publish_count += 1

    def add_end(self, elapsed_ns):
        self.end_ns += max(0, int(elapsed_ns))
        self.end_count += 1

    def add_enqueue(self, elapsed_ns):
        self.enqueue_ns += max(0, int(elapsed_ns))

    def add_fused(self, elapsed_ns):
        self.fused_ns += max(0, int(elapsed_ns))
        self.fused_count += 1


def _timed_fused(prepared, profile):
    """Time a prebound fused launch without capturing the pool in a cycle."""

    def timed():
        start = time.perf_counter_ns()
        try:
            return prepared()
        finally:
            profile.add_fused(time.perf_counter_ns() - start)

    return timed


def _wrap_prebound_fused(prebound, profile):
    wrapped = {}
    for layer, (prepared, record_tensors) in prebound.items():
        wrapped[layer] = (_timed_fused(prepared, profile), record_tensors)
    return wrapped


def _profile_record(profile, *, setup_ms, finish_ns, ready_to_copy_max_ms) -> dict:
    plan_ms = _ms_from_ns(profile.plan_ns)
    return {
        "profile_ms": {
            "plan": plan_ms,
            "owner": max(0.0, _nonnegative_ms(setup_ms) - plan_ms),
            "early": _ms_from_ns(profile.early_ns),
            "publish": _ms_from_ns(profile.publish_ns),
            "end": _ms_from_ns(profile.end_ns),
            "enqueue": _ms_from_ns(profile.enqueue_ns),
            "fused": _ms_from_ns(profile.fused_ns),
            "finish": _ms_from_ns(finish_ns),
            "ready_to_copy_max": _nonnegative_ms(ready_to_copy_max_ms),
            "publish_count": int(profile.publish_count),
            "end_count": int(profile.end_count),
            "early_count": int(profile.early_count),
            "fused_count": int(profile.fused_count),
        }
    }


def _paired_arm(request_id, *, profile_enabled):
    arm, sep, _ = str(request_id).partition("/")
    accepted = _PAIRED_ARMS + ((_PROFILE_ARM,) if profile_enabled else ())
    if not sep or arm not in accepted:
        raise _unsupported("invalid paired replay request")
    return arm


def _paired_request_context(request_id, *, paired, profile_env):
    if not paired:
        return None, False
    profile_enabled = profile_env == "1"
    arm = _paired_arm(request_id, profile_enabled=profile_enabled)
    return arm, profile_enabled and arm == _PROFILE_ARM


class _ProfileKVHostPool(AsyncKVHostPool):
    """Benchmark-only timing subclass created solely for the profile arm."""

    def __init__(self, *args, **kwargs):
        self._profile = _ProfileTimers()
        super().__init__(*args, **kwargs)

    def _apply_plan(self, parsed, bindings=None):
        super()._apply_plan(parsed, bindings)
        self._prebound_fused_kv = _wrap_prebound_fused(
            self._prebound_fused_kv, self._profile
        )

    def begin_step(self, plan, bindings=None):
        self._profile.reset()
        return super().begin_step(plan, bindings)

    def publish(self, layer):
        start = time.perf_counter_ns()
        try:
            return super().publish(layer)
        finally:
            self._profile.add_publish(time.perf_counter_ns() - start)

    def publish_compressed_k(self, layer):
        start = time.perf_counter_ns()
        try:
            return super().publish_compressed_k(layer)
        finally:
            self._profile.add_early(time.perf_counter_ns() - start)

    def mark_layer_end(self, layer):
        start = time.perf_counter_ns()
        try:
            return super().mark_layer_end(layer)
        finally:
            self._profile.add_end(time.perf_counter_ns() - start)

    def _enqueue_copy(self, layer, components):
        start = time.perf_counter_ns()
        try:
            return super()._enqueue_copy(layer, components)
        finally:
            self._profile.add_enqueue(time.perf_counter_ns() - start)

    def set_profile_plan_ns(self, elapsed_ns):
        self._profile.set_plan(elapsed_ns)

    def profile_ready_to_copy_max_ms(self):
        with self._lock:
            return max(
                _nonnegative_ms(
                    self._start_events[layer].elapsed_time(self._copy_events[layer])
                )
                for layer in self._layers
            )

    def profile_record(self, *, setup_ms, finish_ns, ready_to_copy_max_ms):
        return _profile_record(
            self._profile,
            setup_ms=setup_ms,
            finish_ns=finish_ns,
            ready_to_copy_max_ms=ready_to_copy_max_ms,
        )


def _batch_four(widths):
    """Count-only batching is qualified for TP1 x attention DP4 replay."""
    override = os.environ.get("KV_PROBE_BATCH_FOUR")
    if override is None:
        return widths["attn_tp_size"] == 1 and widths["attn_dp_size"] == 4
    if override not in ("0", "1"):
        raise ValueError("KV_PROBE_BATCH_FOUR must be 0 or 1")
    return override == "1"


def _verify_eventual(mirror, pool, probe_dir, rank, rid):
    """Check the complete prefix once, at retirement before GPU row reuse."""
    version = mirror.submitted_version
    if not version or mirror.host_version != version:
        raise RuntimeError("host mirror did not catch up at retirement")
    slots = torch.tensor(
        mirror.source_slots(version), dtype=torch.long, device=mirror.device
    )
    positions = torch.arange(slots.numel(), device=mirror.device)
    reference = qwen4_plan(pool, slots, positions)
    for layer, components in reference.items():
        snapshot = mirror.read(layer, version)
        if set(snapshot) != set(components):
            raise RuntimeError(f"incomplete host components for layer {layer}")
        for key, (source, rows) in components.items():
            expected = source.index_select(0, rows)
            if not torch.equal(_bits(snapshot[key]), _bits(expected)):
                raise RuntimeError(f"incorrect host bytes for layer {layer} {key}")
    _log_jsonl(
        os.path.join(probe_dir, "drained"),
        dict(
            rank=rank,
            rid=rid,
            version=version,
            tokens=slots.numel(),
            layers=sorted(reference),
            verified=True,
            drain_ms=mirror.drain_ms,
            copy_batches=mirror.copy_batches,
            row_bytes={
                k: v.pool.item_bytes * v.pool.layer_num
                for k, v in mirror._pools.items()
            },
            ratio=mirror.ratio,
        ),
    )


def _canonical_indices(indices):
    """Order selected logical indices without changing membership or padding."""
    if indices.dtype not in (torch.int32, torch.int64) or indices.ndim != 2:
        raise _unsupported("expected a matrix of QSA indices")
    # All valid indices are non-negative. Sorting their unsigned bit patterns
    # puts the -1 padding last, including rows with fewer than k valid entries.
    sign = torch.iinfo(indices.dtype).min
    return (indices ^ sign).sort(dim=-1).values ^ sign


def _canonical_forward(fn, runner, *args, **kwargs):
    """Diagnostic intervention scoped to one eager forward on both arms."""
    from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer

    expected = set(runner.token_to_kv_pool.full_attention_layer_id_mapping)
    seen = set()

    def canonicalize(module, inputs, output):
        seen.add(module.layer_id)
        return _canonical_indices(output)

    handles = []
    try:
        for module in runner.model.modules():
            if isinstance(module, QSAIndexer):
                handles.append(module.register_forward_hook(canonicalize))
        result = fn(*args, **kwargs)
        if not expected or seen != expected:
            raise RuntimeError("incomplete canonical QSA hook coverage")
        return result
    finally:
        for handle in handles:
            handle.remove()


def observe_forward(fn):
    """Benchmark-only decorator for an isolated ``ModelRunner.forward``."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        probe_dir = os.environ.get("KV_PROBE_DIR")
        if not probe_dir:
            return fn(*args, **kwargs)

        runner = args[0] if args else kwargs.get("self")
        batch = args[1] if len(args) > 1 else kwargs.get("forward_batch")
        if runner is None or batch is None:
            raise _unsupported("observe_forward expects (self, forward_batch)")

        state = _state_for(runner)
        try:
            phase = _phase(batch)
            if phase is None:
                return fn(*args, **kwargs)

            parallel_info = _check_parallel(runner, batch)
            _check_no_capture(runner)

            out_cache_loc = getattr(batch, "out_cache_loc", None)
            if (
                not torch.is_tensor(out_cache_loc)
                or not out_cache_loc.is_cuda
                or out_cache_loc.numel() == 0
            ):
                raise _unsupported("out_cache_loc must be non-empty CUDA tensor")
            slots = out_cache_loc.long().flatten()
            _check_plain_unpadded(batch, phase, slots)
            eventual = os.environ.get("KV_PROBE_EVENTUAL") == "1"
            if eventual and phase == "decode" and state.extend_target is None:
                raise _unsupported("decode without an extend binding")
            target = _request_target(
                runner,
                batch,
                extend_target=(
                    state.extend_target if eventual and phase == "decode" else None
                ),
            )
            if eventual and phase == "extend":
                state.extend_target = target
            request_id, req_pool_idx, generation, pool = target
            forward_id = getattr(runner, "forward_pass_id", None)
            if isinstance(forward_id, int) and not isinstance(forward_id, bool):
                step = forward_id + 1
            else:
                state.fallback_step += 1
                step = state.fallback_step

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            control = os.environ.get("KV_PROBE_CONTROL") == "1"
            arm, profiling = None, False
            if os.environ.get("KV_PROBE_PAIRED") == "1":
                arm, profiling = _paired_request_context(
                    request_id,
                    paired=True,
                    profile_env=os.environ.get("KV_PROBE_PROFILE"),
                )
                probe_dir = os.path.join(probe_dir, arm)
                control = arm.startswith("a")

            # Include planning and completion in wall time. Readback checks and
            # JSON serialization are diagnostic work outside both intervals.
            run_forward = fn
            if os.environ.get("KV_PROBE_CANONICAL_QSA") == "1":
                run_forward = functools.partial(_canonical_forward, fn, runner)
            wall_start = time.perf_counter()
            if control:
                start.record()
                output = run_forward(*args, **kwargs)
                end.record()
                end.synchronize()
                wall_ms = (time.perf_counter() - wall_start) * 1000
                _log_jsonl(
                    probe_dir,
                    dict(
                        parallel_info,
                        rid=request_id,
                        step=step,
                        phase=phase,
                        tokens=int(slots.numel()),
                        control=True,
                        wall_ms=wall_ms,
                        forward_ms=start.elapsed_time(end),
                    ),
                )
                return output

            if eventual:
                from sglang.srt.mem_cache.eventual_kv_mirror import EventualKVHostPool

                native = runner.token_to_kv_pool

                def factory():
                    class TimedPool(EventualKVHostPool):
                        def _copy_batch(self, batch):
                            begin = time.perf_counter_ns()
                            super()._copy_batch(batch)
                            elapsed = time.perf_counter_ns() - begin
                            self.copy_batches.append(
                                (sum(s.shape[1] for _, s in batch), elapsed)
                            )

                    instance = TimedPool(
                        native,
                        capacity=int(os.environ.get("KV_PROBE_NATURAL_ROWS", "8192")),
                        coalesce_until_full=_batch_four(parallel_info["widths"]),
                        on_drain=functools.partial(
                            _verify_eventual,
                            pool=native,
                            probe_dir=probe_dir,
                            rank=parallel_info["rank"],
                            rid=request_id,
                        ),
                    )

                    instance.copy_batches = []
                    return instance

                mirror = _ensure_mirror(
                    state,
                    request_id,
                    req_pool_idx,
                    generation,
                    pool,
                    None,
                    eventual_factory=factory,
                )
                ready_before = mirror.host_version
                before = mirror.submitted_version
                start.record()
                output = run_forward(*args, **kwargs)
                end.record()
                # Measurement fence on the compute stream only, as in the control.
                # Never wait for the mirror, including on compression boundaries.
                end.synchronize()
                wall_ms = (time.perf_counter() - wall_start) * 1000
                if mirror.submitted_version != before + 1:
                    raise RuntimeError("missing or duplicate eventual submission")
                _log_jsonl(
                    probe_dir,
                    dict(
                        parallel_info,
                        rid=request_id,
                        step=step,
                        phase=phase,
                        tokens=int(slots.numel()),
                        wall_ms=wall_ms,
                        forward_ms=start.elapsed_time(end),
                        submitted=before + 1,
                        ready=mirror.host_version,
                        ready_before=ready_before,
                    ),
                )
                return output

            if profiling:
                plan_start = time.perf_counter_ns()
                plan = _build_plan(runner, batch, phase, slots)
                plan_ns = time.perf_counter_ns() - plan_start
            else:
                plan = _build_plan(runner, batch, phase, slots)
                plan_ns = 0
            mirror = _ensure_mirror(
                state,
                request_id,
                req_pool_idx,
                generation,
                pool,
                plan,
                profile=profiling,
            )

            setup_ms = (time.perf_counter() - wall_start) * 1000
            if profiling:
                mirror.set_profile_plan_ns(plan_ns)

            previous = getattr(batch, "kv_host_mirror", _MISSING)
            finish_ns = 0
            try:
                batch.kv_host_mirror = mirror
                start.record()
                output = run_forward(*args, **kwargs)
                end.record()
                if getattr(output, "can_run_graph", False):
                    raise _unsupported("CUDA graph execution")
                if profiling:
                    finish_start = time.perf_counter_ns()
                    slack = mirror.finish()
                    finish_ns = time.perf_counter_ns() - finish_start
                else:
                    slack = mirror.finish()
                end.synchronize()
                wall_ms = (time.perf_counter() - wall_start) * 1000
            finally:
                if previous is _MISSING:
                    try:
                        delattr(batch, "kv_host_mirror")
                    except AttributeError:
                        pass
                else:
                    batch.kv_host_mirror = previous

            expected_layers = list(plan.keys())
            if not expected_layers or set(slack) != set(expected_layers):
                raise RuntimeError(
                    "kv_host_mirror missing slack coverage: "
                    f"expected {sorted(expected_layers)}, got {sorted(slack)}"
                )

            has_index = _plan_has_index(plan)
            verify_phase = phase not in state.verified_phases
            verify_index = has_index and not state.index_verified
            verified = False
            if verify_phase or verify_index:
                _verify_host_rows(mirror, plan)
                state.verified_phases.add(phase)
                if has_index:
                    state.index_verified = True
                verified = True

            early_layers = _plan_early_layers(plan)
            early_timing = mirror.compressed_timing_ms
            hidden = all_layers_hidden(slack, expected_layers) and _early_hidden(
                early_timing, early_layers
            )
            record = {
                "rank": parallel_info["rank"],
                "tp_rank": parallel_info["tp_rank"],
                "dp_rank": parallel_info["dp_rank"],
                "attn_dp_rank": parallel_info["attn_dp_rank"],
                "attn_tp_rank": parallel_info["attn_tp_rank"],
                "group": parallel_info["group"],
                "widths": dict(parallel_info["widths"]),
                "rid": request_id,
                "step": step,
                "phase": phase,
                "setup_ms": setup_ms,
                "wall_ms": wall_ms,
                "forward_ms": start.elapsed_time(end),
                "slack_ms": {
                    str(layer): float(slack[layer]) for layer in expected_layers
                },
                "compressed_timing_ms": _early_record(early_timing, early_layers),
                "hidden": bool(hidden),
                "tokens": int(slots.numel()),
                "bytes": _plan_bytes(plan),
                "verified": bool(verified),
            }
            if profiling:
                record.update(
                    mirror.profile_record(
                        setup_ms=setup_ms,
                        finish_ns=finish_ns,
                        ready_to_copy_max_ms=mirror.profile_ready_to_copy_max_ms(),
                    )
                )
            _log_jsonl(probe_dir, record)
            return output
        except BaseException as exc:
            close_exc = _close_and_detach(state)
            _RUNNERS.pop(runner, None)
            if close_exc is not None:
                try:
                    exc.add_note(f"kv_host_mirror close failed: {close_exc}")
                except AttributeError:
                    pass
            raise

    return wrapper
