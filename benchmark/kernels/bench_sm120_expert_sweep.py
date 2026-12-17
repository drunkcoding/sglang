#!/usr/bin/env python3
"""Standalone SM120 TP4 grouped-MoE expert-count sweep benchmark.

This script converts the ad-hoc ``full.py`` sweep into a self-contained,
reproducible benchmark. It measures a **synthetic** grouped MoE workload on 4
ranks (TP4) on SM120 (compute capability 12.0):

* Every rank holds the *same* synthetic shape: ``E = 512`` experts, ``top_k = 10``
  routed experts per token, ``hidden_size = 2560``, and a **per-rank intermediate
  partition of 256** (SwiGLU gate+up => ``w1`` is ``(512, 512, 2560)`` and
  ``w2`` is ``(512, 2560, 256)``, both bfloat16, initialized as
  ``N(0, 1) * 0.02`` from seed ``142 + LOCAL_RANK``).
* An input batch ``xx`` of ``(52429, 2560)`` bfloat16 rows is generated on
  rank 0 and broadcast to all ranks with NCCL.
* Each timed call runs the real Triton ``fused_experts`` kernel on a route with
  exact per-expert hit counts, then ``torch.distributed.all_reduce`` (NCCL) of
  the partial output across the 4 ranks.
* This is **not** an end-to-end Qwen4 benchmark: attention, embeddings,
  schedulers, real checkpoint weights, and tokenizer traffic are absent. TP4 is
  represented only by summing 4 independent per-rank intermediate partitions
  (256 each) with an all-reduce, so the measured latency is the synthetic
  per-rank Triton MoE kernel plus NCCL all-reduce, not model serving.

Route coverage (preserved from the original sweep)
---------------------------------------------------
For every expert count ``n`` in ``--stop .. --start`` (inclusive, descending;
default ``1024 .. 1``):

* ``uniform`` (only when ``n % 5 == 0``): ``m = (n * 512) // 10`` tokens whose
  10 consecutive expert ids walk the 512 experts exactly ``n`` times.
* ``balanced_a`` / ``balanced_b`` (only when ``n % 5 != 0``): balanced
  complements shifted by 0 and 256 experts respectively. When ``n % 5 != 0``
  each layout has ``rem = (n * 512) % 10`` experts at count ``n - 1`` (partial
  empties; for ``n = 1`` exactly 2 empty experts per layout and 0 elsewhere),
  and the two shifted layouts together give every expert count ``n``.
* ``skew`` (always): 10 hot experts at offset 0..9 each receive ``n`` hits,
  500 single experts at offset 10..509 receive 1 hit each, and 2 experts at
  offset 510..511 receive 0 hits (total ``10 * n + 500`` pairs, ``n + 50``
  rows). The hot block is rotated by ``hot = (n * 13) % 512``.

Timing and exclusions
---------------------
Per ``(n, kind)`` the script performs:

1. One validation call: ``fused_experts`` + ``all_reduce``; output must be
   finite, correctly shaped, nonzero, and is also used as the determinism
   reference. This call is **excluded** from timing (it only implicitly warms
   kernels/allocator; there is no separate explicit warmup loop).
2. Three timed samples. Each sample brackets exactly one
   ``fused_experts`` + ``all_reduce`` pair with CUDA events on the current
   stream, and the sample value is the maximum elapsed time across the 4 ranks
   (reduced with ``ReduceOp.MAX`` on a single float64 tensor together with the
   CUDA allocator retry counter). Reported ``samples_us`` are those 3 cross-rank
   maximum values; ``median_us`` is their median.

Excluded from the timed segment: weight/input allocation and seeding, the
input broadcast, CPU route construction and per-row/count validation,
``_prepare_fused_moe_run`` and padded-row checks, the validation forward,
the cross-rank max reduction itself, ``torch.cuda.memory_stats()`` lookup,
CUDA context/driver warmup, and JSON serialization. The timed segment
**includes** the real Triton MoE kernel, the NCCL all-reduce, and CUDA event
overhead. ``peak_allocated_bytes`` is rank 0's local
``torch.cuda.max_memory_allocated()`` (bytes) at row emission time.

Usage
-----
GPU sweep (requires 4 SM120 GPUs, launched with torchrun)::

    torchrun --nproc-per-node=4 benchmark/kernels/bench_sm120_expert_sweep.py
    torchrun --nproc-per-node=4 benchmark/kernels/bench_sm120_expert_sweep.py \
        --start 1 --stop 16

CPU-only route verification (stdlib only; does not import torch and needs no
GPU). Analytically checks all ``n_values * 512`` (n, expert) pairs in the
requested range, which is 524288 pairs for the default 1..1024 sweep::

    python3 benchmark/kernels/bench_sm120_expert_sweep.py --verify-routes

On the GPU path every constructed route's actual ``bincount`` is additionally
compared element-wise against the same analytical counts, and ``seen.all()``
coverage is asserted per expert count.

Output is newline-delimited JSON (JSONL) streamed to stdout:

* ``record: "device"``  - emitted by every rank after the SM120 check
  (rank, name, uuid, compute capability).
* ``record: "metadata"`` - one line from rank 0 before the sweep describing
  synthetic shapes, seeds, coverage rules, and timing exclusions.
* ``record: "sample"``   - one line from rank 0 per ``(n, kind)`` with route
  fields, ``counts``, 3 ``samples_us``, ``median_us``, peak memory and retries.

The script fails closed (non-zero exit status) unless CUDA is available and the
active device reports compute capability 12.0.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

BENCHMARK = "bench_sm120_expert_sweep"

TP_SIZE = 4
NUM_EXPERTS = 512
TOP_K = 10
HIDDEN_SIZE = 2560
INTERMEDIATE_SIZE_PER_PARTITION = 256
BASE_SEED = 142
INPUT_ROWS = 52429
MAX_TOKENS = 1024
DEFAULT_START = 1
DEFAULT_STOP = 1024
UNIFORM_MOD = 5
BALANCED_B_SHIFT = NUM_EXPERTS // 2
HOT_EXPERTS = 10
SINGLE_EXPERTS = 500
SKEW_HOT_MULTIPLIER = 13
WEIGHT_SCALE = 0.02
ROUTER_WEIGHT = 0.1
NUM_TIMED_SAMPLES = 3

TIMING_EXCLUSIONS = (
    "weight/input RNG setup and allocation",
    "input broadcast",
    "CPU route construction and row/count validation",
    "_prepare_fused_moe_run and padded-row check",
    "first validation fused_experts + all_reduce call",
    "cross-rank max reduction",
    "memory_stats() lookup",
    "CUDA context/driver warmup",
    "JSON serialization",
)


def _ensure_repo_python_on_path() -> None:
    """Allow direct execution from a source checkout without installation."""
    repo_python = Path(__file__).resolve().parents[2] / "python"
    if repo_python.is_dir() and str(repo_python) not in sys.path:
        sys.path.insert(0, str(repo_python))


def _emit(record: dict) -> None:
    print(json.dumps(record), flush=True)


def kinds_for(n: int) -> tuple[str, ...]:
    """Return the route kinds exercised for expert count ``n``."""
    base = ("uniform",) if n % UNIFORM_MOD == 0 else ("balanced_a", "balanced_b")
    return base + ("skew",)


def route_rows(kind: str, n: int) -> int:
    """Number of token rows (each with ``TOP_K`` expert ids) for a route kind."""
    if kind == "skew":
        # 10 * n hot pairs + 500 single pairs = 10 * (n + 50) pairs.
        return n + SINGLE_EXPERTS // TOP_K
    # uniform / balanced: floor(n * 512 / 10) rows of 10 ids.
    return (n * NUM_EXPERTS) // TOP_K


def analytical_counts(kind: str, n: int) -> list[int]:
    """Closed-form per-expert hit counts, independent of torch.

    ``uniform``/``balanced_a``: ids are ``arange(m * 10) % 512``; each expert
    gets ``q`` or ``q + 1`` hits where ``q, r = divmod(m * 10, 512)``.
    ``balanced_b`` is the same layout shifted by 256 experts.
    ``skew``: offsets 0..9 (rotated by ``hot = (n * 13) % 512``) get ``n``,
    offsets 10..509 get 1, offsets 510..511 get 0.
    """
    if kind == "skew":
        hot = (n * SKEW_HOT_MULTIPLIER) % NUM_EXPERTS
        counts = [0] * NUM_EXPERTS
        for offset in range(HOT_EXPERTS):
            counts[(offset + hot) % NUM_EXPERTS] = n
        for offset in range(HOT_EXPERTS, HOT_EXPERTS + SINGLE_EXPERTS):
            counts[(offset + hot) % NUM_EXPERTS] = 1
        return counts

    if kind not in ("uniform", "balanced_a", "balanced_b"):
        raise ValueError(f"unknown route kind: {kind!r}")
    if kind == "uniform" and n % UNIFORM_MOD != 0:
        raise ValueError(f"uniform route is only defined when n % 5 == 0, got n={n}")

    total = route_rows(kind, n) * TOP_K
    q, r = divmod(total, NUM_EXPERTS)
    shift = BALANCED_B_SHIFT if kind == "balanced_b" else 0
    counts = [0] * NUM_EXPERTS
    for i in range(NUM_EXPERTS):
        counts[(i + shift) % NUM_EXPERTS] = q + (1 if i < r else 0)
    return counts


def verify_routes_cpu(start: int = DEFAULT_START, stop: int = DEFAULT_STOP) -> dict:
    """Stdlib-only analytical check of every (n, expert) pair in [start, stop].

    For the default 1..1024 range this validates all 524288 (n, expert) pairs:
    per-kind invariants, closed-form balanced counts, complementary coverage
    across balanced_a/balanced_b, uniform-only-when-n%5==0, n=1 partial
    empties, and the 10-hot / 500-single / 2-empty skew distribution.
    """
    n_values = 0
    expert_pairs = 0
    kind_expert_pairs = 0
    kinds_checked = {"uniform": 0, "balanced_a": 0, "balanced_b": 0, "skew": 0}

    for n in range(start, stop + 1):
        kinds = kinds_for(n)
        rem = (n * NUM_EXPERTS) % TOP_K
        hot = (n * SKEW_HOT_MULTIPLIER) % NUM_EXPERTS

        # Route-kind selection invariants.
        if n % UNIFORM_MOD == 0:
            if rem != 0 or kinds != ("uniform", "skew"):
                raise AssertionError(
                    f"n={n}: expected (uniform, skew) and rem=0, got {kinds} rem={rem}"
                )
        else:
            if rem == 0 or kinds != ("balanced_a", "balanced_b", "skew"):
                raise AssertionError(
                    f"n={n}: expected (balanced_a, balanced_b, skew) and rem!=0, "
                    f"got {kinds} rem={rem}"
                )

        counts_by_kind: dict[str, list[int]] = {}
        for kind in kinds:
            counts = analytical_counts(kind, n)
            rows = route_rows(kind, n)
            if len(counts) != NUM_EXPERTS:
                raise AssertionError(f"n={n} {kind}: bad counts length {len(counts)}")
            if sum(counts) != rows * TOP_K:
                raise AssertionError(
                    f"n={n} {kind}: sum(counts)={sum(counts)} != rows*top_k={rows * TOP_K}"
                )
            if any(c < 0 or c > n for c in counts):
                raise AssertionError(f"n={n} {kind}: count out of [0, n]")

            if kind == "uniform":
                if any(c != n for c in counts):
                    raise AssertionError(f"n={n} uniform: every expert must have count n")
            elif kind in ("balanced_a", "balanced_b"):
                q, r = divmod(rows * TOP_K, NUM_EXPERTS)
                if r == 0:
                    if q != n:
                        raise AssertionError(f"n={n} {kind}: exact split q={q} != n={n}")
                elif q != n - 1 or r != NUM_EXPERTS - rem:
                    raise AssertionError(
                        f"n={n} {kind}: expected q={n - 1}, r={NUM_EXPERTS - rem}, "
                        f"got q={q}, r={r}"
                    )
                if counts.count(q) != NUM_EXPERTS - r or counts.count(q + 1) != r:
                    raise AssertionError(f"n={n} {kind}: wrong count multiplicities")
                if r > 0 and min(counts) != n - 1:
                    raise AssertionError(f"n={n} {kind}: missing partial-empty experts")
                if n == 1 and (rem != 2 or counts.count(0) != 2):
                    raise AssertionError(
                        f"n=1 {kind}: expected exactly 2 empty experts, "
                        f"got rem={rem} zeros={counts.count(0)}"
                    )
            else:  # skew
                if rows != n + SINGLE_EXPERTS // TOP_K:
                    raise AssertionError(f"n={n} skew: unexpected rows={rows}")
                if counts[hot] != n:
                    raise AssertionError(f"n={n} skew: hot expert has count != n")
                empty = NUM_EXPERTS - HOT_EXPERTS - SINGLE_EXPERTS
                if counts.count(0) != empty:
                    raise AssertionError(f"n={n} skew: expected {empty} empty experts")
                if n == 1:
                    # Hot and single counts collapse to 1 for n == 1.
                    if counts.count(1) != HOT_EXPERTS + SINGLE_EXPERTS:
                        raise AssertionError(
                            f"n=1 skew: expected {HOT_EXPERTS + SINGLE_EXPERTS} "
                            "experts with count 1"
                        )
                else:
                    if counts.count(n) != HOT_EXPERTS:
                        raise AssertionError(
                            f"n={n} skew: expected {HOT_EXPERTS} hot experts at count n"
                        )
                    if counts.count(1) != SINGLE_EXPERTS:
                        raise AssertionError(
                            f"n={n} skew: expected {SINGLE_EXPERTS} single experts"
                        )
                for offset in range(HOT_EXPERTS):
                    if counts[(hot + offset) % NUM_EXPERTS] != n:
                        raise AssertionError(
                            f"n={n} skew: hot expert offset {offset} missing count n"
                        )

            counts_by_kind[kind] = counts
            kinds_checked[kind] += 1

        # Per-(n, expert) analytical pair validation (524288 pairs by default).
        rows_a = route_rows("balanced_a", n)
        q_a, r_a = divmod(rows_a * TOP_K, NUM_EXPERTS)
        seen = [False] * NUM_EXPERTS
        skew_counts = counts_by_kind["skew"]
        for e in range(NUM_EXPERTS):
            if n % UNIFORM_MOD == 0:
                if counts_by_kind["uniform"][e] != n:
                    raise AssertionError(
                        f"n={n} expert={e}: uniform count != n"
                    )
                seen[e] = True
            else:
                # Independent closed-form check of balanced layouts.
                expected_a = q_a + (1 if e < r_a else 0)
                off_b = (e - BALANCED_B_SHIFT) % NUM_EXPERTS
                expected_b = q_a + (1 if off_b < r_a else 0)
                count_a = counts_by_kind["balanced_a"][e]
                count_b = counts_by_kind["balanced_b"][e]
                if count_a != expected_a or count_b != expected_b:
                    raise AssertionError(
                        f"n={n} expert={e}: balanced closed-form mismatch "
                        f"(a={count_a}/{expected_a}, b={count_b}/{expected_b})"
                    )
                if count_a not in (n - 1, n) or count_b not in (n - 1, n):
                    raise AssertionError(
                        f"n={n} expert={e}: balanced count outside {{n-1, n}}"
                    )
                if count_a != n and count_b != n:
                    raise AssertionError(
                        f"n={n} expert={e}: balanced complements fail to cover n"
                    )
                seen[e] = True

            # Independent closed-form check of the skew distribution.
            offset = (e - hot) % NUM_EXPERTS
            if offset < HOT_EXPERTS:
                expected_skew = n
            elif offset < HOT_EXPERTS + SINGLE_EXPERTS:
                expected_skew = 1
            else:
                expected_skew = 0
            if skew_counts[e] != expected_skew:
                raise AssertionError(
                    f"n={n} expert={e}: skew count {skew_counts[e]} != {expected_skew}"
                )

            expert_pairs += 1
            kind_expert_pairs += len(kinds)

        if not all(seen):
            raise AssertionError(f"n={n}: coverage mask not complete")
        n_values += 1

    expected_pairs = n_values * NUM_EXPERTS
    if expert_pairs != expected_pairs:
        raise AssertionError(
            f"pair accounting mismatch: {expert_pairs} != {expected_pairs}"
        )

    return {
        "verify_routes": True,
        "ok": True,
        "benchmark": BENCHMARK,
        "n_range": [start, stop],
        "n_values": n_values,
        "num_experts": NUM_EXPERTS,
        "expert_pairs_checked": expert_pairs,
        "kind_expert_pairs_checked": kind_expert_pairs,
        "kinds_checked": kinds_checked,
        "uniform_rule": f"uniform only when n % {UNIFORM_MOD} == 0",
        "balanced_complements": {
            "balanced_a": "ids = arange(m*10) % 512",
            "balanced_b": "ids = (arange(m*10) + 256) % 512",
        },
        "skew": {
            "hot_experts": HOT_EXPERTS,
            "single_experts": SINGLE_EXPERTS,
            "empty_experts": NUM_EXPERTS - HOT_EXPERTS - SINGLE_EXPERTS,
            "hot_index": "(n * 13) % 512",
        },
        "n1_partial_empties_per_balanced_layout": 2,
        "torch_imported": False,
    }


def build_cpu_route(torch, kind: str, n: int):
    """Build the CPU route for ``(kind, n)`` and validate it against analysis.

    Returns ``(ids_2d_int64, counts_int64, m)`` where ``counts`` is the actual
    ``bincount`` of the generated ids and has been checked element-wise against
    :func:`analytical_counts`.
    """
    if kind == "skew":
        hot = (n * SKEW_HOT_MULTIPLIER) % NUM_EXPERTS
        ids = torch.cat(
            [
                torch.arange(HOT_EXPERTS).repeat(n),
                HOT_EXPERTS + torch.arange(SINGLE_EXPERTS),
            ]
        )
        ids = (ids + hot) % NUM_EXPERTS
    else:
        m = route_rows(kind, n)
        shift = BALANCED_B_SHIFT if kind == "balanced_b" else 0
        ids = (torch.arange(m * TOP_K) + shift) % NUM_EXPERTS

    ids = ids.view(-1, TOP_K)
    if not bool((ids.sort(1).values.diff(dim=1) > 0).all()):
        raise AssertionError(f"n={n} {kind}: route rows contain duplicate experts")

    m = int(ids.shape[0])
    expected_rows = route_rows(kind, n)
    if m != expected_rows or ids.shape[1] != TOP_K:
        raise AssertionError(
            f"n={n} {kind}: route shape {tuple(ids.shape)} != ({expected_rows}, {TOP_K})"
        )
    if kind == "skew":
        expected_total = HOT_EXPERTS * n + SINGLE_EXPERTS
    else:
        expected_total = expected_rows * TOP_K
    if m * TOP_K != expected_total:
        raise AssertionError(
            f"n={n} {kind}: route pairs {m * TOP_K} != {expected_total}"
        )

    counts = ids.flatten().bincount(minlength=NUM_EXPERTS)
    expected_counts = analytical_counts(kind, n)
    if counts.tolist() != expected_counts:
        raise AssertionError(
            f"n={n} {kind}: actual bincount differs from analytical counts"
        )
    return ids, counts, m


def _metadata_record(args, props, rank: int, torch) -> dict:
    max_rows = (MAX_TOKENS * NUM_EXPERTS) // TOP_K
    return {
        "record": "metadata",
        "benchmark": BENCHMARK,
        "synthetic": True,
        "description": (
            "Synthetic TP4 grouped-MoE expert-count sweep: per-rank Triton "
            "fused_experts on exact-count routes plus NCCL all_reduce; not an "
            "end-to-end Qwen4/model-serving benchmark."
        ),
        "not_end_to_end": (
            "No attention, embeddings, scheduler, tokenizer, or real checkpoint "
            "weights. TP4 is modeled only as 4 independent per-rank intermediate "
            "partitions (256 each) summed by NCCL all_reduce."
        ),
        "tp_size": TP_SIZE,
        "num_experts": NUM_EXPERTS,
        "num_local_experts": NUM_EXPERTS,
        "top_k": TOP_K,
        "hidden_size": HIDDEN_SIZE,
        "intermediate_size_per_partition": INTERMEDIATE_SIZE_PER_PARTITION,
        "weight_shapes": {
            "w1": [NUM_EXPERTS, 2 * INTERMEDIATE_SIZE_PER_PARTITION, HIDDEN_SIZE],
            "w2": [NUM_EXPERTS, HIDDEN_SIZE, INTERMEDIATE_SIZE_PER_PARTITION],
        },
        "dtype": "bfloat16",
        "weight_scale": WEIGHT_SCALE,
        "router_weight": ROUTER_WEIGHT,
        "input_rows": INPUT_ROWS,
        "max_rows_per_call": max_rows,
        "base_seed": BASE_SEED,
        "seed_per_rank": "base_seed + LOCAL_RANK",
        "start": args.start,
        "stop": args.stop,
        "direction": "descending_inclusive",
        "uniform_rule": f"uniform only when n % {UNIFORM_MOD} == 0; else balanced_a + balanced_b",
        "balanced_complements": {
            "balanced_a_shift": 0,
            "balanced_b_shift": BALANCED_B_SHIFT,
        },
        "skew": {
            "hot_experts": HOT_EXPERTS,
            "single_experts": SINGLE_EXPERTS,
            "empty_experts": NUM_EXPERTS - HOT_EXPERTS - SINGLE_EXPERTS,
            "hot_index": "(n * 13) % 512",
        },
        "timing": {
            "samples_per_expert_count": NUM_TIMED_SAMPLES,
            "sample_reduction": "max elapsed time over the 4 ranks per sample",
            "median_of": f"{NUM_TIMED_SAMPLES} cross-rank max samples",
            "timed_segment": "one fused_experts (Triton) + NCCL all_reduce, bracketed by CUDA events",
            "units": "microseconds",
            "excluded": list(TIMING_EXCLUSIONS),
            "peak_allocated_bytes_scope": "rank 0 local torch.cuda.max_memory_allocated()",
        },
        "device": {
            "rank": rank,
            "name": props.name,
            "uuid": str(getattr(props, "uuid", "")),
            "compute_capability": f"{props.major}.{props.minor}",
        },
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def run_gpu_sweep(args) -> int:
    _ensure_repo_python_on_path()
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)

    if "LOCAL_RANK" not in os.environ:
        raise SystemExit(
            "LOCAL_RANK is not set; launch with "
            "torchrun --nproc-per-node=4 benchmark/kernels/bench_sm120_expert_sweep.py"
        )
    rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ.get("WORLD_SIZE", "0"))
    if world_size != TP_SIZE:
        raise SystemExit(
            f"TP4 benchmark requires torchrun with world_size={TP_SIZE}, got {world_size}"
        )
    if rank < 0 or rank >= world_size:
        raise SystemExit(f"LOCAL_RANK={rank} outside [0, {world_size})")

    if not torch.cuda.is_available():
        raise SystemExit("SM120 required: CUDA is not available.")
    torch.cuda.set_device(rank)
    props = torch.cuda.get_device_properties(rank)
    if (props.major, props.minor) != (12, 0):
        raise SystemExit(
            "SM120 required: active device has compute capability "
            f"{props.major}.{props.minor}, refusing to run."
        )

    _emit(
        {
            "record": "device",
            "benchmark": BENCHMARK,
            "rank": rank,
            "local_rank": rank,
            "uuid": str(getattr(props, "uuid", "")),
            "name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
        }
    )

    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
        _prepare_fused_moe_run,
        fused_experts,
    )
    from sglang.srt.runtime_context import get_context, get_parallel
    from sglang.srt.server_args import ServerArgs

    get_context().set_server_args(
        ServerArgs(model_path="dummy", device="cuda", tp_size=TP_SIZE)
    )
    dist.init_process_group(
        backend="nccl",
        init_method="env://",
        rank=rank,
        world_size=world_size,
    )
    get_parallel().override_permanently(tp_group=dist.group.WORLD)

    torch.manual_seed(BASE_SEED + rank)

    def rand(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda") * WEIGHT_SCALE

    w1 = rand(NUM_EXPERTS, 2 * INTERMEDIATE_SIZE_PER_PARTITION, HIDDEN_SIZE)
    w2 = rand(NUM_EXPERTS, HIDDEN_SIZE, INTERMEDIATE_SIZE_PER_PARTITION)
    cfg = MoeRunnerConfig(
        num_experts=NUM_EXPERTS,
        num_local_experts=NUM_EXPERTS,
        hidden_size=HIDDEN_SIZE,
        intermediate_size_per_partition=INTERMEDIATE_SIZE_PER_PARTITION,
        top_k=TOP_K,
        inplace=False,
    )

    max_rows = (MAX_TOKENS * NUM_EXPERTS) // TOP_K
    if INPUT_ROWS < max_rows:
        raise AssertionError(f"input pool {INPUT_ROWS} < max rows {max_rows}")
    xx = rand(INPUT_ROWS, HIDDEN_SIZE)
    dist.broadcast(xx, 0)

    if rank == 0:
        _emit(_metadata_record(args, props, rank, torch))

    for n in range(args.stop, args.start - 1, -1):
        seen = torch.zeros(NUM_EXPERTS, dtype=torch.bool)
        for kind in kinds_for(n):
            ids, counts, m = build_cpu_route(torch, kind, n)
            if kind == "skew":
                hot = (n * SKEW_HOT_MULTIPLIER) % NUM_EXPERTS
                assert int(counts[hot]) == n
            else:
                seen |= counts.eq(n)

            ids = ids.int().cuda()
            x = xx[:m]
            weights = torch.full((m, TOP_K), ROUTER_WEIGHT, device="cuda")
            top = (weights, ids, None)

            prep = _prepare_fused_moe_run(
                x,
                w1,
                w2,
                ids,
                use_fp8_w8a8=False,
                use_int8_w8a8=False,
                use_int8_w8a16=False,
                use_int4_w4a16=False,
                per_channel_quant=False,
                block_shape=None,
            )
            bm = prep[0]["BLOCK_SIZE_M"]
            padded = int(prep[-1].item())
            expected_padded = int(((counts + bm - 1) // bm * bm).sum())
            assert padded == expected_padded

            # Validation call (excluded from timing; determinism reference).
            z = fused_experts(x, w1, w2, top, cfg)
            dist.all_reduce(z)
            assert z.shape == x.shape
            assert bool(z.isfinite().all()) and bool(z.abs().max() > 0)

            events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            events[0].record()
            for event in events[1:]:
                y = fused_experts(x, w1, w2, top, cfg)
                dist.all_reduce(y)
                event.record()
            events[-1].synchronize()
            times = [
                begin.elapsed_time(end) * 1000.0
                for begin, end in zip(events, events[1:])
            ]
            assert torch.equal(z, y) and min(times) > 0

            snapshot = torch.tensor(
                times + [torch.cuda.memory_stats()["num_alloc_retries"]],
                device="cuda",
                dtype=torch.float64,
            )
            dist.all_reduce(snapshot, op=dist.ReduceOp.MAX)
            max_rank_times = snapshot[:NUM_TIMED_SAMPLES].tolist()

            if rank == 0:
                _emit(
                    {
                        "record": "sample",
                        "benchmark": BENCHMARK,
                        "n": n,
                        "kind": kind,
                        "m": m,
                        "block_size_m": bm,
                        "padded_rows": padded,
                        "counts": counts.tolist(),
                        "samples_us": max_rank_times,
                        "median_us": statistics.median(max_rank_times),
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "alloc_retries": int(snapshot[NUM_TIMED_SAMPLES].item()),
                        "sample_reduction": "max_over_ranks",
                    }
                )

        assert bool(seen.all()), f"n={n}: coverage mask not complete"

    dist.destroy_process_group()
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Standalone SM120 TP4 synthetic grouped-MoE expert-count sweep "
            "(Triton fused_experts + NCCL all_reduce)."
        )
    )
    parser.add_argument(
        "--start",
        type=int,
        default=DEFAULT_START,
        help=f"first expert count to include, inclusive (default {DEFAULT_START})",
    )
    parser.add_argument(
        "--stop",
        type=int,
        default=DEFAULT_STOP,
        help=(
            f"last expert count to include, inclusive; counts run descending "
            f"from --stop to --start (default {DEFAULT_STOP})"
        ),
    )
    parser.add_argument(
        "--verify-routes",
        action="store_true",
        help=(
            "stdlib-only CPU verification of every analytical route count for "
            "the [--start, --stop] range; imports no torch and needs no GPU"
        ),
    )
    args = parser.parse_args(argv)
    if not (1 <= args.start <= args.stop <= MAX_TOKENS):
        parser.error(
            f"expected 1 <= --start <= --stop <= {MAX_TOKENS}, "
            f"got --start={args.start} --stop={args.stop}"
        )
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.verify_routes:
        summary = verify_routes_cpu(args.start, args.stop)
        _emit(summary)
        return 0
    return run_gpu_sweep(args)


if __name__ == "__main__":
    raise SystemExit(main())
