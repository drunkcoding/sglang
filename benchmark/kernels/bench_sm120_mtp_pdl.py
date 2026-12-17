#!/usr/bin/env python3
"""Standalone SM120 NVFP4 MTP MoE PDL microbenchmark.

This script exercises the native non-paired ``nvfp4_moe_mtp_mma`` kernel on
SM120 (compute capability 12.0) for M=1,2,3,4 with 512 experts and top-k=22.
By default it compares ``enable_pdl=False`` (baseline) against
``enable_pdl=True`` using the same deterministic, realistic, finite inputs.
With ``--clc`` it instead compares the static baseline against the opt-in CLC
tiled scheduler, both with PDL disabled.

Each configuration is validated eagerly (finite, nonzero, bitwise-equal
outputs) and then timed through warmed CUDA graph replays. Samples are taken in
balanced ABBA/BAAB order per cycle to cancel drift and position bias, with one
CUDA event pair per sample; each times ``--replays-per-sample`` replays and reports
microseconds per invocation. Median per-invocation latency is emitted as
newline-delimited JSON, one row per (M, variant).

With ``--profile``, a separate torch.profiler CUDA device breakdown is printed
after the JSON timing rows.

Usage:
    python benchmark/kernels/bench_sm120_mtp_pdl.py [--profile] [--clc]

The script fails closed (non-zero exit status) unless the active CUDA device is
compute capability 12.0.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import torch

M_VALUES = (1, 2, 3, 4)
REQUIRED_EXPERTS = 512
DEFAULT_SEED = 20261017


def _ensure_repo_python_on_path() -> None:
    """Allow direct execution from a source checkout without installation."""
    repo_python = Path(__file__).resolve().parents[2] / "python"
    if repo_python.is_dir() and str(repo_python) not in sys.path:
        sys.path.insert(0, str(repo_python))


def _require_sm120() -> tuple[torch.device, object, int]:
    if not torch.cuda.is_available():
        raise SystemExit("SM120 required: CUDA is not available.")
    device_index = torch.cuda.current_device()
    capability = tuple(torch.cuda.get_device_capability(device_index))
    if capability != (12, 0):
        raise SystemExit(
            "SM120 required: active device has compute capability "
            f"{capability[0]}.{capability[1]}, refusing to run."
        )
    props = torch.cuda.get_device_properties(device_index)
    device = torch.device("cuda", device_index)
    return device, props, int(props.multi_processor_count)


def _build_inputs(cfg, max_m: int, device: torch.device, seed: int) -> dict:
    """Build deterministic, valid, realistic NVFP4 MTP MoE inputs."""
    n1, k1, n2, k2 = cfg.n1, cfg.k1, cfg.n2, cfg.k2
    top_k, num_experts = cfg.top_k, cfg.num_experts
    if num_experts != REQUIRED_EXPERTS:
        raise ValueError(
            f"Expected {REQUIRED_EXPERTS} experts, got config with {num_experts}."
        )
    if not (1 <= max_m <= cfg.max_tokens):
        raise ValueError(f"M={max_m} outside config max_tokens={cfg.max_tokens}.")

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # Packed NVFP4 (E2M1) weights in the non-paired layouts expected by the
    # kernel. Every byte encodes two valid finite E2M1 values.
    w1 = torch.randint(
        0,
        256,
        (num_experts, n1, k1 // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    w2 = torch.randint(
        0,
        256,
        (num_experts, n2, k2 // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )

    # Per-block UE4M3 scales in the kernel's swizzled physical layout. The flat
    # buffer is a bijection over the logical (expert, row, K/16) blocks, so
    # drawing i.i.d. positive E4M3 scales yields valid checkpoint-like scales.
    def _block_scales(shape: tuple[int, ...]) -> torch.Tensor:
        values = torch.rand(
            shape, dtype=torch.float32, device=device, generator=gen
        )
        values.mul_(0.08).add_(0.02)  # [0.02, 0.10), safely inside E4M3 normal range
        return values.to(torch.float8_e4m3fn).contiguous()

    s1 = _block_scales((num_experts, n1, k1 // 16))
    s2 = _block_scales((num_experts, n2, k2 // 16))

    # Per-expert output alphas (positive, realistic spread). Ranges keep FC1
    # ReLU^2 activation block scales comfortably representable in E4M3 and the
    # final BF16 outputs finite and nonzero.
    a1 = (
        torch.rand((num_experts,), dtype=torch.float32, device=device, generator=gen)
        .mul_(0.25)
        .add_(0.25)
    )
    a2 = (
        torch.rand((num_experts,), dtype=torch.float32, device=device, generator=gen)
        .mul_(0.5)
        .add_(0.5)
    )

    # Input global scales. Unit values keep both activation quantization paths
    # in the normal E4M3 range for these calibrated inputs.
    g1 = torch.ones((1,), dtype=torch.float32, device=device)
    g2 = torch.ones((1,), dtype=torch.float32, device=device)

    x = torch.randn(
        (max_m, k1), dtype=torch.float32, device=device, generator=gen
    ).to(torch.bfloat16)

    # Realistic top-k routing: continuous router logits -> distinct top-k
    # experts per token -> normalized positive routing weights.
    router_logits = torch.randn(
        (max_m, num_experts), dtype=torch.float32, device=device, generator=gen
    )
    top_logits, ids = torch.topk(
        router_logits, k=top_k, dim=-1, largest=True, sorted=True
    )
    routing = torch.softmax(top_logits, dim=-1).to(torch.float32).contiguous()
    ids = ids.to(torch.int32).contiguous()

    if not bool(torch.isfinite(x).all().item()):
        raise AssertionError("Input activations must be finite.")
    if not bool(torch.isfinite(a1).all().item()) or not bool(
        torch.isfinite(a2).all().item()
    ):
        raise AssertionError("Per-expert alphas must be finite.")
    if not bool(torch.isfinite(g1).all().item()) or not bool(
        torch.isfinite(g2).all().item()
    ):
        raise AssertionError("Global scales must be finite.")
    if not bool(torch.isfinite(routing).all().item()) or not bool(
        (routing > 0).all().item()
    ):
        raise AssertionError("Routing weights must be finite and positive.")

    ids_rows = ids.cpu().tolist()
    for row in ids_rows:
        if len(set(row)) != top_k:
            raise AssertionError(f"Routing ids must be distinct per token: {row}")
        if min(row) < 0 or max(row) >= num_experts:
            raise AssertionError(f"Routing id out of range: {row}")

    return {
        "w1": w1,
        "s1": s1,
        "w2": w2,
        "s2": s2,
        "a1": a1,
        "a2": a2,
        "g1": g1,
        "g2": g2,
        "x_rows": x,
        "ids_rows": ids,
        "routing_rows": routing,
    }


def _inputs_for_m(all_inputs: dict, m: int) -> tuple:
    return (
        all_inputs["x_rows"][:m].contiguous(),
        all_inputs["w1"],
        all_inputs["s1"],
        all_inputs["w2"],
        all_inputs["s2"],
        all_inputs["a1"],
        all_inputs["a2"],
        all_inputs["g1"],
        all_inputs["g2"],
        all_inputs["ids_rows"][:m].contiguous(),
        all_inputs["routing_rows"][:m].contiguous(),
    )


def _run_kernel(
    fn,
    inputs: tuple,
    cfg,
    *,
    enable_pdl: bool,
    enable_clc: bool = False,
    out=None,
):
    x, w1, s1, w2, s2, a1, a2, g1, g2, ids, routing = inputs
    return fn(
        x,
        w1,
        s1,
        w2,
        s2,
        a1,
        a2,
        g1,
        g2,
        ids,
        routing,
        out=out,
        pair_layout=False,
        enable_pdl=enable_pdl,
        enable_clc=enable_clc,
        cfg=cfg,
    )


def _check_output(label: str, out: torch.Tensor, m: int, cfg) -> None:
    expected_shape = (m, cfg.n2)
    if tuple(out.shape) != expected_shape:
        raise AssertionError(
            f"{label}: expected shape {expected_shape}, got {tuple(out.shape)}"
        )
    if out.dtype != torch.bfloat16:
        raise AssertionError(f"{label}: expected bfloat16, got {out.dtype}")
    if not bool(torch.isfinite(out).all().item()):
        raise AssertionError(f"{label}: output contains non-finite values")
    if int(torch.count_nonzero(out).item()) == 0:
        raise AssertionError(f"{label}: output is all zero")


def _validate_outputs(fn, inputs: tuple, cfg, m: int, variants: tuple) -> None:
    outputs = {}
    for label, enable_pdl, enable_clc in variants:
        outputs[label] = _run_kernel(
            fn,
            inputs,
            cfg,
            enable_pdl=enable_pdl,
            enable_clc=enable_clc,
        )
    torch.cuda.synchronize()
    for label, _, _ in variants:
        _check_output(f"m={m} {label}", outputs[label], m, cfg)
    label_a, _, _ = variants[0]
    label_b, _, _ = variants[1]
    if not torch.equal(
        outputs[label_a].view(torch.int16), outputs[label_b].view(torch.int16)
    ):
        diff = (outputs[label_a].float() - outputs[label_b].float()).abs().max().item()
        raise AssertionError(
            f"m={m}: {label_a} and {label_b} outputs differ (max_abs_diff={diff})"
        )


def _capture_graph(
    fn,
    inputs: tuple,
    cfg,
    m: int,
    device: torch.device,
    *,
    enable_pdl: bool,
    enable_clc: bool,
    warmup_calls: int,
    warmup_replays: int,
):
    out = torch.empty((m, cfg.n2), dtype=torch.bfloat16, device=device)
    capture_stream = torch.cuda.Stream(device=device)
    capture_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture_stream):
        for _ in range(warmup_calls):
            _run_kernel(
                fn,
                inputs,
                cfg,
                enable_pdl=enable_pdl,
                enable_clc=enable_clc,
                out=out,
            )
    torch.cuda.current_stream().wait_stream(capture_stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        _run_kernel(
            fn,
            inputs,
            cfg,
            enable_pdl=enable_pdl,
            enable_clc=enable_clc,
            out=out,
        )
    torch.cuda.synchronize()

    # Warm the captured graph before any timing samples.
    for _ in range(warmup_replays):
        graph.replay()
    torch.cuda.synchronize()
    return graph, out


def _measure_abba(
    graphs: dict[str, torch.cuda.CUDAGraph],
    abba_order: tuple[str, str, str, str],
    abba_cycles: int,
    replays_per_sample: int,
) -> dict[str, list[float]]:
    samples: dict[str, list[float]] = {label: [] for label in graphs}
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    # Balanced ABBA/BAAB quartets counterbalance drift and position bias.
    baab_order = (abba_order[1], abba_order[0], abba_order[0], abba_order[1])
    for _ in range(abba_cycles):
        for label in abba_order + baab_order:
            start.record()
            for _ in range(replays_per_sample):
                graphs[label].replay()
            end.record()
            end.synchronize()
            elapsed_us = start.elapsed_time(end) * 1000.0
            per_invocation_us = elapsed_us / replays_per_sample
            if not math.isfinite(per_invocation_us) or per_invocation_us <= 0.0:
                raise AssertionError(
                    f"Invalid CUDA event sample: {per_invocation_us} us/invocation"
                )
            samples[label].append(float(per_invocation_us))
    return samples


def _profile_once(
    fn,
    inputs: tuple,
    cfg,
    m: int,
    device: torch.device,
    enable_pdl: bool,
    enable_clc: bool,
) -> None:
    from torch.profiler import ProfilerActivity, profile

    out = torch.empty((m, cfg.n2), dtype=torch.bfloat16, device=device)
    # Warm the module outside the profiler so compilation/allocation does not
    # pollute the device breakdown.
    _run_kernel(
        fn,
        inputs,
        cfg,
        enable_pdl=enable_pdl,
        enable_clc=enable_clc,
        out=out,
    )
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
            _run_kernel(
                fn,
                inputs,
                cfg,
                enable_pdl=enable_pdl,
                enable_clc=enable_clc,
                out=out,
            )
        torch.cuda.synchronize()

    print(
        f"--- m={m} enable_pdl={enable_pdl} enable_clc={enable_clc} "
        "CUDA device breakdown ---",
        flush=True,
    )
    print(
        prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=20),
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--abba-cycles", type=int, default=20, help="Balanced ABBA+BAAB cycles."
    )
    parser.add_argument("--replays-per-sample", type=int, default=10)
    parser.add_argument("--warmup-calls", type=int, default=5)
    parser.add_argument("--warmup-replays", type=int, default=10)
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Also print a separate torch.profiler CUDA device breakdown.",
    )
    parser.add_argument(
        "--clc",
        action="store_true",
        help="Compare static baseline (PDL off) against CLC (PDL off).",
    )
    args = parser.parse_args()
    if args.abba_cycles < 1:
        parser.error("--abba-cycles must be >= 1")
    if args.replays_per_sample < 1:
        parser.error("--replays-per-sample must be >= 1")
    if args.warmup_calls < 1:
        parser.error("--warmup-calls must be >= 1")
    if args.warmup_replays < 1:
        parser.error("--warmup-replays must be >= 1")

    # Fail closed before importing/compiling any kernel or allocating buffers.
    device, props, sm_count = _require_sm120()

    _ensure_repo_python_on_path()
    from sglang.kernels.ops.gemm.sm120_nvfp4_moe import (
        DEFAULT_SM120_NVFP4_MOE_CONFIG,
        nvfp4_moe_mtp_mma,
    )

    cfg = DEFAULT_SM120_NVFP4_MOE_CONFIG
    if cfg.num_experts != REQUIRED_EXPERTS:
        raise SystemExit(
            f"Expected {REQUIRED_EXPERTS} experts, kernel config has {cfg.num_experts}."
        )
    if cfg.max_tokens < max(M_VALUES):
        raise SystemExit(
            f"Kernel config max_tokens={cfg.max_tokens} cannot cover M={M_VALUES}."
        )

    all_inputs = _build_inputs(cfg, max(M_VALUES), device, args.seed)
    inputs_by_m = {m: _inputs_for_m(all_inputs, m) for m in M_VALUES}

    if args.clc:
        # (label, enable_pdl, enable_clc)
        variants = (
            ("static", False, False),
            ("clc", False, True),
        )
    else:
        variants = (
            ("baseline", False, False),
            ("pdl", True, False),
        )
    label_a, _, _ = variants[0]
    label_b, _, _ = variants[1]
    abba_order = (label_a, label_b, label_b, label_a)

    # Acceptance validation on the real native kernel before timing.
    for m in M_VALUES:
        _validate_outputs(nvfp4_moe_mtp_mma, inputs_by_m[m], cfg, m, variants)
        print(
            f"[validate] m={m}: outputs finite, nonzero, and bitwise equal "
            f"for {label_a} and {label_b}",
            file=sys.stderr,
            flush=True,
        )

    for m in M_VALUES:
        inputs = inputs_by_m[m]
        graphs = {}
        outs = {}
        for label, enable_pdl, enable_clc in variants:
            graphs[label], outs[label] = _capture_graph(
                nvfp4_moe_mtp_mma,
                inputs,
                cfg,
                m,
                device,
                enable_pdl=enable_pdl,
                enable_clc=enable_clc,
                warmup_calls=args.warmup_calls,
                warmup_replays=args.warmup_replays,
            )
        torch.cuda.synchronize()
        for label, _, _ in variants:
            _check_output(f"m={m} graph {label}", outs[label], m, cfg)
        if not torch.equal(
            outs[label_a].view(torch.int16), outs[label_b].view(torch.int16)
        ):
            raise AssertionError(
                f"m={m}: captured graph outputs differ between {label_a} and {label_b}"
            )

        samples = _measure_abba(
            graphs,
            abba_order,
            args.abba_cycles,
            args.replays_per_sample,
        )

        for label, enable_pdl, enable_clc in variants:
            values = samples[label]
            median_us = float(statistics.median(values))
            row = {
                "benchmark": "bench_sm120_mtp_pdl",
                "m": m,
                "enable_pdl": bool(enable_pdl),
                "enable_clc": bool(enable_clc),
                "variant": label,
                "paired": False,
                "num_experts": cfg.num_experts,
                "top_k": cfg.top_k,
                "median_us": median_us,
                "min_us": float(min(values)),
                "max_us": float(max(values)),
                "unit": "us_per_invocation",
                "num_samples": len(values),
                "abba_cycles": args.abba_cycles,
                "abba_order": "ABBA+BAAB",
                "replays_per_sample": args.replays_per_sample,
                "samples_us": values,
                "sm_count": sm_count,
                "seed": args.seed,
                "output_finite_nonzero_equal": True,
            }
            print(json.dumps(row), flush=True)

        del graphs, outs

    if args.profile:
        print("", flush=True)
        print("=== torch.profiler CUDA device breakdown ===", flush=True)
        for m in M_VALUES:
            for label, enable_pdl, enable_clc in variants:
                _profile_once(
                    nvfp4_moe_mtp_mma,
                    inputs_by_m[m],
                    cfg,
                    m,
                    device,
                    enable_pdl,
                    enable_clc,
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
