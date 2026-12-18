"""ABBA+BAAB CUDA Graph microbenchmark for SM120 BF16 MoE (B256xW4 verify shape).

Compares default Triton BF16 config (64x64x32, 4 warps / 128 threads, 16 KiB SMEM)
against SM120-tuned profiles (``wide_256t``, ``deep_stage4``, ``m128_wide``) on
synthetic routing without requiring NCU performance counter permissions.

Usage (on SM120 GPU):
  python3 benchmark/kernels/bench_sm120_bf16_moe_b256w4.py \
      --num-tokens 952 --num-experts 512 --topk 8 --hidden-size 2048 --inter-size 512
"""

from __future__ import annotations

import argparse
import statistics
import time
from typing import Dict, List, Tuple


def _run_graph_replay(fn, warmup: int, iters: int) -> List[float]:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()

    times_ms: List[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        g.replay()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))
    return times_ms


def _make_synthetic_inputs(
    num_tokens: int,
    num_experts: int,
    topk: int,
    hidden_size: int,
    inter_size: int,
    seed: int,
):
    import torch

    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda", generator=gen)
    w1 = torch.randn((num_experts, 2 * inter_size, hidden_size), dtype=torch.bfloat16, device="cuda", generator=gen) * 0.02
    w2 = torch.randn((num_experts, hidden_size, inter_size), dtype=torch.bfloat16, device="cuda", generator=gen) * 0.02
    logits = torch.randn((num_tokens, num_experts), dtype=torch.float32, device="cuda", generator=gen)
    topk_weights, topk_ids = torch.topk(torch.softmax(logits, dim=-1), k=topk, dim=-1)
    topk_weights = (topk_weights / topk_weights.sum(dim=-1, keepdim=True)).to(torch.float32)
    return x, w1, w2, topk_weights, topk_ids.to(torch.int32)


def main() -> None:
    import torch

    from sglang.srt.layers.moe.fused_moe_triton.fused_moe import fused_experts_impl
    from sglang.srt.layers.moe.moe_runner.triton_utils import (
        fused_moe_triton_config as cfg_mod,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--num-tokens", type=int, default=952, help="B238xW4=952 or B256xW4=1024")
    parser.add_argument("--num-experts", type=int, default=512)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--inter-size", type=int, default=512, help="Per-TP-rank intermediate size")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=["off", "wide_256t", "deep_stage4", "m128_wide"],
    )
    args = parser.parse_args()

    x, w1, w2, topk_weights, topk_ids = _make_synthetic_inputs(
        args.num_tokens,
        args.num_experts,
        args.topk,
        args.hidden_size,
        args.inter_size,
        args.seed,
    )

    # ABBA + BAAB ordering against baseline ("off")
    results: Dict[str, List[float]] = {p: [] for p in args.profiles}
    ref_out = None

    def _run_profile(profile: str) -> Tuple[float, torch.Tensor]:
        from sglang.srt.environ import envs

        envs.SGLANG_SM120_BF16_MOE_TRITON_PROFILE.set(profile)
        out_holder = [None]

        def _step():
            out_holder[0] = fused_experts_impl(
                x,
                w1,
                w2,
                topk_weights,
                topk_ids,
                inplace=False,
            )

        ms = _run_graph_replay(_step, args.warmup, args.iters)
        return statistics.median(ms), out_holder[0].clone()

    base_profile = args.profiles[0]
    for cand in args.profiles[1:]:
        order = [base_profile, cand, cand, base_profile, cand, base_profile, base_profile, cand]
        for p in order:
            med_ms, out = _run_profile(p)
            results[p].append(med_ms)
            if ref_out is None:
                ref_out = out
            else:
                max_diff = (out - ref_out).abs().max().item()
                if max_diff > 1e-1:
                    raise RuntimeError(f"Profile {p} diverged from baseline: max_diff={max_diff}")

    base_med = statistics.median(results[base_profile])
    print(f"SM120 BF16 MoE Benchmark (M={args.num_tokens}, E={args.num_experts}, K={args.hidden_size}, N={args.inter_size}, topk={args.topk})")
    print(f"{'Profile':<16} {'Median (ms)':>12} {'Delta vs base':>15}")
    for p in args.profiles:
        med = statistics.median(results[p])
        delta_pct = (med - base_med) / base_med * 100.0
        print(f"{p:<16} {med:>12.4f} {delta_pct:>+14.2f}%")


if __name__ == "__main__":
    main()
