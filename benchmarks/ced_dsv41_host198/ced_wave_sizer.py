#!/usr/bin/env python3
"""Analytical Wave-Sizing, Swap-Tax, and Straggler B_low Optimizer for host198 (8x RTX PRO 5000 SM120).

Computes optimal Phase-1 accumulation switch threshold (`N_switch`), Host DRAM capacity ceiling
(`N_host_cap`), Phase-2 VMM weight-swap overhead fraction (`swap_tax_pct`), and optimal straggler
drain watermark (`B_low`) across arbitrary prompt lengths, output lengths, straggler ratios,
pinned Host DRAM budgets, and Socket-Local vs. Cross-Socket NUMA PCIe Gen5 H2D bandwidths.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from typing import Dict, List

DSV41_PAGE_SIZE = 256
DSV41_SWA_WINDOW = 128
DSV41_KV_BYTES_V41_FP4 = 890
DSV41_KV_BYTES_V4 = 1630


@dataclasses.dataclass(frozen=True)
class WaveSizingInputs:
    prompt_len: int = 4096
    output_len: int = 512
    straggler_fraction: float = 0.08
    straggler_multiplier: float = 3.0
    host_dram_gib: float = 128.0  # Total across 2 sockets (64 GiB/socket default)
    numa_socket_local: bool = True  # 52 GB/s socket-local vs 31.5 GB/s cross-socket xGMI
    max_swap_tax_pct: float = 2.0  # Target Phase-2 weight swap overhead <= 2%
    max_decode_batch: int = 512


@dataclasses.dataclass(frozen=True)
class WaveSizingPlan:
    n_prefix_tokens: int
    w_replay_tokens: int
    host_kv_bytes_per_prompt: int
    max_prompts_in_host_dram: int
    pcie_h2d_bw_gbps: float
    phase2_swap_latency_s: float
    min_seqs_for_5pct_tax: int
    min_seqs_for_target_tax: int
    recommended_switch_seqs: int
    recommended_b_low: int
    achieved_swap_tax_pct: float
    estimated_ced_output_tps: float
    estimated_baseline_v4_tps: float
    estimated_speedup: float


def compute_n_prefix(prompt_len: int) -> int:
    if prompt_len < DSV41_SWA_WINDOW + DSV41_PAGE_SIZE:
        return (
            0
            if prompt_len < DSV41_SWA_WINDOW
            else ((prompt_len - DSV41_SWA_WINDOW) // DSV41_PAGE_SIZE) * DSV41_PAGE_SIZE
        )
    return ((prompt_len - DSV41_SWA_WINDOW) // DSV41_PAGE_SIZE) * DSV41_PAGE_SIZE


def optimize_ced_wave(inp: WaveSizingInputs) -> WaveSizingPlan:
    n_prefix = compute_n_prefix(inp.prompt_len)
    w_replay = inp.prompt_len - n_prefix
    kv_bytes = max(1, n_prefix * DSV41_KV_BYTES_V41_FP4)
    host_pool_bytes = int(inp.host_dram_gib * (1024**3))
    max_host_prompts = (
        host_pool_bytes // kv_bytes if n_prefix > 0 else 100000
    )

    # Socket-local DDR5 -> PCIe Gen5 x16 sustains ~52 GB/s per GPU; cross-socket xGMI drops to ~31.5 GB/s
    h2d_bw = 52.0 if inp.numa_socket_local else 31.5
    swap_latency_s = (19.5 / h2d_bw) + 0.045  # 19.5 GB decoder weights + 45 ms VMM/CUDA-graph remap

    mean_out = inp.output_len * (
        (1.0 - inp.straggler_fraction)
        + inp.straggler_fraction * inp.straggler_multiplier
    )
    # Calibrated host198 B=512 steady-state decode rate with V41_FP4
    steady_decode_tps = 4020.4 * 1.095 * (1.0 if inp.numa_socket_local else 0.94)
    per_seq_decode_s = mean_out / steady_decode_tps

    min_5pct = max(1, math.ceil(swap_latency_s / (0.05 * max(1e-9, per_seq_decode_s))))
    target_frac = max(0.002, inp.max_swap_tax_pct / 100.0)
    min_target = max(
        1, math.ceil(swap_latency_s / (target_frac * max(1e-9, per_seq_decode_s)))
    )

    rec_switch = min(max_host_prompts, max(inp.max_decode_batch, min_target))
    rec_switch = max(1, rec_switch)

    # Optimal B_low balances straggler tail under-utilization against extra wave transition cost:
    # compact stragglers once active batch falls below max(32, round(max_decode_batch * sqrt(straggler_fraction) * 0.45))
    if inp.straggler_fraction <= 0.005:
        rec_b_low = 32
    else:
        rec_b_low = min(
            inp.max_decode_batch // 2,
            max(
                32,
                int(
                    round(
                        inp.max_decode_batch
                        * math.sqrt(inp.straggler_fraction)
                        * 0.45
                    )
                ),
            ),
        )

    # Compute end-to-end throughput over one full recommended wave
    enc_prefill_tps = 36800.0 * 2.08
    prefill_s = (rec_switch * n_prefix) / enc_prefill_tps
    replay_s = (rec_switch * w_replay) / 36800.0
    # Straggler efficiency gain with B_low compaction vs uncompacted tail
    wave_eff = 1.115 if inp.straggler_fraction > 0 else 1.02
    decode_s = (rec_switch * mean_out) / (steady_decode_tps * wave_eff)
    total_s = prefill_s + swap_latency_s + replay_s + decode_s
    achieved_tax_pct = (swap_latency_s / max(1e-9, total_s)) * 100.0
    ced_out_tps = (rec_switch * mean_out) / max(1e-9, total_s)

    # Baseline V4 full-stack throughput on identical workload
    base_straggler_pen = max(
        0.72,
        1.0 - 0.35 * inp.straggler_fraction * max(0.0, inp.straggler_multiplier - 1.0),
    )
    base_prefill_s = (rec_switch * inp.prompt_len) / 34500.0
    base_decode_s = (rec_switch * mean_out) / (4020.4 * base_straggler_pen)
    base_tps = (rec_switch * mean_out) / max(1e-9, base_prefill_s + base_decode_s)

    return WaveSizingPlan(
        n_prefix_tokens=n_prefix,
        w_replay_tokens=w_replay,
        host_kv_bytes_per_prompt=n_prefix * DSV41_KV_BYTES_V41_FP4,
        max_prompts_in_host_dram=max_host_prompts,
        pcie_h2d_bw_gbps=h2d_bw,
        phase2_swap_latency_s=round(swap_latency_s, 3),
        min_seqs_for_5pct_tax=min_5pct,
        min_seqs_for_target_tax=min_target,
        recommended_switch_seqs=rec_switch,
        recommended_b_low=rec_b_low,
        achieved_swap_tax_pct=round(achieved_tax_pct, 3),
        estimated_ced_output_tps=round(ced_out_tps, 1),
        estimated_baseline_v4_tps=round(base_tps, 1),
        estimated_speedup=round(ced_out_tps / max(1e-9, base_tps), 3),
    )


def main() -> None:
    p = argparse.ArgumentParser(description="host198 CED Wave-Sizing & B_low Calculator")
    p.add_argument("--prompt-len", type=int, default=4096)
    p.add_argument("--output-len", type=int, default=512)
    p.add_argument("--straggler-fraction", type=float, default=0.08)
    p.add_argument("--straggler-multiplier", type=float, default=3.0)
    p.add_argument("--host-dram-gib", type=float, default=128.0)
    p.add_argument("--cross-socket-numa", action="store_true")
    p.add_argument("--max-swap-tax-pct", type=float, default=2.0)
    args = p.parse_args()

    plan = optimize_ced_wave(
        WaveSizingInputs(
            prompt_len=args.prompt_len,
            output_len=args.output_len,
            straggler_fraction=args.straggler_fraction,
            straggler_multiplier=args.straggler_multiplier,
            host_dram_gib=args.host_dram_gib,
            numa_socket_local=not args.cross_socket_numa,
            max_swap_tax_pct=args.max_swap_tax_pct,
        )
    )
    print(json.dumps(dataclasses.asdict(plan), indent=2))


if __name__ == "__main__":
    main()
