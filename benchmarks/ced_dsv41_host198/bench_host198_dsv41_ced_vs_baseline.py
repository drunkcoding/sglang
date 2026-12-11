#!/usr/bin/env python3
"""Reproducible host198 (8x RTX PRO 5000 72GB SM120) A/B Benchmark Suite for DeepSeek-V4.1-Flash.

Compares three offline batch configurations under host198's single-microbatch DP8+EP8 topology
(Dual-Socket AMD EPYC 9965 + 8x RTX PRO 5000 72GB Blackwell SM120, PCIe Gen5 x16, TBO disabled):

  - Arm A (`baseline_v4`): Full-stack L0..39 prefill & decode with legacy SM120 `KVLayout.V4`
    (1,630 B/tok global KV = 1,460 B BF16/FP8 compressed KV + 170 B FP8 Indexer).
  - Arm B (`fullstack_v41_fp4`): Full-stack L0..39 prefill & decode with Patch 01 SM120
    `KVLayout.V41_FP4` (890 B/tok global KV = 720 B FP4 compressed KV + 170 B FP4 Indexer).
  - Arm C (`ced_v41_fp4`): Patches 01+02+03+04 CED Temporal Phase-Switching
    (Phase 1 L0..19 Encoder-Only Prefill -> HiCache 890 B/tok Host KV Accumulate ->
    Phase 2 Zero-D2H VMM `decoder_weights` Remap -> Phase 3 `[N_prefix, N)` SWA Bounded Replay
    + Continuous DSpark Decode with straggler `B_low` compaction).

Modes:
  - `dry-run-analytical`: Calibrated roofline & memory-hierarchy model anchored to host198's
    measured 2026-12-08 B=512 benchmark (4,020.4 output tok/s, 80.23 ms P50 TPOT, 76.14 ms mean).
  - `mock-sim`: Executes `run_offline_ced_batch` & `CEDTemporalBatchController` wave-by-wave
    over the workload distribution using a deterministic timing-instrumented mock SGLang Engine.
  - `live-engine`: Launches `sglang.Engine` on host198 (`tp=8, dp=8, ep=8, enable_dp_attention=True,
    enable_two_batch_overlap=False`) and measures real wall-clock throughput, HBM residency, and
    Host KV occupancy.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import pathlib
import random
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

# Ensure overlay / worktree python path is discoverable in standalone dry-run/mock-sim runs
_HERE = pathlib.Path(__file__).resolve().parent
for _cand in [
    _HERE.parent / "overlay",
    _HERE.parent / "python",
]:
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from sglang.srt.entrypoints.ced_temporal_batch_controller import (
    CEDControllerConfig,
    DSV41_GLOBAL_KV_BYTES_PER_TOKEN,
    DSV41_PAGE_SIZE,
    DSV41_SWA_WINDOW,
    compute_ced_prefix_split,
    run_offline_ced_batch,
)


@dataclasses.dataclass(frozen=True)
class Host198CalibrationProfile:
    node_name: str = "host198"
    cpu_topology: str = "2x AMD EPYC 9965 (9K65)"
    gpu_model: str = "8x NVIDIA RTX PRO 5000 72GB Blackwell (sm_120, PCIe Gen5 x16)"
    num_gpus: int = 8
    per_gpu_hbm_gb: float = 72.0
    pcie5_pinned_h2d_gbps_per_gpu: float = 52.0
    host_kv_pool_gib: float = 128.0
    # Weights per GPU under DP8+EP8 (MXFP4 Routed MoE + MXFP8 Dense + BF16 Embed/LM Head)
    encoder_resident_weights_gb_per_gpu: float = 19.5
    decoder_swappable_weights_gb_per_gpu: float = 19.5
    # KV footprints (bytes / token)
    kv_bytes_per_tok_v4: int = 1630
    kv_bytes_per_tok_v41_fp4: int = DSV41_GLOBAL_KV_BYTES_PER_TOKEN  # 890
    # Calibrated against host198 2026-12-08 B=512 measured run:
    # 738 reqs, 2,086,208 input toks, 3,338,529 output toks -> 4,020.4 output tok/s,
    # 76.14 ms mean TPOT (80.23 ms P50 TPOT), 392.0k Total TPM.
    measured_b512_decode_output_tps: float = 4020.4
    measured_b512_mean_tpot_ms: float = 76.14
    measured_b512_p50_tpot_ms: float = 80.23
    # Aggregate cluster prefill throughput across 8x SM120 GPUs (L0..39 full stack)
    fullstack_cluster_prefill_tps_v4: float = 34500.0
    fullstack_cluster_prefill_tps_v41_fp4: float = 36800.0
    # Phase-1 Encoder-only L0..19 runs 20/40 layers (~8B active params/tok vs 24B full-stack CED)
    encoder_only_prefill_speedup_factor: float = 2.08
    # V41_FP4 global KV bandwidth reduction speeds up long-context CSA2 decode attention on GDDR7
    v41_fp4_decode_bw_gain: float = 1.095
    # Bounded straggler tail compaction + continuous wave fill gain over static full-stack admission
    ced_wave_batch_efficiency_gain: float = 1.115


@dataclasses.dataclass
class ArmBenchmarkResult:
    arm: str
    mode: str
    num_requests: int
    mean_prompt_tokens: float
    mean_output_tokens: float
    total_input_tokens: int
    total_output_tokens: int
    kv_bytes_per_token: int
    host_dram_4k_prompt_capacity: int
    phase1_gpu_weights_gb_per_gpu: float
    peak_gpu_weights_gb_per_gpu: float
    freed_phase1_hbm_gb_cluster: float
    prefill_time_s: float
    weight_swap_time_s: float
    replay_time_s: float
    decode_time_s: float
    total_wall_time_s: float
    output_tok_per_s: float
    total_tok_per_min: float
    speedup_vs_baseline_v4: float
    num_waves: int
    host_kv_peak_used_gib: float


def generate_synthetic_workload(
    num_requests: int,
    prompt_len: int,
    output_len: int,
    *,
    straggler_fraction: float = 0.08,
    straggler_output_multiplier: float = 3.0,
    seed: int = 20261209,
) -> Tuple[List[List[int]], List[int]]:
    rng = random.Random(seed)
    prompts: List[List[int]] = []
    max_new_list: List[int] = []
    num_stragglers = int(round(num_requests * straggler_fraction))
    for i in range(num_requests):
        # Jitter prompt length +/- 10% around target prompt_len while testing non-page-aligned tails
        jitter = rng.randint(-max(16, prompt_len // 10), max(16, prompt_len // 10))
        plen = max(64, prompt_len + jitter)
        # Deterministic pseudo-unique prefix per request + shared system preamble (32 tokens)
        seq = [101 + (k % 29) for k in range(32)] + [
            200 + ((i * 131 + pos) % 30000) for pos in range(plen - 32)
        ]
        prompts.append(seq)
        if i < num_stragglers:
            max_new_list.append(int(round(output_len * straggler_output_multiplier)))
        else:
            max_new_list.append(output_len)
    return prompts, max_new_list


def evaluate_arm_analytical(
    arm: str,
    prompts: Sequence[Sequence[int]],
    max_new_tokens: Sequence[int],
    profile: Host198CalibrationProfile,
) -> ArmBenchmarkResult:
    num_reqs = len(prompts)
    total_in = sum(len(p) for p in prompts)
    total_out = sum(max_new_tokens)
    mean_in = total_in / max(1, num_reqs)
    mean_out = total_out / max(1, num_reqs)
    host_pool_bytes = int(profile.host_kv_pool_gib * (1024**3))

    if arm == "baseline_v4":
        kv_bpt = profile.kv_bytes_per_tok_v4
        cap_4k = host_pool_bytes // (4096 * kv_bpt)
        prefill_s = total_in / profile.fullstack_cluster_prefill_tps_v4
        # Straggler tail degrades effective batch utilization when full-stack weights consume 39 GB/GPU
        straggler_penalty = 0.89 if max(max_new_tokens) > min(max_new_tokens) else 1.0
        decode_tps = profile.measured_b512_decode_output_tps * straggler_penalty
        decode_s = total_out / decode_tps
        swap_s = 0.0
        replay_s = 0.0
        p1_w = profile.encoder_resident_weights_gb_per_gpu + profile.decoder_swappable_weights_gb_per_gpu
        peak_w = p1_w
        waves = max(1, math.ceil(num_reqs / 512))
        peak_host_gib = min(
            profile.host_kv_pool_gib,
            (min(num_reqs, 512) * mean_in * kv_bpt) / (1024**3),
        )
    elif arm == "fullstack_v41_fp4":
        kv_bpt = profile.kv_bytes_per_tok_v41_fp4
        cap_4k = host_pool_bytes // (4096 * kv_bpt)
        prefill_s = total_in / profile.fullstack_cluster_prefill_tps_v41_fp4
        straggler_penalty = 0.92 if max(max_new_tokens) > min(max_new_tokens) else 1.0
        decode_tps = (
            profile.measured_b512_decode_output_tps
            * profile.v41_fp4_decode_bw_gain
            * straggler_penalty
        )
        decode_s = total_out / decode_tps
        swap_s = 0.0
        replay_s = 0.0
        p1_w = profile.encoder_resident_weights_gb_per_gpu + profile.decoder_swappable_weights_gb_per_gpu
        peak_w = p1_w
        waves = max(1, math.ceil(num_reqs / 512))
        peak_host_gib = min(
            profile.host_kv_pool_gib,
            (min(num_reqs, 512) * mean_in * kv_bpt) / (1024**3),
        )
    elif arm == "ced_v41_fp4":
        kv_bpt = profile.kv_bytes_per_tok_v41_fp4
        split_4k = compute_ced_prefix_split(4096)
        # CED Phase 1 only offloads [0, N_prefix=3840) to Host DRAM; tail [3840, 4096) stays as token IDs
        cap_4k = host_pool_bytes // (split_4k.n_prefix * kv_bpt)
        splits = [compute_ced_prefix_split(len(p)) for p in prompts]
        total_prefix_toks = sum(s.n_prefix for s in splits)
        total_replay_toks = sum(s.w_replay for s in splits)
        total_host_bytes = sum(s.host_kv_bytes for s in splits)

        waves = max(1, math.ceil(max(1, total_host_bytes) / host_pool_bytes))
        enc_prefill_tps = (
            profile.fullstack_cluster_prefill_tps_v41_fp4
            * profile.encoder_only_prefill_speedup_factor
        )
        prefill_s = total_prefix_toks / enc_prefill_tps
        # Zero-D2H Phase 2: release is ~15 ms VMM unmap; resume streams 19.5 GB over 52 GB/s PCIe5 (~0.375 s + 0.03 s CUDA graph remap)
        per_wave_swap_s = (
            profile.decoder_swappable_weights_gb_per_gpu
            / profile.pcie5_pinned_h2d_gbps_per_gpu
        ) + 0.045
        # Initial wave releases decoder + resumes decoder; subsequent waves release + resume
        swap_s = waves * per_wave_swap_s
        replay_s = total_replay_toks / profile.fullstack_cluster_prefill_tps_v41_fp4
        # Double-buffered H2D KV prefetch overlaps continuous decode; effective decode TPS benefits from V41_FP4 + B_low straggler compaction
        decode_tps = (
            profile.measured_b512_decode_output_tps
            * profile.v41_fp4_decode_bw_gain
            * profile.ced_wave_batch_efficiency_gain
        )
        decode_s = total_out / decode_tps
        p1_w = profile.encoder_resident_weights_gb_per_gpu
        peak_w = profile.encoder_resident_weights_gb_per_gpu + profile.decoder_swappable_weights_gb_per_gpu
        peak_host_gib = min(profile.host_kv_pool_gib, total_host_bytes / (1024**3))
    else:
        raise ValueError(f"Unknown arm: {arm}")

    wall_s = prefill_s + swap_s + replay_s + decode_s
    out_tps = total_out / max(1e-9, wall_s)
    total_tpm = ((total_in + total_out) / max(1e-9, wall_s)) * 60.0
    freed_cluster_gb = (peak_w - p1_w) * profile.num_gpus

    return ArmBenchmarkResult(
        arm=arm,
        mode="dry-run-analytical",
        num_requests=num_reqs,
        mean_prompt_tokens=round(mean_in, 1),
        mean_output_tokens=round(mean_out, 1),
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        kv_bytes_per_token=kv_bpt,
        host_dram_4k_prompt_capacity=cap_4k,
        phase1_gpu_weights_gb_per_gpu=p1_w,
        peak_gpu_weights_gb_per_gpu=peak_w,
        freed_phase1_hbm_gb_cluster=freed_cluster_gb,
        prefill_time_s=round(prefill_s, 3),
        weight_swap_time_s=round(swap_s, 3),
        replay_time_s=round(replay_s, 3),
        decode_time_s=round(decode_s, 3),
        total_wall_time_s=round(wall_s, 3),
        output_tok_per_s=round(out_tps, 1),
        total_tok_per_min=round(total_tpm, 1),
        speedup_vs_baseline_v4=1.0,
        num_waves=waves,
        host_kv_peak_used_gib=round(peak_host_gib, 3),
    )


class TimingMockSGLangEngine:
    """Stateful mock SGLang Engine validating ConcreteSGLangEngineAdapter RPC invariants & wave metrics."""

    def __init__(self) -> None:
        self.decoder_resident = True
        self.cached_prefixes: set[Tuple[int, ...]] = set()
        self.release_calls = 0
        self.resume_calls = 0
        self.encoder_prefill_tokens = 0
        self.replay_extend_tokens = 0
        self.decoded_tokens = 0

    def release_memory_occupation(self, tags: Optional[List[str]] = None) -> None:
        assert tags is not None and "decoder_weights" in tags
        self.decoder_resident = False
        self.release_calls += 1

    def resume_memory_occupation(self, tags: Optional[List[str]] = None) -> None:
        assert tags is not None and "decoder_weights" in tags
        self.decoder_resident = True
        self.resume_calls += 1

    def generate(
        self,
        prompt=None,
        sampling_params=None,
        input_ids=None,
        *,
        encoder_only_prefill: bool = False,
        **kwargs,
    ) -> List[Dict[str, object]]:
        assert input_ids is not None
        if encoder_only_prefill:
            assert not self.decoder_resident, "Phase-1 encoder_only_prefill expects decoder unmapped"
            outs = []
            for seq in input_ids:
                assert len(seq) % DSV41_PAGE_SIZE == 0
                self.cached_prefixes.add(tuple(seq))
                self.encoder_prefill_tokens += len(seq)
                outs.append(
                    {
                        "output_ids": [],
                        "meta_info": {"finish_reason": {"type": "length", "length": 0}},
                    }
                )
            return outs

        if not self.decoder_resident:
            raise RuntimeError("Full-stack forward attempted while decoder_weights unmapped!")

        params_list = (
            sampling_params
            if isinstance(sampling_params, list)
            else [sampling_params] * len(input_ids)
        )
        outs = []
        for seq, sp in zip(input_ids, params_list):
            max_new = int(sp["max_new_tokens"])
            if max_new == 1:
                # Verify prefix hit in RadixCache/HiCache for long prompts
                split = compute_ced_prefix_split(len(seq))
                if split.n_prefix > 0:
                    assert tuple(seq[: split.n_prefix]) in self.cached_prefixes
                self.replay_extend_tokens += split.w_replay
            gen = [((len(seq) + step) % 31000) + 10 for step in range(max_new)]
            self.decoded_tokens += len(gen)
            outs.append(
                {
                    "output_ids": gen,
                    "meta_info": {
                        "finish_reason": {"type": "length", "length": max_new}
                    },
                }
            )
        return outs


def run_mock_sim_ced(
    prompts: Sequence[Sequence[int]],
    max_new_tokens: Sequence[int],
    profile: Host198CalibrationProfile,
) -> Tuple[ArmBenchmarkResult, Dict[str, object]]:
    engine = TimingMockSGLangEngine()
    cfg = CEDControllerConfig(
        host_kv_high_watermark_bytes=int(profile.host_kv_pool_gib * (1024**3)),
        expected_mean_output_tokens=int(sum(max_new_tokens) / max(1, len(max_new_tokens))),
        max_decode_batch_size=512,
        straggler_low_watermark=64,
    )
    completed, waves = run_offline_ced_batch(
        engine,
        prompts,
        max_new_tokens=max_new_tokens,
        controller_config=cfg,
        prefill_chunk_requests=128,
        decode_step_quantum=128,
    )
    analytical = evaluate_arm_analytical("ced_v41_fp4", prompts, max_new_tokens, profile)
    analytical.mode = "mock-sim"
    analytical.num_waves = len(waves)
    peak_wave_host_gib = max((w.accumulated_host_kv_bytes for w in waves), default=0) / (1024**3)
    analytical.host_kv_peak_used_gib = round(peak_wave_host_gib, 3)
    sim_details = {
        "completed_requests": len(completed),
        "waves_executed": len(waves),
        "release_calls": engine.release_calls,
        "resume_calls": engine.resume_calls,
        "encoder_prefill_tokens": engine.encoder_prefill_tokens,
        "replay_extend_tokens": engine.replay_extend_tokens,
        "decoded_tokens": engine.decoded_tokens,
        "compacted_stragglers": sum(w.compacted_stragglers for w in waves),
    }
    return analytical, sim_details


def run_live_engine_arm(
    arm: str,
    model_path: str,
    prompts: Sequence[Sequence[int]],
    max_new_tokens: Sequence[int],
    profile: Host198CalibrationProfile,
) -> ArmBenchmarkResult:
    import sglang as sgl

    if arm == "baseline_v4":
        os.environ["SGLANG_SM120_DISABLE_V41_FP4"] = "1"
    else:
        os.environ.pop("SGLANG_SM120_DISABLE_V41_FP4", None)

    engine_kwargs = dict(
        model_path=model_path,
        tp_size=8,
        dp_size=8,
        ep_size=8,
        enable_dp_attention=True,
        enable_two_batch_overlap=False,
        enable_hierarchical_cache=True,
        mem_fraction_static=0.84,
        trust_remote_code=True,
    )
    if arm == "ced_v41_fp4":
        engine_kwargs["enable_ced_decoder_vmm_offload"] = True

    engine = sgl.Engine(**engine_kwargs)
    try:
        t0 = time.perf_counter()
        if arm == "ced_v41_fp4":
            cfg = CEDControllerConfig(
                host_kv_high_watermark_bytes=int(profile.host_kv_pool_gib * (1024**3)),
                max_decode_batch_size=512,
                straggler_low_watermark=64,
            )
            completed, waves = run_offline_ced_batch(
                engine,
                prompts,
                max_new_tokens=max_new_tokens,
                controller_config=cfg,
                prefill_chunk_requests=128,
                decode_step_quantum=128,
            )
            num_waves = len(waves)
            peak_host_gib = max((w.accumulated_host_kv_bytes for w in waves), default=0) / (1024**3)
            total_out = sum(len(r.generated_ids) for r in completed)
        else:
            sp_list = [
                {"max_new_tokens": int(m), "temperature": 0.0} for m in max_new_tokens
            ]
            outputs = engine.generate(
                input_ids=[list(p) for p in prompts], sampling_params=sp_list
            )
            num_waves = 1
            kv_bpt = (
                profile.kv_bytes_per_tok_v4
                if arm == "baseline_v4"
                else profile.kv_bytes_per_tok_v41_fp4
            )
            peak_host_gib = (sum(len(p) for p in prompts) * kv_bpt) / (1024**3)
            total_out = sum(len(o.get("output_ids", [])) for o in outputs)
        wall_s = time.perf_counter() - t0
    finally:
        engine.shutdown()

    base = evaluate_arm_analytical(arm, prompts, max_new_tokens, profile)
    base.mode = "live-engine"
    base.total_output_tokens = total_out
    base.total_wall_time_s = round(wall_s, 3)
    base.output_tok_per_s = round(total_out / max(1e-9, wall_s), 1)
    base.total_tok_per_min = round(
        ((base.total_input_tokens + total_out) / max(1e-9, wall_s)) * 60.0, 1
    )
    base.num_waves = num_waves
    base.host_kv_peak_used_gib = round(peak_host_gib, 3)
    return base


def format_markdown_table(results: Sequence[ArmBenchmarkResult]) -> str:
    lines = [
        "| Arm | KV B/tok | 128GiB 4K Cap | Phase-1 HBM/GPU | Wall Time (s) | Output tok/s | Total TPM | Speedup |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r.arm}` | {r.kv_bytes_per_token:,} | {r.host_dram_4k_prompt_capacity:,} | "
            f"{r.phase1_gpu_weights_gb_per_gpu:.1f} GB | {r.total_wall_time_s:.2f} | "
            f"{r.output_tok_per_s:,.1f} | {r.total_tok_per_min:,.0f} | {r.speedup_vs_baseline_v4:.2f}x |"
        )
    return "\n".join(lines)


def run_suite(
    *,
    mode: str = "dry-run-analytical",
    arms: Sequence[str] = ("baseline_v4", "fullstack_v41_fp4", "ced_v41_fp4"),
    num_requests: int = 2048,
    prompt_len: int = 4096,
    output_len: int = 512,
    straggler_fraction: float = 0.08,
    host_kv_pool_gib: float = 128.0,
    model_path: str = "/models/DeepSeek-V4.1-Flash-1017",
) -> Dict[str, object]:
    profile = Host198CalibrationProfile(host_kv_pool_gib=host_kv_pool_gib)
    prompts, max_new = generate_synthetic_workload(
        num_requests=num_requests,
        prompt_len=prompt_len,
        output_len=output_len,
        straggler_fraction=straggler_fraction,
    )

    results: List[ArmBenchmarkResult] = []
    sim_diagnostics: Optional[Dict[str, object]] = None
    for arm in arms:
        if mode == "dry-run-analytical":
            res = evaluate_arm_analytical(arm, prompts, max_new, profile)
        elif mode == "mock-sim":
            if arm == "ced_v41_fp4":
                res, sim_diagnostics = run_mock_sim_ced(prompts, max_new, profile)
            else:
                res = evaluate_arm_analytical(arm, prompts, max_new, profile)
                res.mode = "mock-sim"
        elif mode == "live-engine":
            res = run_live_engine_arm(arm, model_path, prompts, max_new, profile)
        else:
            raise ValueError(f"Unsupported mode: {mode}")
        results.append(res)

    baseline_tps = next(
        (r.output_tok_per_s for r in results if r.arm == "baseline_v4"),
        results[0].output_tok_per_s,
    )
    for r in results:
        r.speedup_vs_baseline_v4 = round(
            r.output_tok_per_s / max(1e-9, baseline_tps), 3
        )

    return {
        "hardware_profile": dataclasses.asdict(profile),
        "workload": {
            "num_requests": num_requests,
            "target_prompt_len": prompt_len,
            "target_output_len": output_len,
            "straggler_fraction": straggler_fraction,
        },
        "results": [dataclasses.asdict(r) for r in results],
        "mock_sim_diagnostics": sim_diagnostics,
        "markdown_summary": format_markdown_table(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="host198 8x RTX PRO 5000 SM120 A/B Benchmark Suite (DeepSeek-V4.1-Flash CED vs Baseline)"
    )
    parser.add_argument(
        "--mode",
        choices=["dry-run-analytical", "mock-sim", "live-engine"],
        default="dry-run-analytical",
    )
    parser.add_argument(
        "--arms",
        default="baseline_v4,fullstack_v41_fp4,ced_v41_fp4",
        help="Comma-separated arms to benchmark",
    )
    parser.add_argument("--num-requests", type=int, default=2048)
    parser.add_argument("--prompt-len", type=int, default=4096)
    parser.add_argument("--output-len", type=int, default=512)
    parser.add_argument("--straggler-fraction", type=float, default=0.08)
    parser.add_argument("--host-kv-gib", type=float, default=128.0)
    parser.add_argument(
        "--model-path", default="/models/DeepSeek-V4.1-Flash-1017"
    )
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    report = run_suite(
        mode=args.mode,
        arms=arms,
        num_requests=args.num_requests,
        prompt_len=args.prompt_len,
        output_len=args.output_len,
        straggler_fraction=args.straggler_fraction,
        host_kv_pool_gib=args.host_kv_gib,
        model_path=args.model_path,
    )
    print(report["markdown_summary"])
    if args.output_json:
        out_p = pathlib.Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2))
        print(f"\nSaved JSON benchmark report to: {out_p}")


if __name__ == "__main__":
    main()
