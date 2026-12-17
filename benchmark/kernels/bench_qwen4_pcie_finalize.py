#!/usr/bin/env python3
"""SM120 4-GPU PCIe synthetic CUDA graph benchmark: Qwen4 local MoE epilogue + shared branch + NCCL (not a model benchmark).
EXPLICITLY SYNTHETIC DEFERRED INPUT: routed deferred GEMM2 is a synthetic BF16
torch.mm of deterministic nonzero per-rank randomized [rows, 256] intermediate
and [256, 2560] weight (synthetic local FFN width 256), not real/trtllm-gen.
Per-rank randomized: GEMM2 inputs, permuted indexes, shared SwiGLU shard weights;
replicated across ranks: hidden, gate weight (scaled by 0.02 to avoid sigmoid
saturation), top-k weights. M=1..16, H=2560, top_k=10. Shared expert: real BF16
SwiGLU H->256->H via torch.mm/F.silu on alt stream.
A: moe_finalize_fuse_shared(...,None,10)+fused_gate_sigmoid_mul_add;
B: shared_expert_gate(side)+moe_finalize_shared_gate. Same main-stream CUDA
work; join side stream before consumption; one all_reduce downstream/replay.
Eager+graph exact finite nonzero checks precede warmed ABBA+BAAB timing (max
rank CUDA event us/replay; raw samples, median, p99, saving us in JSON rows).
Graph references are cleared after each M and, on every exit path, CUDA is
synchronized before the NCCL process group is destroyed.
Run: torchrun --standalone --nproc-per-node=4 benchmark/kernels/bench_qwen4_pcie_finalize.py
Args: --abba-cycles --replays-per-sample --warmup-calls --warmup-replays. Fails closed unless SM120 and world_size==4."""
import argparse
import json
import math
import os
import statistics
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

H = 2560
TOP_K = 10
FFN = 256
ROW_PAD = 256
SEED = 142
GATE_W_SCALE = 0.02
BF = torch.bfloat16
W_DTYPE = torch.float32
SYN_LABEL = "synthetic_deferred_gemm2_bf16_torch_mm"
EPILOGUES = {
    "A": "moe_finalize_fuse_shared(...,None,10)+fused_gate_sigmoid_mul_add",
    "B": "shared_expert_gate(side)+moe_finalize_shared_gate",
}
OPS = {}


def _build_inputs(m, rank, device):
    rows = m * TOP_K + ROW_PAD
    rep = torch.Generator(device=device).manual_seed(SEED + m)
    rk = torch.Generator(device=device).manual_seed(SEED * 100 + rank * 977 + m)
    shard = torch.Generator(device=device).manual_seed(SEED * 1000 + rank * 977 + m)
    shapes = {
        "hidden": ((m, H), rep),
        "gate_w": ((H,), rep),
        "sw_gate": ((H, FFN), shard),
        "sw_up": ((H, FFN), shard),
        "sw_down": ((FFN, H), shard),
        "inter": ((rows, FFN), rk),
        "gemm2_w": ((FFN, H), rk),
    }
    inp = {
        k: torch.randn(*s, device=device, dtype=BF, generator=g)
        for k, (s, g) in shapes.items()
    }
    inp["gate_w"] *= GATE_W_SCALE  # keep sigmoid gate arguments small
    topk_w = (torch.rand(m, TOP_K, device=device, generator=rep) + 0.05).to(W_DTYPE)
    inp.update(rows=rows, topk_w=topk_w)
    idx = torch.randperm(rows, device=device, generator=rk)[: m * TOP_K].to(torch.int32)
    mask = torch.rand(m * TOP_K, device=device, generator=rk) < 0.25
    mask[0 if m == 1 else TOP_K] = False
    mask[-1] = True
    idx[mask] = -1
    if m > 1:
        idx[:TOP_K] = -1  # m > 1: token 0 skips all slots
    inp["idx"] = idx
    return inp


def _alloc(m, inp, device):
    spec = {
        "gemm2": (inp["rows"], H),
        "proj_g": (m, FFN),
        "proj_u": (m, FFN),
        "act": (m, FFN),
        "shared": (m, H),
        "gate": (m,),
        "out": (m, H),
    }
    return {
        k: torch.empty(s, device=device, dtype=torch.float32 if k == "gate" else BF)
        for k, s in spec.items()
    }


def _check(tag, t, *shape):
    bad_shape = bool(shape) and tuple(t.shape) != tuple(shape)
    if bad_shape or not bool(torch.isfinite(t).all()) or not bool((t != 0).any()):
        raise AssertionError(f"{tag}: bad shape, non-finite, or all-zero values")


def _check_inputs(inp, m):
    for k in ("hidden", "gate_w", "topk_w", "sw_gate", "sw_up", "sw_down", "inter", "gemm2_w"):
        _check(f"input {k}", inp[k])
    idx = inp["idx"]
    valid = idx[idx >= 0]
    ok = (
        idx.dtype == torch.int32
        and tuple(idx.shape) == (m * TOP_K,)
        and -1 <= int(idx.min())
        and int(idx.max()) < inp["rows"]
        and valid.numel() > 0
        and bool((idx < 0).any())
        and int(torch.unique(valid).numel()) == int(valid.numel())
    )
    if not ok:
        raise AssertionError("idx: unique permuted entries in range plus -1 skips required")


def _run(kind, inp, buf, alt):
    cur = torch.cuda.current_stream()
    alt.wait_stream(cur)
    with torch.cuda.stream(alt):
        if kind == "B":
            OPS["gate"](inp["hidden"], inp["gate_w"], out=buf["gate"])
        torch.mm(inp["hidden"], inp["sw_gate"], out=buf["proj_g"])
        torch.mm(inp["hidden"], inp["sw_up"], out=buf["proj_u"])
        F.silu(buf["proj_g"], inplace=True)
        torch.mul(buf["proj_g"], buf["proj_u"], out=buf["act"])
        torch.mm(buf["act"], inp["sw_down"], out=buf["shared"])
    # same main-stream work: synthetic deferred GEMM2
    torch.mm(inp["inter"], inp["gemm2_w"], out=buf["gemm2"])
    out = buf["out"]
    if kind == "A":
        OPS["fuse"](buf["gemm2"], inp["idx"], inp["topk_w"], None, TOP_K, out=out)
        cur.wait_stream(alt)  # join before fused_gate_sigmoid_mul_add consumes shared
        OPS["gate_add"](inp["hidden"], inp["gate_w"], buf["shared"], out)
    else:
        cur.wait_stream(alt)  # join before moe_finalize_shared_gate consumes shared+gate
        OPS["finalize"](buf["gemm2"], inp["idx"], inp["topk_w"], buf["shared"], buf["gate"], out=out)
    dist.all_reduce(out, op=dist.ReduceOp.SUM)


def _check_outs(m, tag, outs):
    for kind in ("A", "B"):
        _check(f"{tag} {kind} out", outs[kind], m, H)
    if not torch.equal(outs["A"], outs["B"]):
        raise AssertionError(f"m={m}: {tag} A and B outputs differ")


def _eager_check(m, inp, buf):
    alt, outs = torch.cuda.Stream(), {}
    for kind in ("A", "B"):
        buf["out"].fill_(float("nan"))
        _run(kind, inp, buf, alt)
        torch.cuda.synchronize()
        outs[kind] = buf["out"].clone()
    _check(f"m={m} gemm2", buf["gemm2"], inp["rows"], H)
    _check(f"m={m} shared", buf["shared"], m, H)
    _check(f"m={m} gate", buf["gate"], m)
    _check_outs(m, "eager", outs)
    return outs["A"]


def _capture(kind, inp, buf, warmup_calls, warmup_replays, device):
    alt = torch.cuda.Stream(device=device)
    cap = torch.cuda.Stream(device=device)
    cap.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap):
        for _ in range(warmup_calls):
            _run(kind, inp, buf, alt)
    torch.cuda.current_stream().wait_stream(cap)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=cap):
        _run(kind, inp, buf, alt)
    torch.cuda.synchronize()
    for _ in range(warmup_replays):
        graph.replay()
    torch.cuda.synchronize()
    return graph


def _graph_check(m, graphs, buf, expected):
    outs = {}
    for kind in ("A", "B"):
        buf["out"].fill_(float("nan"))
        graphs[kind].replay()
        torch.cuda.synchronize()
        outs[kind] = buf["out"].clone()
    _check_outs(m, "graph", outs)
    if not torch.equal(outs["A"], expected):
        raise AssertionError(f"m={m}: graph A differs from eager A")


def _measure(graphs, cycles, replays, max_buf):
    samples = {"A": [], "B": []}
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(cycles):
        for label in ("A", "B", "B", "A", "B", "A", "A", "B"):  # ABBA + BAAB
            dist.barrier()
            start.record()
            for _ in range(replays):
                graphs[label].replay()
            end.record()
            end.synchronize()
            us = start.elapsed_time(end) * 1000.0 / replays
            max_buf.fill_(us)
            dist.all_reduce(max_buf, op=dist.ReduceOp.MAX)
            value = float(max_buf.item())
            if not math.isfinite(value) or value <= 0.0:
                raise AssertionError(f"invalid CUDA event sample {value} us")
            samples[label].append(value)
    return samples


def _p99(vals):
    s = sorted(vals)
    pos = 0.99 * (len(s) - 1)
    lo = int(pos)
    hi = int(math.ceil(pos))
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _release_graphs(graphs):
    # Captured graphs own NCCL kernel nodes; wait for in-flight work, then drop refs.
    torch.cuda.synchronize()
    graphs.clear()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    defaults = {"abba_cycles": 4, "replays_per_sample": 3, "warmup_calls": 3, "warmup_replays": 3}
    for k, v in defaults.items():
        p.add_argument(f"--{k.replace('_', '-')}", type=int, default=v)
    args = p.parse_args()
    if any(getattr(args, k) < 1 for k in defaults):
        p.error("cycle/replay/warmup counts must be >= 1")
    env = os.environ
    required_env = ("RANK", "WORLD_SIZE", "MASTER_ADDR")
    if not all(k in env for k in required_env):
        raise SystemExit("torchrun env:// required (RANK, WORLD_SIZE, MASTER_ADDR)")
    if int(env["WORLD_SIZE"]) != 4 or not torch.cuda.is_available():
        raise SystemExit("exactly 4 ranks and SM120 CUDA are required")
    rank = int(env["RANK"])
    local_rank = int(env.get("LOCAL_RANK", env["RANK"]))
    if local_rank >= torch.cuda.device_count():
        raise SystemExit(f"LOCAL_RANK {local_rank} has no CUDA device")
    capability = tuple(torch.cuda.get_device_capability(local_rank))
    if capability != (12, 0):
        raise SystemExit(f"SM120 required: device capability {capability[0]}.{capability[1]}")
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", init_method="env://")
    if dist.get_world_size() != 4 or dist.get_backend() != "nccl":
        raise SystemExit(f"requires 4-rank NCCL, got {dist.get_world_size()} {dist.get_backend()}")
    device = torch.device("cuda", local_rank)
    repo_python = Path(__file__).resolve().parents[2] / "python"
    if repo_python.is_dir() and str(repo_python) not in sys.path:
        sys.path.insert(0, str(repo_python))
    from sglang.kernels.ops.elementwise.elementwise import fused_gate_sigmoid_mul_add
    from sglang.kernels.ops.moe.moe_finalize_fuse_shared import moe_finalize_fuse_shared
    from sglang.kernels.ops.moe.moe_finalize_fuse_shared import moe_finalize_shared_gate
    from sglang.kernels.ops.moe.shared_expert_gate import shared_expert_gate
    OPS["fuse"] = moe_finalize_fuse_shared
    OPS["finalize"] = moe_finalize_shared_gate
    OPS["gate"] = shared_expert_gate
    OPS["gate_add"] = fused_gate_sigmoid_mul_add
    max_buf = torch.zeros(1, device=device, dtype=torch.float32)
    graphs = {}
    try:
        for m in range(1, 17):
            inp = _build_inputs(m, rank, device)
            _check_inputs(inp, m)
            buf = _alloc(m, inp, device)
            expected = _eager_check(m, inp, buf)
            graphs = {
                k: _capture(k, inp, buf, args.warmup_calls, args.warmup_replays, device)
                for k in ("A", "B")
            }
            torch.cuda.synchronize()
            _graph_check(m, graphs, buf, expected)
            samples = _measure(graphs, args.abba_cycles, args.replays_per_sample, max_buf)
            stats = {k: (float(statistics.median(v)), _p99(v)) for k, v in samples.items()}
            if rank == 0:
                for label in ("A", "B"):
                    vals = samples[label]
                    row = {
                        "benchmark": "bench_qwen4_pcie_finalize",
                        "not_model_benchmark": True,
                        "synthetic_deferred_input": SYN_LABEL,
                        "m": m,
                        "variant": label,
                        "epilogue_ops": EPILOGUES[label],
                        "hidden": H,
                        "top_k": TOP_K,
                        "ffn_width": FFN,
                        "row_pad": ROW_PAD,
                        "world_size": 4,
                        "weight_dtype": "float32",
                        "seed": SEED,
                        "num_samples": len(vals),
                        "samples_us": vals,
                        "median_us": stats[label][0],
                        "p99_us": stats[label][1],
                        "saving_us_median_A_minus_B": stats["A"][0] - stats["B"][0],
                        "abba_cycles": args.abba_cycles,
                        "replays_per_sample": args.replays_per_sample,
                        "timing": "max_rank_cuda_event_us_per_replay, warmed ABBA+BAAB",
                        "all_reduce": "torch.distributed.all_reduce SUM exactly once per replay",
                        "checks": "eager+graph finite, nonzero, exact A==B and graph==eager",
                        "unit": "us_per_replay",
                    }
                    print(json.dumps(row), flush=True)
                print(f"[validate] m={m}: eager+graph outputs finite, nonzero, exact",
                      file=sys.stderr, flush=True)
            _release_graphs(graphs)  # clear graph refs after each M
    finally:
        _release_graphs(graphs)  # release graphs before NCCL shutdown, even on exception
        torch.cuda.synchronize()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
