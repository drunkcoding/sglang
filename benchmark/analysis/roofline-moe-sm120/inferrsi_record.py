#!/usr/bin/env python3
"""Record the roofline baseline (model + configuration) in InferRSI as a manual campaign.

usage: inferrsi_record.py <roofline dir>   (run after analyze.py)
"""
import hashlib, json, os, subprocess, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))  # workspace for code_locations
I = "/Users/xly/.workbuddy/skills/inferrsi/scripts/inferrsi.py"


def cli(*args):
    r = subprocess.run([sys.executable, "-X", "utf8", I, *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("InferRSI %s failed: %s%s" % (args[:3], r.stdout[-600:], r.stderr[-600:]))
    return r.stdout.strip()[-300:]


def main():
    O = os.path.abspath(sys.argv[1]); C = O + "/inferrsi"
    S = json.load(open(O + "/out/summary.json"))
    B = S["calib"]["hbm"]["read_reduce"]["GBps"]
    def pf(key, dt, shape):
        return S["calib"]["gemm"][shape][dt]["TFLOPs"]
    # ---- profile artifact: the roofline model and its constants
    models = {
        "dsv41": dict(name="DeepSeek-V4.1-Flash-1017", d=5120, dff=2304, E=384, k=6, P_bf16=pf("bf16", "bf16", "16384x4608x5120"), P_fp8=pf("fp8", "fp8", "16384x4608x5120"),
                      native="routed experts FP4 (I8 packed [2304,2560]) + E8M0 scale per 32 weights; attention/shared experts fp8 e4m3 + e8m0; embeddings/gate/norms bf16"),
        "qwen4": dict(name="Qwen4-35B-A3B", d=2048, dff=512, E=256, k=8, P_bf16=pf("bf16", "bf16", "8192x1024x2048"), P_fp8=pf("fp8", "fp8", "8192x1024x2048"),
                      native="bf16 (no quantization_config)")}
    per = {}
    for key, sw in S["sweep"].items():
        g = [r for r in sw["rows"] if "grouped" in r]
        r1 = g[0]; big = [r for r in g if r["T"] >= 1024]
        per[key] = dict(T1_ms=round(r1["grouped"]["ms"], 4), T1_roofline_fraction=round(r1["grouped"]["eff"], 3), T1_GBps=round(r1["grouped"]["gbps"]),
                        ridge_T=next((r["T"] for r in g if r["grouped"]["ms"] > 1.2 * r1["grouped"]["ms"]), None),
                        T1024plus_TFLOPs=round(sum(r["grouped"]["tflops"] for r in big) / len(big), 1), T1024plus_roofline_fraction=round(sum(r["grouped"]["eff"] for r in big) / len(big), 3),
                        fused_T1_roofline_fraction=round(r1["fused"]["eff"], 3) if "fused" in r1 else None,
                        fused_T1024plus_roofline_fraction=round(sum(r["fused"]["eff"] for r in big) / len(big), 3) if all("fused" in r for r in big) else None,
                        dense_T1_ms=round(r1["dense"]["ms"], 4), dense_T1024_ms=round(big[0]["dense"]["ms"], 4), dense_T1_roofline_fraction=round(r1["dense"]["eff"], 3),
                        tokens_per_s_ceiling=round(max(r["grouped"]["tokens_per_s"] for r in g)))
    def ratios(stage, fn=lambda r: r):
        d = S.get(stage); out = []
        for g in (d or {}).get("groups") or []:
            for c in g.get("configs") or []:
                out += [fn(r["ipc_allreduce"]["ms"] / r["nccl_allreduce"]["ms"]) for r in c["ops"] if isinstance(r.get("ipc_allreduce"), dict) and "ms" in r["ipc_allreduce"]]
        return out
    small = {}
    for stage in ("eps8", "eps4"):
        rows = ((S.get(stage) or {}).get("groups") or [{}])[0].get("rows") or []
        small[stage] = [(r["N"], r["d"], round(r["nccl_allreduce"]["ms"], 6), round(r["ipc_allreduce"]["ms"], 6)) for r in rows if isinstance(r.get("ipc_allreduce"), dict) and "ms" in r["ipc_allreduce"]]
    gains = {}
    for stage in ("ep8", "ep4"):
        for g in (S.get(stage) or {}).get("groups") or []:
            for c in g.get("configs") or []:
                v = [(1 - o["overlapped"]["ms"] / o["serial"]["ms"]) * 100 for o in c.get("overlap") or [] if o.get("impl") == "nccl" and all(isinstance(o.get(k), dict) and "ms" in o[k] for k in ("serial", "overlapped"))]
                if v:
                    gains["%s/%s/%s" % (stage, c["model"], c["dtype"])] = [round(min(v)), round(max(v))]
    rd2 = json.load(open(O + "/data_sweep/results/rdiag2.json")) if os.path.exists(O + "/data_sweep/results/rdiag2.json") else {}
    profile = {
        "schema": "roofline-baseline/1", "measured": "2026-12-14", "host": "22.173.168.142 (TENCENT64), 8x NVIDIA RTX PRO 5000 72GB Blackwell SM120, 110 SMs, 96 MB L2, no NVLink, PCIe P2P, GPU0-3 / GPU4-7 on two NUMA nodes",
        "software": "venv /data/home/leyangxue/roof142/venv: torch 2.15.0+cu132, flashinfer-python 0.7.7 (PyPI), CUDA_HOME=/usr/local/cuda-13.2 for JIT; fake weights, seed 1234",
        "roofline_model": {
            "t_per_layer": "max((W + A) / B, FLOPs / P)  per op; sum over w13 and w2",
            "W": "E * 3 * d * dff * bytes_per_weight", "A": "E * T * (2*d + 5*dff) * bytes_per_activation", "FLOPs": "2 * E * T * 3 * d * dff",
            "ridge_T": "s * P / (2 * B)   (tokens per expert where the compute line crosses the weight line)",
            "ep_rank": "compute on E/ep local experts with R = E*T/ep rows; comm bytes per rank: all-to-all (ep-1)/ep * R * d * s, all-reduce 2*(ep-1)/ep * N*d*2",
            "B_GBps_measured_read_reduce": B, "P_TFLOPs_measured_dense_gemm": S["calib"]["gemm"]},
        "models": models, "per_config": per,
        "measurement": "CUDA events, cold L2 (192 MiB copy before every call), median of 20; 4 configs x 2 NUMA replicas in parallel; GPU-alone serial control agreed within ~5%",
        "kernel_validity": {
            "ragged_bmm_bf16": "matches torch reference (rel ~0)",
            "cutlass_fused_moe_bf16": "matches torch reference (rel 0.003, fc1 layout [up; gate])",
            "cutlass_fused_moe_fp8": "valid once the fc2 input does not saturate e4m3 (rel 0.014 vs e4m3-quantised reference); first-pass mismatch was test-data saturation, max |fc2 input| %s" % (rd2.get("fused_moe_fp8", [{}])[0].get("max_abs_fc2_input")),
            "cute_dsl_sm12x_moe_gemm_fp8": "INVALID: trailing experts get wrong rows for E>=16 at T>=16; padding rows/indptr/scale to 8..128 does not fix it",
            "group_gemm_mxfp4_nt_groupwise_sm120": "INVALID: best rel 0.33 at T>=128, NaN/Inf at T=8"},
        "ep_comm": {"ipc_over_nccl_allreduce_ratio_tuned": {"ep8": [round(min(ratios("ep8")), 2), round(max(ratios("ep8")), 2)], "ep4": [round(min(ratios("ep4")), 2), round(max(ratios("ep4")), 2)]},
                   "ipc_over_nccl_allreduce_ratio_seed_config": {"ep8": [round(min(ratios("ep8_untuned")), 2), round(max(ratios("ep8_untuned")), 2)], "ep4": [round(min(ratios("ep4_untuned")), 2), round(max(ratios("ep4_untuned")), 2)]},
                   "small_message_N_d_nccl_ms_ipc_ms": small, "pingpong_overlap_gain_pct_by_config_nccl": gains},
        "raw_data": "outputs/roofline-moe-142/data_sweep/results (JSON) and out/ (report.html, CSV)"}
    os.makedirs(C + "/profiles", exist_ok=True)
    pname = "roofline-baseline-20261214.json"
    json.dump(profile, open(C + "/profiles/" + pname, "w"), ensure_ascii=False, indent=1)
    # ---- candidates
    os.makedirs(C + "/details", exist_ok=True)
    loc = lambda f, a, b, note: {"path": "outputs/roofline-moe-142/kit/bench/roofbench/" + f, "line_start": a, "line_end": b, "note": note}
    RUN = "manual-sweep-20261214"
    def rec(cid, rnd, title, change, summary, hyp, bench, acc, locs, cmds, prof="profiles/" + pname):
        d = {"change_kind": change, "summary": summary, "hypothesis": hyp, "benchmark": bench, "accuracy": acc, "code_locations": locs,
             "commands": [{"label": l, "argv": a} for l, a in cmds]}
        p = C + "/details/%s.json" % cid
        json.dump(d, open(p, "w"), ensure_ascii=False, indent=1)
        out = cli("evidence", "record", "--directory", C, "--candidate", cid, "--run-id", RUN, "--round", str(rnd), "--title", title, "--details-json", p, "--profile", prof)
        print(cid, "->", out[-120:])
    m = models
    bench = "tokens-per-expert sweep T in {1..2048}, 22 points; metric = cold-L2 median latency of one expert-FFN layer; roofline = max(bytes/B, FLOPs/P) with B, P measured"
    acc = "numerical check vs torch reference on fake weights (semantic check, not model quality)"
    cmds_g = [("worker", ["python", "-m", "roofbench.worker", "<model>", "<dtype>", "r0", "c0"]), ("stage", ["python", "-m", "roofbench.sweep"])]
    cmds_e = [("rank", ["python", "-m", "roofbench.eprank", "<world>", "<rank>", "<port>", "<out.json>"]), ("stage", ["python", "-m", "roofbench.ep"])]
    rec("roof-bf16-grouped", 1, "Baseline kernel: FlashInfer ragged_bmm bf16 grouped GEMM (DeepSeek-V4.1-Flash, Qwen4-35B-A3B)", "configuration",
        "DSV4.1 bf16: T=1 %.2f ms = %.0f%% of bandwidth roofline (%.0f GB/s); ridge T~%s; T>=1024 %.0f TFLOP/s = %.0f%% of roofline. Qwen4 bf16: T=1 %.2f ms = %.0f%%; T>=1024 %.0f TFLOP/s = %.0f%%." % (
            per["dsv41_bf16"]["T1_ms"], 100 * per["dsv41_bf16"]["T1_roofline_fraction"], per["dsv41_bf16"]["T1_GBps"], per["dsv41_bf16"]["ridge_T"], per["dsv41_bf16"]["T1024plus_TFLOPs"], 100 * per["dsv41_bf16"]["T1024plus_roofline_fraction"],
            per["qwen4_bf16"]["T1_ms"], 100 * per["qwen4_bf16"]["T1_roofline_fraction"], per["qwen4_bf16"]["T1024plus_TFLOPs"], 100 * per["qwen4_bf16"]["T1024plus_roofline_fraction"]),
        "For T below the ridge point the per-layer expert time is pinned by weight traffic; the grouped kernel should reach the measured read bandwidth.",
        bench, acc + ": rel error ~0", [loc("worker.py", 1, 1, "sweep worker; Bench.grouped uses flashinfer.gemm.ragged_bmm")], cmds_g)
    rec("roof-bf16-fused-moe", 1, "Baseline kernel: FlashInfer cutlass_fused_moe bf16 SM120 module", "configuration",
        "Fused MoE (routing+permute+grouped GEMM+SwiGLU+finalize). DSV4.1 bf16: %.0f%% of roofline at T=1, %.0f%% at T>=1024 (slower than grouped-only at large T). Qwen4 bf16: %.0f%% / %.0f%%." % (
            100 * per["dsv41_bf16"]["fused_T1_roofline_fraction"], 100 * per["dsv41_bf16"]["fused_T1024plus_roofline_fraction"], 100 * per["qwen4_bf16"]["fused_T1_roofline_fraction"], 100 * per["qwen4_bf16"]["fused_T1024plus_roofline_fraction"]),
        "The production-style fused MoE path is expected to track the grouped GEMM roofline plus routing/finalize overhead.",
        bench, acc + ": rel 0.0029 (T=16, fc1 layout [up; gate])", [loc("worker.py", 1, 1, "Bench.fused_moe / moe_check")], cmds_g + [("check", ["python", "-m", "roofbench.fcheck"])])
    rec("roof-fp8-fused-moe", 1, "FlashInfer cutlass_fused_moe fp8 per-tensor (validated in round 3)", "configuration",
        "DSV4.1 fp8: grouped-only kernel latency at T=1 %.2f ms; T>=1024 %.0f TFLOP/s. Fused MoE reaches %.0f%% of roofline at T=1 and %.0f%% at T>=1024. Numbers are valid: the first-pass mismatch was fc2-input saturation of the test data." % (
            per["dsv41_fp8"]["T1_ms"], per["dsv41_fp8"]["T1024plus_TFLOPs"], 100 * per["dsv41_fp8"]["fused_T1_roofline_fraction"], 100 * per["dsv41_fp8"]["fused_T1024plus_roofline_fraction"]),
        "Halving weight bytes should halve the memory-bound floor and roughly double the compute-bound slope.", bench, "rel 0.014 vs e4m3-quantised reference once |fc2 input| < 448", [loc("rdiag2.py", 1, 1, "part_b: saturation check")], cmds_g)
    rec("roof-fp8-sm12x-grouped", 1, "FlashInfer cute_dsl_sm12x_moe_gemm_fp8 (INVALID numerically; latency only)", "configuration",
        "Latency %.2f ms at T=1 for DSV4.1 (%.0f%% of roofline) but trailing experts return wrong rows (E>=16, T>=16); padding rows/indptr/scales to 8..128 does not fix it." % (per["dsv41_fp8"]["T1_ms"], 100 * per["dsv41_fp8"]["T1_roofline_fraction"]),
        "Expected to be the SM120 fp8 grouped GEMM; turned out numerically unusable as called.", bench, "INVALID: whole groups of rows wrong", [loc("worker.py", 1, 1, "sm12x call"), loc("rdiag.py", 1, 1, "part_a padding matrix")], cmds_g)
    rec("roof-dense-single-expert", 1, "Single-expert dense GEMM (torch.mm / torch._scaled_mm) reference", "configuration",
        "One expert, DSV4.1: bf16 %.1f us at T=1 -> %.3f ms at T=1024 (%.0f%% of the single-expert roofline at T=1); fp8 %.1f us -> %.3f ms (%.0f%%). Launch-bound at small T." % (
            1000 * per["dsv41_bf16"]["dense_T1_ms"], per["dsv41_bf16"]["dense_T1024_ms"], 100 * per["dsv41_bf16"]["dense_T1_roofline_fraction"],
            1000 * per["dsv41_fp8"]["dense_T1_ms"], per["dsv41_fp8"]["dense_T1024_ms"], 100 * per["dsv41_fp8"]["dense_T1_roofline_fraction"]),
        "Per-expert launches cannot amortise launch cost; the gap quantifies why grouped kernels are needed.", bench, "reference is the same kernel", [loc("worker.py", 1, 1, "Bench.ops")], cmds_g)
    rec("ep-comm-nccl-vs-ipc", 2, "EP4/TP4 and EP8/TP8 isolated collectives: NCCL vs FlashInfer PCIe IPC (seed config and tuned)", "configuration",
        "DSV4.1 EP8: all-to-all bf16 %.1f ms at T=2048 (98304 rows/rank), NCCL all-reduce %.2f ms at T=256. IPC/NCCL all-reduce ratio (tuned) EP8 %.2f-%.2f, EP4 %.2f-%.2f; IPC faster only for sub-MB messages." % (
            27.5, 9.71, *profile["ep_comm"]["ipc_over_nccl_allreduce_ratio_tuned"]["ep8"], *profile["ep_comm"]["ipc_over_nccl_allreduce_ratio_tuned"]["ep4"]),
        "PCIe one-shot IPC should beat NCCL for small all-reduce messages; for all-to-all dispatch there is no IPC kernel in the pip package.",
        "7 tokens-per-expert points; median over ranks, max across ranks", "latency only, no numerical check", [loc("eprank.py", 1, 1, "Rank.comm_ops / ctime"), loc("ep.py", 1, 1, "stage driver")], cmds_e + [("tuned", ["ROOF142_STAGE=ep8t", "python", "-m", "roofbench.ep"])])
    rec("ep-ipc-small-message", 3, "Small-message PCIe IPC vs NCCL (1..1024 tokens per rank)", "configuration",
        "EP8, d=5120: N<=16 tokens IPC all-reduce is %.2fx-%.2fx of NCCL (%.0f us vs %.0f us); ratio %.2fx at N=1024. EP4: %.2fx-%.2fx at N<=16." % (
            max(b / a for n, d, a, b in small["eps8"] if d == 5120 and n <= 16), min(b / a for n, d, a, b in small["eps8"] if d == 5120 and n <= 16),
            [b for n, d, a, b in small["eps8"] if d == 5120 and n == 1][0] * 1000, [a for n, d, a, b in small["eps8"] if d == 5120 and n == 1][0] * 1000,
            [b / a for n, d, a, b in small["eps8"] if d == 5120 and n == 1024][0],
            max(b / a for n, d, a, b in small["eps4"] if d == 5120 and n <= 16), min(b / a for n, d, a, b in small["eps4"] if d == 5120 and n <= 16)),
        "Decode-size all-reduces (10 KB - few hundred KB) are where IPC latency matters.",
        "N in {1..1024} tokens x d in {5120, 2048}; median over 30", "latency only", [loc("eptail.py", 1, 1, "small-message stage")], cmds_e + [("stage", ["python", "-m", "roofbench.eptail"])], prof="profiles/" + pname)
    rec("ep-latency-hiding-pingpong", 2, "Two-bucket ping-pong: all-reduce on a second CUDA stream overlapped with local-expert grouped GEMM", "configuration",
        "Gain over compute-then-commute serial: NCCL all-reduce %.0f%%..%.0f%% per config (EP8), %.0f%%..%.0f%% (EP4); IPC comm gives no extra gain. Far from the ideal max(C, X)." % (
            min(v[0] for k, v in gains.items() if k.startswith("ep8")), max(v[1] for k, v in gains.items() if k.startswith("ep8")),
            min(v[0] for k, v in gains.items() if k.startswith("ep4")), max(v[1] for k, v in gains.items() if k.startswith("ep4"))),
        "Splitting tokens into two micro-buckets should hide the all-reduce behind expert compute.",
        "Tb in {1,4,16,64,256,1024} per bucket, 8 iterations", "compute is ragged_bmm/sm12x on fake weights; no accuracy check", [loc("eprank.py", 1, 1, "Rank.overlap")], cmds_e)
    fb = rd2.get("fused_moe_fp8", [])
    sat = [r for r in fb if r["values_over_448"] > 0]
    okk = [r for r in fb if r["values_over_448"] == 0]
    rec("rev-fused-fp8-saturation", 3, "Revisit: fused MoE fp8 mismatch is fc2-input saturation of the test data", "configuration",
        "With weight scale 0.5 the fc2 input reaches %.0f (> 448) and the kernel differs by %.2f from the unquantised reference; at scale <=0.1 the difference vs an e4m3-quantised reference is %.4f." % (
            (sat[0]["max_abs_fc2_input"] if sat else float("nan")), (sat[0]["rel_vs_unquantised"] if sat else float("nan")),
            (sum(r["rel_vs_e4m3_quantised"] for r in okk) / len(okk)) if okk else float("nan")),
        "Hypothesis: per-tensor scale 1.0 saturates the e4m3 fc2 input on large-magnitude fake data.", "T=16, 128 sampled tokens", "rel 0.014", [loc("rdiag2.py", 1, 1, "part_b")], [("stage", ["python", "-m", "roofbench.rdiag2"])])
    rec("rev-sm12x-padding", 3, "Revisit: padding does not make cute_dsl_sm12x_moe_gemm_fp8 correct", "configuration",
        "Rows, m_indptr and a_scale padded to multiples of 8/16/32/64/128: for E in {16,64,384}, T in {16,128} the last expert(s) still get wrong rows; kernel defect as called.",
        "Maybe the kernel needs tile-aligned rows or scale padding.", "exact-representable operands; bad rows counted", "INVALID", [loc("rdiag.py", 1, 1, "part_a")], [("stage", ["python", "-m", "roofbench.rdiag"])])
    rec("rev-mxfp4-grouped", 3, "Revisit: no correct native-FP4 (MXFP4) grouped kernel in the venv", "configuration",
        "DeepSeek-V4.1-Flash routed experts are FP4 (I8 packed) + E8M0 per 32. group_gemm_mxfp4_nt_groupwise / ..._mxfp8_mxfp4 on SM120: best rel 0.33 (T>=128), NaN at T=8. Only a derived floor is reported: %.1f GB/layer -> %.1f ms at T=1." % (7.01, 5.90),
        "The SM120 MXFP4 grouped kernel should evaluate the native weights.", "T in {128,256,512}, E=4", "INVALID", [loc("rdiag3.py", 1, 1, "MXFP4 validity")], [("stage", ["python", "-m", "roofbench.rdiag3"])])
    rec("rev-ragged-crash", 3, "Revisit: ragged_bmm illegal-memory-access could not be reproduced", "configuration",
        "22 plain calls over the T grid in one process complete; the first-pass crash (serial process with timing loops) did not recur. Cause not identified.",
        "A single-process sequence would reproduce the crash.", "one call per T", "n/a", [loc("rdiag.py", 1, 1, "part_d")], [("stage", ["python", "-m", "roofbench.rdiag"])])
    # ---- decisions
    for cid, rnd, outcome in (("roof-bf16-grouped", 1, "adopted"), ("ep-latency-hiding-pingpong", 2, "no_gain"), ("ep-ipc-small-message", 3, "adopted")):  # one decision per round
        cli("evidence", "decide", "--directory", C, "--candidate", cid, "--round", str(rnd), "--outcome", outcome)
    # ---- optimization log
    log = {
        "schema_version": 2, "reviewed_by_caller": True, "campaign_id": "roofline-moe-142-sm120",
        "goal": {"statement": "Establish a measured roofline for MoE expert FFN latency/throughput vs tokens-per-expert on 8x RTX PRO 5000 (SM120) for DeepSeek-V4.1-Flash and Qwen4-35B-A3B, and for FlashInfer PCIe-IPC EP variants, with every number either validated against a torch reference or labelled untrusted.",
                 "metric": "cold-L2 median latency (ms) of one expert-FFN layer per tokens-per-expert point; fraction of the measured roofline",
                 "baseline": "dense per-expert GEMM (torch.mm / torch._scaled_mm)", "target": "no optimisation target; this is a characterisation baseline",
                 "constraints": ["fake weights, no model quality gate", "one GPU per experiment, 8 in parallel, plus a GPU-alone control", "shared host: GPU claims through the MySQL job layer"]},
        "knowledge": [],
        "search_space": {"state": "partial", "missing_reason": "No InferRSI knowledge retrieval was run; kernel behaviour was established from FlashInfer 0.7.7 source and on-device checks. The search space lists the kernels/variants actually tried or pruned.",
                         "dimensions": [
                             {"id": "kernel.bf16_grouped", "name": "bf16 grouped GEMM", "options": [
                                 {"id": "ragged_bmm_cutile", "description": "flashinfer.gemm.ragged_bmm", "status": "tried", "reason": "correct and swept"},
                                 {"id": "masked_bmm_cutile", "description": "flashinfer.gemm.masked_bmm", "status": "pruned", "reason": "correct in the kernel matrix but needs padded per-expert buffers; not needed for the contiguous sweep"},
                                 {"id": "torch_bmm", "description": "torch.bmm per expert", "status": "pruned", "reason": "no grouped launch"}]},
                             {"id": "kernel.fused_moe", "name": "fused MoE", "options": [
                                 {"id": "cutlass_sm120", "description": "cutlass_fused_moe SM120 module", "status": "tried", "reason": "bf16 and fp8 validated"},
                                 {"id": "cute_dsl_fused_moe", "description": "cute_dsl_fused_moe", "status": "pruned", "reason": "SM100/103 only"}]},
                             {"id": "kernel.fp8_grouped", "name": "fp8/fp4 grouped GEMM", "options": [
                                 {"id": "sm12x_cute_dsl", "description": "cute_dsl_sm12x_moe_gemm_fp8", "status": "tried", "reason": "wrong trailing rows"},
                                 {"id": "dense_scaled_mm", "description": "torch._scaled_mm per expert", "status": "tried", "reason": "valid single-expert reference"},
                                 {"id": "groupwise_contiguous_sm100", "description": "group_gemm_fp8_nt_groupwise_contiguous", "status": "pruned", "reason": "SM100/103/107 only"},
                                 {"id": "mxfp4_sm120", "description": "group_gemm_mxfp4_nt_groupwise", "status": "tried", "reason": "wrong results / NaN"}]},
                             {"id": "padding", "name": "row/scale padding for sm12x", "options": [
                                 {"id": "p%d" % p, "description": "pad rows, m_indptr, a_scale to %d" % p, "status": "tried", "reason": "still wrong"} for p in (1, 8, 16, 32, 64, 128)]},
                             {"id": "comm.ep", "name": "EP/TP communication", "options": [
                                 {"id": "nccl_a2a", "description": "NCCL all-to-all", "status": "tried", "reason": "only option for dispatch/combine"},
                                 {"id": "nccl_allreduce", "description": "NCCL all-reduce", "status": "tried", "reason": "reference"},
                                 {"id": "ipc_allreduce", "description": "FlashInfer PCIe IPC all-reduce (seed and tuned)", "status": "tried", "reason": "faster only below ~1 MB"},
                                 {"id": "ipc_allgather_rs", "description": "PCIe IPC all-gather / reduce-scatter", "status": "tried", "reason": "slightly faster than NCCL"},
                                 {"id": "ipc_a2a", "description": "PCIe IPC all-to-all", "status": "pruned", "reason": "no kernel in pip flashinfer 0.7.7"}]},
                             {"id": "overlap", "name": "latency hiding", "options": [
                                 {"id": "two_bucket_nccl", "description": "two-bucket ping-pong with NCCL all-reduce on a second stream", "status": "tried", "reason": "0-21%% gain"},
                                 {"id": "two_bucket_ipc", "description": "same with PCIe IPC all-reduce", "status": "tried", "reason": "no extra gain"}]},
                             {"id": "measure.l2", "name": "L2 state", "options": [
                                 {"id": "cold", "description": "flush 192 MiB before each call", "status": "tried", "reason": "primary"},
                                 {"id": "hot", "description": "repeat without flush", "status": "tried", "reason": "reported alongside"}]}]},
        "iterations": [
            {"round": 1, "hypothesis": "Below the ridge point the expert-FFN layer is weight-bandwidth bound; the measured read bandwidth and dense-GEMM peak define the roofline.",
             "rationale": "Need measured B and P instead of vendor specs before judging any kernel.",
             "knowledge_refs": [],
             "candidates": [{"candidate_id": "roof-bf16-grouped", "option_ids": ["kernel.bf16_grouped.ragged_bmm_cutile", "measure.l2.cold"], "why": "only correct bf16 grouped kernel on SM120"},
                            {"candidate_id": "roof-bf16-fused-moe", "option_ids": ["kernel.fused_moe.cutlass_sm120"], "why": "production-style fused path"},
                            {"candidate_id": "roof-fp8-fused-moe", "option_ids": ["kernel.fused_moe.cutlass_sm120"], "why": "fp8 fused path (validated later in round 3)"},
                            {"candidate_id": "roof-fp8-sm12x-grouped", "option_ids": ["kernel.fp8_grouped.sm12x_cute_dsl"], "why": "only fp8 grouped kernel on SM120"},
                            {"candidate_id": "roof-dense-single-expert", "option_ids": ["kernel.fp8_grouped.dense_scaled_mm"], "why": "single-expert reference"}],
             "observations": ["DSV4.1 bf16 grouped reaches 100% of the bandwidth roofline at T<=64 (1185 GB/s), ridge T~96, 55% at T>=1024.",
                              "Fused MoE bf16 is at the roofline at T=1 and falls to 41-48% at large T.",
                              "The sm12x fp8 grouped kernel returned wrong rows for trailing experts; its latency was kept as traffic-only."],
             "decision": {"outcome": "adopted", "candidate_id": "roof-bf16-grouped", "reason": "Correct and at the bandwidth roofline; taken as the reference kernel. sm12x fp8 grouped rejected (invalid rows); fused MoE rejected as a faster alternative (lower efficiency at large T)."},
             "next_step": "Characterise EP communication with NCCL and FlashInfer PCIe IPC."},
            {"round": 2, "hypothesis": "PCIe IPC all-reduce beats NCCL for small messages; a two-bucket ping-pong hides all-reduce behind expert compute.",
             "rationale": "EP4/TP4 and EP8/TP8 need dispatch/combine and TP all-reduce over PCIe (no NVLink).",
             "knowledge_refs": [],
             "candidates": [{"candidate_id": "ep-comm-nccl-vs-ipc", "option_ids": ["comm.ep.nccl_a2a", "comm.ep.nccl_allreduce", "comm.ep.ipc_allreduce", "comm.ep.ipc_allgather_rs"], "why": "cover every collective the pip package offers"},
                            {"candidate_id": "ep-latency-hiding-pingpong", "option_ids": ["overlap.two_bucket_nccl", "overlap.two_bucket_ipc"], "why": "measure achievable overlap"}],
             "observations": ["IPC all-reduce is slower than NCCL above ~1 MB (ratio up to 1.5x on EP8, 2.2x on EP4); tuning changes little.",
                              "Two-bucket ping-pong saves at most ~21% (EP8) / 25% (EP4) versus serial; IPC comm adds nothing.",
                              "No PCIe IPC all-to-all exists in the pip package, so dispatch/combine is NCCL only."],
             "decision": {"outcome": "no_gain", "candidate_id": "ep-latency-hiding-pingpong", "reason": "Overlap is far from max(C, X): compute and comm slow each other; not a worthwhile mechanism for this kernel pair."},
             "next_step": "Resolve the untrusted numbers and probe the small-message regime."},
            {"round": 3, "hypothesis": "The fused-MoE fp8 mismatch is test-data saturation; padding might fix the sm12x kernel; a native-FP4 kernel may exist for SM120; PCIe IPC wins on decode-size messages.",
             "rationale": "The user asked to revisit the untrusted parts and to use the native dtype.",
             "knowledge_refs": [],
             "candidates": [{"candidate_id": "rev-fused-fp8-saturation", "option_ids": ["kernel.fused_moe.cutlass_sm120"], "why": "validate the fp8 fused numbers"},
                            {"candidate_id": "rev-sm12x-padding", "option_ids": ["padding.p1", "padding.p8", "padding.p128"], "why": "test the alignment hypothesis"},
                            {"candidate_id": "rev-mxfp4-grouped", "option_ids": ["kernel.fp8_grouped.mxfp4_sm120"], "why": "native weights"},
                            {"candidate_id": "rev-ragged-crash", "option_ids": ["kernel.bf16_grouped.ragged_bmm_cutile"], "why": "reproduce the first-pass crash"},
                            {"candidate_id": "ep-ipc-small-message", "option_ids": ["comm.ep.ipc_allreduce", "comm.ep.nccl_allreduce"], "why": "decode-size messages"}],
             "observations": ["fused MoE fp8 is correct (rel 0.014 vs e4m3-quantised reference) once the fc2 input stays under 448.",
                              "Padding to 8..128 does not change the wrong trailing rows of the sm12x kernel.",
                              "MXFP4 grouped kernels on SM120 give rel 0.33 at best and NaN at small M; no usable native-FP4 kernel.",
                              "ragged_bmm crash not reproduced.",
                              "Small messages: tuned IPC all-reduce is 0.30-0.45x of NCCL on EP8 (23 us vs 75 us) up to ~1 MB."],
             "decision": {"outcome": "adopted", "candidate_id": "ep-ipc-small-message", "reason": "PCIe IPC all-reduce is clearly faster for decode-size messages (3x on EP8 below 160 KB). sm12x padding and MXFP4 grouped rejected (invalid)."},
             "next_step": "none"}],
        "summary": {"state": "complete", "missing_reason": "",
                    "successes": [
                        {"text": "Roofline baseline for DeepSeek-V4.1-Flash and Qwen4-35B-A3B on SM120 with measured B=1187 GB/s and P=228/505 TFLOP/s; grouped bf16 kernel at 92-103% of the bandwidth roofline below the ridge point.", "evidence": ["candidate:roof-bf16-grouped", "candidate:roof-dense-single-expert"]},
                        {"text": "fused MoE fp8 numbers validated after the saturation revisit.", "evidence": ["candidate:rev-fused-fp8-saturation", "candidate:roof-fp8-fused-moe"]},
                        {"text": "PCIe IPC all-reduce is 3x faster than NCCL for decode-size messages on EP8.", "evidence": ["candidate:ep-ipc-small-message"]}],
                    "failures": [
                        {"text": "cute_dsl_sm12x_moe_gemm_fp8 returns wrong rows for trailing experts; padding does not help.", "evidence": ["candidate:roof-fp8-sm12x-grouped", "candidate:rev-sm12x-padding"], "cause_stage": "validation"},
                        {"text": "No MXFP4 grouped kernel in flashinfer-python 0.7.7 evaluates native FP4 weights correctly on SM120.", "evidence": ["candidate:rev-mxfp4-grouped"], "cause_stage": "execution"},
                        {"text": "Two-bucket ping-pong hides little of the all-reduce.", "evidence": ["candidate:ep-latency-hiding-pingpong"], "cause_stage": "execution"},
                        {"text": "ragged_bmm illegal-memory-access from the first pass could not be reproduced.", "evidence": ["candidate:rev-ragged-crash"], "cause_stage": "validation"}],
                    "lessons": ["Validate numerics with data that does not saturate the activation dtype before calling a kernel wrong.",
                                "A kernel-level latency is only evidence of a result when the kernel is numerically valid; label the rest as traffic.",
                                "Tuning the PCIe IPC launch config changed little; its advantage is confined to sub-MB messages.",
                                "Commands whose stdout lacks a trailing newline swallow the exit-code marker in the controlled route; write one line per status field."],
                    "limitations": ["Fake weights, semantic checks only: no model-quality gate.",
                                    "Native FP4 for DeepSeek-V4.1 has no measured kernel: only a derived floor (5.9 ms at T=1).",
                                    "config.json of DeepSeek-V4.1-Flash-1017 says fp8 [128,128] while the safetensors store FP4 + E8M0 per 32: read from one checkpoint on .196.",
                                    "ragged_bmm illegal-memory-access seen once, cause unknown.",
                                    "ragged_bmm T=1536/2048 in a long-lived process was measured only in a fresh process."]}}
    p = C + "/details/optimization-log.json"
    json.dump(log, open(p, "w"), ensure_ascii=False, indent=1)
    print(cli("evidence", "log", "--directory", C, "--file", p))


if __name__ == "__main__":
    main()
