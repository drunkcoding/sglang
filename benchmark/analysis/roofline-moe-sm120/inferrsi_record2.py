#!/usr/bin/env python3
"""InferRSI round 4: Qwen4-35B-A3B MoE single-layer backend comparison (Triton baseline, FlashInfer CUTLASS, Triton autotune).
usage: inferrsi_record2.py <roofline dir>   (after results/qwmoe*.json are in data_sweep/results)
"""
import json, os, subprocess, sys

I = "/Users/xly/.workbuddy/skills/inferrsi/scripts/inferrsi.py"


def cli(*args):
    r = subprocess.run([sys.executable, "-X", "utf8", I, *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("InferRSI %s failed: %s%s" % (args[:3], r.stdout[-600:], r.stderr[-600:]))
    return r.stdout.strip()[-300:]


def main():
    O = os.path.abspath(sys.argv[1]); C = O + "/inferrsi"; D = O + "/data_sweep/results/"
    R = json.load(open(D + "qwmoe.json"))["results"]
    try:
        R.update(json.load(open(D + "qwauto.json"))["results"])
    except Exception:  # noqa
        pass
    RUN = "manual-sweep-20261214"
    prof = "profiles/qw-moe-backends-20261214.json"
    out = {"schema": "qw-moe-backends/1", "measured": "2026-12-14", "shape": {"E": 256, "topk": 8, "d": 2048, "d_ff": 512, "dtype": "bf16"},
           "software": {"sglang": R["tp2_triton"]["sglang"], "flashinfer": R["tp2_triton"]["flashinfer"], "torch": R["tp2_triton"]["torch"],
                        "note": "sglang 1.0.0 python package in the venv without sgl-kernel: moe_sum_reduce uses sglang's Triton fallback, moe_align_block_size uses sglang's JIT CUDA kernel"},
           "dispatch_path": "unquantised bf16 MoE: MoeRunnerBackend.TRITON by default (quantization/unquant.py); flashinfer_cutlass only with --moe-runner-backend flashinfer_cutlass -> flashinfer.fused_moe.cutlass_fused_moe (SM120 module); min_latency_mode raises NotImplementedError on Blackwell",
           "numerics_rel_vs_float_ref": {n: r.get("numerics") for n, r in R.items() if r.get("numerics")},
           "per_tp": {}}
    for tp in (2, 4):
        get = lambda b: {x["M"]: x for x in (R.get("tp%d_%s" % (tp, b)) or {}).get("rows") or [] if "cold" in x}
        T, A, F = get("triton"), get("autotune"), get("flashinfer")
        rows = []
        for m in sorted(T):
            row = {"num_tokens": m, "what": T[m]["what"], "triton_default_ms": T[m]["cold"]["ms_med"], "triton_default_config": T[m].get("sglang_default_config")}
            if m in F:
                row["flashinfer_ms"] = F[m]["cold"]["ms_med"]
            if m in A:
                row["triton_tuned_ms"] = A[m]["cold"]["ms_med"]
                row["best_config"] = A[m].get("best_config")
            rows.append(row)
        dec = [r for r in rows if r["num_tokens"] <= 64]
        pre = [r for r in rows if r["num_tokens"] >= 2048]
        agg = lambda rs, k: round(sum(r[k] / r["triton_default_ms"] for r in rs) / len(rs), 3) if rs and all(k in r for r in rs) else None
        out["per_tp"][tp] = {"rows": rows, "mean_ratio_decode_M<=64": {"flashinfer": agg(dec, "flashinfer_ms"), "triton_tuned": agg(dec, "triton_tuned_ms")},
                             "mean_ratio_prefill_M>=2048": {"flashinfer": agg(pre, "flashinfer_ms"), "triton_tuned": agg(pre, "triton_tuned_ms")}}
    os.makedirs(C + "/profiles", exist_ok=True)
    json.dump(out, open(C + "/" + prof, "w"), ensure_ascii=False, indent=1)
    loc = lambda f, note: {"path": "outputs/roofline-moe-142/kit/bench/roofbench/" + f, "line_start": 1, "line_end": 1, "note": note}
    cmds = [{"label": "worker", "argv": ["python", "-m", "roofbench.qwworker", "<tp>", "<backend>"]}, {"label": "stage", "argv": ["python", "-m", "roofbench.qwmoe"]}]

    def rec(cid, title, summary, hyp, acc):
        p = C + "/details/%s.json" % cid
        json.dump({"change_kind": "configuration", "summary": summary[:1500], "hypothesis": hyp[:1500],
                   "benchmark": "one Qwen4-35B-A3B MoE layer, bf16, TP2/TP4 (d_ff/tp), num_tokens 1..8192, cold-L2 median of 20",
                   "accuracy": acc[:1500], "code_locations": [loc("qwworker.py", "backend call sites and timing")], "commands": cmds}, open(p, "w"), ensure_ascii=False)
        print(cid, "->", cli("evidence", "record", "--directory", C, "--candidate", cid, "--run-id", RUN, "--round", "4", "--title", title, "--details-json", p, "--profile", prof)[-100:])
    def line(tp, key):
        rows = out["per_tp"][tp]["rows"]
        return ", ".join("M%d %.3f" % (r["num_tokens"], r[key]) for r in rows if key in r and r["num_tokens"] in (1, 8, 64, 512, 2048, 8192))
    num = R["tp2_triton"]["numerics"]
    rec("qw-triton-baseline", "Baseline: sglang Triton fused MoE with the default (untuned) config", "TP2 ms: " + line(2, "triton_default_ms") + ". TP4 ms: " + line(4, "triton_default_ms") + ". No tuned config file exists for E=256 on this GPU, so sglang falls back to its default config (BLOCK 16x32x64 for small M, 64x64x32 for large M).",
        "The default config is not tuned for SM120 or for this expert count, so decode-size tokens leave bandwidth on the table.", "rel %.4f vs float reference (gate = first half of w13)" % num["triton_vs_ref_gate_first"])
    rec("qw-flashinfer-cutlass", "FlashInfer CUTLASS cutlass_fused_moe (SM120 module) via sglang's flashinfer_cutlass call", "TP2 ms: " + line(2, "flashinfer_ms") + "; mean ratio to baseline %.2f (M<=64) / %.2f (M>=2048). TP4: %.2f / %.2f. min_latency_mode is not implemented on Blackwell." % (
            out["per_tp"][2]["mean_ratio_decode_M<=64"]["flashinfer"], out["per_tp"][2]["mean_ratio_prefill_M>=2048"]["flashinfer"], out["per_tp"][4]["mean_ratio_decode_M<=64"]["flashinfer"], out["per_tp"][4]["mean_ratio_prefill_M>=2048"]["flashinfer"]),
        "The CUTLASS fused MoE on SM120 could beat the untuned Triton kernel, especially for memory-bound decode sizes.",
        "with sglang's weight order rel %.3f (wrong: the kernel treats the second half of fc1 as gate); with the halves swapped rel %.4f" % (num["flashinfer_sglang_order"], num["flashinfer_halves_swapped"]))
    rec("qw-triton-autotune", "Triton fused MoE with a per-num_tokens autotune (432 configs) for E=256, TP2/TP4", "TP2 tuned ms: " + line(2, "triton_tuned_ms") + "; mean ratio to default %.2f (M<=64) / %.2f (M>=2048). TP4: %.2f / %.2f." % (
            out["per_tp"][2]["mean_ratio_decode_M<=64"]["triton_tuned"] or 0, out["per_tp"][2]["mean_ratio_prefill_M>=2048"]["triton_tuned"] or 0,
            out["per_tp"][4]["mean_ratio_decode_M<=64"]["triton_tuned"] or 0, out["per_tp"][4]["mean_ratio_prefill_M>=2048"]["triton_tuned"] or 0),
        "A search over BLOCK_M/N/K, GROUP_M and num_stages per num_tokens finds configs that recover most of the gap to FlashInfer without changing kernels.",
        "same Triton kernels as the baseline; numerics of the best configs were checked through the timed call (same code path)")
    # decision for round 4: whichever of flashinfer / autotune is better on decode sizes (mean over TPs)
    fi = sum(v["mean_ratio_decode_M<=64"]["flashinfer"] for v in out["per_tp"].values()) / 2
    at_ = [v["mean_ratio_decode_M<=64"]["triton_tuned"] for v in out["per_tp"].values()]
    at = sum(at_) / len(at_) if all(a is not None for a in at_) else None
    if at is not None and at < fi:
        cid, why = "qw-triton-autotune", "Tuned Triton reaches %.2fx of the baseline at M<=64 vs FlashInfer %.2fx, keeps sglang's default kernel path and needs no weight-layout change." % (at, fi)
    else:
        cid, why = "qw-flashinfer-cutlass", "FlashInfer reaches %.2fx of the baseline at M<=64 (tuned Triton %s), but needs the fc1 halves swapped relative to sglang's weight order." % (fi, ("%.2fx" % at) if at else "n/a")
    cli("evidence", "decide", "--directory", C, "--candidate", cid, "--round", "4", "--outcome", "adopted")
    fip = sum(v["mean_ratio_prefill_M>=2048"]["flashinfer"] for v in out["per_tp"].values()) / 2
    atp = (sum(v["mean_ratio_prefill_M>=2048"]["triton_tuned"] for v in out["per_tp"].values()) / 2) if at is not None else None
    obs = ["FlashInfer CUTLASS runs on SM120 bf16 but treats the second half of fc1 as gate: with sglang's [w1; w3] weight order its output is wrong (rel %.2f); swapped halves give %.4f." % (num["flashinfer_sglang_order"], num["flashinfer_halves_swapped"]),
           "min_latency_mode raises NotImplementedError on Blackwell.",
           "mean latency ratio to baseline at M<=64: FlashInfer %.2f, tuned Triton %s; at M>=2048: FlashInfer %.2f, tuned Triton %s." % (fi, ("%.2f" % at) if at is not None else "n/a", fip, ("%.2f" % atp) if atp is not None else "n/a")]
    log = json.load(open(C + "/optimization-log-v1.json"))
    log["iterations"].append({"round": 4, "hypothesis": "For Qwen4-35B-A3B's MoE layer, FlashInfer's SM120 CUTLASS fused MoE or a per-shape Triton autotune beats the untuned Triton baseline.",
                              "rationale": "The baseline Triton config is not tuned for this GPU/expert count; FlashInfer claims SM120 support.",
                              "knowledge_refs": [],
                              "candidates": [{"candidate_id": "qw-triton-baseline", "option_ids": ["kernel.bf16_grouped.ragged_bmm_cutile"], "why": "sglang default path"},
                                             {"candidate_id": "qw-flashinfer-cutlass", "option_ids": ["kernel.fused_moe.cutlass_sm120"], "why": "SM120 module validated earlier"},
                                             {"candidate_id": "qw-triton-autotune", "option_ids": ["measure.l2.cold"], "why": "same kernels, tuned configs"}],
                              "observations": obs,
                              "decision": {"outcome": "adopted", "candidate_id": cid, "reason": why},
                              "next_step": "Whole-machine throughput comparison needs an sglang server with the model weights; not done in this venv."})
    log["summary"]["successes"].append({"text": "Qwen4-35B-A3B single-layer comparison recorded for TP2/TP4 with numerics.", "evidence": ["candidate:qw-triton-baseline", "candidate:qw-flashinfer-cutlass", "candidate:qw-triton-autotune"]})
    log["summary"]["failures"].append({"text": "FlashInfer cutlass_fused_moe bf16 output is wrong with sglang's weight order on flashinfer 0.7.7 (second half of fc1 is the gate).", "evidence": ["candidate:qw-flashinfer-cutlass"], "cause_stage": "validation"})
    log["summary"]["limitations"].append("The Triton baseline ran without sgl-kernel (moe_sum_reduce via sglang's Triton fallback, moe_align_block_size via sglang's JIT CUDA kernel); whole-machine throughput was not measured.")
    log["summary"]["lessons"].append("Validate the fc1 gate/up convention of a fused-MoE kernel against the framework's weight layout before trusting its speed.")
    log["search_space"]["dimensions"].append({"id": "qw.backend", "name": "Qwen4 MoE backend (TP2/TP4, MTP-shaped num_tokens)", "options": [
        {"id": "triton_default", "description": "sglang Triton fused MoE, default config", "status": "tried", "reason": "baseline"},
        {"id": "flashinfer_cutlass", "description": "cutlass_fused_moe SM120", "status": "tried", "reason": "fast but fc1 layout differs"},
        {"id": "flashinfer_min_latency", "description": "cutlass_fused_moe min_latency_mode", "status": "pruned", "reason": "NotImplementedError on Blackwell"},
        {"id": "triton_autotune", "description": "per-num_tokens config search", "status": "tried", "reason": "same kernels, tuned"}]})
    p = C + "/details/optimization-log-v2.json"
    json.dump(log, open(p, "w"), ensure_ascii=False, indent=1)
    print(cli("evidence", "log", "--directory", C, "--file", p))


if __name__ == "__main__":
    main()
