"""qwworker: one backend of the Qwen4-35B-A3B MoE-layer comparison, on one GPU.

usage: python -m roofbench.qwworker <tp> <backend>   (backend: triton | flashinfer | flashinfer_minlat | autotune)
Shapes: E=256, d=2048, d_ff=512, top-8; TP shards d_ff (w13 [E, 2*d_ff/tp, d], w2 [E, d, d_ff/tp]).
  triton          sglang fused_moe Triton kernels with sglang's default (untuned) config  = current baseline
  flashinfer      sglang's flashinfer_cutlass runner call: flashinfer.fused_moe.cutlass_fused_moe (SM120 module)
  flashinfer_minlat  same with min_latency_mode=True
  autotune        Triton with the best config of a per-num_tokens search (override_config), measured afterwards
Output: results/qwmoe_tp<tp>_<backend>.json
"""
import json, os, sys, time, traceback

import torch

from roofbench import common as C

E, D, DFF, K = 256, 2048, 512, 8
M_GRID = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
# how num_tokens arises in serving: batch x (draft tokens + 1) for speculative decoding (MTP), or plain decode
MTP_MAP = {1: "B=1, no draft", 2: "B=1 x2 or B=2 no draft", 4: "B=1 x4 / B=2 x2 / B=4", 8: "B=2 x4 / B=4 x2 / B=8",
           16: "B=4 x4 / B=8 x2 / B=16", 32: "B=8 x4 / B=16 x2 / B=32", 64: "B=16 x4 / B=32 x2 / B=64",
           128: "B=32 x4 / B=64 x2 / B=128", 256: "B=64 x4 / B=128 x2 / B=256", 512: "B=128 x4 / B=256 x2",
           1024: "B=256 x4", 2048: "prefill chunk / large batch", 4096: "prefill chunk", 8192: "prefill chunk"}


def nexp2(n):
    return 1 << (n - 1).bit_length()


def timeit(fn, flusher, reps=20, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    for _ in range(reps):
        flusher.flush()
        torch.cuda.synchronize()
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    ts.sort()
    return {"ms_med": round(ts[len(ts) // 2], 5), "ms_min": round(ts[0], 5), "ms_p90": round(ts[(9 * reps) // 10], 5)}


def search_space():
    out = []
    for bm in (16, 32, 64, 128):
        for bn in (32, 64, 128, 256):
            for bk in (64, 128, 256):
                for g in (1, 16, 32):
                    for ns in (2, 3, 4):
                        out.append({"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk, "GROUP_SIZE_M": g,
                                    "num_warps": 4 if bm < 64 else 8, "num_stages": ns})
    return out


def main():
    tp, backend = int(sys.argv[1]), sys.argv[2]
    import flashinfer.fused_moe as fm_infer
    from flashinfer.fused_moe import ActivationType
    from collections import namedtuple
    StandardTopKOutput = namedtuple("StandardTopKOutput", "topk_weights topk_ids router_logits")  # same field order as sglang's type

    if os.environ.get("ROOF142_QW_MGRID"):
        M_GRID[:] = [int(v) for v in os.environ["ROOF142_QW_MGRID"].split(",")]
    from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
    import sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe as tmod
    ctx = {}
    try:  # without the real sgl-kernel wheel, route moe_align_block_size to sglang's own JIT CUDA kernel (same algorithm as the AOT one)
        import sglang.kernels.ops.moe as skm
        import sglang.kernels.ops.moe.moe_align as jma
        _gk0 = skm.get_kernel

        def _get_kernel(op, backend=None):
            if op == "moe.moe_align_block_size":
                return jma.moe_align_block_size
            return _gk0(op, backend)
        skm.get_kernel = _get_kernel
        ctx["moe_align"] = "sglang JIT CUDA kernel (sglang.kernels.ops.moe.moe_align)"
    except Exception:  # noqa
        ctx["moe_align_error"] = traceback.format_exc()[-500:]
    try:  # sglang 1.0.0 reads server config through a process-wide RuntimeContext; publish defaults so the kernels run standalone
        from sglang.srt.server_args import ServerArgs
        from sglang.srt.runtime_context import get_context
        sa = ServerArgs(model_path="qwen4-35b-a3b-shape-only", trust_remote_code=False)
        get_context().set_server_args(sa)
        ctx["server_args"] = "published"
        try:
            ctx["runner_backend"] = str(get_context().config_bag("exec").moe.runner_backend)
        except Exception:  # noqa
            pass
    except Exception:  # noqa
        ctx["server_args_error"] = traceback.format_exc()[-700:]
    fused_moe = tmod.fused_moe
    from sglang.srt.layers.moe.moe_runner.triton_utils import override_config  # sglang's own tuning hook (sets the Triton kernel config)
    dffr = DFF // tp
    gen = torch.Generator(device="cuda").manual_seed(1234)
    w13 = (torch.randn(E, 2 * dffr, D, generator=gen, device="cuda") * 0.05).bfloat16()   # sglang order: [w1 gate; w3 up]
    w2 = (torch.randn(E, D, dffr, generator=gen, device="cuda") * 0.05).bfloat16()
    flusher = C.Flusher(torch)
    cfg_note = {}
    try:
        cfn = getattr(tmod, "try_get_optimal_moe_config", None)
        if cfn is not None:
            import inspect
            cfg_note["try_get_optimal_moe_config_sig"] = str(inspect.signature(cfn))
    except Exception:  # noqa
        pass
    res = {"tp": tp, "backend": backend, "sglang": __import__("sglang").__version__, "flashinfer": __import__("flashinfer").__version__,
           "torch": torch.__version__, "weights": {"w13": list(w13.shape), "w2": list(w2.shape), "topk": K}, "rows": [], "notes": cfg_note, "context": ctx}

    def inputs(M, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        x = (torch.randn(M, D, generator=g, device="cuda") * 0.5).bfloat16()
        logits = torch.randn(M, E, generator=g, device="cuda")
        pw, pi = torch.topk(torch.softmax(logits, -1), K, dim=-1)
        pw = pw / pw.sum(-1, keepdim=True)
        return x, StandardTopKOutput(pw.to(torch.float32), pi.to(torch.int32), logits)

    def run_triton(x, tk):
        return fused_moe(x, w13, w2, tk)

    def run_fi(x, tk, minlat=False, swap=False, out=None):
        w = w13 if not swap else torch.cat([w13[:, dffr:], w13[:, :dffr]], dim=1).contiguous()
        if out is None:
            out = torch.empty(x.shape[0], D, dtype=torch.bfloat16, device="cuda")
        r = fm_infer.cutlass_fused_moe(
            output=out, input=x, token_selected_experts=tk.topk_ids.to(torch.int32), token_final_scales=tk.topk_weights.to(torch.float32),
            fc1_expert_weights=w, fc2_expert_weights=w2, output_dtype=torch.bfloat16, input_sf=None, quant_scales=[None] * 4,
            swiglu_alpha=None, swiglu_beta=None, swiglu_limit=None, ep_size=1, ep_rank=0, tp_size=tp, tp_rank=0,
            tune_max_num_tokens=nexp2(x.shape[0]), activation_type=ActivationType.Swiglu, enable_alltoall=False,
            min_latency_mode=minlat)
        return r[0] if isinstance(r, (list, tuple)) else r

    # ---------------- numerical check against a float reference with sglang's convention (gate = first half of w13)
    import torch.nn.functional as F
    M0 = 64

    def check_against_ref(call, seed):
        """call(x, topk) -> output; each backend gets its own fresh inputs (the Triton path renormalises topk weights in place)."""
        import torch.nn.functional as F
        x0, tk0 = inputs(M0, seed)
        ref = torch.zeros(M0, D, device="cuda")
        xf = x0.float()
        for e in range(E):
            hit = (tk0.topk_ids == e).nonzero()
            if hit.numel() == 0:
                continue
            rows, j = hit[:, 0], hit[:, 1]
            h = xf[rows]
            w13e, w2e = w13[e].float(), w2[e].float()
            o = (F.silu(h @ w13e[:dffr].t()) * (h @ w13e[dffr:].t())) @ w2e.t()
            ref.index_add_(0, rows, o * tk0.topk_weights[rows, j][:, None])
        y = call(x0, tk0)
        torch.cuda.synchronize()
        return round(float((y.float() - ref).norm() / (ref.norm() + 1e-9)), 5)

    checks = {}
    for name, call, seed in (("triton_vs_ref_gate_first", run_triton, 11), ("flashinfer_sglang_order", lambda x, tk: run_fi(x, tk), 12),
                             ("flashinfer_halves_swapped", lambda x, tk: run_fi(x, tk, swap=True), 13)):
        try:
            checks[name] = check_against_ref(call, seed)
        except Exception:  # noqa
            checks[name + "_error"] = traceback.format_exc()[-400:]
    res["numerics"] = checks
    print("QW", tp, backend, "numerics", json.dumps(checks)[:600], flush=True)

    # ---------------- timings
    if backend == "autotune":
        if override_config is None:
            res["error"] = "override_config not importable"
        else:
            space = search_space()
            res["search_space_size"] = len(space)
            best_all = {}
            for M in M_GRID:
                x, tk = inputs(M, M + 7)
                best, tried, t0 = (float("inf"), None), 0, time.time()
                for cfg in space:
                    try:
                        with override_config(cfg):
                            for _ in range(2):
                                fused_moe(x, w13, w2, tk)
                            torch.cuda.synchronize()
                            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
                            flusher.flush()
                            torch.cuda.synchronize()
                            e0.record()
                            for _ in range(10):
                                fused_moe(x, w13, w2, tk)
                            e1.record()
                            torch.cuda.synchronize()
                            t = e0.elapsed_time(e1) / 10
                            tried += 1
                            if t < best[0]:
                                best = (t, cfg)
                    except Exception:  # noqa
                        continue
                best_all[M] = best
                cfg = best[1] or {}
                r = {"M": M, "what": MTP_MAP[M], "best_config": cfg, "tuned_ms": round(best[0], 5), "configs_ok": tried, "search_sec": round(time.time() - t0, 1)}
                try:
                    with override_config(cfg):
                        r["cold"] = timeit(lambda: run_triton(x, tk), flusher)
                except Exception:  # noqa
                    r["error"] = traceback.format_exc()[-400:]
                res["rows"].append(r)
                print("QW", tp, backend, json.dumps(r)[:400], flush=True)
                with open(C.DIR + "/results/qwmoe_tp%d_%s.json" % (tp, backend), "w") as f:
                    json.dump(res, f, indent=1)
    else:
        for M in M_GRID:
            x, tk = inputs(M, M + 7)
            r = {"M": M, "what": MTP_MAP[M], "flops": 2 * M * K * 3 * D * dffr, "weight_bytes": E * 3 * D * dffr * 2}
            try:
                import sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config as tc
                cfgs = tc.try_get_optimal_moe_config(w13.shape, w2.shape, K, "float32", M) if False else tc.try_get_optimal_moe_config(tuple(w13.shape), tuple(w2.shape), K, None, M)
                r["sglang_default_config"] = cfgs if isinstance(cfgs, dict) else str(cfgs)[:200]
            except Exception:  # noqa
                r["sglang_default_config"] = "n/a: " + traceback.format_exc()[-200:]
            try:
                if backend == "triton":
                    r["cold"] = timeit(lambda: run_triton(x, tk), flusher)
                else:
                    r["cold"] = timeit(lambda: run_fi(x, tk, minlat=(backend == "flashinfer_minlat")), flusher)
                r["TFLOPs"] = round(r["flops"] / (r["cold"]["ms_med"] * 1e-3) / 1e12, 1)
                r["GBps_weights"] = round(r["weight_bytes"] / (r["cold"]["ms_med"] * 1e-3) / 1e9, 1)
            except Exception:  # noqa
                r["error"] = traceback.format_exc()[-500:]
            res["rows"].append(r)
            print("QW", tp, backend, json.dumps(r)[:300], flush=True)
            with open(C.DIR + "/results/qwmoe_tp%d_%s.json" % (tp, backend), "w") as f:
                json.dump(res, f, indent=1)
    print("WORKER_DONE", tp, backend, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
