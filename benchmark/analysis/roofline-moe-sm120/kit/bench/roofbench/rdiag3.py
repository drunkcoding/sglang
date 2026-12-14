"""rdiag3: can any pip-FlashInfer kernel on SM120 evaluate MXFP4 weights correctly?
 1. group_gemm_mxfp4_nt_groupwise / ..._mxfp8_mxfp4: realistic sizes (rows >= tile_m), padded scales, both scale layouts
 2. cute_dsl_sm12x_moe_gemm_mxfp8_mxfp4 (SM12x grouped W4A8)
 3. b12x_fused_moe (W4A16 fused MoE)
Weights come from FlashInfer's own mxfp4_quantize; the reference is a float matmul against mxfp4_dequantize.
Output: results/rdiag3.json
"""
import inspect, json, os, sys, traceback

from roofbench import common as C


def flush(res):
    os.makedirs(C.DIR + "/results", exist_ok=True)
    with open(C.DIR + "/results/rdiag3.json", "w") as f:
        json.dump(res, f, indent=1)


def bad(y, ref):
    err = (y.float() - ref).norm(dim=-1) / (ref.norm(dim=-1) + 1e-6)
    return dict(rel=round(float((y.float() - ref).norm() / (ref.norm() + 1e-9)), 5), bad_rows=int((err > 0.25).sum().item()),
                finite=bool(torch_isfinite(y)))


def torch_isfinite(y):
    import torch
    return torch.isfinite(y.float()).all().item()


def main():
    import torch
    import flashinfer.gemm as fg
    import flashinfer.fused_moe as fm
    import flashinfer.quantization as fq
    t = torch
    linear = getattr(getattr(fq, "SfLayout", None), "layout_linear", None)
    res = {"kernels": {}, "cases": []}
    res["kernels"]["sm12x_mxfp8_sig"] = str(inspect.signature(fm.cute_dsl_sm12x_moe_gemm_mxfp8_mxfp4)) if hasattr(fm, "cute_dsl_sm12x_moe_gemm_mxfp8_mxfp4") else "missing"
    E, N, K = 4, 4608, 5120
    gen = t.Generator(device="cuda").manual_seed(7)
    w = (t.randn(E, N, K, generator=gen, device="cuda") * 0.5).bfloat16()
    ps, ss, ref = [], [], []
    for g in range(E):
        p, s = fq.mxfp4_quantize(w[g], sfLayout=linear)
        ps.append(p.view(N, K // 2).to(t.uint8))
        ss.append(s.view(N, K // 32).to(t.uint8))
        ref.append(fq.mxfp4_dequantize(ps[-1], ss[-1], linear).float().cuda())
    b_row, b_s, refs = t.stack(ps), t.stack(ss), t.stack(ref)

    def run(name, fn):
        rec = {"name": name}
        try:
            rec.update(fn())
        except Exception:  # noqa
            rec["error"] = traceback.format_exc()[-260:]
        res["cases"].append(rec)
        print("R3", json.dumps(rec)[:420], flush=True)
        t.cuda.empty_cache()

    for T in (128, 256, 512):
        M = E * T
        a8 = (t.randint(-4, 5, (M, K), device="cuda", dtype=t.int64) / 2.0).to(t.float8_e4m3fn)
        a3 = a8.view(E, T, K)
        ref_y = a3.float() @ refs.transpose(1, 2)
        indptr = t.arange(0, E + 1, device="cuda", dtype=t.int32) * T
        for fn_name in ("group_gemm_mxfp4_nt_groupwise", "group_gemm_mxfp8_mxfp4_nt_groupwise"):
            fn = getattr(fg, fn_name)
            for a_lay, a_s in (("col_major", t.full((K // 32, M), 127, device="cuda", dtype=t.uint8).t()),
                               ("row_major", t.full((M, K // 32), 127, device="cuda", dtype=t.uint8))):
                for kw in (dict(tile_n=128, tile_k=128, swap_ab=False), dict(tile_n=128, tile_k=256, swap_ab=False), dict(tile_n=128, tile_k=128, swap_ab=True)):

                    def call(fn=fn, a_s=a_s, kw=kw):
                        y = fn(a8, b_row, a_s, b_s, indptr, **kw).view(E, T, N)
                        t.cuda.synchronize()
                        return {**bad(y, ref_y), "T": T, "fn": fn_name[10:], "a_scale": a_lay, **kw}
                    run("mxfp4_grouped", call)
        del a8
    for T in (16, 128):
        M = E * T
        a8 = (t.randint(-4, 5, (M, K), device="cuda", dtype=t.int64) / 2.0).to(t.float8_e4m3fn)
        a3 = a8.view(E, T, K)
        ref_y = a3.float() @ refs.transpose(1, 2)
        indptr = t.arange(0, E + 1, device="cuda", dtype=t.int32) * T
        if hasattr(fm, "cute_dsl_sm12x_moe_gemm_mxfp8_mxfp4"):
            for a_sl, a_s in (("km", t.full((K // 32, M), 127, device="cuda", dtype=t.uint8)), ("mk", t.full((M, K // 32), 127, device="cuda", dtype=t.uint8))):
                def call2(a_s=a_s, a_sl=a_sl):
                    y = fm.cute_dsl_sm12x_moe_gemm_mxfp8_mxfp4(a8, a_s, b_row, b_s, indptr, tune=False).view(E, T, N)
                    t.cuda.synchronize()
                    return {**bad(y, ref_y), "T": T, "fn": "sm12x_mxfp8_mxfp4", "a_scale": a_sl}
                run("sm12x_mxfp8_mxfp4", call2)
        del a8
    # b12x fused MoE (W4A16): top-1 routing with one expert per token, T tokens per expert
    try:
        sig = str(inspect.signature(fm.b12x_fused_moe))
    except Exception:  # noqa
        sig = "missing"
    res["kernels"]["b12x_sig"] = sig
    print("b12x sig", sig[:600], flush=True)
    flush(res)
    print("rdiag3.json written", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
