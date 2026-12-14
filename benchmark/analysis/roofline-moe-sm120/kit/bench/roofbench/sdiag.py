"""sdiag: where does FlashInfer cute_dsl_sm12x_moe_gemm_fp8 (SM120 FP8 grouped GEMM) return wrong rows?

Exactly representable fp8 operands (k/2 with |k|<=4) so the float reference is exact: any row off by more than
0.25 relative error is a kernel defect under this call pattern, not rounding. Per (N, K, E, T) it reports how
many groups have wrong rows, which ones, and where inside the group. Output: results/sdiag.json
"""
import inspect, json, sys, traceback

from roofbench import common as C

SHAPES = {"dsv_w13": (4608, 5120), "dsv_w2": (5120, 2304), "qwen_w13": (1024, 2048), "qwen_w2": (512, 2048)}


def main():
    import torch
    import flashinfer.fused_moe as fm
    mod = inspect.getmodule(fm.cute_dsl_sm12x_moe_gemm_fp8)
    t = torch
    dev = "cuda"
    res = {"tiles": str(getattr(getattr(mod, "CuteDslSm120GroupedFp8Op", object), "TILES", None)), "cases": []}
    for name, (N, K) in SHAPES.items():
        kb, nb = K // 128, N // 128
        for E in (16, 32, 64, 128, 256, 384):
            b8 = torch.empty(E, N, K, device=dev, dtype=torch.float8_e4m3fn)
            for e in range(E):  # expert at a time: randint would need 72 GB in int64
                b8[e] = (torch.randint(-4, 5, (N, K), device=dev, dtype=torch.int8).float() / 2.0).to(torch.float8_e4m3fn)
            b_s = torch.ones(E, kb, nb, device=dev)
            for T in (1, 8, 16, 64, 128, 1024):
                M = E * T
                a8 = (torch.randint(-4, 5, (M, K), device=dev) / 2.0).to(torch.float8_e4m3fn)
                a_s = torch.ones(kb, M, device=dev)
                indptr = torch.arange(0, M + 1, T, device=dev, dtype=torch.int32)
                try:
                    tile = mod.select_tile(total_rows=M, n=N, k=K, num_experts=E, num_sms=110)
                    y = fm.cute_dsl_sm12x_moe_gemm_fp8(a8, a_s, b8, b_s, indptr, tune=False)
                    t.cuda.synchronize()
                    bad_g, rows_lo, rows_hi = [], set(), set()
                    for g in range(E):
                        sl = slice(g * T, (g + 1) * T)
                        ref = a8[sl].float() @ b8[g].float().t()
                        err = (y[sl].float() - ref).norm(dim=1) / (ref.norm(dim=1) + 1e-6)
                        bad = (err > 0.25).nonzero(as_tuple=True)[0]
                        if bad.numel():
                            bad_g.append(g)
                            rows_lo.update(bad.tolist())
                    case = dict(shape=name, N=N, K=K, E=E, T=T, M=M, tile=list(tile), bad_groups=len(bad_g),
                                first_bad=(bad_g[0] if bad_g else None), last_bad=(bad_g[-1] if bad_g else None),
                                bad_row_min=(min(rows_lo) if rows_lo else None), bad_row_max=(max(rows_lo) if rows_lo else None))
                except Exception:  # noqa
                    case = dict(shape=name, N=N, K=K, E=E, T=T, error=traceback.format_exc()[-500:])
                res["cases"].append(case)
                print("SDIAG", json.dumps(case)[:300], flush=True)
                del a8, a_s, indptr
            del b8, b_s
            t.cuda.empty_cache()
    with open(C.DIR + "/results/sdiag.json", "w") as f:
        json.dump(res, f)
    print("sdiag.json written", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
