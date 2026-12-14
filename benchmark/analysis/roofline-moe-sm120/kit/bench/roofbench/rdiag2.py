"""rdiag2: (B) fused MoE fp8 saturation check, (C2) MXFP4 grouped GEMM conventions using FlashInfer's own
mxfp4_quantize / mxfp4_dequantize so the packed weights and scales are exactly what the kernels expect.
Output: results/rdiag2.json
"""
import json, os, sys, traceback

from roofbench import common as C


def flush(res):
    os.makedirs(C.DIR + "/results", exist_ok=True)
    with open(C.DIR + "/results/rdiag2.json", "w") as f:
        json.dump(res, f, indent=1)


def part_b(t, fm):
    import torch.nn.functional as F
    out = []
    d, dff, E, k, T = 5120, 2304, 384, 6, 16
    N = T * E // k
    ids = ((t.arange(N, device="cuda")[:, None] + t.arange(k, device="cuda")[None, :] * (E // k)) % E).to(t.int32)
    wgt = t.full((N, k), 1.0 / k, device="cuda", dtype=t.float32)
    sel = t.linspace(0, N - 1, 128).long()
    for wscale in (0.5, 0.1, 0.05, 0.02):
        gen = t.Generator(device="cuda").manual_seed(1234)
        w13_8 = (t.randn(E, 2 * dff, d, generator=gen, device="cuda", dtype=t.bfloat16) * wscale).to(t.float8_e4m3fn)
        w2_8 = (t.randn(E, d, dff, generator=gen, device="cuda", dtype=t.bfloat16) * wscale).to(t.float8_e4m3fn)
        x8 = (t.randn(N, d, generator=gen, device="cuda", dtype=t.bfloat16) * 0.5).to(t.float8_e4m3fn)
        oe, o = t.ones(E, device="cuda"), t.ones((), device="cuda")
        y = None
        for scales in ([oe, o, oe, o], [oe, o, o, o]):
            try:
                res = fm.cutlass_fused_moe(x8, ids, wgt, w13_8, w2_8, t.bfloat16, scales)
                items = [v for v in (res if isinstance(res, (list, tuple)) else [res]) if isinstance(v, t.Tensor)]
                if items:
                    y = items[0]
                    break
            except Exception:  # noqa
                pass
        if y is None:
            out.append(dict(wscale=wscale, error="no working scale list"))
            continue
        xf = x8[sel].float()
        ref, refq = t.zeros(sel.numel(), d, device="cuda"), t.zeros(sel.numel(), d, device="cuda")
        sat, amax = 0, 0.0
        for g in range(E):
            hit = (ids[sel] == g).nonzero()
            if hit.numel() == 0:
                continue
            rows = hit[:, 0]
            h = xf[rows]
            w13g, w2g = w13_8[g].float(), w2_8[g].float()
            inter = F.silu(h @ w13g[dff:].t()) * (h @ w13g[:dff].t())   # kernel order [up; gate]
            interq = inter.to(t.float8_e4m3fn).float()
            amax = max(amax, float(inter.abs().max().item()))
            sat += int((inter.abs() > 448).sum().item())
            ref.index_add_(0, rows, inter @ w2g.t() * (1.0 / k))
            refq.index_add_(0, rows, interq @ w2g.t() * (1.0 / k))
        rel = lambda a, b: round(float((a.float() - b).norm() / (b.norm() + 1e-9)), 5)
        rec = dict(wscale=wscale, max_abs_fc2_input=round(amax, 1), values_over_448=sat,
                   rel_vs_unquantised=rel(y[sel], ref), rel_vs_e4m3_quantised=rel(y[sel], refq))
        out.append(rec)
        print("B", rec, flush=True)
        del w13_8, w2_8
        t.cuda.empty_cache()
    return out


def part_c2(t, fg, fq):
    out = {"quantize": None, "cases": []}
    E, T, N, K = 4, 8, 4608, 5120
    M = E * T
    lay = getattr(fq, "SfLayout", None)
    linear = getattr(lay, "layout_linear", None) if lay is not None else None
    try:
        gen = t.Generator(device="cuda").manual_seed(7)
        w = (t.randn(E, N, K, generator=gen, device="cuda") * 0.5).bfloat16()
        ps, ss, ref = [], [], []
        for g in range(E):
            p, s = fq.mxfp4_quantize(w[g], sfLayout=linear)
            ps.append(p.view(N, K // 2).to(t.uint8))
            ss.append(s.view(N, K // 32).to(t.uint8))
            ref.append(fq.mxfp4_dequantize(ps[-1], ss[-1], linear).float().cuda())
        out["quantize"] = {"ok": True, "scale_shape": list(ss[0].shape), "packed_shape": list(ps[0].shape),
                           "scale_values": sorted(set(ss[0].flatten().tolist()))[:8]}
        b_row = t.stack(ps)
        b_s = t.stack(ss)
        refs = t.stack(ref)
    except Exception:  # noqa
        out["quantize"] = {"ok": False, "error": traceback.format_exc()[-700:]}
        return out
    a8 = (t.randint(-4, 5, (M, K), device="cuda", dtype=t.int64) / 2.0).to(t.float8_e4m3fn)
    a_ref = a8.view(E, T, K).float()
    ref_y = a_ref @ refs.transpose(1, 2)
    indptr = t.arange(0, E + 1, device="cuda", dtype=t.int32) * T
    b_col = b_row.transpose(1, 2).contiguous().transpose(1, 2)
    for fn_name in ("group_gemm_mxfp4_nt_groupwise", "group_gemm_mxfp8_mxfp4_nt_groupwise"):
        fn = getattr(fg, fn_name, None)
        if fn is None:
            out["cases"].append(dict(fn=fn_name, missing=True))
            continue
        for lay_b, b in (("row_major", b_row), ("col_major", b_col)):
            for a_lay, a_s in (("col_major", t.full((K // 32, M), 127, device="cuda", dtype=t.uint8).t()),
                               ("row_major", t.full((M, K // 32), 127, device="cuda", dtype=t.uint8))):
                for kwargs in (dict(tile_n=128, tile_k=128, swap_ab=False), dict(tile_n=128, tile_k=128, swap_ab=True),
                               dict(tile_n=64, tile_k=128, swap_ab=False), dict(tile_n=32, tile_k=128, swap_ab=False)):
                    rec = dict(fn=fn_name[10:], b_layout=lay_b, a_scale_layout=a_lay, **kwargs)
                    try:
                        y = fn(a8, b, a_s, b_s, indptr, **kwargs)
                        t.cuda.synchronize()
                        yy = y.view(E, T, N).float()
                        rec.update(rel=round(float((yy - ref_y).norm() / (ref_y.norm() + 1e-9)), 6),
                                   finite=bool(t.isfinite(yy).all().item()), y_absmax=round(float(yy.abs().max().item()), 1), ref_absmax=round(float(ref_y.abs().max().item()), 1))
                        del y
                    except Exception:  # noqa
                        rec["error"] = traceback.format_exc()[-250:]
                    out["cases"].append(rec)
                    print("C2", json.dumps(rec)[:360], flush=True)
                    t.cuda.empty_cache()
    return out


def main():
    import torch
    import flashinfer.gemm as fg
    import flashinfer.fused_moe as fm
    import flashinfer.quantization as fq
    res = {}
    try:
        res["fused_moe_fp8"] = part_b(torch, fm)
    except Exception:  # noqa
        res["fused_moe_fp8_error"] = traceback.format_exc()[-900:]
    flush(res)
    try:
        res["mxfp4"] = part_c2(torch, fg, fq)
    except Exception:  # noqa
        res["mxfp4_error"] = traceback.format_exc()[-900:]
    flush(res)
    print("rdiag2.json written", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
