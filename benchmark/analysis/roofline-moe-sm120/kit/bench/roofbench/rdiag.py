"""rdiag: revisit the parts of the first sweep whose numbers were not trusted.

A. cute_dsl_sm12x_moe_gemm_fp8 (SM120 FP8 grouped GEMM): which row/scale padding makes it correct.
B. cutlass_fused_moe fp8: is the mismatch an fp8 saturation artefact of the test data.
C. group_gemm_mxfp4_nt_groupwise / group_gemm_mxfp8_mxfp4_nt_groupwise on SM120: layout conventions and correctness.
D. ragged_bmm: illegal-memory-access repro in one process over the T grid (last: a crash must not lose A-C).
Exactly representable operands wherever a torch reference is used. Output: results/rdiag.json
"""
import glob, json, os, sys, traceback

from roofbench import common as C

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def bad_rows(y, ref):
    err = (y.float() - ref).norm(dim=1) / (ref.norm(dim=1) + 1e-6)
    return int((err > 0.25).sum().item()), float(err.max().item())


def flush(res, name="rdiag"):
    os.makedirs(C.DIR + "/results", exist_ok=True)
    with open(C.DIR + "/results/%s.json" % name, "w") as f:
        json.dump(res, f, indent=1)


def part_a(t, fm):
    """sm12x fp8: pad each expert's rows to a multiple of p (A, indptr, a_scale all padded)."""
    import torch
    out = []
    d = 5120
    for E in (16, 64, 384):
        for T in (1, 16, 128):
            N, K = 4608, d
            b8 = torch.empty(E, N, K, device="cuda", dtype=torch.float8_e4m3fn)
            for e in range(E):
                b8[e] = (torch.randint(-4, 5, (N, K), device="cuda", dtype=torch.int8).float() / 2.0).to(torch.float8_e4m3fn)
            a8 = (torch.randint(-4, 5, (E * T, K), device="cuda", dtype=torch.int8).float() / 2.0).to(torch.float8_e4m3fn)
            a3 = a8.view(E, T, K)
            b_s = torch.ones(E, K // 128, N // 128, device="cuda")
            gs = list(range(E)) if E == 16 else sorted({0, E // 4, E // 2, 3 * E // 4, E - 1})
            for pad in (1, 8, 16, 32, 64, 128):
                rows = ((T + pad - 1) // pad) * pad
                aP = torch.zeros(E * rows, K, device="cuda", dtype=torch.float8_e4m3fn)
                aP.view(E, rows, K)[:, :T] = a3
                indptr = torch.arange(0, E + 1, device="cuda", dtype=torch.int32) * rows
                rec = dict(E=E, T=T, pad=pad, rows_per_expert=rows)
                try:
                    y = fm.cute_dsl_sm12x_moe_gemm_fp8(aP, torch.ones(K // 128, E * rows, device="cuda"), b8, b_s, indptr, tune=False)
                    bad = 0
                    mx = 0.0
                    for g in gs:
                        b_, m_ = bad_rows(y[g * rows:g * rows + T], a3[g].float() @ b8[g].float().t())
                        bad += b_
                        mx = max(mx, m_)
                    rec.update(bad_rows=bad, max_rel=round(mx, 4))
                except Exception:  # noqa
                    rec["error"] = traceback.format_exc()[-300:]
                out.append(rec)
                print("A", rec, flush=True)
                del aP
            del b8, a8
            torch.cuda.empty_cache()
    return out


def part_b(t, fm):
    import torch
    """fused MoE fp8: vary the weight magnitude so the fc2 input does / does not saturate e4m3 under scale 1.0."""
    import torch.nn.functional as F
    out = []
    d, dff, E, k, T = 5120, 2304, 384, 6, 16
    N = T * E // k
    ids = ((t.arange(N, device="cuda")[:, None] + t.arange(k, device="cuda")[None, :] * (E // k)) % E).to(torch.int32)
    wgt = t.full((N, k), 1.0 / k, device="cuda", dtype=t.float32)
    sel = t.linspace(0, N - 1, 128).long()
    for wscale in (0.5, 0.1, 0.05, 0.02):
        gen = t.Generator(device="cuda").manual_seed(1234)
        w13_8 = (t.randn(E, 2 * dff, d, generator=gen, device="cuda") * wscale).to(t.bfloat16).to(t.float8_e4m3fn)
        w2_8 = (t.randn(E, d, dff, generator=gen, device="cuda") * wscale).to(t.bfloat16).to(t.float8_e4m3fn)
        x8 = (t.randn(N, d, generator=gen, device="cuda") * 0.5).to(t.float8_e4m3fn)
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
        sat, amax = 0.0, 0.0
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
            sat += float((inter.abs() > 448).float().sum().item())
            ref.index_add_(0, rows, inter @ w2g.t() * (1.0 / k))
            refq.index_add_(0, rows, interq @ w2g.t() * (1.0 / k))
        rel = lambda a, b: round(float((a.float() - b).norm() / (b.norm() + 1e-9)), 5)
        rec = dict(wscale=wscale, max_abs_fc2_input=round(amax, 1), values_over_448=int(sat),
                   rel_vs_unquantised=rel(y[sel], ref), rel_vs_e4m3_quantised=rel(y[sel], refq))
        out.append(rec)
        print("B", rec, flush=True)
    return out


def part_c(t, fg):
    """MXFP4 grouped GEMM: find the packing / layout convention that matches a torch dequantisation."""
    out = []
    E, T, N, K = 4, 8, 4608, 5120
    M = E * T
    codes = t.randint(0, 16, (E, N, K), device="cuda", dtype=t.int64)
    tab = t.tensor(E2M1, device="cuda")
    vals = tab[codes % 8] * t.where(codes >= 8, -1.0, 1.0)
    # compare against both nibble orders of the packed bytes
    packed = codes[..., 0::2].to(t.uint8) | (codes[..., 1::2].to(t.uint8) << 4)
    swapped = codes[..., 1::2].to(t.uint8) | (codes[..., 0::2].to(t.uint8) << 4)
    val_swap = tab[swapped.long() % 8] * t.where(swapped.long() >= 8, -1.0, 1.0) * 0  # placeholder, replaced below
    lo, hi = (swapped & 0xF).long(), ((swapped >> 4) & 0xF).long()
    vs = tab[(hi % 8)] * t.where(hi >= 8, -1.0, 1.0)
    vs2 = tab[(lo % 8)] * t.where(lo >= 8, -1.0, 1.0)
    vals_swap = t.stack([vs, vs2], dim=-1).flatten(-2)
    a8 = (t.randint(-4, 5, (M, K), device="cuda", dtype=t.int8).float() / 2.0).to(t.float8_e4m3fn)
    a_ref = a8.view(E, T, K).float()
    indptr = t.arange(0, E + 1, device="cuda", dtype=t.int32) * T
    b_s = t.full((E, N, K // 32), 127, device="cuda", dtype=t.uint8)
    refs = {"low_nibble_even_k": a_ref @ vals.transpose(1, 2), "high_nibble_even_k": a_ref @ vals_swap.transpose(1, 2)}
    for fn_name in ("group_gemm_mxfp4_nt_groupwise", "group_gemm_mxfp8_mxfp4_nt_groupwise"):
        fn = getattr(fg, fn_name, None)
        if fn is None:
            out.append(dict(fn=fn_name, missing=True))
            continue
        b_col = packed.transpose(1, 2).contiguous().transpose(1, 2)
        for lay, b in (("row_major", packed), ("col_major", b_col)):
            for a_lay, a_s in (("col_major", t.full((K // 32, M), 127, device="cuda", dtype=t.uint8).t()),
                               ("row_major", t.full((M, K // 32), 127, device="cuda", dtype=t.uint8))):
                for kwargs in (dict(tile_n=128, tile_k=128, swap_ab=False), dict(tile_n=128, tile_k=128, swap_ab=True), dict(tile_n=32, tile_k=128, swap_ab=False)):
                    rec = dict(fn=fn_name, b_layout=lay, a_scale_layout=a_lay, **kwargs)
                    try:
                        y = fn(a8, b, a_s, b_s, indptr, **kwargs)
                        t.cuda.synchronize()
                        yy = y.view(E, T, N).float()
                        rel = {n: round(float((yy - r).norm() / (r.norm() + 1e-9)), 6) for n, r in refs.items()}
                        rec.update(rel=rel, y_shape=list(y.shape), finite=bool(t.isfinite(y).all().item()))
                        del y
                    except Exception:  # noqa
                        rec["error"] = traceback.format_exc()[-350:]
                    out.append(rec)
                    print("C", json.dumps(rec)[:420], flush=True)
                    t.cuda.empty_cache()
    return out


def part_d(t, fg):
    import torch
    """ragged_bmm over the T grid in one process, DeepSeek-V4.1 bf16 shapes."""
    E, N, K = 384, 4608, 5120
    done = []
    wb = (torch.randn(E, N, K, device="cuda") * 0.05).bfloat16()
    for T in C.T_GRID:
        M = E * T
        x = (torch.randn(M, K, device="cuda") * 0.5).bfloat16()
        indptr = torch.arange(0, M + 1, T, device="cuda", dtype=torch.int32)
        print("D ragged_bmm T", T, "M", M, flush=True)
        fg.ragged_bmm(x, wb, indptr, T)
        torch.cuda.synchronize()
        done.append(T)
        with open(C.DIR + "/results/ragged_repro_progress.json", "w") as f:
            json.dump(done, f)
        del x
        torch.cuda.empty_cache()
    return done


def main():
    import torch
    import flashinfer.gemm as fg
    import flashinfer.fused_moe as fm
    res = {}
    try:
        prev = {}
        if os.path.isfile(C.DIR + "/results/rdiag.json") and os.environ.get("ROOF142_RDIAG_A") != "1":
            with open(C.DIR + "/results/rdiag.json") as f:   # part A is already measured; skip the 3-minute rerun
                prev = json.load(f)
        res.update({k: v for k, v in prev.items() if k == "sm12x_padding"})
        res["sm12x_padding"] = prev.get("sm12x_padding", part_a(torch, fm))
    except Exception:  # noqa
        res["sm12x_padding_error"] = traceback.format_exc()[-900:]
    flush(res)
    try:
        res["fused_moe_fp8"] = part_b(torch, fm)
    except Exception:  # noqa
        res["fused_moe_fp8_error"] = traceback.format_exc()[-900:]
    flush(res)
    try:
        res["mxfp4_grouped"] = part_c(torch, fg)
    except Exception:  # noqa
        res["mxfp4_grouped_error"] = traceback.format_exc()[-900:]
    flush(res)
    print("rdiag.json written", flush=True)
    import flashinfer
    base = os.path.dirname(flashinfer.__file__)
    out = C.DIR + "/results/src3"
    os.makedirs(out, exist_ok=True)
    for sub in ("fused_moe/cute_dsl/blackwell_sm12x/_moe_utils", "fused_moe/cute_dsl/_moe_utils", "quantization"):
        for p in sorted(glob.glob(os.path.join(base, sub, "*.py"))):
            with open(p) as fi, open(os.path.join(out, sub.replace("/", "__") + "__" + os.path.basename(p)), "w") as fo:
                fo.write(fi.read())
    try:  # last: a CUDA illegal address here poisons the context
        res["ragged_crash_repro"] = part_d(torch, fg)
    except Exception:  # noqa
        res["ragged_crash_repro"] = "crash: " + traceback.format_exc()[-400:]
    flush(res)
    print("ragged repro", res["ragged_crash_repro"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
