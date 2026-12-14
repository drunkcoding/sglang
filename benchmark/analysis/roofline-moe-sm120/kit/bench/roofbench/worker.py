"""Per-worker sweep: one GPU, one (model, dtype), fake weights.

Output: results/sweep_<model>_<dtype>_r<replica>.json. For every T (tokens per expert) and kernel:
cold-L2 (HBM) and hot-L2 latency, FLOP/byte accounting, and a sampled semantic check vs a torch reference.
"""
import json, os, sys, traceback

import torch

from roofbench import common as C

LOG = print
# one process per chunk: a CUDA illegal-address failure in one T point must not take the rest down
CHUNKS = {"c0": [T for T in C.T_GRID if T <= 1024], "c1": [1536], "c2": [2048]}


def as_tensor(y):
    import torch
    if isinstance(y, torch.Tensor):
        return y, None
    if isinstance(y, (list, tuple)):
        for item in y:
            if isinstance(item, torch.Tensor):
                return item, "returned %s[%d tensors]" % (type(y).__name__, len(y))
        return None, "returned %s without tensors" % (type(y).__name__,)
    info = "type=%s attrs=%s" % (type(y).__name__, [a for a in dir(y) if not a.startswith("_")][:30])
    for a in ("value", "tensor", "result", "out", "output"):
        v = getattr(y, a, None)
        if isinstance(v, torch.Tensor):
            return v, info
    return None, info


class Bench:
    def __init__(self, torch, model, dt, full_checks=True):
        import flashinfer.gemm as fg
        import flashinfer.fused_moe as fm
        self.t, self.fg, self.fm = torch, fg, fm
        m = C.MODELS[model]
        self.name, self.d, self.dff, self.E, self.k = m["name"], m["d"], m["dff"], m["E"], m["k"]
        self.dt, self.s = dt, C.SW[dt]
        gen = torch.Generator(device="cuda").manual_seed(1234)

        def weights(shape):
            """Fake weights, generated per expert in bf16 (never materialised in fp32: DSV4.1 is 36 GB in fp32)."""
            w = torch.empty(shape, dtype=torch.bfloat16, device="cuda")
            for i in range(shape[0]):
                w[i].normal_(0.0, 1.0, generator=gen)
            w.mul_(0.5)
            if dt == "fp8":
                w = w.clamp(-4, 4).to(torch.float8_e4m3fn)
                torch.cuda.empty_cache()
            return w
        self.w13, self.w2 = weights((self.E, 2 * self.dff, self.d)), weights((self.E, self.d, self.dff))
        self.flusher = C.Flusher(torch)
        self.phys = os.environ.get("ROOF142_PHYS", "?")
        self.one = torch.ones((), device="cuda")
        self.full_checks = full_checks

    def x(self, rows, k):
        t = self.t
        v = torch.randn(rows, k, device="cuda") * 0.5
        return v.bfloat16() if self.dt == "bf16" else v.to(torch.float8_e4m3fn)

    def check(self, y, x, w, T, groups=3):
        """Rows of a few groups vs a float reference. bad_frac is a semantic/padding indicator, not accuracy."""
        gs = sorted({0, self.E // 2, self.E - 1})
        bad = n = 0.0
        meds, mx = [], []
        for g in gs:
            sl = slice(g * T, (g + 1) * T)
            b, md, m = C.row_bad_frac(y[sl], x[sl].float() @ w[g].float().t())
            bad += b * T
            n += T
            meds.append(md)
            mx.append(m)
        return dict(bad_frac=round(bad / n, 4), med=round(max(meds), 4), max=round(max(mx), 4))

    def ops(self, T):
        """List of (name, fn, flops, check(y)). Two weight matrices of the expert FFN are timed as separate ops."""
        t = self.t
        s, d, dff, E = self.s, self.d, self.dff, self.E
        out = []
        x1, x2 = self.x(T, d), self.x(T, dff)
        if self.dt == "bf16":
            o1, o2 = t.empty(T, 2 * dff, dtype=t.bfloat16, device="cuda"), t.empty(T, d, dtype=t.bfloat16, device="cuda")
            out.append(("dense_w13", lambda: t.mm(x1, self.w13[0].t(), out=o1), 2 * T * d * 2 * dff, (T, d, 2 * dff)))
            out.append(("dense_w2", lambda: t.mm(x2, self.w2[0].t(), out=o2), 2 * T * dff * d, (T, dff, d)))
        else:
            out.append(("dense_w13", lambda: t._scaled_mm(x1, self.w13[0].t(), scale_a=self.one, scale_b=self.one, out_dtype=t.bfloat16), 2 * T * d * 2 * dff, (T, d, 2 * dff)))
            out.append(("dense_w2", lambda: t._scaled_mm(x2, self.w2[0].t(), scale_a=self.one, scale_b=self.one, out_dtype=t.bfloat16), 2 * T * dff * d, (T, dff, d)))
        return out

    def grouped(self, T, which):
        """FlashInfer grouped GEMM: E groups x T rows. One weight matrix at a time so the largest case fits in HBM."""
        t = self.t
        s, d, dff, E = self.s, self.d, self.dff, self.E
        M = E * T
        indptr = t.arange(0, M + 1, T, device="cuda", dtype=t.int32)
        kb = d // 128
        if which == "w13":
            x, w, a_s, b_s, k_, n_ = self.x(M, d), self.w13, t.ones(kb, M, device="cuda"), t.ones(E, kb, 2 * dff // 128, device="cuda"), d, 2 * dff
        else:
            x, w, a_s, b_s, k_, n_ = self.x(M, dff), self.w2, t.ones(dff // 128, M, device="cuda"), t.ones(E, dff // 128, d // 128, device="cuda"), dff, d
        if self.dt == "bf16":
            fn = lambda: self.fg.ragged_bmm(x, w, indptr, T)
        else:
            fn = lambda: self.fm.cute_dsl_sm12x_moe_gemm_fp8(x, a_s, w, b_s, indptr, tune=False)
        return ("ragged_" if self.dt == "bf16" else "sm12x_") + which, fn, 2 * M * k_ * n_, (M, k_, n_), (lambda y: self.check(y, x, w, T))

    def fused_moe(self, T):
        """End-to-end expert layer on the production SM120 path: routing + permute + grouped GEMMs + SwiGLU + finalize.
        Exactly T token-expert pairs per expert: token t's j-th expert is (t + j*E/k) mod E."""
        t, E, k, d, dff = self.t, self.E, self.k, self.d, self.dff
        if (T * E) % k or self.scales_combo is None:
            return None
        N = T * E // k
        x = self.x(N, d)
        ids = ((t.arange(N, device="cuda")[:, None] + t.arange(k, device="cuda")[None, :] * (E // k)) % E).to(torch.int32)
        wgt = t.full((N, k), 1.0 / k, device="cuda", dtype=t.float32)
        scales = self.scale_combos()[self.scales_combo]
        fn = lambda: self.fm.cutlass_fused_moe(x, ids, wgt, self.w13, self.w2, t.bfloat16, scales)
        flops = 2 * N * k * 3 * d * dff
        return ("fused_moe", fn, flops, (N * k, d, 2 * dff))

    def scale_combos(self):
        """fp8 per-tensor scale lists accepted by cutlass_fused_moe (order of trial)."""
        t, E = self.t, self.E
        o, oe = self.one, t.ones(E, device="cuda")
        if self.dt == "bf16":
            return [[o] * 4]
        return [[oe, o, oe, o], [oe, o, o, o], [oe, o, oe, oe], [oe, o, o, oe]]

    def moe_check(self, T=1):
        """Find a working scale list and check the T == 1 result against a full reference (weighted sum of expert FFNs)."""
        t, E, k, d, dff = self.t, self.E, self.k, self.d, self.dff
        N = T * E // k
        x = self.x(N, d)
        ids = ((t.arange(N, device="cuda")[:, None] + t.arange(k, device="cuda")[None, :] * (E // k)) % E).to(torch.int32)
        wgt = t.full((N, k), 1.0 / k, device="cuda", dtype=t.float32)
        combos = self.scale_combos()
        y = info = err = None
        for i, scales in enumerate(combos):
            try:
                y, info = as_tensor(self.fm.cutlass_fused_moe(x, ids, wgt, self.w13, self.w2, t.bfloat16, scales))
                if y is not None:
                    self.scales_combo = i
                    break
            except Exception:  # noqa
                err = traceback.format_exc()[-400:]
        if y is None:
            return {"error": "no working scale list; last=%s info=%s" % (err, info)}
        ref = t.zeros(N, d, device="cuda")
        gate_last = t.zeros(N, d, device="cuda")
        import torch.nn.functional as F
        xf = x.float()
        for g in range(E):
            sel = (ids == g).nonzero(as_tuple=True)[0]
            if sel.numel() == 0:
                continue
            h = xf[sel]
            w13g, w2g = self.w13[g].float(), self.w2[g].float()  # one expert at a time: DSV4.1 is 72 GB in fp32
            ref.index_add_(0, sel, (F.silu(h @ w13g[:dff].t()) * (h @ w13g[dff:].t())) @ w2g.t() * (1.0 / k))
            gate_last.index_add_(0, sel, (F.silu(h @ w13g[dff:].t()) * (h @ w13g[:dff].t())) @ w2g.t() * (1.0 / k))
        return dict(scales_combo=self.scales_combo, rel_gate_first=round(float((y.float() - ref).norm() / (ref.norm() + 1e-9)), 5),
                    rel_gate_last=round(float((y.float() - gate_last).norm() / (gate_last.norm() + 1e-9)), 5), info=info, y_shape=list(y.shape))

    def measure(self, name, fn, flops, shape, check=None):
        t = self.t
        y = fn()
        t.cuda.synchronize()
        y, info = as_tensor(y)
        r = dict(flops=flops, rows=shape[0], K=shape[1], N=shape[2], bytes_w=shape[1] * shape[2] * self.s,
                 bytes_a=shape[0] * (shape[1] + shape[2]) * self.s)
        if info:
            r["ret"] = info
        if check is not None and y is not None:
            r["check"] = check(y)
        r["cold"] = C.time_cold(t, fn, self.flusher)
        r["hot"] = C.time_hot(t, fn)
        return r

    def run(self, tgrid):
        t = self.t
        self.scales_combo = 0
        res = dict(model=self.name, dtype=self.dt, d=self.d, dff=self.dff, E=self.E, k=self.k, phys_gpu=self.phys, phys=self.phys,
                   device=t.cuda.get_device_name(0), torch=t.__version__, rows=[], errors=[])
        if True:
            try:
                res["fused_moe_T1_check"] = self.moe_check(1)
            except Exception:  # noqa
                res["fused_moe_T1_check"] = {"error": traceback.format_exc()[-1500:]}
            LOG("SWEEP moe_check", json.dumps(res["fused_moe_T1_check"])[:900], flush=True)
            t.cuda.empty_cache()
        for T in tgrid:
            rec = dict(T=T, tele_before=C.telemetry(self.phys))
            try:
                for name, fn, flops, shape in self.ops(T):
                    try:
                        rec[name] = self.measure(name, fn, flops, shape, None)
                    except Exception:  # noqa
                        rec[name] = {"error": traceback.format_exc()[-900:]}
                t.cuda.empty_cache()
                for which in ("w13", "w2"):
                    t.cuda.empty_cache()
                    op = None
                    try:
                        op = self.grouped(T, which)
                        rec[op[0]] = self.measure(*op)
                    except Exception:  # noqa
                        rec[op[0] if op else "grouped_" + which] = {"error": traceback.format_exc()[-900:]}
                    del op
                    t.cuda.empty_cache()
                fm = self.fused_moe(T)
                if fm is not None:
                    try:
                        rec[fm[0]] = self.measure(*fm)
                    except Exception:  # noqa
                        rec[fm[0]] = {"error": traceback.format_exc()[-900:]}
                t.cuda.empty_cache()
            except Exception:  # noqa
                rec["error"] = traceback.format_exc()[-1800:]
            rec["tele_after"] = C.telemetry(self.phys)
            res["rows"].append(rec)
            brief = {k: (v.get("cold", {}).get("ms_med"), (v.get("check") or {}).get("bad_frac"), "ERR" if "error" in v else "") for k, v in rec.items() if isinstance(v, dict)}
            LOG("SWEEP T=%d %s %s" % (T, self.dt, brief), flush=True)
        return res


def main():
    model, dt, replica = sys.argv[1], sys.argv[2], sys.argv[3]
    chunk = sys.argv[4] if len(sys.argv) > 4 else "c0"
    import torch
    torch.manual_seed(0)
    res = Bench(torch, model, dt).run(CHUNKS[chunk])
    res["replica"], res["chunk"] = replica, chunk
    with open(C.DIR + "/results/sweep_%s_%s_r%s_%s.json" % (model, dt, replica, chunk), "w") as f:
        json.dump(res, f)
    LOG("WORKER_DONE", model, dt, replica, chunk, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
