"""kmat: kernel-availability matrix on the actual SM120 device.

Tries the FlashInfer grouped-GEMM / fused-MoE entry points with several layout variants and
checks each against a torch reference with all-ones scales. Output: results/kmat.json.
No timing here; this only decides which kernels the sweeps can use and with which layout.
"""
import inspect, json, os, re, subprocess, sys, traceback

DIR = "/data/home/leyangxue/roof142"
SP = DIR + "/venv/lib/python3.11/site-packages"


def ensure_deps():
    import importlib
    need = []
    for mod, pkgs in (("numpy", ["numpy"]), ("psutil", ["psutil"]), ("ninja", ["ninja"])):
        try:
            importlib.import_module(mod)
        except Exception:  # noqa
            need += pkgs
    if not os.path.isdir(SP + "/nvidia/curand/include"):
        for name in ("nvidia-curand-cu13", "nvidia-curand"):
            r = subprocess.run(["/usr/bin/uv", "pip", "install", "--python", sys.executable, name],
                               env={**os.environ, "UV_INDEX_URL": "https://mirrors.tencent.com/pypi/simple/"}, capture_output=True, text=True)
            print("install", name, r.returncode, (r.stdout or r.stderr)[-300:], flush=True)
            if os.path.isdir(SP + "/nvidia/curand/include"):
                break
    if need:
        subprocess.run(["/usr/bin/uv", "pip", "install", "--python", sys.executable] + need,
                       env={**os.environ, "UV_INDEX_URL": "https://mirrors.tencent.com/pypi/simple/"}, check=False)
    inc = []
    for root, dirs, _ in os.walk(SP + "/nvidia"):
        if root.endswith("/include"):
            inc.append(root)
            dirs[:] = []
    # System toolkit 13.2 == torch cu132; the pip toolchain mixes nvcc 13.5 with runtime 13.2 headers (cccl rejects that).
    for k in ("CPATH", "CFLAGS", "CPPFLAGS"):
        os.environ.pop(k, None)
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-13.2")
    os.environ["PATH"] = DIR + "/venv/bin:/usr/local/cuda-13.2/bin:" + os.environ.get("PATH", "")
    return inc


def rel_err(x, ref):
    x = x.float()
    if tuple(x.shape) != tuple(ref.shape):
        return "shape=%s" % (tuple(x.shape),)
    return round(float((x - ref).norm() / (ref.norm() + 1e-9)), 6)


def first_errors(text, n=4):
    ls = [l for l in text.splitlines() if re.search(r"error|Error|fatal", l) and "Traceback" not in l]
    return ls[-n:] if ls else [text[-600:]]


def main():
    inc = ensure_deps()
    import torch
    import flashinfer
    import flashinfer.gemm as fg
    import flashinfer.fused_moe as fm
    res = {"include_dirs": inc, "nvidia_pkgs": sorted(os.listdir(SP + "/nvidia"))}
    print("ENV", {k: os.environ.get(k) for k in ("CPATH", "CUDA_HOME", "PATH")}, flush=True)
    G, d, n_, T = 4, 2048, 1024, 96
    M = G * T
    dev = "cuda"
    torch.manual_seed(0)
    indptr = torch.arange(0, M + 1, T, device=dev, dtype=torch.int32)
    msz = indptr[1:] - indptr[:-1]

    def try_(name, fn, ref=None):
        import time
        t0 = time.time()
        try:
            y = fn()
            torch.cuda.synchronize()
            r = {"ok": True, "shape": tuple(y.shape) if hasattr(y, "shape") else None, "rel_err": rel_err(y, ref) if ref is not None else None,
                 "sec": round(time.time() - t0, 1)}
        except Exception:  # noqa
            e = traceback.format_exc()
            torch.cuda.synchronize()
            r = {"ok": False, "err": first_errors(e), "tail": e[-700:], "sec": round(time.time() - t0, 1)}
        res[name] = r
        print("KMAT", name, json.dumps(r)[:900], flush=True)
        return r

    # ---- JIT smoke + helper sources
    try:
        x = torch.randn(64, 256, device=dev, dtype=torch.bfloat16)
        flashinfer.silu_and_mul(x)
        torch.cuda.synchronize()
        res["jit_smoke"] = {"ok": True}
    except Exception:  # noqa
        res["jit_smoke"] = {"ok": False, "err": first_errors(traceback.format_exc())}
    print("KMAT jit_smoke", json.dumps(res["jit_smoke"])[:900], flush=True)
    src = {}
    try:
        import flashinfer.jit.env as jenv
        for k, v in vars(jenv).items():
            if inspect.isfunction(v) and re.search(r"include|home|nvcc", k, re.I):
                src["jit.env." + k] = inspect.getsource(v)[:2500]
        src["jit.env.CUDA_HOME"] = str(getattr(jenv, "CUDA_HOME", None))
    except Exception as e:  # noqa
        src["jit.env._error"] = repr(e)
    try:
        mod = inspect.getmodule(fm.cute_dsl_sm12x_moe_gemm_fp8)
        for k in ("_check_a_scale_granularity", "_check_b_scale_granularity", "_op", "make_args", "select_tile"):
            f = getattr(mod, k, None)
            if f is not None:
                src["sm12x." + k] = inspect.getsource(f)[:3000]
    except Exception as e:  # noqa
        src["sm12x._error"] = repr(e)
    res["helper_sources"] = src
    # verbatim sources of the JIT plumbing, for offline reading
    import flashinfer.jit as fjit
    os.makedirs(DIR + "/results/src", exist_ok=True)
    base = os.path.dirname(fjit.__file__)
    for rel in ("env.py", "cpp_ext.py", "core.py", "final.py", "utils.py", "config.py"):
        p = os.path.join(base, rel)
        if os.path.isfile(p):
            with open(p) as fi, open(DIR + "/results/src/jit_" + rel + ".txt", "w") as fo:
                fo.write(fi.read())
    res["jit_env_after"] = {}
    try:
        import flashinfer.jit.env as jenv2
        for k, v in vars(jenv2).items():
            if k.startswith("_") or inspect.ismodule(v) or inspect.isfunction(v):
                continue
            res["jit_env_after"][k] = str(v)[:200]
    except Exception as e:  # noqa
        res["jit_env_after"] = {"_error": repr(e)}

    # ---- bf16 grouped
    ab = torch.randn(M, d, device=dev, dtype=torch.bfloat16)
    bb = torch.randn(G, n_, d, device=dev, dtype=torch.bfloat16)
    a3 = ab.view(G, T, d)
    refb = torch.cat([a3[g] @ bb[g].t() for g in range(G)])
    refb3 = torch.stack([a3[g] @ bb[g].t() for g in range(G)])
    bT = bb.transpose(1, 2).contiguous()
    for tb in (True, False):
        try_("ragged_bmm_tb%d" % tb, lambda tb=tb: fg.ragged_bmm(ab, bb, indptr, T, transpose_b=tb), refb)
        try_("ragged_bmm_bT_tb%d" % tb, lambda tb=tb: fg.ragged_bmm(ab, bT, indptr, T, transpose_b=tb), refb)
    for tb in (True, False):
        try_("masked_bmm_tb%d" % tb, lambda tb=tb: fg.masked_bmm(a3, bb, msz, transpose_b=tb), refb3)
        try_("masked_bmm_bT_tb%d" % tb, lambda tb=tb: fg.masked_bmm(a3, bT, msz, transpose_b=tb), refb3)
    try_("bmm_bf16_bT", lambda: fg.bmm_bf16(a3, bT), refb3)
    try_("bmm_bf16_b", lambda: fg.bmm_bf16(a3, bb, backend="cutile"), refb3)

    # ---- fp8 grouped (SM12x CuTe DSL)
    a8 = ab.to(torch.float8_e4m3fn)
    b8 = bb.to(torch.float8_e4m3fn)
    ref8 = torch.cat([a8.view(G, T, d)[g].float() @ b8[g].float().t() for g in range(G)])
    kb, nb = d // 128, n_ // 128
    a_s_mn = torch.ones(M, kb, device=dev)
    a_s_km = torch.ones(kb, M, device=dev)
    b_s_nk = torch.ones(G, nb, kb, device=dev)
    b_s_kn = torch.ones(G, kb, nb, device=dev)
    for an, a_s in (("mn", a_s_mn), ("km", a_s_km), ("kmT", a_s_mn.t()), ("mnT", a_s_km.t())):
        for bn, b_s in (("nk", b_s_nk), ("kn", b_s_kn)):
            try_("sm12x_a%s_b%s" % (an, bn), lambda a_s=a_s, b_s=b_s: fm.cute_dsl_sm12x_moe_gemm_fp8(a8, a_s, b8, b_s, indptr, tune=False), ref8)

    # numerics diagnostic for the SM12x fp8 kernel: exactly representable operands must give an exact result
    try:
        ae = (torch.randint(-4, 5, (M, d), device=dev) / 2.0).to(torch.float8_e4m3fn)
        be = (torch.randint(-4, 5, (G, n_, d), device=dev) / 2.0).to(torch.float8_e4m3fn)
        refe = torch.cat([ae.view(G, T, d)[g].float() @ be[g].float().t() for g in range(G)])
        ye = fm.cute_dsl_sm12x_moe_gemm_fp8(ae, a_s_km, be, b_s_kn, indptr, tune=False)
        rowerr = ((ye.float() - refe).norm(dim=1) / (refe.norm(dim=1) + 1e-6))
        res["sm12x_diag_exact"] = {"rel": rel_err(ye, refe), "row_max": float(rowerr.max()), "row_median": float(rowerr.median()),
                                   "row_min_out_norm": float(refe.norm(dim=1).min())}
        yr = fm.cute_dsl_sm12x_moe_gemm_fp8(a8, a_s_km, b8, b_s_kn, indptr, tune=False)
        rr = ((yr.float() - ref8).norm(dim=1) / (ref8.norm(dim=1) + 1e-6))
        res["sm12x_diag_randn"] = {"row_max": float(rr.max()), "row_median": float(rr.median()), "rel": rel_err(yr, ref8)}
        ao = torch.ones(M, d, device=dev).to(torch.float8_e4m3fn); bo = torch.ones(G, n_, d, device=dev).to(torch.float8_e4m3fn)
        yo = fm.cute_dsl_sm12x_moe_gemm_fp8(ao, a_s_km, bo, b_s_kn, indptr, tune=False)
        res["sm12x_diag_ones"] = {"expect": d, "min": float(yo.min()), "max": float(yo.max())}
        print("KMAT sm12x_diag", res["sm12x_diag_exact"], res["sm12x_diag_randn"], res["sm12x_diag_ones"], flush=True)
    except Exception:  # noqa
        res["sm12x_diag_error"] = traceback.format_exc()[-1200:]

    # ---- fused MoE (CUTLASS, SM120 module)
    N, topk = 64, 2
    dff = 512
    x = torch.randn(N, d, device=dev, dtype=torch.bfloat16)
    ids = torch.randint(0, G, (N, topk), device=dev, dtype=torch.int32)
    wgt = torch.rand(N, topk, device=dev, dtype=torch.float32)
    w13 = torch.randn(G, 2 * dff, d, device=dev, dtype=torch.bfloat16) * 0.05
    w2 = torch.randn(G, d, dff, device=dev, dtype=torch.bfloat16) * 0.05

    def moe_ref(x_, w13_, w2_, gate_first=True):
        w1, w3 = (w13_[:, :dff], w13_[:, dff:]) if gate_first else (w13_[:, dff:], w13_[:, :dff])
        o = torch.zeros(N, d, device=dev)
        for t in range(N):
            for j in range(topk):
                g = int(ids[t, j]); h = x_[t].float()
                o[t] += float(wgt[t, j]) * ((torch.nn.functional.silu(h @ w1[g].float().t()) * (h @ w3[g].float().t())) @ w2_[g].float().t())
        return o
    one = torch.ones((), device=dev)
    for label, xx, w13x, w2x in (("bf16", x, w13, w2), ("fp8", x.to(torch.float8_e4m3fn), w13.to(torch.float8_e4m3fn), w2.to(torch.float8_e4m3fn))):
        ra, rb = moe_ref(xx.float(), w13x.float(), w2x.float(), True), moe_ref(xx.float(), w13x.float(), w2x.float(), False)
        def call(xx=xx, w13x=w13x, w2x=w2x):
            return fm.cutlass_fused_moe(xx, ids, wgt, w13x, w2x, torch.bfloat16, [one, one, one, one])
        r = try_("cutlass_fused_moe_" + label, call)
        if r.get("ok"):
            try:
                y = call()
                r["rel_gate_first"], r["rel_gate_last"] = rel_err(y, ra), rel_err(y, rb)
            except Exception:  # noqa
                r["rel_err"] = "second call failed"
        print("KMAT fused_moe_" + label, r.get("rel_gate_first"), r.get("rel_gate_last"), flush=True)
    with open(DIR + "/results/kmat.json", "w") as f:
        json.dump(res, f, indent=1)
    print("kmat.json written", flush=True)
    return 0 if res.get("jit_smoke", {}).get("ok") else 3


if __name__ == "__main__":
    sys.exit(main())
