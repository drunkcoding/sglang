"""Environment + FlashInfer API introspection. Writes results/env.json on the host; never runs a sweep."""
import inspect, json, os, re, subprocess, sys, time, traceback

DIR = "/data/home/leyangxue/roof142"


def sh(cmd):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=90)
        return (r.stdout or "") + (r.stderr or "")
    except Exception as e:  # noqa
        return "ERR %r" % e


def ensure_deps():
    """Python-only deps that the one-time setup does not install."""
    need = []
    for mod, pkg in (("numpy", "numpy"), ("psutil", "psutil"), ("ninja", "ninja")):
        try:
            __import__(mod)
        except Exception:  # noqa
            need.append(pkg)
    if need:
        subprocess.run(["/usr/bin/uv", "pip", "install", "--python", sys.executable] + need,
                       env={**os.environ, "UV_INDEX_URL": "https://mirrors.tencent.com/pypi/simple/"}, check=False)


def sig(fn):
    try:
        return str(inspect.signature(fn))
    except Exception as e:  # noqa
        return "?" + repr(e)


def rel_err(x, ref):
    return float((x.float() - ref.float()).norm() / (ref.float().norm() + 1e-9))


def probe_kernels(torch):
    """Small-shape probes. All scale tensors are 1.0 so the torch reference is plain dequant-free matmul."""
    import flashinfer
    import flashinfer.gemm as fg
    import flashinfer.fused_moe as fm
    res = {}
    G, d, dff, T = 4, 2048, 512, 96
    M = G * T
    torch.manual_seed(0)
    dev = "cuda"

    def run(name, fn):
        import time
        t0 = time.time()
        try:
            v = fn()
            torch.cuda.synchronize()
            res[name] = {"ok": True, "rel_err": v, "sec": round(time.time() - t0, 1)}
        except Exception:  # noqa
            torch.cuda.synchronize()
            res[name] = {"ok": False, "err": traceback.format_exc()[-2500:], "sec": round(time.time() - t0, 1)}
        print("probe", name, res[name].get("ok"), res[name].get("rel_err"), res[name].get("sec"), flush=True)
        return res[name]

    a8 = torch.randn(M, d, device=dev).to(torch.float8_e4m3fn)
    b8 = torch.randn(G, 1024, d, device=dev).to(torch.float8_e4m3fn)
    a_s = torch.ones(M, d // 128, device=dev)
    b_s = torch.ones(G, 1024 // 128, d // 128, device=dev)
    indptr = torch.arange(0, M + 1, T, device=dev, dtype=torch.int32)
    mi = torch.arange(G, device=dev).repeat_interleave(T).to(torch.int32)

    def ref8(w):
        r = torch.zeros(M, w.shape[1], device=dev)
        for g in range(G):
            r[g * T:(g + 1) * T] = a8[g * T:(g + 1) * T].float() @ w[g].float().t()
        return r
    run("sm12x_fp8_contig", lambda: rel_err(fm.cute_dsl_sm12x_moe_gemm_fp8(a8, a_s, b8, b_s, indptr, tune=False), ref8(b8)))
    run("fp8_groupwise_contiguous", lambda: rel_err(fg.group_gemm_fp8_nt_groupwise_contiguous(a8, b8, a_s, b_s, mi), ref8(b8)))

    ab = torch.randn(M, d, device=dev, dtype=torch.bfloat16)
    bb = torch.randn(G, 1024, d, device=dev, dtype=torch.bfloat16)
    refb = ref8(bb)

    def sig_of(n):
        import flashinfer
        return getattr(flashinfer, n).__code__.co_varnames[:getattr(flashinfer, n).__code__.co_argcount] if hasattr(flashinfer, n) else None
    for n, call in (("ragged_bmm", lambda: fg.ragged_bmm(ab, bb, indptr, T)),
                    ("masked_bmm", lambda: fg.masked_bmm(ab.view(G, T, d), bb, indptr[1:] - indptr[:-1], transpose_b=True)),
                    ("bmm_bf16", lambda: fg.bmm_bf16(ab.view(G, T, d), bb.transpose(1, 2)))):
        run("bf16_" + n, (lambda call=call: rel_err(call(), refb)))
    try:
        a8v, b8v, b8s = a8.view(G, T, d), b8.permute(0, 2, 1).contiguous(), torch.ones(G, d // 128, 1024 // 128, device=dev)
        run("fp8_masked_scaled_bmm", lambda: rel_err(fg.masked_scaled_bmm(a8v, b8v, a_s.view(G, T, d // 128), b8s, indptr[1:] - indptr[:-1], "per_token_per_128_channel", out_dtype=torch.bfloat16), ref8(b8)))
    except Exception:  # noqa
        res["fp8_masked_scaled_bmm_outer"] = {"_error": traceback.format_exc()[-1500:]}

    # fused MoE: N tokens, top-2 routing with exact-T occupancy is not needed for a semantic probe.
    N, topk = 64, 2
    x = torch.randn(N, d, device=dev, dtype=torch.bfloat16)
    topk_ids = torch.randint(0, G, (N, topk), device=dev, dtype=torch.int32)
    topk_w = torch.rand(N, topk, device=dev, dtype=torch.float32)
    w13 = torch.randn(G, 2 * dff, d, device=dev, dtype=torch.bfloat16) * 0.05
    w2 = torch.randn(G, d, dff, device=dev, dtype=torch.bfloat16) * 0.05

    def moe_ref(w1, w3):
        o = torch.zeros(N, d, device=dev)
        for t in range(N):
            for j in range(topk):
                g = int(topk_ids[t, j]); h = x[t].float()
                o[t] += float(topk_w[t, j]) * ((torch.nn.functional.silu(h @ w1[g].float().t()) * (h @ w3[g].float().t())) @ w2[g].float().t())
        return o
    ref_a = moe_ref(w13[:, :dff], w13[:, dff:])
    ref_b = moe_ref(w13[:, dff:], w13[:, :dff])

    def best_err(y):
        return [rel_err(y, ref_a), rel_err(y, ref_b)]
    one = torch.ones((), device=dev)
    for label, kw in (("bf16", {}), ("fp8_pertensor", dict())):
        try:
            if label == "bf16":
                run("cutlass_fused_moe_" + label, lambda: best_err(fm.cutlass_fused_moe(x, topk_ids, topk_w, w13, w2, torch.bfloat16, [one, one, one, one])))
            else:
                x8 = x.to(torch.float8_e4m3fn); w13_8 = w13.to(torch.float8_e4m3fn); w2_8 = w2.to(torch.float8_e4m3fn)
                def deq():
                    return (x8.float(), w13_8.float(), w2_8.float())
                def ref8w(w1, w3):
                    o = torch.zeros(N, d, device=dev)
                    for t in range(N):
                        for j in range(topk):
                            g = int(topk_ids[t, j]); h = x8[t].float()
                            o[t] += float(topk_w[t, j]) * ((torch.nn.functional.silu(h @ w1[g].float().t()) * (h @ w3[g].float().t())) @ w2_8[g].float().t())
                    return o
                ra = ref8w(w13_8[:, :dff], w13_8[:, dff:]); rb = ref8w(w13_8[:, dff:], w13_8[:, :dff])
                def fp8_moe():
                    return fm.cutlass_fused_moe(x8, topk_ids, topk_w, w13_8, w2_8, torch.bfloat16, [one, one, one, one])
                run("cutlass_fused_moe_fp8_pertensor", lambda: [rel_err(fp8_moe(), ra), rel_err(fp8_moe(), rb)])
        except Exception:  # noqa
            res["cutlass_fused_moe_" + label + "_outer"] = {"ok": False, "err": traceback.format_exc()[-2000:]}
    try:
        import flashinfer.comm as fc
        t = fc.probe_pcie_ipc_rank_topology(0)
        res["probe_pcie_ipc_rank_topology"] = {"ok": True, "repr": repr(t)[:1500], "vars": str(getattr(t, "__dict__", {}))[:1500]}
    except Exception:  # noqa
        res["probe_pcie_ipc_rank_topology"] = {"ok": False, "err": traceback.format_exc()[-1500:]}
    return res


def main():
    ensure_deps()
    out = {"python": sys.version, "cwd": os.getcwd()}
    import torch
    p = torch.cuda.get_device_properties(0)
    out["torch"] = dict(version=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                        name=p.name, sm="%d.%d" % (p.major, p.minor), mem_gib=round(p.total_memory / 2**30, 1),
                        sm_count=p.multi_processor_count, l2_mb=getattr(p, "L2_cache_size", 0) / 2**20,
                        visible=os.environ.get("CUDA_VISIBLE_DEVICES"), gpus=torch.cuda.device_count())
    out["nvidia_smi"] = sh("nvidia-smi --query-gpu=index,driver_version,clocks.max.sm,clocks.max.mem,power.limit,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader | head -8")
    out["nvcc_system"] = sh("ls -d /usr/local/cuda*; /usr/local/cuda/bin/nvcc --version | tail -2")
    out["pip_list"] = sh("%s -m pip list 2>/dev/null | grep -iE 'nvidia|flashinfer|cutlass|triton|tvm|cuda|numpy|psutil'" % sys.executable)
    sp = os.path.join(DIR, "venv/lib/python3.11/site-packages")
    out["cuda_visible"] = sh("ls %s/nvidia 2>/dev/null; ls %s/nvidia/cuda_nvcc/bin %s/nvidia/cuda_nvcc/include 2>/dev/null | head -30" % (sp, sp, sp))
    import flashinfer
    out["flashinfer_version"] = getattr(flashinfer, "__version__", "?")
    out["flashinfer_file"] = flashinfer.__file__
    for modname in ("flashinfer.gemm", "flashinfer.fused_moe", "flashinfer.comm"):
        d = {}
        try:
            mod = __import__(modname, fromlist=["x"])
            for name in dir(mod):
                if name.startswith("_"):
                    continue
                fn = getattr(mod, name)
                if inspect.isfunction(fn) and re.search(r"group|moe|ipc|all_reduce|all_to|ragged|masked|bmm", name, re.I):
                    d[name] = {"sig": sig(fn), "doc": (inspect.getsource(fn) if inspect.isfunction(fn) else "")[:7000]}
            d["_has_modules"] = [n for n in dir(mod) if not n.startswith("__")]
        except Exception:  # noqa
            d["_error"] = traceback.format_exc()[-1500:]
        out[modname] = d
    # classes (constructor + public methods)
    import flashinfer.comm as fcomm
    import flashinfer.fused_moe as fmoe
    cls_out = {}
    def cls_dump(label, cls):
        try:
            methods = {n: sig(getattr(cls, n)) for n in dir(cls) if not n.startswith("__") and callable(getattr(cls, n))}
            src = inspect.getsource(cls) if inspect.isclass(cls) else ""
            cls_out[label] = {"init": sig(cls.__init__), "methods": methods, "src": src[:9000]}
        except Exception as e:  # noqa
            cls_out[label] = {"_error": repr(e)}
    for n in ("PcieIpcAllReduceWorkspace", "PcieIpcReduceScatterWorkspace", "PcieIpcAllGatherWorkspace", "PcieIpcLaunchConfig",
              "PcieIpcReduceScatterLaunchConfig", "PcieIpcAllGatherLaunchConfig"):
        if hasattr(fcomm, n):
            cls_dump("comm." + n, getattr(fcomm, n))
    for n in ("MoELayer", "MoEConfig", "ExecutionConfig", "ExpertConfig", "BackendOptions", "QuantConfig", "CutlassBf16Config",
              "CutlassBf16Runner", "SM12xFp8Config", "SM12xFp8Runner", "CutlassFp8PerTensorConfig"):
        if hasattr(fmoe, n):
            cls_dump("fused_moe." + n, getattr(fmoe, n))
    for sub in ("flashinfer.comm.pcie_ipc_ar", "flashinfer.comm.pcie_ipc_collectives", "flashinfer.comm.cuda_ipc",
                "flashinfer.comm.trtllm_ar", "flashinfer.gemm.ragged_bmm", "flashinfer.fused_moe.core"):
        try:
            m = __import__(sub, fromlist=["x"])
            cls_out["module." + sub] = {"names": [n for n in dir(m) if not n.startswith("__")],
                                        "funcs": {n: sig(getattr(m, n)) for n in dir(m) if not n.startswith("__") and inspect.isfunction(getattr(m, n))}}
        except Exception as e:  # noqa
            cls_out["module." + sub] = {"_error": repr(e)[:300]}
    out["classes"] = cls_out
    # backend availability checks
    av = {}
    for mod, names in (("flashinfer.gemm", ("FP8_BLOCKSCALE_GEMM_BACKENDS", "is_cute_dsl_available", "is_cuda_tile_available")),
                       ("flashinfer.fused_moe", ("cute_dsl_fused_moe", "cutlass_fused_moe"))):
        m = __import__(mod, fromlist=["x"])
        for n in names:
            try:
                v = getattr(m, n)
                av[mod + "." + n] = (v() if callable(v) else str(v))
            except Exception as e:  # noqa
                av[mod + "." + n] = "ERR %r" % e
    out["availability"] = {k: str(v)[:600] for k, v in av.items()}
    try:
        import flashinfer.jit.env as jenv
        out["jit_env"] = {}
        for k in ("CUDA_HOME", "nvcc_version", "cuda_version"):
            out["jit_env"][k] = str(getattr(jenv, k, None))
        for k in ("get_nvcc_version", "get_cuda_home", "cuda_include_paths", "find_cuda_home", "get_cuda_path"):
            if hasattr(jenv, k):
                try:
                    out["jit_env"][k] = str(getattr(jenv, k)())
                except Exception as e:  # noqa
                    out["jit_env"][k] = "ERR %r" % e
    except Exception as e:  # noqa
        out["jit_env"] = {"_error": repr(e)}
    out["jit_flags"] = {k: v for k, v in os.environ.items() if "FLASHINFER" in k or "CUDA_HOME" in k}
    # JIT smoke: smallest op that needs a compiled module.
    try:
        x = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)
        t0 = time.time()
        y = flashinfer.silu_and_mul(x)
        torch.cuda.synchronize()
        out["jit_smoke_silu_and_mul"] = {"ok": True, "sec": round(time.time() - t0, 1)}
    except Exception:  # noqa
        out["jit_smoke_silu_and_mul"] = {"ok": False, "err": traceback.format_exc()[-3000:]}
    # Kernel probes on the actual device: correctness against a torch reference, or the exact error.
    out["probes"] = probe_kernels(torch)
    os.makedirs(DIR + "/results", exist_ok=True)
    with open(DIR + "/results/env.json", "w") as f:
        json.dump(out, f, indent=1)
    print("env.json written", flush=True)


if __name__ == "__main__":
    main()
