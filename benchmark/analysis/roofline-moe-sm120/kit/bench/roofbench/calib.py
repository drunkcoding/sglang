"""Calibration on ONE idle GPU: HBM bandwidth and dense-GEMM peak for bf16 / fp8.

These are the P (TFLOP/s) and B (GB/s) of the roofline, measured on the device; nothing is a vendor spec.
Output: results/calib.json
"""
import json, subprocess, sys, traceback

from roofbench import common as C


def main():
    import torch
    t = torch
    res = dict(device=t.cuda.get_device_name(0), torch=t.__version__, phys_gpu=C.telemetry(), hbm={}, gemm={})
    prop = t.cuda.get_device_properties(0)
    res["l2_mb"] = getattr(prop, "L2_cache_size", 0) / 2**20
    res["sm_count"] = prop.multi_processor_count
    f = C.Flusher(t, 1024)

    def timed(fn, nbytes, reps=20):
        r = C.time_cold(t, fn, f, reps=reps)
        return {**r, "GBps": round(nbytes / (r["ms_med"] * 1e-3) / 1e9, 1)}

    n = 2 * 2**30 // 2  # 2 GiB bf16
    a = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(n, device="cuda", dtype=torch.bfloat16)
    res["hbm"]["read_reduce"] = timed(lambda: t.sum(a), n * 2)
    res["hbm"]["copy"] = timed(lambda: c.copy_(a), 2 * n * 2)
    res["hbm"]["axpy"] = timed(lambda: t.add(a, b, out=c), 3 * n * 2)
    del a, b, c
    t.cuda.empty_cache()
    shapes = [(8192, 8192, 8192), (16384, 4608, 5120), (16384, 2304, 5120), (8192, 1024, 2048), (8192, 512, 2048), (4096, 5120, 5120)]
    for M, N, K in shapes:
        key = "%dx%dx%d" % (M, N, K)
        res["gemm"][key] = {}
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
        o = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
        flops = 2 * M * N * K
        try:
            r = C.time_cold(t, lambda: t.mm(x, w.t(), out=o), f, reps=10)
            res["gemm"][key]["bf16"] = {**r, "TFLOPs": round(flops / (r["ms_med"] * 1e-3) / 1e12, 1)}
        except Exception:  # noqa
            res["gemm"][key]["bf16"] = {"error": traceback.format_exc()[-500:]}
        try:
            x8, w8 = x.to(torch.float8_e4m3fn), w.to(torch.float8_e4m3fn)
            one = torch.ones((), device="cuda")

            def mm8():
                return t._scaled_mm(x8, w8.t(), scale_a=one, scale_b=one, out_dtype=t.bfloat16)
            r = C.time_cold(t, mm8, f, reps=10)
            res["gemm"][key]["fp8"] = {**r, "TFLOPs": round(flops / (r["ms_med"] * 1e-3) / 1e12, 1)}
            del x8, w8
        except Exception:  # noqa
            res["gemm"][key]["fp8"] = {"error": traceback.format_exc()[-500:]}
        del x, w, o
        t.cuda.empty_cache()
        print("CALIB", key, json.dumps(res["gemm"][key])[:400], flush=True)
    # fp8 vs bf16 dense GEMM at the single-expert shapes for one large T (same kernel family as the sweep)
    with open(C.DIR + "/results/calib.json", "w") as fo:
        json.dump(res, fo)
    print("calib.json written", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
