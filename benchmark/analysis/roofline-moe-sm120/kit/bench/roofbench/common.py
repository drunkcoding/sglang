"""Shared helpers: model shapes, config, timing with L2 flush, GPU telemetry."""
import json, os, statistics, subprocess

DIR = "/data/home/leyangxue/roof142"
os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-13.2")  # system toolkit 13.2 == torch cu132
os.environ["PATH"] = DIR + "/venv/bin:/usr/local/cuda-13.2/bin:" + os.environ.get("PATH", "")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# MoE shapes read from the hosts' config.json (2026-12-14), not from memory.
MODELS = {
    "dsv41": dict(name="DeepSeek-V4.1-Flash-1017", d=5120, dff=2304, E=384, k=6),
    "qwen4": dict(name="Qwen4-35B-A3B", d=2048, dff=512, E=256, k=8),
}
# tokens-per-expert sweep: log-spaced with extra points around the expected ridge (~100-200)
T_GRID = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048]
SW = {"bf16": 2, "fp8": 1}
REPS = 20


def cfg():
    with open(DIR + "/active-config.json") as f:
        return json.load(f)


def telemetry(phys=None):
    """Clocks/power of this worker's physical GPU (the worker only sees its own CUDA_VISIBLE_DEVICES)."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        out = {}
        for line in r.stdout.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) == 7:
                out[int(p[0])] = dict(sm_mhz=int(p[1]), mem_mhz=int(p[2]), power_w=float(p[3]), temp_c=int(p[4]),
                                      util=int(p[5]), mem_mib=int(p[6]))
        if phys is not None and str(phys) in out:
            return {str(phys): out[str(phys)]}
        return out
    except Exception as e:  # noqa
        return {"_error": repr(e)}


class Flusher:
    """Evicts the 96 MB L2 between timed reps so weights come from HBM (the decode-like regime)."""

    def __init__(self, torch, mib=192):  # 2x the 96 MB L2, read + write
        n = mib * 2**20 // 4
        self.src = torch.empty(n, dtype=torch.float32, device="cuda")
        self.dst = torch.empty(n, dtype=torch.float32, device="cuda")
        self.src.fill_(1.0)

    def flush(self):
        self.dst.copy_(self.src)


def _stats(torch, fn, reps, warm, flush):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    for _ in range(reps):
        if flush is not None:
            flush.flush()
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))  # ms
    ts.sort()
    return dict(ms_med=round(statistics.median(ts), 6), ms_min=round(ts[0], 6),
                ms_p10=round(ts[max(0, reps // 10)], 6), ms_p90=round(ts[min(reps - 1, (9 * reps) // 10)], 6), reps=reps)


def time_cold(torch, fn, flush, reps=REPS, warm=3):
    return _stats(torch, fn, reps, warm, flush)


def time_hot(torch, fn, reps=REPS, warm=3):
    return _stats(torch, fn, reps, warm, None)


def row_bad_frac(y, ref, thr=0.25):
    """Fraction of rows whose relative error exceeds thr (semantic / padding check, not an accuracy metric)."""
    import torch
    err = (y.float() - ref.float()).norm(dim=1) / (ref.float().norm(dim=1) + 1e-6)
    return float((err > thr).float().mean()), float(err.median()), float(err.max())
