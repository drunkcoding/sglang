"""eng: NUMA placement of the DeepSeek-V4.1 engram host table, measured with the real lookup pattern.

Real pattern (sglang srt/layers/engram.py + kernels/ops/embeddings/engram_gather.py):
  * one fp8 e4m3 hash table per engram layer: engram_num_embeddings[0] = 384,006,168 rows, head_dim = 256 bytes + 8 e8m0 block-scale
    bytes (FP8_BLOCK_SIZE = 32), max_ngram_size = 4, n_heads = 8 -> 3 x 8 = 24 row ids per token per layer
  * the GPU gathers rows straight from pinned host memory (UVA zero-copy) with the Triton kernel engram_gather, dequantising to bf16
  * layout 'per_rank': each TP rank holds rows [n*rank/8, n*(rank+1)/8) in host memory and reads only ids it owns (others come out zero,
    then an all-reduce reassembles); layout 'shared': every rank reads the one shared table (all ids owned)
Here: all 8 GPUs (TP8) look up concurrently, as in a decode step; the table lives on NUMA node 0 or node 1.
per_rank_host / shared_host: table in pinned host memory first-touched on <node> (mmap + MADV_HUGEPAGE, like _HostTable).
per_rank_device: the same shard in HBM (reference).
Output: results/eng.json
"""
import json, mmap, os, re, subprocess, sys, time, traceback

import numpy as np

from roofbench import common as C

ROWS_ALL = 384006168
DIM, BLK, NHEAD, NGRAM = 256, 32, 8, 4
IDS_PER_TOKEN = (NGRAM - 1) * NHEAD          # 24
T_GRID = [1, 8, 32, 128, 512, 2048, 8192]
TP = 8


def node_cpus(n):
    with open("/sys/devices/system/node/node%d/cpulist" % n) as f:
        out = []
        for part in f.read().strip().split(","):
            a, _, b = part.partition("-")
            out += list(range(int(a), int(b or a) + 1))
    return out


def worker(gpu, node, pattern):
    import torch
    from roofbench.engram_gather import engram_gather
    rank = gpu                                  # GPU index == TP rank order; GPUs 0-3 sit on NUMA node 0, 4-7 on node 1
    res = {"gpu": gpu, "node": node, "pattern": pattern, "tp_rank": rank}
    row_lo = ROWS_ALL * rank // TP
    row_hi = ROWS_ALL * (rank + 1) // TP
    n = row_hi - row_lo if pattern.startswith("per_rank") else ROWS_ALL
    t0 = time.time()
    if pattern == "per_rank_device":
        w = torch.zeros(n, DIM, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
        s = torch.zeros(n, DIM // BLK, dtype=torch.uint8, device="cuda").view(torch.float8_e8m0fnu)
        res["setup_s"] = round(time.time() - t0, 1)
    else:
        os.sched_setaffinity(0, node_cpus(node))   # first touch lands on this node
        nbytes = n * (DIM + DIM // BLK)
        mm = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        mm.madvise(mmap.MADV_HUGEPAGE)
        arr = np.frombuffer(mm, dtype=np.uint8)
        arr[:: mmap.PAGESIZE] = 0                # pre-fault page by page (as _HostTable does for the per_rank layout)
        t1 = time.time()
        rc = torch.cuda.cudart().cudaHostRegister(int(arr.ctypes.data), nbytes, 0)
        err = int(rc[0] if isinstance(rc, tuple) else rc)
        res.update(host_bytes=nbytes, rows=n, register_err=err, prefault_s=round(t1 - t0, 1), register_s=round(time.time() - t1, 1))
        raw_ptr = int(arr.ctypes.data)
        try:
            with open("/proc/self/numa_maps") as f:
                best = None
                for line in f:
                    start = int(line.split()[0], 16)
                    if start <= raw_ptr and (best is None or start > best[0]):   # the mapping that contains the table
                        best = (start, line)
                res["numa_maps"] = best[1].strip()[:160]
                res["placement"] = dict(re.findall(r"N(\d+)=(\d+)", best[1]))
            with open("/proc/self/smaps_rollup") as f:
                res["anon_huge_kb"] = int(re.search(r"AnonHugePages:\s+(\d+)", f.read()).group(1))
        except Exception:  # noqa
            res["proc_err"] = traceback.format_exc()[-200:]
        raw = torch.frombuffer(mm, dtype=torch.uint8)
        w, s = raw[: n * DIM].view(torch.float8_e4m3fn), raw[n * DIM:].view(torch.float8_e8m0fnu)
        w_ptr, s_ptr = w.data_ptr(), s.data_ptr()   # UVA: the host address is the device-visible address
    if pattern == "per_rank_device":
        w_ptr, s_ptr = w.data_ptr(), s.data_ptr()
    res["row_lo"], res["row_hi"] = (row_lo, row_hi) if pattern.startswith("per_rank") else (0, ROWS_ALL)
    gen = torch.Generator(device="cuda").manual_seed(1000 + rank if pattern.startswith("per_rank") else 7)
    for T in T_GRID:
        ids = torch.randint(0, ROWS_ALL, (T * IDS_PER_TOKEN,), device="cuda", dtype=torch.int64, generator=gen)   # n-gram hash ~ uniform
        owned = ((ids >= res["row_lo"]) & (ids < res["row_hi"])).sum().item()
        out = torch.empty(ids.numel(), DIM, dtype=torch.bfloat16, device="cuda")
        fn = lambda: engram_gather(w_ptr, s_ptr, ids, out, DIM, BLK, row_lo=res["row_lo"], row_hi=res["row_hi"])
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        ts = []
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        for _ in range(20):
            torch.cuda.synchronize()
            e0.record()
            fn()
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        ts.sort()
        res[T] = {"ids": ids.numel(), "owned": owned, "ms_med": round(ts[10], 5), "ms_min": round(ts[0], 5), "ms_p90": round(ts[17], 5),
                  "us_per_owned_row": round(ts[10] * 1000 / max(owned, 1), 3)}
        print("ENG_WORKER_ROW", gpu, node, pattern, T, json.dumps(res[T]), flush=True)
    print("ENG_WORKER " + json.dumps(res), flush=True)


def run_wave(jobs, results, max_sec, tag):
    procs = {}
    for gpu, node, pattern in jobs:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), ROOF142_PHYS=str(gpu))
        name = "%s_g%d_n%d" % (pattern, gpu, node)
        lf = open(C.DIR + "/logs/eng_%s_%s.log" % (tag, name), "w")
        p = subprocess.Popen([sys.executable, "-u", "-m", "roofbench.eng", "--worker", str(gpu), str(node), pattern], cwd=C.DIR + "/bench", env=env, stdout=lf, stderr=subprocess.STDOUT)
        procs[name] = (p, lf)
    t0 = time.time()
    while any(p.poll() is None for p, _ in procs.values()) and time.time() - t0 < max_sec:
        time.sleep(10)
    print("ENG wave", tag, "elapsed", round(time.time() - t0, 1), flush=True)
    for name, (p, lf) in procs.items():
        if p.poll() is None:
            p.kill()
        lf.close()
        path = C.DIR + "/logs/eng_%s_%s.log" % (tag, name)
        try:
            with open(path) as f:
                txt = f.read()
            lines = [l for l in txt.splitlines() if l.startswith("ENG_WORKER ")]
            results[name] = json.loads(lines[-1][len("ENG_WORKER "):]) if lines else {"error": txt[-700:]}
        except Exception as e:  # noqa
            results[name] = {"error": repr(e)}


def main():
    if len(sys.argv) > 4 and sys.argv[1] == "--worker":     # the stage driver passes the stage name as argv[1]
        worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
        return 0
    results = {}
    stage = os.environ.get("ROOF142_STAGE", "eng")
    todo = [("per_rank_host", 0), ("per_rank_host", 1), ("shared_host", 0), ("shared_host", 1), ("per_rank_device", -1)]
    if stage == "eng2":                              # placement re-check only: the 11.8 GiB per-rank shards, both nodes
        todo = [("per_rank_host", 0), ("per_rank_host", 1)]
    for pattern, node in todo:
        run_wave([(g, node, pattern) for g in range(8)], results, 1200, "%s_n%d" % (pattern, node))
        json.dump({"results": results}, open(C.DIR + "/results/%s.json" % stage, "w"), indent=1)
    print("eng.json written", len(results), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
