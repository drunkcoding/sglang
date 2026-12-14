"""eptail: PCIe IPC vs NCCL in the small-message regime (token counts that decode actually produces).

For d in {5120 (DeepSeek-V4.1), 2048 (Qwen4)} and N in 1..1024 tokens per rank: all-reduce of (N, d) bf16
with NCCL and with the FlashInfer PcieIpcAllReduceWorkspace (tuned once per hidden), plus ping-pong latency.
No model weights needed. Rank 0 merges and writes results/<stage>.json. Output rows carry max-over-ranks medians.
"""
import json, os, sys, time, traceback

import torch
import torch.distributed as dist

from roofbench import common as C

N_GRID = [1, 2, 4, 8, 16, 32, 64, 128, 256, 1024]


def merge_max(per, key):
    vals = [p[key] for p in per if isinstance(p.get(key), dict) and "ms" in p[key]]
    if len(vals) != len(per):
        return None
    return {**per[0][key], "ms": max(v["ms"] for v in vals), "local_med": [v["local_med"] for v in vals]}


def main():
    world, rank, port, path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", port)
    import flashinfer.comm as fc
    torch.manual_seed(0)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    torch.cuda.set_device(0)
    flusher = C.Flusher(torch)
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)

    def ctime(fn, reps=30, warm=5):
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        dist.barrier()
        ts = []
        for _ in range(reps):
            flusher.flush()
            dist.barrier()
            e0.record()
            fn()
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        ts.sort()
        med = ts[len(ts) // 2]
        q = torch.tensor([med, ts[-1], ts[0]], device="cuda")
        dist.all_reduce(q, op=dist.ReduceOp.MAX)
        return {"ms": round(float(q[0]), 6), "p90": round(float(q[1]), 6), "min": round(float(q[2]), 6), "local_med": round(med, 6), "rank": rank}

    rows = []
    tune = {}
    for name, d in (("dsv41", 5120), ("qwen4", 2048)):
        if os.environ.get("ROOF142_IPC_TUNE") == "1":
            t0 = time.time()
            try:
                ws = fc.PcieIpcAllReduceWorkspace(group=dist.group.WORLD, max_numel=1024 * d, dtype=torch.bfloat16)
                ws.tune([d])
                ws.destroy()
                tune[name] = {"ok": True, "sec": round(time.time() - t0, 1)}
            except Exception:  # noqa
                tune[name] = {"ok": False, "error": traceback.format_exc()[-400:]}
            dist.barrier()
        ws = None
        try:
            ws = fc.PcieIpcAllReduceWorkspace(group=dist.group.WORLD, max_numel=1024 * d, dtype=torch.bfloat16)
        except Exception:  # noqa
            ws = None
        for N in N_GRID:
            buf = torch.randn(N, d, device="cuda", dtype=torch.bfloat16)
            out = torch.empty_like(buf)
            row = {"d": d, "N": N, "bytes": N * d * 2}
            try:
                row["nccl_allreduce"] = ctime(lambda: dist.all_reduce(buf))
            except Exception:  # noqa
                row["nccl_allreduce"] = {"error": traceback.format_exc()[-300:]}
            if ws is not None:
                try:
                    row["ipc_allreduce"] = ctime(lambda: ws.all_reduce(buf, out=out))
                except Exception:  # noqa
                    row["ipc_allreduce"] = {"error": traceback.format_exc()[-300:]}
            rows.append(row)
            print("EPTAIL", name, N, {k: v.get("ms") for k, v in row.items() if isinstance(v, dict)}, flush=True)
            del buf, out
        if ws is not None:
            ws.destroy()
        dist.barrier()
    # ping-pong at token granularity: rank 0 <-> rank 1 (same NUMA) and rank 0 <-> rank world//2
    pp = []
    for label, a, b in (("intra_numa", 0, 1), ("cross_numa", 0, world // 2)):
        for N in (1, 4, 16, 64):
            buf = torch.randn(N, 5120, device="cuda", dtype=torch.bfloat16)
            tmp = torch.empty_like(buf)
            I = 30

            def pair():
                if rank == a:
                    for _ in range(I):
                        dist.send(buf, b)
                        dist.recv(tmp, b)
                elif rank == b:
                    for _ in range(I):
                        dist.recv(tmp, a)
                        dist.send(buf, a)
            for _ in range(3):
                pair()
            torch.cuda.synchronize()
            dist.barrier()
            rtt = []
            for _ in range(10):
                e0.record()
                pair()
                e1.record()
                torch.cuda.synchronize()
                if rank == a:
                    rtt.append(e0.elapsed_time(e1) / I)
            if rank == a:
                rtt.sort()
                pp.append({"pair": label, "rows": N, "rtt_ms": round(rtt[5], 6), "oneway_us": round(rtt[5] * 500, 3)})
            dist.barrier()
    per = [None] * world
    dist.all_gather_object(per, rows)
    if rank == 0:
        merged = []
        for i, row in enumerate(rows):
            m = dict(row)
            for key in ("nccl_allreduce", "ipc_allreduce"):
                v = merge_max([p[i] for p in per], key)
                if v is not None:
                    m[key] = v
            merged.append(m)
        with open(path, "w") as f:
            json.dump({"world": world, "tuned": bool(tune), "tune": tune, "rows": merged, "pingpong": pp}, f)
        print("EPTAIL_DONE", path, flush=True)
    dist.barrier()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
