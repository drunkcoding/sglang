"""eprank: one rank of the EP microbenchmarks (EP4/TP4 and EP8/TP8 on 8x RTX PRO 5000, PCIe, no NVLink).

Isolated operations per "tokens per expert" T (N = T*E/k tokens per rank, every rank holds E/ep local experts):
  dispatch / combine : all-to-all of R = E*T/ep token-expert rows (bf16 and fp8), NCCL
  TP all-reduce       : N x d bf16, NCCL vs FlashInfer PCIe IPC
  all-gather / reduce-scatter : NCCL vs FlashInfer PCIe IPC
  ping-pong          : two ranks, send/recv round trip (intra- and cross-NUMA)
  latency hiding     : two micro-buckets ping-pong: comm(bucket i) overlapped with expert compute(bucket i+1)
                       on a second stream; NCCL vs PCIe IPC comm.
All ranks run identical sequences. Rank 0 merges (max over ranks of the local median) and writes results/ep<ep>_g<g>.json.
"""
import json, os, sys, time, traceback

import torch
import torch.distributed as dist

from roofbench import common as C

T_GRID = [1, 4, 16, 64, 256, 1024, 2048]
IPC_MAX_ELEM = 160 * 2**20  # keep IPC slabs modest; larger sizes fall back to NCCL-only


class Rank:
    def __init__(self, model, dt, ep, bench_cls):
        import flashinfer.comm as fc
        import flashinfer.gemm as fg
        import flashinfer.fused_moe as fm
        self.t, self.fc, self.fg, self.fm = torch, fc, fg, fm
        m = C.MODELS[model]
        self.model, self.d, self.dff, self.E, self.k = model, m["d"], m["dff"], m["E"], m["k"]
        self.dt, self.s, self.ep = dt, C.SW[dt], ep
        self.G = self.E // ep
        b = bench_cls(torch, model, dt)
        self.w13, self.w2 = b.w13[: self.G].clone(), b.w2[: self.G].clone()
        del b
        torch.cuda.empty_cache()
        self.flusher = C.Flusher(torch)
        self.comm_pg = dist.new_group(backend="nccl")
        self.xs = torch.cuda.Stream()
        self.o = {}

    def x(self, rows, k, dt=None):
        v = torch.randn(rows, k, device="cuda") * 0.5
        if (dt or self.dt) == "bf16":
            return v.bfloat16()
        return v.to(torch.float8_e4m3fn)

    def ctime(self, fn, reps=15, warm=4):
        """Collective timing: every rank times itself on a barrier-aligned start; result = max over ranks of medians."""
        t = self.t
        for _ in range(warm):
            fn()
        t.cuda.synchronize()
        dist.barrier()
        ts = []
        e0, e1 = t.cuda.Event(True), t.cuda.Event(True)
        for _ in range(reps):
            self.flusher.flush()
            dist.barrier()
            e0.record()
            fn()
            e1.record()
            t.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        ts.sort()
        med = ts[len(ts) // 2]
        q = t.tensor([med, ts[-1], ts[0]], device="cuda")
        dist.all_reduce(q, op=dist.ReduceOp.MAX)
        return dict(ms=round(float(q[0]), 6), p90_maxrank=round(float(q[1]), 6), min_maxrank=round(float(q[2]), 6), local_med=round(med, 6), rank=dist.get_rank())

    # ---------------- isolated communication operations
    def comm_ops(self, T):
        t, d, E, k, ep = self.t, self.d, self.E, self.k, self.ep
        N, R = T * E // k, E * T // ep
        out = {}
        xb = self.x(R, d, "bf16").contiguous()
        buf = xb.clone()
        ob = torch.empty_like(buf)
        out["nccl_a2a_bf16"] = (lambda: dist.all_to_all_single(ob, buf), R * d * 2, "rows R=%d x d bf16" % R)
        x8 = self.x(R, d, "fp8").view(torch.uint8).contiguous()
        b8 = x8.clone()
        o8 = torch.empty_like(b8)
        out["nccl_a2a_fp8"] = (lambda: dist.all_to_all_single(o8, b8), R * d, "rows R=%d x d fp8" % R)
        del x8
        ar = self.x(N, d, "bf16").contiguous()
        ab = ar.clone()
        out["nccl_allreduce"] = (lambda: dist.all_reduce(ab), N * d * 2, "N=%d x d bf16" % N)
        ipc = {"ok": False, "reason": "N*d over the IPC slab cap"}
        if N * d <= IPC_MAX_ELEM:
            try:
                ws = self.fc.PcieIpcAllReduceWorkspace(group=dist.group.WORLD, max_numel=N * d, dtype=torch.bfloat16)
                aob = torch.empty_like(ab)
                out["ipc_allreduce"] = (lambda: ws.all_reduce(ab, out=aob), N * d * 2, "N=%d x d bf16" % N)
                ipc = {"ok": True}
                self.keep = ws
            except Exception:  # noqa
                ipc = {"ok": False, "error": traceback.format_exc()[-700:]}
        out["_ipc_allreduce_status"] = ipc
        if T <= 1024:
            gi = ar.contiguous()
            go = torch.empty(ep * N, d, device="cuda", dtype=torch.bfloat16)
            out["nccl_allgather"] = (lambda: dist.all_gather_into_tensor(go, gi), N * d * 2, "N=%d x d bf16" % N)
            ri = torch.randn(ep * N, d, device="cuda", dtype=torch.bfloat16)
            ro = torch.empty(N, d, device="cuda", dtype=torch.bfloat16)
            out["nccl_reduce_scatter"] = (lambda: dist.reduce_scatter_tensor(ro, ri), N * d * 2, "N=%d x d bf16" % N)
            if N * d <= IPC_MAX_ELEM:
                try:
                    ws_ag = self.fc.PcieIpcAllGatherWorkspace(group=dist.group.WORLD, max_numel=N * d, dtype=torch.bfloat16)
                    out["ipc_allgather"] = (lambda: ws_ag.all_gather(gi, out=go), N * d * 2, "N=%d x d bf16" % N)
                    self.keep_ag = ws_ag
                except Exception:  # noqa
                    out["_ipc_allgather_status"] = {"ok": False, "error": traceback.format_exc()[-700:]}
                try:
                    ws_rs = self.fc.PcieIpcReduceScatterWorkspace(group=dist.group.WORLD, max_numel=N * d, dtype=torch.bfloat16)
                    out["ipc_reduce_scatter"] = (lambda: ws_rs.reduce_scatter(ri, out=ro), N * d * 2, "N=%d x d bf16" % N)
                    self.keep_rs = ws_rs
                except Exception:  # noqa
                    out["_ipc_rs_status"] = {"ok": False, "error": traceback.format_exc()[-700:]}
        return out

    def pingpong(self, rows_list):
        t, d, rank, ep = self.t, self.d, dist.get_rank(), self.ep
        res = []
        for label, a, b in (("intra_numa", 0, 1), ("cross_numa", 0, ep // 2)):
            for rows in rows_list:
                buf = torch.randn(rows, d, device="cuda", dtype=torch.bfloat16)
                ack = torch.zeros(1, device="cuda", dtype=torch.bfloat16)
                tmp = torch.empty_like(buf)
                I = 20
                e0, e1 = t.cuda.Event(True), t.cuda.Event(True)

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
                t.cuda.synchronize()
                dist.barrier()
                rtt = []
                for _ in range(10):
                    self.flusher.flush()
                    dist.barrier()
                    e0.record()
                    pair()
                    e1.record()
                    t.cuda.synchronize()
                    if rank == a:
                        rtt.append(e0.elapsed_time(e1) / I)
                r = {"pair": label, "ranks": [a, b], "rows": rows, "bytes": rows * d * 2}
                if rank == a:
                    rtt.sort()
                    r.update(rtt_ms=round(rtt[5], 6), oneway_us=round(rtt[5] * 500, 3))
                res.append(r)
                dist.barrier()
        return res

    # ---------------- latency-hiding ping-pong
    def compute_fn(self, Tb, w13, w2, a_s1, b_s1, a_s2, b_s2, indptr):
        rows = self.G * Tb
        x1 = self.x(rows, self.d)
        x2 = self.x(rows, self.dff)
        if self.dt == "bf16":
            f1 = lambda: self.fg.ragged_bmm(x1, w13, indptr, Tb)
            f2 = lambda: self.fg.ragged_bmm(x2, w2, indptr, Tb)
        else:
            f1 = lambda: self.fm.cute_dsl_sm12x_moe_gemm_fp8(x1, a_s1, w13, b_s1, indptr, tune=False)
            f2 = lambda: self.fm.cute_dsl_sm12x_moe_gemm_fp8(x2, a_s2, w2, b_s2, indptr, tune=False)
        return lambda: (f1(), f2())

    def overlap(self, Tb, nb, impl, ipc_cls=None):
        """comm(bucket) on a second stream overlaps compute(bucket') of the next iteration. I iterations, 2 buckets."""
        t, d, G = self.t, self.d, self.G
        E, k, ep = self.E, self.k, self.ep
        rows = G * Tb
        Nb = Tb * E // k
        indptr = t.arange(0, rows + 1, Tb, device="cuda", dtype=t.int32)
        kb = d // 128
        a1, a2 = t.ones(kb, rows, device="cuda"), t.ones(self.dff // 128, rows, device="cuda")
        b1, b2 = t.ones(G, kb, 2 * self.dff // 128, device="cuda"), t.ones(G, self.dff // 128, d // 128, device="cuda")
        compute = [self.compute_fn(Tb, self.w13, self.w2, a1, b1, a2, b2, indptr) for _ in range(2)]
        bufs = [self.x(Nb, d, "bf16").contiguous() for _ in range(2)]
        outs = [torch.empty_like(bufs[0]) for _ in range(2)]
        ws = None
        if impl == "ipc":
            if ipc_cls is None:
                return {"skip": "ipc workspace unavailable"}
            with t.cuda.stream(self.xs):
                ws = ipc_cls(group=dist.group.WORLD, max_numel=Nb * d, dtype=torch.bfloat16)

            def comm(i):
                with t.cuda.stream(self.xs):
                    ws.all_reduce(bufs[i], out=outs[i])
        else:
            def comm(i):
                with t.cuda.stream(self.xs):
                    dist.all_reduce(bufs[i], group=self.comm_pg)
        I = 8
        ev_c = [t.cuda.Event(), t.cuda.Event()]
        ev_x = [t.cuda.Event(), t.cuda.Event()]

        def compute_only():
            for i in range(I):
                compute[i % 2]()

        def comm_only():
            for i in range(I):
                comm(i % 2)
            t.cuda.current_stream().wait_stream(self.xs)   # the timing events live on the default stream: wait for the comm stream

        def serial():
            cs = t.cuda.current_stream()
            for i in range(I):
                b = i % 2
                compute[b]()
                ev_c[b].record(cs)
                with t.cuda.stream(self.xs):      # comm waits for the compute it depends on, then the next compute waits for it
                    self.xs.wait_event(ev_c[b])
                    comm(b)
                    ev_x[b].record(self.xs)
                cs.wait_event(ev_x[b])

        def overlapped():
            cs = t.cuda.current_stream()
            for i in range(I):
                b = i % 2
                if i >= 2:
                    cs.wait_event(ev_x[b])       # bucket b is reused only after its previous comm finished
                compute[b]()
                ev_c[b].record(cs)
                with t.cuda.stream(self.xs):     # comm(bucket b) overlaps compute(bucket 1-b) of the next iteration
                    self.xs.wait_event(ev_c[b])
                    comm(b)
                    ev_x[b].record(self.xs)
            cs.wait_stream(self.xs)

        r = {"Tb": Tb, "nb": nb, "impl": impl, "rows_per_bucket": rows, "tokens_per_bucket": Nb,
             "comm_bytes_algebraic": Nb * d * 2, "local_experts": G}
        for name, fn in (("compute_only", compute_only), ("comm_only", comm_only), ("serial", serial), ("overlapped", overlapped)):
            try:
                r[name] = self.ctime(fn, reps=10, warm=2)
            except Exception:  # noqa
                r[name] = {"error": traceback.format_exc()[-500:]}
                break
        if ws is not None:
            try:
                ws.destroy()
            except Exception:  # noqa
                pass
        del compute, bufs, outs
        t.cuda.empty_cache()
        return r

    def run_cfg(self, bench_cls, ipc_cls):
        d, E, k, ep = self.d, self.E, self.k, self.ep
        res = {"model": self.model, "dtype": self.dt, "ep": ep, "d": d, "E": E, "k": k, "local_experts": self.G, "ops": [], "pingpong": None, "overlap": []}
        for T in T_GRID:
            ops = self.comm_ops(T)
            rec = {"T": T, "N": T * E // k, "R": E * T // ep}
            for name, val in ops.items():
                if name.startswith("_"):
                    rec[name] = val
                    continue
                fn, nbytes, desc = val
                try:
                    rec[name] = {**self.ctime(fn), "bytes": nbytes, "what": desc}
                except Exception:  # noqa
                    rec[name] = {"error": traceback.format_exc()[-400:]}
                    break  # a failed collective leaves the group un synchronised; stop this T for every rank alike
            res["ops"].append(rec)
            print("EP", self.model, self.dt, ep, "T", T, {n: (v or {}).get("ms") for n, v in rec.items() if isinstance(v, dict) and "ms" in v}, flush=True)
            for a in ("keep", "keep_ag", "keep_rs"):
                if hasattr(self, a):
                    try:
                        getattr(self, a).destroy()
                    except Exception:  # noqa
                        pass
                    delattr(self, a)
            torch.cuda.empty_cache()
        res["pingpong"] = self.pingpong([1, 8, 64, 512, 4096])
        for Tb in (1, 4, 16, 64, 256, 1024):
            for impl in ("nccl", "ipc"):
                try:
                    r = self.overlap(Tb, 2, impl, ipc_cls)
                except Exception:  # noqa
                    r = {"Tb": Tb, "nb": 2, "impl": impl, "error": traceback.format_exc()[-500:]}
                res["overlap"].append(r)
                print("EP overlap", self.model, self.dt, ep, json.dumps(r), flush=True)
        return res


def main():
    world, rank, port, path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", port)
    import torch
    torch.manual_seed(0)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    torch.cuda.set_device(0)
    import flashinfer.comm as fc
    from roofbench.worker import Bench
    ipc_cls = getattr(fc, "PcieIpcAllReduceWorkspace", None)
    res = {"world": world, "rank": rank, "ipc_available": ipc_cls is not None, "configs": []}
    # The PCIe IPC launch config starts from a slow seed; tune it once per (world, hidden) so the IPC numbers are fair.
    if ipc_cls is not None and os.environ.get("ROOF142_IPC_TUNE") == "1":
        import time
        res["ipc_tune"] = {}
        for name, d in (("dsv41", 5120), ("qwen4", 2048)):
            t0 = time.time()
            try:
                ws = ipc_cls(group=dist.group.WORLD, max_numel=4096 * d, dtype=torch.bfloat16)
                info = ws.tune([d])
                ws.destroy()
                res["ipc_tune"][name] = {"ok": True, "sec": round(time.time() - t0, 1), "tuned": len(info) if hasattr(info, "__len__") else str(type(info))}
            except Exception:  # noqa
                res["ipc_tune"][name] = {"ok": False, "sec": round(time.time() - t0, 1), "error": traceback.format_exc()[-600:]}
                torch.cuda.synchronize()
                dist.barrier()
            print("EP ipc_tune", name, json.dumps(res["ipc_tune"][name])[:300], flush=True)
    for model in ("dsv41", "qwen4"):
        for dt in ("bf16", "fp8"):
            try:
                r = Rank(model, dt, world, Bench).run_cfg(Bench, ipc_cls)
            except Exception:  # noqa
                r = {"model": model, "dtype": dt, "error": traceback.format_exc()[-1500:]}
            res["configs"].append(r)
            torch.cuda.empty_cache()
            dist.barrier()
    with open(path + ".r%d.json" % rank, "w") as f:   # per-rank copy: a merge failure must not lose the measurements
        json.dump(res, f)
    gathered = [None] * world
    try:
        dist.all_gather_object(gathered, res)
    except Exception:  # noqa
        return 1
    if rank == 0:
        merged = {"world": world, "ranks": world, "ipc_available": res["ipc_available"], "ipc_tuned": os.environ.get("ROOF142_IPC_TUNE") == "1", "ipc_tune": res.get("ipc_tune"), "configs": []}
        for ci in range(len(res["configs"])):
            per = [g["configs"][ci] for g in gathered]
            m = dict(per[0])
            m.pop("error", None)
            if per[0].get("ops"):
                ops = []
                for i, rec in enumerate(per[0]["ops"]):
                    rr = dict(rec)
                    for name in rec:
                        if isinstance(rec[name], dict) and "ms" in rec[name] and all("ms" in p["ops"][i].get(name, {}) for p in per):
                            rr[name] = {**rec[name], "ms": max(p["ops"][i][name]["ms"] for p in per),
                                         "local_med": [p["ops"][i][name]["local_med"] for p in per]}
                    ops.append(rr)
                m["ops"] = ops
                m["overlap"] = []
                for i, o in enumerate(per[0].get("overlap") or []):
                    oo = dict(o)
                    for mode in ("compute_only", "comm_only", "serial", "overlapped"):
                        n_ov = min(len(q.get("overlap") or []) for q in per)
                        if i < n_ov and isinstance(o.get(mode), dict) and "ms" in o[mode] and all("ms" in q["overlap"][i].get(mode, {}) for q in per):
                            oo[mode] = {**o[mode], "ms": max(p["overlap"][i][mode]["ms"] for p in per),
                                        "local_med": [p["overlap"][i][mode]["local_med"] for p in per]}
                    m["overlap"].append(oo)
                pp = {}
                for q in per:
                    for r in q.get("pingpong") or []:
                        if "rtt_ms" in r:
                            pp[(r["pair"], r["rows"])] = r
                m["pingpong"] = sorted(pp.values(), key=lambda r: (r["pair"], r["rows"]))
            merged["configs"].append(m)
        with open(path, "w") as f:
            json.dump(merged, f)
        print("EP_DONE", path, flush=True)
    bad = any("error" in c for c in res["configs"])
    dist.barrier()
    dist.destroy_process_group()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
