"""fcheck: semantic check of FlashInfer cutlass_fused_moe (SM120 module) with fake weights.

Both models, both dtypes. T == 1 (one token-expert pair per expert) against a full reference: the weighted sum of
expert FFNs, gate/up order both ways. T == 16 checked on sampled tokens. Reports the CPU affinity a worker sees
(launch-overhead contention when 8 workers run in parallel). Output: results/fcheck.json
"""
import json, os, sys, traceback

from roofbench import common as C

T16 = 16
SAMPLE = 512


def main():
    import torch
    import torch.nn.functional as F
    from roofbench.worker import Bench, as_tensor
    res = {"cpu_affinity": sorted(os.sched_getaffinity(0)), "cpu_count": os.cpu_count(), "configs": []}
    print("FCHECK affinity", res["cpu_affinity"][:48], "n=", len(res["cpu_affinity"]), "cpu_count", res["cpu_count"], flush=True)
    rel = lambda a, b: round(float((a.float() - b).norm() / (b.norm() + 1e-9)), 5)
    for model in ("dsv41", "qwen4"):
        for dt in ("bf16", "fp8"):
            torch.manual_seed(0)
            r = {"model": model, "dtype": dt}
            try:
                b = Bench(torch, model, dt)
                r["T1"] = b.moe_check(1)
                t, E, k, d, dff = b.t, b.E, b.k, b.d, b.dff
                N = T16 * E // k
                x = b.x(N, d)
                ids = ((t.arange(N, device="cuda")[:, None] + t.arange(k, device="cuda")[None, :] * (E // k)) % E).to(torch.int32)
                wgt = t.full((N, k), 1.0 / k, device="cuda", dtype=t.float32)
                y = info = None
                for scales in b.scale_combos():
                    try:
                        y, info = as_tensor(b.fm.cutlass_fused_moe(x, ids, wgt, b.w13, b.w2, t.bfloat16, scales))
                        if y is not None:
                            break
                    except Exception:  # noqa
                        pass
                sel = t.linspace(0, N - 1, min(SAMPLE, N)).long()
                xf = x[sel].float()
                layouts = ("gate_first", "gate_last", "gate_even", "gate_odd")  # fc1 rows: [gate; up] halves or interleaved
                acc = {n: t.zeros(sel.numel(), d, device="cuda") for n in layouts}
                for g in range(E):
                    hit = (ids[sel] == g).nonzero()
                    if hit.numel() == 0:
                        continue
                    w13g, w2g = b.w13[g].float(), b.w2[g].float()
                    rows = hit[:, 0]
                    h = xf[rows]
                    parts = {"gate_first": (w13g[:dff], w13g[dff:]), "gate_last": (w13g[dff:], w13g[:dff]),
                             "gate_even": (w13g[0::2], w13g[1::2]), "gate_odd": (w13g[1::2], w13g[0::2])}
                    for n in layouts:
                        wg, wu = parts[n]
                        acc[n].index_add_(0, rows, (F.silu(h @ wg.t()) * (h @ wu.t())) @ w2g.t() * (1.0 / k))
                out16 = {"T": T16, "tokens": int(sel.numel()), "info": info}
                if y is not None:
                    for n in layouts:
                        ref = acc[n]
                        c = float((y[sel].float() * ref).sum() / ((ref * ref).sum() + 1e-9))
                        out16[n] = {"rel": rel(y[sel], ref), "best_scale": round(c, 4), "rel_after_scale": rel(y[sel] * (1.0 / c if c else 1.0), ref)}
                r["T16"] = out16
            except Exception:  # noqa
                r["error"] = traceback.format_exc()[-1500:]
            res["configs"].append(r)
            print("FCHECK", json.dumps(r)[:1200], flush=True)
            del b
            torch.cuda.empty_cache()
    with open(C.DIR + "/results/fcheck.json", "w") as f:
        json.dump(res, f)
    print("fcheck.json written", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
