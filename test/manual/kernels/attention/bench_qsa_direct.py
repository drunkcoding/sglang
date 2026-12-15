"""Compare packed and direct decode on shuffled physical 64-token pages."""

import itertools
import os

import torch

from sglang.kernels.ops.attention.qsa_decode import direct_decode
from sglang.srt.layers.attention.qsa.fused_kv import fused_kv_prepare

torch.manual_seed(1412)
torch.set_default_device("cuda")
torch.set_default_dtype(torch.bfloat16)
r = 300
length = torch.full((r,), 6147, dtype=torch.int32)
length[:10] = torch.tensor([1, 2, 3, 4, 5, 63, 64, 65, 2048, 2050], dtype=torch.int32)
req = torch.randperm(r, dtype=torch.int32)
pages = torch.randperm(r * 100, dtype=torch.int32).reshape(r, 100) + 1
mapping = (pages[:, :, None] * 64 + torch.arange(64, dtype=torch.int32)).reshape(r, -1)
loc = mapping[req, length - 1].long()
loc[9] = 0
pos = length - 1
idx = torch.rand(r, 1536, dtype=torch.float32).argsort(1)[:, :512].int().contiguous()
for i in range(10):
    n = min(int(length[i]) // 4, 512)
    idx[i, :n] = torch.arange(n, dtype=torch.int32)
    idx[i, n:] = -1
kc, vc = torch.randn(2, (r * 100 + 1) * 64, 1, 256).unbind()
heads = int(os.environ.get("QSA_BENCH_HEADS", "8"))
assert heads in (4, 8)
q = torch.randn(r, heads, 256)
k, v = torch.randn(r, 2, 1, 256).unbind(1)
counts = torch.empty_like(length)
ok, ov = torch.zeros(2, r * 2112, 1, 256).unbind()


def pack():
    fused_kv_prepare(
        kc,
        vc,
        k,
        v,
        loc,
        mapping,
        req,
        idx,
        length,
        counts,
        ok,
        ov,
        1,
        4,
        pos,
        True,
        64,
    )


def bench(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(41)]
    events[0].record()
    for ev in events[1:]:
        fn()
        ev.record()
    torch.cuda.synchronize()
    return sorted(a.elapsed_time(b) * 1000 for a, b in itertools.pairwise(events))[20]


old = kc[0].clone()
pack()
refs = []
for i in range(0, r, 20):
    kk = ok.view(r, 2112, 256)[i : i + 20].float()
    vv = ov.view(r, 2112, 256)[i : i + 20].float()
    score = q[i : i + 20].float() @ kk.transpose(1, 2) / 16
    score.masked_fill_(
        torch.arange(2112)[None, None, :] >= counts[i : i + 20, None, None], -torch.inf
    )
    refs.append(score.softmax(-1) @ vv)
ref = torch.cat(refs)
print("PACK_US", bench(pack), flush=True)
for block, warps in [(64, 4), (64, 2), (64, 1), (32, 2), (32, 1), (128, 4), (128, 2)]:

    def run(block=block, warps=warps):
        return direct_decode(
            q, kc, vc, k, v, loc, mapping, req, idx, length, pos, 1 / 16, block, warps
        )

    kc[loc[loc != 0]] = 0
    vc[loc[loc != 0]] = 0
    actual = run().float()
    assert torch.equal(kc[0], old)
    for cache, new in [(kc, k), (vc, v)]:
        assert torch.equal(cache[loc[loc != 0]], new[loc != 0])
    diff = (actual - ref).abs()
    rel = diff.norm() / ref.norm()
    print(
        "DIRECT",
        block,
        warps,
        "max",
        diff.max().item(),
        "rel",
        rel.item(),
        "us",
        bench(run),
        flush=True,
    )
    assert rel < 0.006 and diff.max() < 0.02
print("PASS", flush=True)
