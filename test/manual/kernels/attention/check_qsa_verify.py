"""GPU regression for request-major, top-1 speculative QSA verification."""

import torch

from sglang.kernels.ops.attention.qsa_decode import direct_decode
from sglang.srt.layers.attention.qsa.fused_kv import fused_kv_prepare


def check(width, heads):
    prefixes = [
        0,
        1,
        2,
        3,
        4,
        61,
        62,
        63,
        64,
        65,
        2045,
        2047,
        2048,
        2051,
        4094,
        6144,
        0,
    ]
    batch = len(prefixes)
    rows = batch * width
    base = torch.tensor(prefixes, dtype=torch.int32).repeat_interleave(width)
    lane = torch.arange(rows, dtype=torch.int32) % width
    pos = base + lane
    lens = pos + 1
    req = torch.randperm(batch, dtype=torch.int32).repeat_interleave(width)
    pages = torch.randperm(batch * 100, dtype=torch.int32).view(batch, 100) + 1
    mapping = (pages[:, :, None] * 64 + torch.arange(64, dtype=torch.int32)).view(
        batch, -1
    )
    maxslot = (batch * 100 + 1) * 64
    kc, vc = torch.randn(2, maxslot + 2 * rows, 1, 256).unbind()
    k, v = torch.randn(rows, 2, 1, 256).unbind(1)
    q = torch.randn(rows, heads, 256)
    # Leave stale entries in the table for all tentative slots.
    loc = maxslot + torch.randperm(rows)
    loc[-width:] = 0
    idx = torch.full((rows, 512), -1, dtype=torch.int32)
    for i, n in enumerate(lens.tolist()):
        idx[i, : min(n // 4, 512)] = torch.randperm(n // 4, dtype=torch.int32)[:512]
    counts = torch.empty_like(lens)
    ok, ov = torch.zeros(2, rows * 2112, 1, 256).unbind()
    refk, refv = kc.clone(), vc.clone()

    def reference():
        fused_kv_prepare(
            refk,
            refv,
            k,
            v,
            loc,
            mapping,
            req,
            idx,
            lens,
            counts,
            ok,
            ov,
            width,
            4,
            pos,
            True,
            64,
        )
        kk = ok.view(rows, 2112, 256).float()
        vv = ov.view(rows, 2112, 256).float()
        scores = (q.float() @ kk.transpose(1, 2)) / 16
        scores.masked_fill_(
            torch.arange(2112)[None, None, :] >= counts[:, None, None], -torch.inf
        )
        return scores.softmax(-1) @ vv

    def run():
        return direct_decode(
            q, kc, vc, k, v, loc, mapping, req, idx, lens, pos, 1 / 16, width=width
        )

    old = mapping.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = run()

    def compare():
        ref = reference()
        graph.replay()
        diff = (out.float() - ref).abs()
        rel = diff.norm() / ref.norm()
        print(
            "VERIFY",
            width,
            heads,
            "max",
            diff.max().item(),
            "rel",
            rel.item(),
            flush=True,
        )
        assert diff.max() < 0.02 and rel < 0.006
        assert torch.equal(kc, refk) and torch.equal(vc, refv)
        assert not out[-width:].count_nonzero()
        return out.clone()

    before = compare()
    # Future K/V must not change any earlier prediction in the same chain.
    k[width - 1 :: width].normal_()
    v[width - 1 :: width].normal_()
    after = compare()
    assert torch.equal(before[lane < width - 1], after[lane < width - 1])
    assert torch.equal(mapping, old)
    # Commit the first token only. Replace every rejected slot and replay
    # with the next position. This crosses page and compression boundaries.
    first = (lane == 0) & (loc != 0)
    mapping[req[first].long(), pos[first].long()] = loc[first].int()
    loc[:-width] += rows
    k.normal_()
    v.normal_()
    pos.add_(1)
    lens.add_(1)
    for i, n in enumerate(lens.tolist()):
        idx[i, : min(n // 4, 512)] = torch.randperm(n // 4, dtype=torch.int32)[:512]
    compare()


if __name__ == "__main__":
    torch.manual_seed(1214)
    torch.set_default_device("cuda")
    torch.set_default_dtype(torch.bfloat16)
    for width in (2, 3, 4):
        for heads in (4, 8):
            check(width, heads)
    print("VERIFY_PASS", flush=True)
