"""Direct BF16 decode and chain verification for 4 or 8 query heads sharing one KV head, 512 blocks of 4."""

import torch
import triton
import triton.language as tl


@triton.jit
def _append(K, V, NK, NV, LOC, KS: tl.constexpr, VS: tl.constexpr):
    r = tl.program_id(0)
    d = tl.arange(0, 256)
    slot = tl.load(LOC + r).to(tl.int64)
    tl.store(K + slot * 256 + d, tl.load(NK + r * KS + d), slot != 0)
    tl.store(V + slot * 256 + d, tl.load(NV + r * VS + d), slot != 0)


@triton.jit
def _qsa_direct(
    Q,
    K,
    V,
    LOC,
    MAP,
    REQ,
    IDX,
    LEN,
    POS,
    PART,
    LSE,
    SCALE,
    HEADS: tl.constexpr,
    QS: tl.constexpr,
    MS: tl.constexpr,
    N: tl.constexpr,
    NS: tl.constexpr,
    WIDTH: tl.constexpr,
):
    r = tl.program_id(0)
    split = tl.program_id(1)
    c = split * N + tl.arange(0, N)
    d = tl.arange(0, 256)
    h = tl.arange(0, 16)
    length = tl.load(LEN + r)
    end = tl.load(POS + r) + 1
    if WIDTH > 1:
        # A chain's row i can see the committed prefix and candidates 0..i.
        # Bound both the expanded index blocks and the partial final block.
        length = tl.minimum(length, end)
    n = tl.minimum(length // 4, 512) * 4
    b = tl.load(IDX + r * 512 + c // 4, c < n, -1)
    # The uncompressed tail follows the selected complete blocks.
    pos = tl.where(c < n, b * 4 + c % 4, end // 4 * 4 + c - n)
    valid = (
        (tl.load(LOC + r) != 0)
        & (pos >= 0)
        & (pos < length)
        & ((c < n) | ((c - n < 3) & (pos < end)))
    )
    req = tl.load(REQ + r).to(tl.int64)
    if WIDTH > 1:
        # The request table can still contain tentative/rejected entries.
        # Read this round's candidates from their explicit physical slots,
        # independent of page boundaries and allocation order.
        lane = r % WIDTH
        rel = pos - (end - 1 - lane)
        fresh = valid & (rel >= 0) & (rel <= lane)
        candidate = tl.load(LOC + (r - lane) + rel, fresh, 0).to(tl.int64)
        history = tl.load(MAP + req * MS + pos, valid & (rel < 0), 0).to(tl.int64)
        slot = tl.where(fresh, candidate, history)
        valid = valid & (slot != 0)
    else:
        slot = tl.load(MAP + req * MS + pos, valid, 0).to(tl.int64)
    q = tl.load(Q + r * QS + h[:, None] * 256 + d[None, :], h[:, None] < HEADS, 0.0)
    k = tl.load(K + slot[:, None] * 256 + d[None, :], valid[:, None], 0.0)
    v = tl.load(V + slot[:, None] * 256 + d[None, :], valid[:, None], 0.0)
    scores = tl.dot(q, tl.trans(k)) * (SCALE * 1.4426950408889634)
    scores = tl.where(valid[None, :], scores, -float("inf"))
    m = tl.max(scores, 1)
    safe = tl.where(m == -float("inf"), 0.0, m)
    p = tl.exp2(scores - safe[:, None])
    z = tl.sum(p, 1)
    acc = tl.dot(p.to(tl.bfloat16), v)
    off = (r * HEADS + h) * NS + split
    tl.store(
        PART + off[:, None] * 256 + d[None, :],
        acc / tl.where(z > 0, z, 1.0)[:, None],
        h[:, None] < HEADS,
    )
    tl.store(LSE + off, m + tl.log2(tl.where(z > 0, z, 1.0)), h < HEADS)


@triton.jit
def _merge(PART, LSE, O, NS: tl.constexpr, PAD: tl.constexpr):
    r = tl.program_id(0)
    s = tl.arange(0, PAD)
    d = tl.arange(0, 256)
    off = r * NS + s
    lse = tl.load(LSE + off, s < NS, -float("inf"))
    m = tl.max(lse, 0)
    weights = tl.exp2(lse - tl.where(m == -float("inf"), 0.0, m))
    partial = tl.load(PART + off[:, None] * 256 + d[None, :], s[:, None] < NS, 0.0)
    z = tl.sum(weights, 0)
    tl.store(
        O + r * 256 + d, tl.sum(partial * weights[:, None], 0) / tl.where(z > 0, z, 1.0)
    )


def direct_decode(
    q,
    kc,
    vc,
    k,
    v,
    loc,
    mapping,
    req,
    idx,
    length,
    pos,
    scale,
    block=128,
    warps=4,
    *,
    width=1,
):
    """One row per candidate in request-major order. Slot zero denotes padding.

    Append runs before all split-attention CTAs on the same stream. Only the
    allocator owns acceptance and rollback; this never edits the request map.
    """
    rows, heads, dim = q.shape
    assert width in (1, 2, 3, 4) and rows % width == 0
    assert heads in (4, 8) and dim == 256 and kc.shape[1:] == (1, 256)
    ns = triton.cdiv(2051, block)
    part = torch.empty((rows, heads, ns, 256), device=q.device, dtype=torch.float32)
    lse = torch.empty((rows, heads, ns), device=q.device, dtype=torch.float32)
    out = torch.empty((rows, heads, 256), device=q.device, dtype=q.dtype)
    _append[(rows,)](kc, vc, k, v, loc, k.stride(0), v.stride(0), num_warps=1)
    _qsa_direct[(rows, ns)](
        q,
        kc,
        vc,
        loc,
        mapping,
        req,
        idx,
        length,
        pos,
        part,
        lse,
        scale,
        heads,
        q.stride(0),
        mapping.stride(0),
        block,
        ns,
        width,
        num_warps=warps,
    )
    _merge[(rows * heads,)](part, lse, out, ns, triton.next_power_of_2(ns), num_warps=4)
    return out
