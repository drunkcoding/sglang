"""SM120 Qwen4 local gated-finalize regression test (H=2560, top_k=10).

moe_finalize_shared_gate must match moe_finalize_fuse_shared(..., None, 10)
then fused_gate_sigmoid_mul_add bit for bit; shared_expert_gate gives the
FP32 gate. Run: python test/manual/layers/test_qwen4_local_finalize.py
"""

import itertools
import unittest

import torch

from sglang.kernels.ops.elementwise.elementwise import (
    fused_gate_sigmoid_mul, fused_gate_sigmoid_mul_add
)
from sglang.kernels.ops.moe.moe_finalize_fuse_shared import (
    moe_finalize_fuse_shared, moe_finalize_shared_gate
)
from sglang.kernels.ops.moe.shared_expert_gate import shared_expert_gate

DEV, H, TOP_K = "cuda", 2560, 10
M_LIST = (1, 2, 8, 16)
W_DTYPES = (torch.float32, torch.bfloat16)


def _inputs(m, weight_dtype, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    rows = m * TOP_K + 256
    gemm2_out = torch.randn(rows, H, device=DEV, dtype=torch.bfloat16, generator=g)
    idx = torch.randperm(rows, device=DEV, generator=g)[: m * TOP_K].int()
    idx[torch.rand(len(idx), device=DEV, generator=g) < 0.25] = -1
    idx[:TOP_K] = -1  # token 0 has every slot skipped
    weights = torch.rand(m, TOP_K, device=DEV, generator=g).to(weight_dtype)
    hidden = torch.randn(m, H, device=DEV, dtype=torch.bfloat16, generator=g)
    w = torch.randn(H, device=DEV, dtype=torch.bfloat16, generator=g)
    shared = torch.randn(m, H, device=DEV, dtype=torch.bfloat16, generator=g)
    return gemm2_out, idx, weights, hidden, w, shared


def _reference(gemm2_out, idx, weights, hidden, w, shared):
    out = moe_finalize_fuse_shared(gemm2_out, idx, weights, None, TOP_K).clone()
    fused_gate_sigmoid_mul_add(hidden, w, shared, out)
    return out


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
    "requires an SM120 GPU",
)
class TestQwen4LocalFinalize(unittest.TestCase):
    def _check(self, t, gate, out):
        g, idx, weights, hidden, w, shared = t
        ref = _reference(*t)
        self.assertEqual(gate.dtype, torch.float32)
        self.assertTrue(torch.isfinite(gate).all())
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.isfinite(ref).all())
        self.assertTrue(torch.equal(out, ref))
        gated = fused_gate_sigmoid_mul(hidden, w, shared)
        expected = (gate[:, None] * shared.float()).to(torch.bfloat16)
        self.assertTrue(torch.equal(gated, expected))

    def test_matches_reference_exactly(self):
        for i, (m, dtype) in enumerate(itertools.product(M_LIST, W_DTYPES)):
            with self.subTest(m=m, weight_dtype=dtype):
                t = _inputs(m, dtype, 142 + i)
                g, idx, weights, hidden, w, shared = t
                self.assertTrue((idx == -1).any())
                gate = shared_expert_gate(hidden, w)
                out = moe_finalize_shared_gate(g, idx, weights, shared, gate)
                self._check(t, gate, out)

    def test_graph_replay_exact(self):
        for j, dtype in enumerate(W_DTYPES):
            with self.subTest(weight_dtype=dtype):
                m = 16
                t = _inputs(m, dtype, 300 + j)
                g, idx, weights, hidden, w, shared = t
                gate = torch.empty(m, device=DEV, dtype=torch.float32)
                out = torch.empty(m, H, device=DEV, dtype=torch.bfloat16)
                # Compile and warm up outside capture.
                shared_expert_gate(hidden, w, out=gate)
                moe_finalize_shared_gate(g, idx, weights, shared, gate, out=out)
                _reference(*t)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    shared_expert_gate(hidden, w, out=gate)
                    moe_finalize_shared_gate(g, idx, weights, shared, gate, out=out)
                for step in range(3):
                    gen = torch.Generator(device=DEV).manual_seed(1000 + step)
                    for x in (g, hidden, w, shared):
                        x.normal_(generator=gen)
                    new_w = torch.rand(m, TOP_K, device=DEV, generator=gen)
                    weights.copy_(new_w.to(dtype))
                    perm = torch.randperm(g.shape[0], device=DEV, generator=gen)
                    idx.copy_(perm[: m * TOP_K].int())
                    idx[:TOP_K] = -1
                    gate.fill_(float("nan"))
                    out.fill_(float("nan"))
                    graph.replay()
                    self._check(t, gate, out)

    def test_rejects_bad_gate_and_m17(self):
        g, idx, weights, hidden, w, shared = _inputs(4, torch.float32, 55)
        gate = shared_expert_gate(hidden, w)
        for bad in (
            gate.to(torch.bfloat16),
            gate.unsqueeze(1),
            torch.cat((gate, gate[:1])),
        ):
            with self.assertRaises(ValueError):
                moe_finalize_shared_gate(g, idx, weights, shared, bad)
        _, _, _, hidden17, w17, _ = _inputs(17, torch.float32, 56)
        with self.assertRaises((AssertionError, ValueError)):
            shared_expert_gate(hidden17, w17)


if __name__ == "__main__":
    unittest.main()
