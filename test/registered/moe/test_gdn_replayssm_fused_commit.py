"""CPU unit tests for GDN ReplaySSM fused dual conv-window scatter commit."""

from __future__ import annotations

import ast
import os
import unittest


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))


def _ref_single_scatter(dst, src, dst_indices, step_indices, src_indices):
    num_layers, dst_req_size, dim, km1 = (
        len(dst),
        len(dst[0]),
        len(dst[0][0]),
        len(dst[0][0][0]),
    )
    src_req_size = len(src[0])
    src_step_size = len(src[0][0])
    for req_i in range(len(step_indices)):
        step = step_indices[req_i]
        d_idx = dst_indices[req_i]
        s_idx = src_indices[req_i]
        if (
            0 <= step < src_step_size
            and 0 <= d_idx < dst_req_size
            and 0 <= s_idx < src_req_size
        ):
            for l in range(num_layers):
                for d in range(dim):
                    for w in range(km1):
                        dst[l][d_idx][d][w] = src[l][s_idx][step][d][w]


def _ref_dual_scatter(dst, src, dst_a, step_a, dst_b, step_b, src_indices):
    num_layers, dst_req_size, dim, km1 = (
        len(dst),
        len(dst[0]),
        len(dst[0][0]),
        len(dst[0][0][0]),
    )
    src_req_size = len(src[0])
    src_step_size = len(src[0][0])
    loads = 0
    for req_i in range(len(step_a)):
        s_idx = src_indices[req_i]
        if not (0 <= s_idx < src_req_size):
            continue
        sa, da = step_a[req_i], dst_a[req_i]
        sb, db = step_b[req_i], dst_b[req_i]
        va = 0 <= sa < src_step_size and 0 <= da < dst_req_size
        vb = 0 <= sb < src_step_size and 0 <= db < dst_req_size
        if not (va or vb):
            continue
        for l in range(num_layers):
            if va and vb and sa == sb:
                loads += 1
                for d in range(dim):
                    for w in range(km1):
                        val = src[l][s_idx][sa][d][w]
                        dst[l][da][d][w] = val
                        dst[l][db][d][w] = val
            else:
                if va:
                    loads += 1
                    for d in range(dim):
                        for w in range(km1):
                            dst[l][da][d][w] = src[l][s_idx][sa][d][w]
                if vb:
                    loads += 1
                    for d in range(dim):
                        for w in range(km1):
                            dst[l][db][d][w] = src[l][s_idx][sb][d][w]
    return loads


class TestGdnReplaySsmFusedCommit(unittest.TestCase):
    def test_dual_scatter_matches_two_sequential_scatters_and_saves_loads(self):
        # 2 layers, 6 cache slots, dim=4, km1=3; src has 4 reqs, 4 draft steps
        src = [
            [
                [[[l * 1000 + r * 100 + s * 10 + d + w * 0.1 for w in range(3)] for d in range(4)] for s in range(4)]
                for r in range(4)
            ]
            for l in range(2)
        ]
        dst_seq = [[[[0.0 for _ in range(3)] for _ in range(4)] for _ in range(6)] for _ in range(2)]
        dst_fused = [[[[0.0 for _ in range(3)] for _ in range(4)] for _ in range(6)] for _ in range(2)]

        # req0: same step (both valid -> shared load)
        # req1: different steps (both valid)
        # req2: only rollback valid (track step = -1)
        # req3: freed slot (-1) skipped
        dst_a = [0, 1, 2, -1]
        step_a = [2, 3, 1, 0]
        dst_b = [3, 4, 5, 5]
        step_b = [2, 1, -1, -1]
        src_idx = [0, 1, 2, 3]

        _ref_single_scatter(dst_seq, src, dst_a, step_a, src_idx)
        _ref_single_scatter(dst_seq, src, dst_b, step_b, src_idx)
        loads = _ref_dual_scatter(dst_fused, src, dst_a, step_a, dst_b, step_b, src_idx)

        self.assertEqual(dst_fused, dst_seq)
        # 2 layers * (1 shared + 2 distinct + 1 single + 0 skipped) = 8 loads vs 10 sequential
        self.assertEqual(loads, 8)

    def test_kernel_and_commit_wiring_present(self):
        scatter_path = os.path.join(
            REPO_ROOT, "python/sglang/kernels/ops/mamba/mamba_state_scatter_triton.py"
        )
        with open(scatter_path, "r", encoding="utf-8") as f:
            scatter_src = f.read()
        self.assertIn("def _fused_conv_window_scatter_dual_with_mask_kernel", scatter_src)
        self.assertIn("def fused_conv_window_scatter_dual_with_mask", scatter_src)
        ast.parse(scatter_src, filename=scatter_path)

        commit_path = os.path.join(
            REPO_ROOT,
            "python/sglang/kernels/ops/attention/linear/gdn_replayssm_spec_decode.py",
        )
        with open(commit_path, "r", encoding="utf-8") as f:
            commit_src = f.read()
        self.assertIn("fused_conv_window_scatter_dual_with_mask", commit_src)
        self.assertIn("SGLANG_GDN_REPLAYSSM_FUSED_CONV_SCATTER", commit_src)
        ast.parse(commit_src, filename=commit_path)


if __name__ == "__main__":
    unittest.main()
