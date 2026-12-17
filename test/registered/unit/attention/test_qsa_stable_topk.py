"""CPU reference checks for QSA deterministic top-k on unsupported devices."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention.qsa import kernel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestQSAStableTopK(CustomTestCase):
    def test_tied_scores_and_padding(self):
        generator = torch.Generator().manual_seed(42)
        for k in (512, 2048):
            for width in (0, 128, 512, 2048, 4096):
                with self.subTest(k=k, width=width):
                    rows = 270 if width == 4096 else 10
                    scores = torch.randint(
                        0, 12, (rows, width), generator=generator
                    ).float()
                    starts = torch.arange(rows, dtype=torch.int32) * 37 % max(width, 1)
                    lengths = torch.minimum(
                        width - starts, torch.arange(rows, dtype=torch.int32) * 193
                    )
                    lengths[0] = width
                    lengths[1] = 0
                    ref = torch.full((rows, k), -1, dtype=torch.int32)
                    for i, (a, n) in enumerate(zip(starts.tolist(), lengths.tolist())):
                        idx = (
                            torch.argsort(
                                scores[i, a : a + n], descending=True, stable=True
                            )[:k]
                            .sort()
                            .values
                        )
                        ref[i, : len(idx)] = idx.int()
                    actual = kernel._stable_ragged_topk(scores, starts, lengths, k)
                    torch.testing.assert_close(actual, ref, rtol=0, atol=0)

    def test_fast_path_is_sort_free(self):
        with patch.object(torch, "sort", side_effect=AssertionError("unexpected sort")):
            for width in (296, 512):
                scores = torch.empty(3, width)
                lengths = torch.tensor([0, 7, width], dtype=torch.int32)
                out = kernel._stable_ragged_topk(
                    scores, torch.tensor([5, 47, 0]), lengths, 512
                )
                self.assertEqual(out.dtype, torch.int32)
                self.assertEqual(out.shape, (3, 512))
                self.assertEqual(out[1, :9].tolist(), [0, 1, 2, 3, 4, 5, 6, -1, -1])
                self.assertTrue((out[0] == -1).all())

    def test_batch_and_mask_invariance(self):
        scores = torch.tensor(
            [[90.0, 2.0, 2.0, 1.0, 2.0, 91.0], [88.0, 1.0, 2.0, -torch.inf, 99.0, 88.0]]
        )
        starts = torch.tensor([1, 1], dtype=torch.int32)
        lengths = torch.tensor([4, 3], dtype=torch.int32)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            x = scores.to(dtype)
            out = kernel._stable_ragged_topk(x, starts, lengths, 2)
            self.assertEqual(out.tolist(), [[0, 1], [0, 1]])
            for i in range(2):
                single = kernel._stable_ragged_topk(
                    x[i : i + 1], starts[i : i + 1], lengths[i : i + 1], 2
                )
                torch.testing.assert_close(out[i : i + 1], single, rtol=0, atol=0)
            padded = kernel._stable_ragged_topk(x, starts, lengths, 4)
            self.assertEqual(padded[1].tolist(), [0, 1, -1, -1])

    def test_per_device_smem_gate_precedes_flashinfer(self):
        op = Mock()
        flashinfer = SimpleNamespace(
            TopKTieBreak=SimpleNamespace(SMALL=1), top_k_ragged_transform=op
        )
        start, end = torch.tensor([2]), torch.tensor([8])
        kernel._needs_stable_topk.cache_clear()
        self.addCleanup(kernel._needs_stable_topk.cache_clear)
        with (
            patch.dict(sys.modules, {"flashinfer": flashinfer}),
            patch.object(kernel, "_is_npu", False),
            patch.object(kernel, "is_hip", return_value=False),
            patch.object(kernel, "is_batch_invariant_mode_enabled", return_value=True),
            patch.object(kernel, "_stable_ragged_topk") as fallback,
            patch.object(torch.cuda, "get_device_properties") as props,
        ):
            for i, kib in enumerate((99, 127, 128, 228)):
                device = torch.device("cpu", i)
                scores = SimpleNamespace(is_cuda=True, device=device)
                props.return_value = SimpleNamespace(
                    shared_memory_per_block_optin=kib * 1024
                )
                actual = kernel.qsa_fast_topk(scores, start, end, 512)
                self.assertIs(
                    actual, fallback.return_value if kib < 128 else op.return_value
                )
                kernel._needs_stable_topk(device)
            self.assertEqual(props.call_count, 4)
            self.assertEqual(op.call_count, 2)
            self.assertEqual(fallback.call_count, 2)
            op.side_effect = NotImplementedError("different reason")
            with self.assertRaisesRegex(NotImplementedError, "different reason"):
                kernel.qsa_fast_topk(scores, start, end, 512)


if __name__ == "__main__":
    unittest.main()
