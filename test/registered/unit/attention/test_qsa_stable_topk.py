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

    def test_only_unsupported_dispatch_falls_back(self):
        op = Mock(
            side_effect=NotImplementedError(
                "top_k_ragged_transform with dsa_graph_safe=True requires native FilteredTopK (k <= 2048 and 128 KiB shared memory) or a supported CUB call."
            )
        )
        flashinfer = SimpleNamespace(
            TopKTieBreak=SimpleNamespace(SMALL=1), top_k_ragged_transform=op
        )
        scores = SimpleNamespace(is_cuda=True, device="cpu")
        with (
            patch.dict(sys.modules, {"flashinfer": flashinfer}),
            patch.object(kernel, "_is_npu", False),
            patch.object(kernel, "is_hip", return_value=False),
            patch.object(kernel, "is_batch_invariant_mode_enabled", return_value=True),
            patch.object(kernel, "_stable_ragged_topk") as fallback,
        ):
            start, end = torch.tensor([2]), torch.tensor([8])
            self.assertIs(
                kernel.qsa_fast_topk(scores, start, end, 512), fallback.return_value
            )
            op.side_effect = NotImplementedError("different reason")
            with self.assertRaisesRegex(NotImplementedError, "different reason"):
                kernel.qsa_fast_topk(scores, start, end, 512)
            fallback.assert_called_once()


if __name__ == "__main__":
    unittest.main()
