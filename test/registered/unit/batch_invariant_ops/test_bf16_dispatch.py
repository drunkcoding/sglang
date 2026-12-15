"""CPU-only checks for batch-invariant BF16 dispatch, including SM12x."""

import unittest
from unittest.mock import Mock, patch

import torch

from sglang.srt.batch_invariant_ops import batch_invariant_ops as ops
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def inputs(m=2048, n=16, k=2048):
    a = torch.empty((m, k), device="meta", dtype=torch.bfloat16)
    b = torch.empty((n, k), device="meta", dtype=torch.bfloat16).T
    return a, b


class TestBF16Dispatch(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.deep = Mock(return_value="deep")
        self.triton = Mock(return_value="triton")
        self.enterContext(
            patch.multiple(
                ops,
                _ENABLE_MM_DEEPGEMM_BF16=True,
                _MIN_BF16_DEEPGEMM_N=16,
                _ENABLE_MM_FALLBACK_VARIANT=True,
                _ENABLE_MM_COMPARISON_TEST=False,
                _failed_bf16_projections=set(),
                _matmul_persistent_triton=self.triton,
                _matmul_persistent_deepgemm=self.deep,
            )
        )
        self.enterContext(
            patch.object(torch, "einsum", side_effect=AssertionError("batch variant"))
        )

    def test_sm12x_only_skips_narrow_projections(self):
        with patch.object(ops, "_MIN_BF16_DEEPGEMM_N", 40):
            for n in [16, 24, 32]:
                a, b = inputs(n=n)
                self.assertEqual(ops.matmul_persistent(a, b), "triton")
            self.deep.assert_not_called()
            for n in (40, 48, 64, 128):
                self.assertEqual(ops.matmul_persistent(*inputs(n=n)), "deep")

    def test_other_devices_keep_supported_shapes(self):
        for n in [16, 128]:
            self.assertEqual(ops.matmul_persistent(*inputs(n=n)), "deep")
        self.triton.assert_not_called()

    def test_failed_projection_uses_triton_across_batch_sizes(self):
        self.deep.side_effect = RuntimeError("JIT failed")
        bias = torch.empty(16, device="meta")
        with self.assertLogs(ops.logger, level="WARNING") as logs:
            for m in (2048, 1, 2048):
                a, b = inputs(m=m)
                self.assertEqual(ops.matmul_persistent(a, b, bias=bias), "triton")
                self.triton.assert_called_with(
                    a=a, b=b, bias=bias, out_dtype=torch.bfloat16
                )
        self.assertEqual(len(logs.records), 1)
        self.deep.assert_called_once()
        self.deep.side_effect = None
        self.assertEqual(ops.matmul_persistent(*inputs(n=128)), "deep")
        self.assertEqual(
            ops.matmul_persistent(*inputs(), out_dtype=torch.float32), "deep"
        )

    def test_comparison_failure_is_not_silenced(self):
        with (
            patch.object(ops, "_ENABLE_MM_COMPARISON_TEST", True),
            patch.object(ops, "calc_diff", return_value=1.0),
        ):
            with self.assertRaises(AssertionError):
                ops.matmul_persistent(*inputs())
        self.assertFalse(ops._failed_bf16_projections)

    def test_fatal_errors_propagate(self):
        for error in (
            torch.OutOfMemoryError("oom"),
            RuntimeError("CUDA error: illegal memory access"),
        ):
            self.deep.side_effect = error
            with self.assertRaises(type(error)):
                ops.matmul_persistent(*inputs())
        self.triton.assert_not_called()
        self.assertFalse(ops._failed_bf16_projections)


if __name__ == "__main__":
    unittest.main()
