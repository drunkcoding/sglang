"""CPU unit tests for disjoint dual CUDA Green Context SM partitioning & stream wiring."""

from __future__ import annotations

import importlib.util
import os
import types
import unittest


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))


def _load_green_ctx_module():
    import sys

    path = os.path.join(REPO_ROOT, "python/sglang/srt/utils/green_ctx.py")
    spec = importlib.util.spec_from_file_location("green_ctx_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestSm120GreenCtx(unittest.TestCase):
    def setUp(self):
        self.mod = _load_green_ctx_module()

    def test_compute_sm_split_rtx_pro_5000_and_5090_disjoint(self):
        cfg = self.mod.GreenContextConfig(
            enabled=True,
            side_sm_ratio=0.15,
            min_sm_granularity=8,
            min_side_sms=8,
            min_main_sms=16,
        )
        for total_sms in (140, 170, 188, 128, 96):
            main_sms, side_sms = self.mod.compute_sm_split(total_sms, cfg)
            self.assertEqual(main_sms % 8, 0)
            self.assertEqual(side_sms % 8, 0)
            self.assertGreaterEqual(side_sms, 8)
            self.assertGreaterEqual(main_sms, 16)
            self.assertLessEqual(main_sms + side_sms, total_sms)
            # Remainder below granularity is at most 7 SMs
            self.assertLess(total_sms - (main_sms + side_sms), 8)

    def test_compute_sm_split_explicit_side_count_and_clamping(self):
        cfg = self.mod.GreenContextConfig(
            enabled=True,
            side_sm_count=24,
            min_sm_granularity=8,
            min_side_sms=8,
            min_main_sms=16,
        )
        main_sms, side_sms = self.mod.compute_sm_split(140, cfg)
        self.assertEqual(side_sms, 24)
        self.assertEqual(main_sms, 112)  # floor(140/8)*8 - 24 = 136 - 24 = 112

        # RTX 5060 Ti (36 SMs): usable=32, side clamped to 16 so main >= 16
        main_sms, side_sms = self.mod.compute_sm_split(36, cfg)
        self.assertEqual((main_sms, side_sms), (16, 16))

    def test_compute_sm_split_rejects_tiny_gpu(self):
        cfg = self.mod.GreenContextConfig(
            enabled=True,
            min_sm_granularity=8,
            min_side_sms=8,
            min_main_sms=16,
        )
        with self.assertRaises(ValueError):
            self.mod.compute_sm_split(16, cfg)

    def test_maybe_init_qwen4_green_ctx_streams_registers_streams(self):
        fake_streams = self.mod.DisjointGreenContextStreams(
            device_index=0,
            total_sms=140,
            main_sms=112,
            side_sms=24,
            main_stream="MAIN_GREEN_STREAM",
            side_stream="SIDE_GREEN_STREAM",
            is_green_ctx=True,
        )

        class _FakeRuntimeCtx:
            def __init__(self):
                self.resources = types.SimpleNamespace(streams={}, buffers={})

            def set_stream(self, name, stream):
                self.resources.streams[name] = stream

        orig_create = self.mod.create_disjoint_green_ctx_streams
        self.mod.create_disjoint_green_ctx_streams = lambda config=None: fake_streams
        try:
            ctx = _FakeRuntimeCtx()
            cfg = self.mod.GreenContextConfig(enabled=True)
            res = self.mod.maybe_init_qwen4_green_ctx_streams(runtime_ctx=ctx, config=cfg)
            self.assertIs(res, fake_streams)
            self.assertEqual(ctx.resources.streams["main_green"], "MAIN_GREEN_STREAM")
            self.assertEqual(ctx.resources.streams["alt"], "SIDE_GREEN_STREAM")
            self.assertEqual(ctx.resources.streams["ple_prefetch"], "SIDE_GREEN_STREAM")
            self.assertIs(ctx.resources.buffers["qwen4_green_ctx"], fake_streams)

            # Disabled config is a clean no-op
            ctx2 = _FakeRuntimeCtx()
            res2 = self.mod.maybe_init_qwen4_green_ctx_streams(
                runtime_ctx=ctx2, config=self.mod.GreenContextConfig(enabled=False)
            )
            self.assertIsNone(res2)
            self.assertEqual(ctx2.resources.streams, {})
        finally:
            self.mod.create_disjoint_green_ctx_streams = orig_create


if __name__ == "__main__":
    unittest.main()
