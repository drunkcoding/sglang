"""CPU unit tests for disjoint dual CUDA Green Context SM partitioning & stream wiring."""

from __future__ import annotations

import importlib.util
import os
import sys
import types
import unittest
from contextlib import contextmanager


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))


@contextmanager
def _patch_modules(mapping):
    """Temporarily install fake modules/attributes (with parent package chain)."""
    names = set()
    for full_name in mapping:
        parts = full_name.split(".")
        for i in range(1, len(parts) + 1):
            names.add(".".join(parts[:i]))
    saved = {name: sys.modules.get(name) for name in names}
    try:
        for name in sorted(names):
            if name not in sys.modules:
                pkg = types.ModuleType(name)
                pkg.__path__ = []
                sys.modules[name] = pkg
        for full_name, attrs in mapping.items():
            mod = sys.modules[full_name]
            for key, value in attrs.items():
                setattr(mod, key, value)
        for name in sorted(names):
            if "." in name:
                parent, child = name.rsplit(".", 1)
                if parent in sys.modules:
                    setattr(sys.modules[parent], child, sys.modules[name])
        yield
    finally:
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod


class _FakeStream:
    def __init__(self, name):
        self.name = name
        self.waits = []
        self.recorded = []

    def wait_stream(self, other):
        self.waits.append(other)

    def record_stream(self, stream):
        self.recorded.append(stream)

    def __repr__(self):
        return f"_FakeStream({self.name})"


class _FakeCuda:
    def __init__(self, current):
        self.current = current
        self.available = True
        self.outer_calls = 0

    def is_available(self):
        return self.available

    def current_device(self):
        return 0

    def current_stream(self, *args, **kwargs):
        self.outer_calls += 1
        return self.current

    def stream(self, stream):
        cuda = self

        class _Ctx:
            def __enter__(self):
                self._prev = cuda.current
                cuda.current = stream
                return self

            def __exit__(self, *exc):
                cuda.current = self._prev
                return False

        return _Ctx()


class _FakeTensor:
    def __init__(self, name):
        self.name = name
        self.recorded_streams = []

    def record_stream(self, stream):
        self.recorded_streams.append(stream)

    def __repr__(self):
        return f"_FakeTensor({self.name})"


def _load_green_ctx_module():
    import sys

    path = os.path.join(REPO_ROOT, "python/sglang/srt/utils/green_ctx.py")
    spec = importlib.util.spec_from_file_location("green_ctx_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_qwen4_decode_module():
    path = os.path.join(REPO_ROOT, "python/sglang/srt/layers/moe/qwen4_decode.py")
    spec = importlib.util.spec_from_file_location("qwen4_decode_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _qwen4_decode_stub_modules(fake_torch, green_ctx_mod):
    return {
        "torch": fake_torch,
        "sglang.kernels.ops.communication.all_reduce_fusion": {
            "moe_finalize_shared_gate_all_reduce": lambda *a: None,
        },
        "sglang.kernels.ops.moe.shared_expert_gate": {
            "shared_expert_gate": lambda *a: None,
        },
        "sglang.srt.distributed.device_communicators.symm_workspace": {
            "WorkspaceLease": object,
            "WorkspaceRequest": lambda *a, **k: None,
            "request_group_workspace": lambda *a, **k: None,
        },
        "sglang.srt.layers.dp_attention": {
            "is_enable_moe_cp_allgather": lambda: False,
        },
        "sglang.srt.model_executor.runner": {
            "get_is_capture_mode": lambda: False,
        },
        "sglang.srt.runtime_context": {
            "get_exec": lambda: None,
            "get_lora": lambda: None,
            "get_parallel": lambda: None,
            "get_spec": lambda: None,
            "get_context": lambda: None,
        },
        "sglang.srt.utils.green_ctx": {
            "get_main_green_stream_context": green_ctx_mod.get_main_green_stream_context,
        },
    }


class _FakeDriver:
    CU_GREEN_CTX_DEFAULT_STREAM = 1
    CU_STREAM_NON_BLOCKING = 1

    class CUdevResourceType:
        CU_DEV_RESOURCE_TYPE_SM = 0

    def __init__(
        self,
        actual_sms=110,
        side_override=None,
        remainder_override=None,
    ):
        self.actual_sms = actual_sms
        self.side_override = side_override
        self.remainder_override = remainder_override
        self.split_calls = []
        self.desc_calls = []
        self.next_stream = 100

    @staticmethod
    def _res(sm_count):
        return types.SimpleNamespace(
            type=_FakeDriver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM,
            sm=types.SimpleNamespace(smCount=sm_count),
        )

    def cuDeviceGet(self, device_index):
        return (0, f"CU_DEV:{device_index}")

    def cuDeviceGetDevResource(self, cu_dev, resource_type):
        return (0, self._res(self.actual_sms))

    def cuDevSmResourceSplitByCount(self, nb_groups, input_res, use_flags, min_count):
        self.split_calls.append((nb_groups, min_count, input_res))
        if len(self.split_calls) > 1:
            # Splitting a remainder again is the illegal second split (915).
            return (915, None, 0, None)
        side_count = (
            self.side_override if self.side_override is not None else min_count
        )
        remainder_count = (
            self.remainder_override
            if self.remainder_override is not None
            else self.actual_sms - min_count
        )
        return (0, [self._res(side_count)], 1, self._res(remainder_count))

    def cuDevResourceGenerateDesc(self, resources, nb_resources):
        self.desc_calls.append(list(resources))
        return (0, f"DESC:{len(self.desc_calls)}")

    def cuGreenCtxCreate(self, desc, cu_dev, flags):
        return (0, f"CTX:{desc}")

    def cuGreenCtxStreamCreate(self, ctx, flags, priority):
        self.next_stream += 1
        return (0, self.next_stream)


def _driver_fake_torch(fake_driver, props):
    torch_mod = types.ModuleType("torch")
    cuda_mod = types.SimpleNamespace()
    cuda_mod.is_available = lambda: True
    cuda_mod.current_device = lambda: 0
    cuda_mod.get_device_properties = lambda dev: props
    cuda_mod.ExternalStream = lambda handle, device=None: _FakeStream(
        f"external:{handle}"
    )
    cuda_mod.Stream = lambda device=None: _FakeStream(f"standard:{device}")
    torch_mod.cuda = cuda_mod
    torch_mod.device = lambda type_, index=None: f"{type_}:{index}"
    torch_mod.bfloat16 = "bfloat16"
    return torch_mod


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

    def test_driver_single_split_uses_actual_smcount_and_verifies_partition(self):
        # Device reports 142 SMs via torch props, but the SM dev resource
        # actually exposes 110 SMs (the real SM120 case that hit error 915).
        driver = _FakeDriver(actual_sms=110)
        props = types.SimpleNamespace(
            multi_processor_count=142, major=12, minor=0
        )
        fake_torch = _driver_fake_torch(driver, props)
        driver_attrs = {
            name: getattr(driver, name)
            for name in dir(driver)
            if not name.startswith("_")
        }
        cfg = self.mod.GreenContextConfig(enabled=True)
        with _patch_modules(
            {
                "torch": {
                    "cuda": fake_torch.cuda,
                    "device": fake_torch.device,
                    "bfloat16": fake_torch.bfloat16,
                },
                "cuda.bindings.driver": driver_attrs,
            }
        ):
            streams = self.mod.create_disjoint_green_ctx_streams(
                device_index=0, config=cfg
            )

        self.assertIsNotNone(streams)
        self.assertTrue(streams.is_green_ctx)
        # Exactly one split call, sized from actual sm.smCount=110 (side=16),
        # never a second split on the remainder.
        self.assertEqual(len(driver.split_calls), 1)
        self.assertEqual(driver.split_calls[0][0], 1)
        self.assertEqual(driver.split_calls[0][1], 16)
        # Partition sizes are the actual sm.smCount values: 16 + 94 = 110.
        self.assertEqual(streams.side_sms, 16)
        self.assertEqual(streams.main_sms, 94)
        self.assertEqual(streams.total_sms, 142)
        self.assertEqual(len(driver.desc_calls), 2)
        self.assertEqual(driver.desc_calls[0][0].sm.smCount, 16)
        self.assertEqual(driver.desc_calls[1][0].sm.smCount, 94)
        self.assertEqual(len(streams._handles), 4)

    def test_driver_partition_mismatch_falls_back_to_standard_streams(self):
        # Returned side partition disagrees with the requested size -> reject
        # and fall back instead of creating mismatched green contexts.
        driver = _FakeDriver(actual_sms=110, side_override=8)
        props = types.SimpleNamespace(
            multi_processor_count=142, major=12, minor=0
        )
        fake_torch = _driver_fake_torch(driver, props)
        driver_attrs = {
            name: getattr(driver, name)
            for name in dir(driver)
            if not name.startswith("_")
        }
        with _patch_modules(
            {
                "torch": {
                    "cuda": fake_torch.cuda,
                    "device": fake_torch.device,
                    "bfloat16": fake_torch.bfloat16,
                },
                "cuda.bindings.driver": driver_attrs,
            }
        ):
            streams = self.mod.create_disjoint_green_ctx_streams(
                device_index=0, config=self.mod.GreenContextConfig(enabled=True)
            )

        self.assertIsNotNone(streams)
        self.assertFalse(streams.is_green_ctx)
        self.assertEqual(driver.desc_calls, [])

    def test_maybe_init_uses_get_context_and_preserves_ordinary_on_fallback(self):
        class _Ctx:
            def __init__(self):
                self.resources = types.SimpleNamespace(streams={}, buffers={})

            def set_stream(self, name, stream):
                self.resources.streams[name] = stream

        good = self.mod.DisjointGreenContextStreams(
            device_index=0,
            total_sms=110,
            main_sms=94,
            side_sms=16,
            main_stream="MAIN",
            side_stream="SIDE",
            is_green_ctx=True,
        )
        fallback = self.mod.DisjointGreenContextStreams(
            device_index=0,
            total_sms=110,
            main_sms=94,
            side_sms=16,
            main_stream="MAIN_FALLBACK",
            side_stream="SIDE_FALLBACK",
            is_green_ctx=False,
        )
        ctx = _Ctx()
        # Runtime exposes only get_context() (no get_runtime_context()).
        with _patch_modules(
            {
                "sglang.srt.runtime_context": {"get_context": lambda: ctx},
            }
        ):
            orig_create = self.mod.create_disjoint_green_ctx_streams
            try:
                self.mod.create_disjoint_green_ctx_streams = lambda config=None: good
                res = self.mod.maybe_init_qwen4_green_ctx_streams(
                    config=self.mod.GreenContextConfig(enabled=True)
                )
                self.assertIs(res, good)
                self.assertEqual(ctx.resources.streams["main_green"], "MAIN")
                self.assertEqual(ctx.resources.streams["alt"], "SIDE")
                self.assertEqual(
                    ctx.resources.streams["ple_prefetch"], "SIDE"
                )

                # Driver fallback: leave ordinary streams completely untouched.
                ctx2 = _Ctx()
                sys.modules["sglang.srt.runtime_context"].get_context = lambda: ctx2
                self.mod.create_disjoint_green_ctx_streams = (
                    lambda config=None: fallback
                )
                res2 = self.mod.maybe_init_qwen4_green_ctx_streams(
                    config=self.mod.GreenContextConfig(enabled=True)
                )
                self.assertIsNone(res2)
                self.assertEqual(ctx2.resources.streams, {})
            finally:
                self.mod.create_disjoint_green_ctx_streams = orig_create

    def test_main_green_stream_context_symmetric_wait_even_on_exception(self):
        outer = _FakeStream("outer")
        main = _FakeStream("main_green")
        fake_cuda = _FakeCuda(outer)
        fake_torch = {"cuda": fake_cuda}

        with _patch_modules({"torch": fake_torch}):
            # No registered main_green -> ordinary path yields None, no waits.
            ctx = types.SimpleNamespace(
                resources=types.SimpleNamespace(streams={})
            )
            with self.mod.get_main_green_stream_context(runtime_ctx=ctx) as yield_1:
                self.assertIsNone(yield_1)
            self.assertEqual(main.waits, [])
            self.assertEqual(outer.waits, [])

            ctx = types.SimpleNamespace(
                resources=types.SimpleNamespace(streams={"main_green": main})
            )
            with self.assertRaises(ValueError):
                with self.mod.get_main_green_stream_context(runtime_ctx=ctx) as s:
                    self.assertIs(s, main)
                    self.assertEqual(main.waits, [outer])
                    self.assertIs(fake_cuda.current, main)
                    raise ValueError("boom")
            # Symmetric wait on exit even though the body raised.
            self.assertIn(main, outer.waits)
            self.assertIs(fake_cuda.current, outer)

    def test_qwen4_decode_moe_green_ctx_wiring_and_alt_kept(self):
        outer = _FakeStream("outer")
        main = _FakeStream("main_green")
        alt = _FakeStream("alt")
        fake_cuda = _FakeCuda(outer)
        fake_torch = {
            "cuda": fake_cuda,
            "device": lambda *a: "cuda",
            "bfloat16": "bfloat16",
            "Tensor": _FakeTensor,
        }
        runtime_ctx = types.SimpleNamespace(
            resources=types.SimpleNamespace(
                streams={"main_green": main}, buffers={}
            )
        )
        hidden = _FakeTensor("hidden")
        gate = _FakeTensor("gate")
        shared = _FakeTensor("shared")
        gemm2 = _FakeTensor("gemm2")
        out = _FakeTensor("out")
        finalize_args = []

        class _FakeMLP:
            def __init__(self):
                self.alt_stream = alt
                self.shared_expert_gate = types.SimpleNamespace(weight="W")

            def _forward_shared_experts(self, hidden, apply_gate=False):
                return shared

            def _forward_router_experts(self, hidden, defer_finalize=True):
                return types.SimpleNamespace(
                    gemm2_out=gemm2,
                    expanded_idx_to_permuted_idx="IDX",
                    expert_weights="WEIGHTS",
                )

        class _FakeComm:
            def get_communicator(self):
                return "COMM"

        mapping = _qwen4_decode_stub_modules(fake_torch, self.mod)
        mapping["sglang.srt.runtime_context"]["get_context"] = lambda: runtime_ctx
        with _patch_modules(mapping):
            qwen4 = _load_qwen4_decode_module()
            qwen4.get_is_capture_mode = lambda: True
            qwen4.shared_expert_gate = lambda h, w: gate
            qwen4.moe_finalize_shared_gate_all_reduce = (
                lambda *args: finalize_args.append(args) or out
            )
            result = qwen4.qwen4_decode_moe(hidden, _FakeMLP(), _FakeComm())

        self.assertIs(result, out)
        # Main partition entered/exited with symmetric waits.
        self.assertIs(main.waits[0], outer)
        self.assertIn(main, outer.waits)
        self.assertIs(fake_cuda.current, outer)
        # Shared expert branch still runs on alt (opted-in capture path).
        self.assertEqual(alt.waits, [main])
        self.assertIn(alt, main.waits)
        self.assertEqual(gate.recorded_streams, [main])
        self.assertEqual(shared.recorded_streams, [main])
        # Output allocated on main_green is recorded on the caller's stream.
        self.assertEqual(out.recorded_streams, [outer])
        self.assertEqual(len(finalize_args), 1)

    def test_qwen4_decode_moe_waits_main_on_exception_and_preserves_ordinary(self):
        outer = _FakeStream("outer")
        main = _FakeStream("main_green")
        alt = _FakeStream("alt")
        fake_cuda = _FakeCuda(outer)
        fake_torch = {
            "cuda": fake_cuda,
            "device": lambda *a: "cuda",
            "bfloat16": "bfloat16",
            "Tensor": _FakeTensor,
        }
        runtime_ctx = types.SimpleNamespace(
            resources=types.SimpleNamespace(
                streams={"main_green": main}, buffers={}
            )
        )
        gate = _FakeTensor("gate")
        shared = _FakeTensor("shared")
        out = _FakeTensor("out")

        class _FakeMLP:
            def __init__(self, fail=False):
                self.alt_stream = alt
                self.shared_expert_gate = types.SimpleNamespace(weight="W")
                self.fail = fail

            def _forward_shared_experts(self, hidden, apply_gate=False):
                return shared

            def _forward_router_experts(self, hidden, defer_finalize=True):
                if self.fail:
                    raise RuntimeError("kernel failed")
                return types.SimpleNamespace(
                    gemm2_out=_FakeTensor("gemm2"),
                    expanded_idx_to_permuted_idx="IDX",
                    expert_weights="WEIGHTS",
                )

        class _FakeComm:
            def get_communicator(self):
                return "COMM"

        mapping = _qwen4_decode_stub_modules(fake_torch, self.mod)
        mapping["sglang.srt.runtime_context"]["get_context"] = lambda: runtime_ctx
        with _patch_modules(mapping):
            qwen4 = _load_qwen4_decode_module()
            qwen4.shared_expert_gate = lambda h, w: gate
            qwen4.moe_finalize_shared_gate_all_reduce = lambda *args: out
            qwen4.get_is_capture_mode = lambda: False

            with self.assertRaises(RuntimeError):
                qwen4.qwen4_decode_moe(
                    _FakeTensor("hidden"), _FakeMLP(fail=True), _FakeComm()
                )
            self.assertIn(main, outer.waits)
            self.assertIs(fake_cuda.current, outer)

            # Disabled/fallback: no main_green registered -> ordinary path.
            runtime_ctx.resources.streams.pop("main_green")
            alt.waits.clear()
            out.recorded_streams.clear()
            qwen4.get_is_capture_mode = lambda: True
            result = qwen4.qwen4_decode_moe(
                _FakeTensor("hidden"), _FakeMLP(fail=False), _FakeComm()
            )
            self.assertIs(result, out)
            self.assertEqual(alt.waits, [outer])
            self.assertIn(alt, outer.waits)
            self.assertEqual(out.recorded_streams, [])
            self.assertIs(fake_cuda.current, outer)


if __name__ == "__main__":
    unittest.main()
