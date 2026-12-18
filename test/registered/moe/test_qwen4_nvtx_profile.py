"""CPU unit tests for Qwen4-Exp coarse-grained NVTX profiling helpers."""

from __future__ import annotations

import importlib.util
import os
import sys
import types
import unittest


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))


def _load_nvtx_module():
    path = os.path.join(REPO_ROOT, "python/sglang/srt/utils/qwen4_nvtx.py")
    spec = importlib.util.spec_from_file_location("qwen4_nvtx_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestQwen4NvtxProfile(unittest.TestCase):
    def setUp(self):
        self.mod = _load_nvtx_module()

    def test_disabled_by_default_is_zero_cost_noop(self):
        fake_env = types.SimpleNamespace(
            SGLANG_QWEN4_NVTX_PROFILE=types.SimpleNamespace(get=lambda: False)
        )
        fake_environ_mod = types.ModuleType("sglang.srt.environ")
        fake_environ_mod.envs = fake_env
        sys.modules["sglang.srt.environ"] = fake_environ_mod
        try:
            self.assertFalse(self.mod.is_qwen4_nvtx_enabled(refresh=True))
            with self.mod.nvtx_range(self.mod.NVTX_GDN):
                pass
        finally:
            sys.modules.pop("sglang.srt.environ", None)

    def test_enabled_pushes_and_pops_nvtx_even_on_exception(self):
        events = []
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(
            nvtx=types.SimpleNamespace(
                range_push=lambda name: events.append(("push", name)),
                range_pop=lambda: events.append(("pop", None)),
            )
        )
        fake_env = types.SimpleNamespace(
            SGLANG_QWEN4_NVTX_PROFILE=types.SimpleNamespace(get=lambda: True)
        )
        fake_environ_mod = types.ModuleType("sglang.srt.environ")
        fake_environ_mod.envs = fake_env
        sys.modules["torch"] = fake_torch
        sys.modules["sglang.srt.environ"] = fake_environ_mod
        try:
            self.assertTrue(self.mod.is_qwen4_nvtx_enabled(refresh=True))
            with self.mod.nvtx_range(self.mod.NVTX_MOE_FFN):
                pass
            with self.assertRaises(RuntimeError):
                with self.mod.nvtx_range(self.mod.NVTX_QSA_ATTN):
                    raise RuntimeError("boom")
            self.assertEqual(
                events,
                [
                    ("push", "qwen4:moe_ffn"),
                    ("pop", None),
                    ("push", "qwen4:qsa_attn"),
                    ("pop", None),
                ],
            )
        finally:
            sys.modules.pop("torch", None)
            sys.modules.pop("sglang.srt.environ", None)


if __name__ == "__main__":
    unittest.main()
