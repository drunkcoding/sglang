"""CPU unit tests for SM120 Qwen4 MoE PDL chaining and qwen4_decode arch gating."""

from __future__ import annotations

import ast
import inspect
import os
import types
import unittest


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))


def _exec_functions_from_file(rel_path: str, func_names: list[str], extra_globals: dict):
    path = os.path.join(REPO_ROOT, rel_path)
    with open(path, "r", encoding="utf-8") as f:
        source = f.read()
    tree = ast.parse(source, filename=path)
    selected = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in func_names
    ]
    mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = dict(extra_globals)
    exec(compile(mod, path, "exec"), ns)
    return ns


class TestSm120Qwen4MoePdl(unittest.TestCase):
    def test_qwen4_decode_arch_supported_sm100_and_sm120(self):
        ns = _exec_functions_from_file(
            "python/sglang/srt/layers/moe/qwen4_decode.py",
            ["is_qwen4_decode_arch_supported"],
            {},
        )
        fn = ns["is_qwen4_decode_arch_supported"]
        self.assertTrue(fn((10, 0)))
        self.assertTrue(fn((10, 3)))
        self.assertTrue(fn((12, 0)))
        self.assertTrue(fn((12, 1)))
        self.assertFalse(fn((9, 0)))
        self.assertFalse(fn((8, 9)))

    def test_sm120_cutlass_moe_enable_pdl_gating(self):
        class _EnvVal:
            def __init__(self, value):
                self._value = value

            def get(self):
                return self._value

            def is_set(self):
                return True

        state = {"sm120": True, "enable": True, "max_tokens": 256}
        envs = types.SimpleNamespace(
            SGLANG_SM120_MOE_ENABLE_PDL=_EnvVal(True),
            SGLANG_SM120_MOE_PDL_MAX_TOKENS=_EnvVal(256),
        )
        ns = _exec_functions_from_file(
            "python/sglang/srt/layers/moe/moe_runner/flashinfer_cutlass.py",
            ["sm120_cutlass_moe_enable_pdl", "_cutlass_fused_moe_pdl_kwargs"],
            {"is_sm120": lambda: state["sm120"], "envs": envs},
        )
        enable_pdl = ns["sm120_cutlass_moe_enable_pdl"]
        pdl_kwargs = ns["_cutlass_fused_moe_pdl_kwargs"]

        self.assertTrue(enable_pdl(1))
        self.assertTrue(enable_pdl(256))
        self.assertFalse(enable_pdl(0))
        self.assertFalse(enable_pdl(257))

        # Non-SM120 disables SM120 PDL helper
        state["sm120"] = False
        self.assertFalse(enable_pdl(16))
        state["sm120"] = True

        # Env disable flag respected
        envs.SGLANG_SM120_MOE_ENABLE_PDL = _EnvVal(False)
        self.assertFalse(enable_pdl(16))
        envs.SGLANG_SM120_MOE_ENABLE_PDL = _EnvVal(True)

        # Signature-checked forwarding
        def fn_with_pdl(x, enable_pdl=False):
            return x, enable_pdl

        def fn_without_pdl(x):
            return x

        self.assertEqual(pdl_kwargs(fn_with_pdl, 32), {"enable_pdl": True})
        self.assertEqual(pdl_kwargs(fn_with_pdl, 512), {})
        self.assertEqual(pdl_kwargs(fn_without_pdl, 32), {})

    def test_sm120_native_pdl_default_and_explicit(self):
        class _EnvVal:
            def __init__(self, value, is_set=True):
                self._value = value
                self._is_set = is_set

            def get(self):
                return self._value

            def is_set(self):
                return self._is_set

        state = {"sm120": True}
        envs = types.SimpleNamespace(
            SGLANG_SM120_MOE_ENABLE_PDL=_EnvVal(True, is_set=False),
            SGLANG_SM120_MOE_PDL_MAX_TOKENS=_EnvVal(256),
        )
        ns = _exec_functions_from_file(
            "python/sglang/srt/layers/moe/moe_runner/flashinfer_cutlass.py",
            [
                "sm120_cutlass_moe_enable_pdl",
                "sm120_native_moe_enable_pdl",
                "_cutlass_fused_moe_pdl_kwargs",
            ],
            {"is_sm120": lambda: state["sm120"], "envs": envs},
        )
        native_pdl = ns["sm120_native_moe_enable_pdl"]
        pdl_kwargs = ns["_cutlass_fused_moe_pdl_kwargs"]

        def fn_with_pdl(x, enable_pdl=False):
            return x, enable_pdl

        class _NoInspect:
            __signature__ = property(
                lambda self: (_ for _ in ()).throw(
                    AssertionError("signature inspected on disabled path")
                )
            )

        no_inspect = _NoInspect()

        # Unset env (default): only native nonpaired M=2,3 within cap.
        self.assertEqual(
            [native_pdl(m) for m in (1, 2, 3, 4)], [False, True, True, False]
        )
        self.assertFalse(native_pdl(2, paired=True))
        self.assertFalse(native_pdl(3, paired=True))
        self.assertEqual(pdl_kwargs(fn_with_pdl, 2), {})
        self.assertEqual(pdl_kwargs(no_inspect, 2), {})

        envs.SGLANG_SM120_MOE_PDL_MAX_TOKENS = _EnvVal(2)
        self.assertTrue(native_pdl(2))
        self.assertFalse(native_pdl(3))
        envs.SGLANG_SM120_MOE_PDL_MAX_TOKENS = _EnvVal(256)

        # Explicit 1: all native shapes (paired included) and FlashInfer within cap.
        envs.SGLANG_SM120_MOE_ENABLE_PDL = _EnvVal(True, is_set=True)
        self.assertEqual([native_pdl(m) for m in (1, 2, 3, 4)], [True] * 4)
        self.assertTrue(native_pdl(1, paired=True))
        self.assertTrue(native_pdl(4, paired=True))
        self.assertEqual(pdl_kwargs(fn_with_pdl, 2), {"enable_pdl": True})
        envs.SGLANG_SM120_MOE_PDL_MAX_TOKENS = _EnvVal(3)
        self.assertFalse(native_pdl(4))
        self.assertEqual(pdl_kwargs(fn_with_pdl, 4), {})
        envs.SGLANG_SM120_MOE_PDL_MAX_TOKENS = _EnvVal(256)

        # Explicit 0: disables everything, no signature inspection.
        envs.SGLANG_SM120_MOE_ENABLE_PDL = _EnvVal(False, is_set=True)
        self.assertEqual([native_pdl(m) for m in (1, 2, 3, 4)], [False] * 4)
        self.assertFalse(native_pdl(2, paired=True))
        self.assertEqual(pdl_kwargs(fn_with_pdl, 2), {})
        self.assertEqual(pdl_kwargs(no_inspect, 2), {})

    def test_sm120_nvfp4_moe_plumbs_enable_pdl(self):
        path = os.path.join(
            REPO_ROOT, "python/sglang/kernels/ops/gemm/sm120_nvfp4_moe.py"
        )
        with open(path, "r", encoding="utf-8") as f:
            src = f.read()
        tree = ast.parse(src, filename=path)
        funcs = {
            node.name: node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        }
        for name in ("_mtp_module", "nvfp4_moe_mtp_mma", "try_nvfp4_moe"):
            self.assertIn(name, funcs)
            args = [a.arg for a in funcs[name].args.args] + [
                a.arg for a in funcs[name].args.kwonlyargs
            ]
            self.assertIn("enable_pdl", args)


if __name__ == "__main__":
    unittest.main()
