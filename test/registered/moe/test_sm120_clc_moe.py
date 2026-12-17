"""CPU unit tests for SM120 CLC persistent tile scheduler and NVFP4 MoE config generalization."""

from __future__ import annotations

import ast
import os
import types
import unittest


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))


def _exec_nodes_from_file(rel_path: str, names: list[str], extra_globals: dict):
    path = os.path.join(REPO_ROOT, rel_path)
    with open(path, "r", encoding="utf-8") as f:
        source = f.read()
    tree = ast.parse(source, filename=path)
    selected = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in names:
                    selected.append(node)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id in names:
                selected.append(node)
    mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = dict(extra_globals)
    exec(compile(mod, path, "exec"), ns)
    return ns


class TestSm120ClcMoe(unittest.TestCase):
    def test_clc_scheduler_header_contains_ptx_and_fallback(self):
        path = os.path.join(
            REPO_ROOT, "python/sglang/kernels/jit/csrc/gemm/sm120_clc_scheduler.cuh"
        )
        with open(path, "r", encoding="utf-8") as f:
            src = f.read()
        for token in (
            "struct ClcTileScheduler",
            "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128",
            "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128",
            "clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128",
            "mbarrier.try_wait.parity.shared::cta.b64",
            "atomicAdd(fallback_counter, 1u)",
        ):
            self.assertIn(token, src)

    def test_sm120_nvfp4_moe_config_validation_and_resolution(self):
        from dataclasses import dataclass
        from typing import Optional, Tuple

        ns = _exec_nodes_from_file(
            "python/sglang/kernels/ops/gemm/sm120_nvfp4_moe.py",
            [
                "Sm120Nvfp4MoeConfig",
                "DEFAULT_SM120_NVFP4_MOE_CONFIG",
                "SUPPORTED_SM120_NVFP4_MOE_CONFIGS",
                "resolve_sm120_nvfp4_moe_config",
            ],
            {"dataclass": dataclass, "Optional": Optional, "Tuple": Tuple},
        )
        Cfg = ns["Sm120Nvfp4MoeConfig"]
        resolve = ns["resolve_sm120_nvfp4_moe_config"]

        # Default Nemotron/SM120 config matches
        matched = resolve((2, 1024), (512, 2688, 512), (512, 1024, 1344), (2, 22))
        self.assertEqual(matched, ns["DEFAULT_SM120_NVFP4_MOE_CONFIG"])

        # Out-of-range M returns None
        self.assertIsNone(resolve((8, 1024), (512, 2688, 512), (512, 1024, 1344), (8, 22)))

        # Custom Qwen4-like aligned config validates and matches when provided
        qwen4_cfg = Cfg(n1=1024, k1=2048, n2=2048, k2=1024, top_k=8, num_experts=512, max_tokens=4)
        self.assertTrue(qwen4_cfg.is_valid())
        self.assertEqual(
            resolve((1, 2048), (512, 1024, 1024), (512, 2048, 512), (1, 8), configs=(qwen4_cfg,)),
            qwen4_cfg,
        )

        # Misaligned config is rejected
        bad_cfg = Cfg(n1=1000, k1=2048, n2=2048, k2=1000, top_k=8)
        self.assertFalse(bad_cfg.is_valid())

    def test_sm120_cutlass_moe_enable_clc_gating(self):
        class _EnvVal:
            def __init__(self, v):
                self._v = v

            def get(self):
                return self._v

        state = {"sm120": True}
        envs = types.SimpleNamespace(SGLANG_SM120_MOE_ENABLE_CLC=_EnvVal(True))
        ns = _exec_nodes_from_file(
            "python/sglang/srt/layers/moe/moe_runner/flashinfer_cutlass.py",
            ["sm120_cutlass_moe_enable_clc"],
            {"is_sm120": lambda: state["sm120"], "envs": envs},
        )
        fn = ns["sm120_cutlass_moe_enable_clc"]
        self.assertTrue(fn())
        state["sm120"] = False
        self.assertFalse(fn())
        state["sm120"] = True
        envs.SGLANG_SM120_MOE_ENABLE_CLC = _EnvVal(False)
        self.assertFalse(fn())


if __name__ == "__main__":
    unittest.main()
