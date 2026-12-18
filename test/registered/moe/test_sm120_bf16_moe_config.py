"""CPU unit tests for SM120 BF16 Triton MoE config selection and BLOCK_SIZE_M invariants."""

from __future__ import annotations

import ast
import os
import unittest
from typing import Dict, Optional, Tuple


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))


def _load_sm120_bf16_helpers():
    path = os.path.join(
        REPO_ROOT,
        "python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py",
    )
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    tree = ast.parse(src, filename=path)
    selected = [
        node
        for node in tree.body
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "get_sm120_bf16_moe_config"
        )
        or (
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "SM120_BF16_MOE_TRITON_PROFILES"
                for t in node.targets
            )
        )
    ]
    mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = {"Optional": Optional, "Tuple": Tuple, "Dict": Dict}
    exec(compile(mod, path, "exec"), ns)
    return ns


class TestSm120Bf16MoeConfig(unittest.TestCase):
    def setUp(self):
        self.ns = _load_sm120_bf16_helpers()
        self.fn = self.ns["get_sm120_bf16_moe_config"]

    def test_off_and_non_sm120_return_none(self):
        self.assertIsNone(self.fn(952, 512, 512, 2048, profile="off", sm120_override=True))
        self.assertIsNone(self.fn(952, 512, 512, 2048, profile="wide_256t", sm120_override=False))

    def test_all_profiles_preserve_shared_block_size_m_and_256t_large_m(self):
        for profile in ("wide_256t", "deep_stage4", "m128_wide"):
            for m in (128, 512, 952, 1024):
                pair = self.fn(m, 512, 512, 2048, profile=profile, sm120_override=True)
                self.assertIsNotNone(pair)
                fc1, fc2 = pair
                # Shared moe_align_block_size invariant
                self.assertEqual(fc1["BLOCK_SIZE_M"], fc2["BLOCK_SIZE_M"])
                self.assertGreaterEqual(fc1["num_stages"], 3)
                if m > 512:
                    # Must exceed legacy 128-thread 64x64x32 fallback on FC1
                    self.assertEqual(fc1["num_warps"], 8)
                    self.assertEqual(fc1["BLOCK_SIZE_N"], 128)
                    self.assertEqual(fc1["BLOCK_SIZE_K"], 64)

    def test_invalid_profile_raises(self):
        with self.assertRaises(ValueError):
            self.fn(952, 512, 512, 2048, profile="bogus_profile", sm120_override=True)


if __name__ == "__main__":
    unittest.main()
