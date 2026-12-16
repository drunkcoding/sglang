"""Unit tests for Deliverable 1: SM120 KVLayout.V41_FP4 (890 B/tok) Enablement.

Runs both:
1. Dependency-free AST/bytecode + IEEE-754 bit-exact E2M1 / UE8M0 / KVLayout page-stride
   verification (executes anywhere, including macOS client python3 without torch).
2. Full PyTorch / SM120 _gather_and_dequant & flash_mla_with_kvcache_sm120 tensor tests
   when PyTorch is installed (e.g. on host198 8x RTX PRO 5000).
"""

from __future__ import annotations

import ast
import importlib.util
import math
import py_compile
import struct
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_PYTHON = Path("/Users/xly/Documents/sglang/python")
OVERLAY_DIR = Path("/tmp/sglang-batchgen-dsv41-offline/overlay")

try:
    import torch  # type: ignore

    HAS_TORCH = True
except ModuleNotFoundError:
    torch = None  # type: ignore
    HAS_TORCH = False


def _load_module_direct(mod_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _f32_to_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _bits_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _triton_e2m1_bitwise_model(code: int) -> float:
    """Exact scalar model of _e2m1_code_to_fp32_sm120 in flash_mla_sm120_triton.py."""
    m = code & 7
    e = m >> 1
    f = float(m & 1)
    mag = (0.5 * f) if e == 0 else ((2.0 ** (e - 1)) * (1.0 + 0.5 * f))
    sign = (code & 8) << 28
    return _bits_to_f32(_f32_to_bits(mag) | sign)


def _triton_ue8m0_bitwise_model(scale_u8: int) -> float:
    """Exact scalar model of _ue8m0_to_fp32_sm120 in flash_mla_sm120_triton.py."""
    if scale_u8 == 255:
        return float("nan")
    if scale_u8 == 0:
        return _bits_to_f32(0x00400000)  # 2**-127 denormal
    return _bits_to_f32(scale_u8 << 23)


class TestSM120V41FP4BitExactAndSyntax(unittest.TestCase):
    def test_patched_sm120_files_compile_cleanly_and_expose_kernels(self):
        """Verify patched deepseek_v4_memory_pool.py, flash_mla_sm120.py, and
        flash_mla_sm120_triton.py compile to valid Python bytecode and define all V41/V41_FP4 hooks.
        """
        files = [
            OVERLAY_DIR / "sglang/srt/mem_cache/deepseek_v4_memory_pool.py",
            OVERLAY_DIR / "sglang/kernels/ops/attention/flash_mla_sm120.py",
            OVERLAY_DIR / "sglang/kernels/ops/attention/flash_mla_sm120_triton.py",
        ]
        for f in files:
            self.assertTrue(f.exists(), f"Missing overlay file: {f}")
            py_compile.compile(str(f), doraise=True)

        triton_ast = ast.parse(files[2].read_text())
        fn_names = {n.name for n in ast.walk(triton_ast) if isinstance(n, ast.FunctionDef)}
        self.assertIn("_tiled_sparse_decode_v41_fp8_kernel", fn_names)
        self.assertIn("_tiled_sparse_decode_v41_fp4_kernel", fn_names)
        self.assertIn("_e2m1_code_to_fp32_sm120", fn_names)
        self.assertIn("_ue8m0_to_fp32_sm120", fn_names)

        pool_src = files[0].read_text()
        self.assertIn("torch.cuda.get_device_capability()[0] in (10, 12)", pool_src)

    def test_kv_layout_890_bytes_per_token_and_page_alignment_invariants(self):
        """Verify KVLayout V4 (584 B), V41 (528 B), and V41_FP4 (288 B) page byte geometry
        and exact 890 B/tok DeepSeek-V4.1-Flash global KV footprint.
        """
        kv_mod = _load_module_direct(
            "_kv_layout_direct",
            REPO_PYTHON / "sglang/kernels/ops/attention/dsv4/kv_layout.py",
        )
        KVLayout = kv_mod.KVLayout
        is_valid_kv_layout_pair = kv_mod.is_valid_kv_layout_pair

        self.assertEqual(KVLayout.V4.bytes_per_token, 584)
        self.assertEqual(KVLayout.V41.bytes_per_token, 528)
        self.assertEqual(KVLayout.V41_FP4.bytes_per_token, 288)

        # Page alignment checks for SWA/C1 (page_size=256) and C2 (page_size=128)
        self.assertEqual(KVLayout.V4.page_bytes(256), 149760)
        self.assertEqual(KVLayout.V41.page_bytes(256), 256 * 528)
        self.assertEqual(KVLayout.V41_FP4.page_bytes(256), 256 * 288)
        self.assertEqual(KVLayout.V41_FP4.page_bytes(128), 128 * 288)

        self.assertTrue(is_valid_kv_layout_pair(KVLayout.V41, KVLayout.V41_FP4))
        self.assertTrue(is_valid_kv_layout_pair(KVLayout.V41, KVLayout.V41))

        # FP4 Indexer-K: index_head_dim=128 -> 128//2 + 128//32 = 64 + 4 = 68 B/slot
        fp4_indexer_bytes = 128 // 2 + 128 // 32
        self.assertEqual(fp4_indexer_bytes, 68)
        # L3 (ratio=2 -> 0.5x), L12 (ratio=1 -> 1.0x), L19 (ratio=1 -> 1.0x) => 2.5 slots/token
        global_kv_bytes_per_tok = int(2.5 * (KVLayout.V41_FP4.bytes_per_token + fp4_indexer_bytes))
        self.assertEqual(global_kv_bytes_per_tok, 890)

    def test_e2m1_and_ue8m0_triton_bitwise_formulas_match_reference_lut_bit_for_bit(self):
        """Exhaustively test all 16 E2M1 4-bit codes (including -0.0 on 0x8) and all 256 UE8M0 bytes."""
        ref_mags = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
        for code in range(16):
            mag = ref_mags[code & 0x7]
            ref_val = -mag if (code & 0x8) else mag
            got_val = _triton_e2m1_bitwise_model(code)
            # Bit-exact IEEE-754 float32 comparison (verifies -0.0 == 0x80000000 on code 0x8!)
            self.assertEqual(
                _f32_to_bits(got_val),
                _f32_to_bits(ref_val),
                f"E2M1 mismatch on code {code:#x}: got {got_val} vs {ref_val}",
            )

        for u8 in range(256):
            got_scale = _triton_ue8m0_bitwise_model(u8)
            if u8 == 255:
                self.assertTrue(math.isnan(got_scale))
            else:
                expected_scale = 2.0 ** (-127 if u8 == 0 else (u8 - 127))
                self.assertEqual(_f32_to_bits(got_scale), _f32_to_bits(expected_scale))


@unittest.skipUnless(HAS_TORCH, "PyTorch tensor tests run on GPU host (host198) with torch installed")
class TestSM120V41FP4TorchTensors(unittest.TestCase):
    def test_sm120_selects_v41_and_dequants_v41_fp4_bit_exact(self):
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.kernels.ops.attention.flash_mla_sm120 import (
            _gather_and_dequant,
            flash_mla_with_kvcache_sm120,
        )
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
            resolve_compressed_kv_layout,
            select_dsv4_kv_layout,
        )
        from sglang.test.kernels.deepseek_v4.dsv41_kv_quant_reference import (
            dequantize_k_cache_v41_fp4,
            quantize_k_cache_v41_fp4,
        )

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.version.cuda", "12.8"),
            patch("torch.cuda.get_device_capability", return_value=(12, 0)),
        ):
            main_layout, opt = select_dsv4_kv_layout()
            self.assertEqual(main_layout, KVLayout.V41)
            self.assertEqual(
                resolve_compressed_kv_layout(main_layout, 1, opt), KVLayout.V41_FP4
            )
            self.assertEqual(
                resolve_compressed_kv_layout(main_layout, 2, opt), KVLayout.V41_FP4
            )

        torch.manual_seed(42)
        k_orig = torch.randn((2, 128, 512), dtype=torch.bfloat16) * 2.5
        packed = quantize_k_cache_v41_fp4(k_orig)
        expected = dequantize_k_cache_v41_fp4(packed, page_size=128).reshape(-1, 512)
        view_288 = packed[:, : 128 * 288].view(2, 128, 1, 288)
        idx = torch.tensor([[[0, 1, 127, 128, 255, -1]]], dtype=torch.int32)
        got = _gather_and_dequant(view_288, idx, page_size=128)
        for j, tok in enumerate([0, 1, 127, 128, 255]):
            torch.testing.assert_close(got[0, 0, j], expected[tok], rtol=0.0, atol=0.0)

        q = torch.randn((1, 1, 8, 512), dtype=torch.bfloat16)
        sink = torch.full((8,), -2.0, dtype=torch.float32)
        out, _ = flash_mla_with_kvcache_sm120(
            q=q,
            k_cache=view_288,
            indices=idx,
            topk_length=torch.tensor([5], dtype=torch.int32),
            attn_sink=sink,
            head_dim_v=512,
            softmax_scale=512**-0.5,
        )
        self.assertEqual(out.shape, (1, 1, 8, 512))


if __name__ == "__main__":
    unittest.main()
