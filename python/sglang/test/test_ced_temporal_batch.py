"""Unit tests for Deliverable 2: Path B SGLang v0.5.22 CED VMM Swap, Page-Aligned
[0, N_prefix) Cutoff, PinnedDecoderWeightMirror, and CEDTemporalBatchController.
"""

from __future__ import annotations

import ast
import importlib.util
import py_compile
import sys
import types
import unittest
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

OVERLAY_DIR = Path("/tmp/sglang-batchgen-dsv41-offline/overlay")

try:
    import torch  # type: ignore

    HAS_TORCH = True
except ModuleNotFoundError:
    torch = None  # type: ignore
    HAS_TORCH = False


def _load_ced_modules_direct():
    """Load patched constants.py and ced_temporal_batch_controller.py without importing sglang.__init__."""
    # Ensure lightweight stub namespaces exist so relative/absolute imports succeed cleanly
    for pkg in ("sglang", "sglang.srt", "sglang.srt.entrypoints"):
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            m.__path__ = []  # type: ignore[attr-defined]
            sys.modules[pkg] = m

    const_spec = importlib.util.spec_from_file_location(
        "sglang.srt.constants", str(OVERLAY_DIR / "sglang/srt/constants.py")
    )
    assert const_spec and const_spec.loader
    const_mod = importlib.util.module_from_spec(const_spec)
    sys.modules["sglang.srt.constants"] = const_mod
    const_spec.loader.exec_module(const_mod)

    ctrl_spec = importlib.util.spec_from_file_location(
        "sglang.srt.entrypoints.ced_temporal_batch_controller",
        str(OVERLAY_DIR / "sglang/srt/entrypoints/ced_temporal_batch_controller.py"),
    )
    assert ctrl_spec and ctrl_spec.loader
    ctrl_mod = importlib.util.module_from_spec(ctrl_spec)
    sys.modules["sglang.srt.entrypoints.ced_temporal_batch_controller"] = ctrl_mod
    ctrl_spec.loader.exec_module(ctrl_mod)
    return const_mod, ctrl_mod


class TestPathBCEDTemporalControllerAndPatches(unittest.TestCase):
    def test_all_path_b_patched_and_new_files_compile_cleanly(self):
        """Verify all 8 Path B modified/added SGLang modules compile cleanly to Python bytecode."""
        files = [
            OVERLAY_DIR / "sglang/srt/constants.py",
            OVERLAY_DIR / "sglang/srt/arg_groups/fields/exec_.py",
            OVERLAY_DIR / "sglang/srt/model_executor/forward_batch_info.py",
            OVERLAY_DIR / "sglang/srt/model_executor/model_runner_components/load_model_utils.py",
            OVERLAY_DIR / "sglang/srt/managers/scheduler_components/weight_updater.py",
            OVERLAY_DIR / "sglang/srt/models/deepseek_v4.py",
            OVERLAY_DIR / "sglang/srt/mem_cache/ced_pinned_weight_mirror.py",
            OVERLAY_DIR / "sglang/srt/entrypoints/ced_temporal_batch_controller.py",
        ]
        for f in files:
            self.assertTrue(f.exists(), f"Missing Path B overlay file: {f}")
            py_compile.compile(str(f), doraise=True)

        # Verify critical invariants in weight_updater.py and deepseek_v4.py AST/source
        wu_src = files[4].read_text()
        self.assertIn("GPU_MEMORY_TYPE_DECODER_WEIGHTS", wu_src)
        self.assertIn("get_global_ced_weight_mirror().restore_all", wu_src)

        dsv4_src = files[5].read_text()
        self.assertIn("encoder_only_prefill", dsv4_src)
        self.assertIn("active_end_layer", dsv4_src)
        self.assertIn("GPU_MEMORY_TYPE_DECODER_WEIGHTS", dsv4_src)

    def test_prefix_split_256_page_alignment_and_even_ratio2_invariants(self):
        const_mod, ctrl_mod = _load_ced_modules_direct()
        self.assertEqual(const_mod.GPU_MEMORY_TYPE_DECODER_WEIGHTS, "decoder_weights")
        self.assertEqual(
            const_mod.CED_DECODER_PHASE_MEMORY_TYPES,
            ["decoder_weights", "cuda_graph"],
        )

        compute_ced_prefix_split = ctrl_mod.compute_ced_prefix_split
        for n in [1, 63, 127, 128, 255, 256, 383, 384, 385, 512, 1023, 4096, 32768, 131072]:
            s = compute_ced_prefix_split(n)
            self.assertEqual(s.n_prefix + s.w_replay, n)
            self.assertEqual(s.n_prefix % 256, 0)
            self.assertEqual(s.n_prefix % 2, 0)  # Zero odd-token pending ratio-2 state
            if n < 384:
                self.assertEqual(s.n_prefix, 0)
                self.assertEqual(s.w_replay, n)
            else:
                self.assertGreaterEqual(s.w_replay, 128)
                self.assertLessEqual(s.w_replay, 383)
                self.assertEqual(s.host_kv_bytes, s.n_prefix * 890)

    def test_temporal_controller_multi_wave_double_buffer_and_straggler_drain(self):
        const_mod, ctrl_mod = _load_ced_modules_direct()
        EngineRuntimeAdapter = ctrl_mod.EngineRuntimeAdapter
        OfflinePromptRequest = ctrl_mod.OfflinePromptRequest
        CEDControllerConfig = ctrl_mod.CEDControllerConfig
        CEDTemporalBatchController = ctrl_mod.CEDTemporalBatchController

        class _MockRuntime(EngineRuntimeAdapter):
            def __init__(self) -> None:
                self.decoder_mapped = True
                self.prefill_batches: List[List[str]] = []
                self.prefetch_slots: List[int] = []
                self.replay_batches: List[List[str]] = []
                self.offloaded_stragglers: List[List[str]] = []

            def release_decoder_occupation(self, tags: Sequence[str]) -> None:
                assert const_mod.GPU_MEMORY_TYPE_DECODER_WEIGHTS in tags
                assert const_mod.GPU_MEMORY_TYPE_KV_CACHE not in tags
                self.decoder_mapped = False

            def resume_decoder_occupation(self, tags: Sequence[str]) -> None:
                assert const_mod.GPU_MEMORY_TYPE_DECODER_WEIGHTS in tags
                self.decoder_mapped = True

            def run_encoder_only_prefill_batch(self, requests) -> None:
                assert not self.decoder_mapped
                for r in requests:
                    assert r.split.n_prefix > 0 and r.split.n_prefix % 256 == 0
                self.prefill_batches.append([r.req_id for r in requests])

            def prefetch_host_kv_async(self, requests, buffer_slot: int) -> None:
                assert self.decoder_mapped
                self.prefetch_slots.append(buffer_slot)

            def run_tail_bounded_replay_and_first_token(self, requests) -> List[int]:
                assert self.decoder_mapped
                self.replay_batches.append([r.req_id for r in requests])
                return [9001 for _ in requests]

            def run_continuous_decode_step(self, active_requests) -> Dict[str, Tuple[List[int], bool]]:
                assert self.decoder_mapped
                return {r.req_id: ([42, 43, 44, 45], False) for r in active_requests}

            def offload_straggler_kv_to_host(self, stragglers) -> int:
                self.offloaded_stragglers.append([r.req_id for r in stragglers])
                return sum(len(r.generated_ids) * 890 for r in stragglers)

        rt = _MockRuntime()
        cfg = CEDControllerConfig(
            host_kv_high_watermark_bytes=6 * 2048 * 890,
            max_decode_batch_size=4,
            straggler_low_watermark=3,
            prefetch_double_buffer_depth=2,
        )
        ctrl = CEDTemporalBatchController(rt, cfg, prefill_chunk_requests=4)
        reqs = [
            OfflinePromptRequest(f"req_{i}", [11] * 2200, max_new_tokens=(64 if i == 0 else 8))
            for i in range(6)
        ] + [
            OfflinePromptRequest("req_short", [22] * 90, max_new_tokens=8),
            OfflinePromptRequest("req_wave2_a", [33] * 1024, max_new_tokens=12),
            OfflinePromptRequest("req_wave2_b", [44] * 1500, max_new_tokens=12),
        ]

        ctrl.submit_all(reqs)
        done = ctrl.run_until_complete()

        self.assertEqual(len(done), 9)
        for r in done:
            self.assertTrue(r.finished)
            self.assertEqual(len(r.generated_ids), r.max_new_tokens)
            self.assertEqual(r.generated_ids[0], 9001)

        prefilled = {rid for b in rt.prefill_batches for rid in b}
        self.assertNotIn("req_short", prefilled)
        replayed = [rid for b in rt.replay_batches for rid in b]
        self.assertEqual(replayed.count("req_0"), 1)
        self.assertGreaterEqual(len(rt.offloaded_stragglers), 1)
        self.assertIn("req_0", rt.offloaded_stragglers[0])
        self.assertTrue({0, 1}.issubset(set(rt.prefetch_slots)))
        self.assertEqual(ctrl.host_kv_used_bytes, 0)


@unittest.skipUnless(HAS_TORCH, "PyTorch VMM tensor mirror test runs when torch is installed")
class TestPinnedDecoderWeightMirrorTorch(unittest.TestCase):
    def test_zero_d2h_mirror_preserves_pointer_and_restores_weights(self):
        import torch.nn as nn
        from sglang.srt.mem_cache.ced_pinned_weight_mirror import PinnedDecoderWeightMirror

        mirror = PinnedDecoderWeightMirror(pin_memory=False)
        mod = nn.Linear(16, 16, bias=False)
        snap = mod.weight.detach().clone()
        ptr = mod.weight.data_ptr()
        mirror.register_module("decoder", mod)
        with torch.no_grad():
            mod.weight.zero_()
        self.assertEqual(float(mod.weight.abs().sum().item()), 0.0)
        mirror.restore_all(non_blocking=False)
        self.assertEqual(mod.weight.data_ptr(), ptr)
        self.assertEqual(mirror.d2h_bytes_on_pause, 0)
        torch.testing.assert_close(mod.weight, snap)


if __name__ == "__main__":
    unittest.main()
