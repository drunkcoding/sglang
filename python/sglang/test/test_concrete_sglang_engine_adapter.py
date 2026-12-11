"""Unit tests for Patch 04: Engine/Scheduler RPC & DP8 Sync Wiring + ConcreteSGLangEngineAdapter."""

from __future__ import annotations

import ast
import pathlib
import sys
import unittest
from typing import Dict, List, Optional, Tuple

WORK_ROOT = pathlib.Path("/tmp/sglang-batchgen-dsv41-offline")
OVERLAY_ROOT = WORK_ROOT / "overlay"
if str(OVERLAY_ROOT) not in sys.path:
    sys.path.insert(0, str(OVERLAY_ROOT))

from sglang.srt.constants import (
    CED_DECODER_PHASE_MEMORY_TYPES,
    GPU_MEMORY_TYPE_CUDA_GRAPH,
    GPU_MEMORY_TYPE_DECODER_WEIGHTS,
)
from sglang.srt.entrypoints.ced_temporal_batch_controller import (
    CEDControllerConfig,
    ConcreteSGLangEngineAdapter,
    DSV41_GLOBAL_KV_BYTES_PER_TOKEN,
    DSV41_PAGE_SIZE,
    compute_ced_prefix_split,
    run_offline_ced_batch,
)


class StatefulFakeSGLangEngine:
    """Simulates SGLang v0.5.22 Engine RPCs, VMM occupation state, and RadixCache/HiCache."""

    def __init__(self, *, eos_token_id: int = 2) -> None:
        self.eos_token_id = eos_token_id
        self.occupied_tags = set(CED_DECODER_PHASE_MEMORY_TYPES)
        self.hicache_pages: set[Tuple[int, ...]] = set()
        self.rpc_log: List[Tuple[str, object]] = []
        self.flushed_stragglers: List[List[str]] = []

    def release_memory_occupation(self, tags: Optional[List[str]] = None) -> None:
        assert tags is not None
        for t in tags:
            self.occupied_tags.discard(t)
        self.rpc_log.append(("release", tuple(tags)))

    def resume_memory_occupation(self, tags: Optional[List[str]] = None) -> None:
        assert tags is not None
        for t in tags:
            self.occupied_tags.add(t)
        self.rpc_log.append(("resume", tuple(tags)))

    def prefetch_hicache_prefix(
        self, prefix_batches: List[List[int]], *, buffer_slot: int
    ) -> None:
        for pref in prefix_batches:
            assert tuple(pref) in self.hicache_pages
        self.rpc_log.append(("prefetch", (buffer_slot, len(prefix_batches))))

    def flush_hicache_writeback(self, req_ids: List[str]) -> None:
        self.flushed_stragglers.append(list(req_ids))
        self.rpc_log.append(("flush_stragglers", tuple(req_ids)))

    def generate(
        self,
        prompt=None,
        sampling_params=None,
        input_ids=None,
        *,
        encoder_only_prefill: bool = False,
        **kwargs,
    ) -> List[Dict[str, object]]:
        assert input_ids is not None
        if encoder_only_prefill:
            if GPU_MEMORY_TYPE_DECODER_WEIGHTS in self.occupied_tags:
                raise AssertionError(
                    "Phase 1 encoder_only_prefill ran before releasing decoder_weights!"
                )
            results = []
            for seq in input_ids:
                assert len(seq) > 0 and len(seq) % DSV41_PAGE_SIZE == 0
                self.hicache_pages.add(tuple(seq))
                results.append(
                    {
                        "output_ids": [],
                        "meta_info": {"finish_reason": {"type": "length", "length": 0}},
                    }
                )
            self.rpc_log.append(("prefill_enc_only", len(input_ids)))
            return results

        # Full-stack L0..39 Phase-3 replay or continuous decode
        if GPU_MEMORY_TYPE_DECODER_WEIGHTS not in self.occupied_tags:
            raise RuntimeError(
                "Attempted full-stack L0..39 generate while decoder_weights are unmapped!"
            )
        if GPU_MEMORY_TYPE_CUDA_GRAPH not in self.occupied_tags:
            raise RuntimeError(
                "Attempted Phase-3 decode while cuda_graph memory is unmapped!"
            )

        sp_list = (
            sampling_params
            if isinstance(sampling_params, list)
            else [sampling_params] * len(input_ids)
        )
        results = []
        for seq, sp in zip(input_ids, sp_list):
            max_new = int(sp["max_new_tokens"])
            stop_ids = set(sp.get("stop_token_ids") or [])
            if max_new == 1:
                split = compute_ced_prefix_split(len(seq))
                if split.n_prefix > 0:
                    assert (
                        tuple(seq[: split.n_prefix]) in self.hicache_pages
                    ), "Phase-3 bounded replay missed Phase-1 HiCache prefix!"
            out_ids: List[int] = []
            finish_type = "length"
            for step in range(max_new):
                tok = 100 + ((len(seq) + step) % 500)
                # Deterministically emit EOS for requests whose first token is 999 at total len 600
                if seq[0] == 999 and (len(seq) + step + 1) >= 600:
                    tok = self.eos_token_id
                out_ids.append(tok)
                if tok in stop_ids or tok == self.eos_token_id and seq[0] == 999:
                    finish_type = "stop"
                    break
            results.append(
                {
                    "output_ids": out_ids,
                    "meta_info": {
                        "finish_reason": {"type": finish_type, "length": len(out_ids)}
                    },
                }
            )
        self.rpc_log.append(("decode_fullstack", len(input_ids)))
        return results


class TestConcreteSGLangEngineAdapterAndWiring(unittest.TestCase):
    def test_end_to_end_multi_wave_offline_ced_batch_with_stragglers_and_short_prompts(self) -> None:
        engine = StatefulFakeSGLangEngine(eos_token_id=2)
        # Build 20 requests:
        # - 2 short prompts (< 128 tokens -> n_prefix=0, bypass Phase-1 RPC directly to Phase-3)
        # - 2 early-EOS prompts (first token 999)
        # - 2 long stragglers (max_new_tokens=320)
        # - 14 regular 1024-token prompts (max_new_tokens=64)
        prompts: List[List[int]] = []
        max_new: List[int] = []
        for i in range(20):
            if i < 2:
                prompts.append([50 + k for k in range(96)])
                max_new.append(48)
            elif i < 4:
                prompts.append([999] + [60 + (k % 100) for k in range(579)])
                max_new.append(128)
            elif i < 6:
                prompts.append([70 + ((i + k) % 200) for k in range(1050)])
                max_new.append(320)
            else:
                prompts.append([80 + ((i + k) % 200) for k in range(1050)])
                max_new.append(64)

        # Cap host_kv_high_watermark_bytes so multiple Phase-1 <-> Phase-3 waves + straggler B_low trigger
        single_1050_bytes = compute_ced_prefix_split(1050).host_kv_bytes  # 768 * 890 = 683,520 B
        cfg = CEDControllerConfig(
            host_kv_high_watermark_bytes=single_1050_bytes * 8,
            max_decode_batch_size=8,
            straggler_low_watermark=3,
        )
        completed, waves = run_offline_ced_batch(
            engine,
            prompts,
            max_new_tokens=max_new,
            stop_token_ids=[2],
            controller_config=cfg,
            prefill_chunk_requests=4,
            decode_step_quantum=32,
        )

        self.assertEqual(len(completed), 20)
        self.assertGreaterEqual(len(waves), 2)
        by_id = {r.req_id: r for r in completed}
        for idx in range(20):
            req = by_id[f"ced_req_{idx:05d}"]
            self.assertTrue(req.finished)
            if 2 <= idx < 4:
                # Early EOS triggered at total sequence len 600 (580 prompt + 20 generated)
                self.assertEqual(req.generated_ids[-1], 2)
                self.assertLess(len(req.generated_ids), max_new[idx])
            else:
                self.assertEqual(len(req.generated_ids), max_new[idx])

        # Verify release/resume alternation and straggler compaction occurred
        op_names = [op for op, _ in engine.rpc_log]
        self.assertIn("release", op_names)
        self.assertIn("resume", op_names)
        self.assertIn("prefill_enc_only", op_names)
        self.assertIn("prefetch", op_names)
        self.assertIn("decode_fullstack", op_names)
        self.assertGreaterEqual(sum(w.compacted_stragglers for w in waves), 1)

    def test_patch04_rpc_and_dp8_sync_wiring_ast_invariants(self) -> None:
        # 1. Engine.generate & Engine.async_generate expose encoder_only_prefill
        eng_src = (OVERLAY_ROOT / "sglang/srt/entrypoints/engine.py").read_text()
        eng_tree = ast.parse(eng_src)
        gen_kwonly = {}
        for node in ast.walk(eng_tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in (
                "generate",
                "async_generate",
            ):
                gen_kwonly[node.name] = [a.arg for a in node.args.kwonlyargs]
        self.assertIn("encoder_only_prefill", gen_kwonly["generate"])
        self.assertIn("encoder_only_prefill", gen_kwonly["async_generate"])

        # 2. GenerateReqInput & TokenizedGenerateReqInput propagate encoder_only_prefill
        io_src = (OVERLAY_ROOT / "sglang/srt/managers/io_struct.py").read_text()
        ast.parse(io_src)
        self.assertGreaterEqual(io_src.count("encoder_only_prefill"), 3)

        # 3. TokenizerManager forwards obj.encoder_only_prefill
        tm_src = (OVERLAY_ROOT / "sglang/srt/managers/tokenizer_manager.py").read_text()
        ast.parse(tm_src)
        self.assertIn("encoder_only_prefill=obj.encoder_only_prefill", tm_src)

        # 4. ScheduleBatch & Req.is_prefill_only support encoder_only_prefill even with DSpark
        sb_src = (OVERLAY_ROOT / "sglang/srt/managers/schedule_batch.py").read_text()
        ast.parse(sb_src)
        self.assertIn("if self.encoder_only_prefill:\n            return True", sb_src)
        self.assertIn(
            "all(req.encoder_only_prefill for req in reqs)",
            sb_src,
        )

        # 5. DP8 MLPSyncBatchInfo syncs 12th column (index 11) and disables CUDA graphs + updates IDLE ranks
        dp_src = (
            OVERLAY_ROOT / "sglang/srt/managers/scheduler_components/dp_attn.py"
        ).read_text()
        ast.parse(dp_src)
        self.assertIn("int(self.encoder_only_prefill)", dp_src)
        self.assertIn("tp0_info_cpu[:, 11].max()", dp_src)
        self.assertIn("batch.encoder_only_prefill = mlp_sync_info.any_encoder_only_prefill", dp_src)

        # 6. Scheduler routes encoder_only_prefill through self.tp_worker (bypassing DSpark draft_worker)
        sched_src = (OVERLAY_ROOT / "sglang/srt/managers/scheduler.py").read_text()
        ast.parse(sched_src)
        self.assertIn(
            "worker_for_batch = (\n                            self.tp_worker if is_enc_only else self.model_worker\n                        )",
            sched_src,
        )
        self.assertIn("and not new_batch.encoder_only_prefill", sched_src)


if __name__ == "__main__":
    unittest.main()
