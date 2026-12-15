"""Targeted CPU plan tests and CUDA lifecycle tests for the async KV host mirror.

The plan builders are exercised with real CPU tensors (Qwen QSA full/compressed
buffers, DeepSeek-V4.1 stages, index subpages, aliases, request windows and SWA
pools) plus bad-layout rejections. The host pool lifecycle is covered by real
CUDA events/copies only when CUDA is available; no test fakes elapsed time.
"""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.managers.scheduler_components import request_retirer
from sglang.srt.mem_cache.async_kv_mirror import AsyncKVHostPool, all_layers_hidden
from sglang.srt.mem_cache.kv_mirror_plan import deepseek_v41_plan, qwen4_plan
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.scheduler_test_utils import FakeReq, release_only_retirer
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cuda_ci(est_time=30, stage="extra-a", runner_config="1-gpu-small")


class TestAllLayersHidden(CustomTestCase):
    """Acceptance helper on synthetic slack mappings (no timing involved)."""

    def test_exact_coverage_including_last_layer_is_hidden(self):
        slack = {0: 0.0, 3: 1.5, 7: 2.0}
        self.assertTrue(all_layers_hidden(slack, [0, 3, 7]))
        self.assertTrue(all_layers_hidden({5: 4.0}, [5]))
        # Zero slack is still hidden; nothing has to be strictly positive.
        self.assertTrue(all_layers_hidden({0: 0.0, 1: 0.0}, [0, 1]))

    def test_missing_layers_fail_including_missing_last(self):
        self.assertFalse(all_layers_hidden({0: 1.0}, [0, 1]))
        self.assertFalse(all_layers_hidden({0: 1.0, 2: 1.0}, [0, 1, 2]))
        self.assertFalse(all_layers_hidden({}, [0]))
        self.assertFalse(all_layers_hidden({}, []))

    def test_extra_layers_fail(self):
        self.assertFalse(all_layers_hidden({0: 1.0, 1: 2.0, 2: 3.0}, [0, 1]))
        self.assertFalse(all_layers_hidden({0: 1.0, 1: 2.0}, [0]))

    def test_non_positive_or_non_finite_slack_fails(self):
        self.assertFalse(all_layers_hidden({0: -0.001}, [0]))
        self.assertFalse(all_layers_hidden({0: 1.0, 1: -1.0}, [0, 1]))
        self.assertFalse(all_layers_hidden({0: float("nan")}, [0]))
        self.assertFalse(all_layers_hidden({0: float("inf")}, [0]))
        self.assertFalse(all_layers_hidden({0: float("-inf")}, [0]))
        self.assertFalse(all_layers_hidden({0: 1.0, 1: float("nan")}, [0, 1]))

    def test_non_numeric_or_non_mapping_slack_fails(self):
        self.assertFalse(all_layers_hidden(None, [0]))
        self.assertFalse(all_layers_hidden([1.0], [0]))
        self.assertFalse(all_layers_hidden({0: "1.0"}, [0]))
        self.assertFalse(all_layers_hidden({0: True}, [0]))
        self.assertFalse(all_layers_hidden({0: None}, [0]))


def _qwen_pool():
    k_buffer = [
        torch.arange(20 * 2 * 4, dtype=torch.float32).reshape(20, 2, 4) + 100 * i
        for i in range(2)
    ]
    v_buffer = [
        torch.arange(20 * 2 * 4, dtype=torch.float32).reshape(20, 2, 4) + 500 + 100 * i
        for i in range(2)
    ]
    index_buffer = [
        torch.arange(20 * 4, dtype=torch.float32).reshape(20, 4) + 2000 + 100 * i
        for i in range(2)
    ]
    return SimpleNamespace(
        # Nonconsecutive full-attention layers; layers 3 and 11 alias slot 0.
        full_attention_layer_id_mapping={3: 0, 7: 1, 11: 0},
        qsa_compress_ratio=4,
        full_kv_pool=SimpleNamespace(k_buffer=k_buffer, v_buffer=v_buffer),
        qsa_compressed_k_buffer_pool=index_buffer,
    )


def _with(obj, **changes):
    return SimpleNamespace(**(vars(obj) | changes))


class TestQwen4Plan(CustomTestCase):
    """Qwen QSA plan over real CPU tensors: layers, compressed rows, aliases."""

    def _check_entry_shapes(self, plan, layer_i_map):
        for layer, i in layer_i_map.items():
            entry = plan[layer]
            for name, (source, indices) in entry.items():
                self.assertEqual(indices.dtype, torch.long)
                self.assertEqual(indices.ndim, 1)
                self.assertEqual(indices.device, source.device)
                selected = torch.index_select(source, 0, indices)
                self.assertEqual(selected.shape[0], indices.numel())
                self.assertEqual(selected.shape[1:], source.shape[1:])
                self.assertEqual(selected.dtype, source.dtype)
                self.assertEqual(selected.device.type, "cpu")

    def test_nonconsecutive_layers_alias_and_compressed_index(self):
        pool = _qwen_pool()
        slots = torch.tensor([4, 8, 12, 16, 19], dtype=torch.long)
        positions = torch.tensor([3, 7, 11, 15, 18], dtype=torch.long)
        plan = qwen4_plan(pool, slots, positions)
        self.assertEqual(list(plan), [3, 7, 11])
        # All but the incomplete tail (position 18 ends no group) compact here.
        expected = torch.tensor([1, 2, 3, 4], dtype=torch.long)
        index_tensor = plan[3]["index"][1]
        for layer, i in {3: 0, 7: 1, 11: 0}.items():
            entry = plan[layer]
            self.assertEqual(set(entry), {"k", "v", "index"})
            self.assertIs(entry["k"][0], pool.full_kv_pool.k_buffer[i])
            self.assertIs(entry["v"][0], pool.full_kv_pool.v_buffer[i])
            self.assertIs(entry["index"][0], pool.qsa_compressed_k_buffer_pool[i])
            # Slots are aliased by every full-KV component, not recomputed.
            self.assertIs(entry["k"][1], slots)
            self.assertIs(entry["v"][1], slots)
            # The compacted index selection is computed once and shared.
            self.assertIs(entry["index"][1], index_tensor)
            torch.testing.assert_close(entry["index"][1], expected)
            self.assertNotEqual(entry["index"][1].data_ptr(), slots.data_ptr())
        self._check_entry_shapes(plan, {3: 0, 7: 1, 11: 0})
        # Aliased nonconsecutive layers share sources; distinct slots do not.
        self.assertIs(plan[3]["k"][0], plan[11]["k"][0])
        self.assertIs(plan[3]["v"][0], plan[11]["v"][0])
        self.assertIs(plan[3]["index"][0], plan[11]["index"][0])
        self.assertIsNot(plan[3]["k"][0], plan[7]["k"][0])

    def test_aligned_prefill_with_incomplete_tail(self):
        pool = _qwen_pool()
        slots = torch.tensor([4, 8, 12, 16, 17, 18], dtype=torch.long)
        positions = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.long)
        plan = qwen4_plan(pool, slots, positions)
        # Only position 3 ends a ratio-4 group; 4 and 5 are the incomplete tail.
        torch.testing.assert_close(
            plan[3]["index"][1], torch.tensor([4], dtype=torch.long)
        )
        # K and V still mirror every slot, including the incomplete tail.
        self.assertIs(plan[3]["k"][1], slots)
        self.assertIs(plan[3]["v"][1], slots)
        self._check_entry_shapes(plan, {3: 0, 7: 1, 11: 0})

    def test_mixed_requests_group_ends_per_request(self):
        pool = _qwen_pool()
        slots = torch.tensor([4, 5, 6, 7, 8, 9, 10, 11, 12, 13], dtype=torch.long)
        # Request A is aligned and complete (0..3); request B has a 2-token tail.
        positions = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 4, 5], dtype=torch.long)
        plan = qwen4_plan(pool, slots, positions)
        torch.testing.assert_close(
            plan[3]["index"][1], torch.tensor([1, 2], dtype=torch.long)
        )
        self._check_entry_shapes(plan, {3: 0, 7: 1, 11: 0})

    def test_decode_off_and_on_group_boundary(self):
        pool = _qwen_pool()
        off_slots = torch.tensor([8], dtype=torch.long)
        off_positions = torch.tensor([4], dtype=torch.long)
        off_plan = qwen4_plan(pool, off_slots, off_positions)
        # Off boundary: no group ends, so the index component is omitted.
        for entry in off_plan.values():
            self.assertEqual(set(entry), {"k", "v"})
            self.assertIs(entry["k"][1], off_slots)
            self.assertIs(entry["v"][1], off_slots)

        on_slots = torch.tensor([8], dtype=torch.long)
        on_positions = torch.tensor([3], dtype=torch.long)
        on_plan = qwen4_plan(pool, on_slots, on_positions)
        for entry in on_plan.values():
            self.assertEqual(set(entry), {"k", "v", "index"})
            torch.testing.assert_close(
                entry["index"][1], torch.tensor([2], dtype=torch.long)
            )
        self._check_entry_shapes(on_plan, {3: 0, 7: 1, 11: 0})

        # Mixed decode batch: only the request on the boundary is mirrored.
        mixed_slots = torch.tensor([8, 9], dtype=torch.long)
        mixed_positions = torch.tensor([3, 4], dtype=torch.long)
        mixed_plan = qwen4_plan(pool, mixed_slots, mixed_positions)
        torch.testing.assert_close(
            mixed_plan[3]["index"][1], torch.tensor([2], dtype=torch.long)
        )
        self.assertIs(mixed_plan[3]["k"][1], mixed_slots)
        self._check_entry_shapes(mixed_plan, {3: 0, 7: 1, 11: 0})

    def test_physical_padding_slot_zero_omitted(self):
        pool = _qwen_pool()
        # A group-ending position in physical padding slot 0 (and any slot whose
        # compressed row is 0) is inert and omitted; K/V still mirror the slots.
        slots = torch.tensor([0, 3], dtype=torch.long)
        positions = torch.tensor([3, 7], dtype=torch.long)
        plan = qwen4_plan(pool, slots, positions)
        for entry in plan.values():
            self.assertEqual(set(entry), {"k", "v"})
            self.assertIs(entry["k"][1], slots)
            self.assertIs(entry["v"][1], slots)

        slots = torch.tensor([0, 4], dtype=torch.long)
        plan = qwen4_plan(pool, slots, positions)
        torch.testing.assert_close(
            plan[3]["index"][1], torch.tensor([1], dtype=torch.long)
        )
        self._check_entry_shapes(plan, {3: 0, 7: 1, 11: 0})

    def test_index_plan_parity_with_qwen_write_plan(self):
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
            QwenSparseAttnBackend,
        )

        ratio = 4
        cache = torch.empty(256, 2, 3)
        pool = SimpleNamespace(
            full_attention_layer_id_mapping={3: 0},
            qsa_compress_ratio=ratio,
            full_kv_pool=SimpleNamespace(k_buffer=[cache], v_buffer=[cache]),
            qsa_compressed_k_buffer_pool=[cache],
        )
        backend = object.__new__(QwenSparseAttnBackend)
        backend.token_to_kv_pool = pool
        cases = 0
        for decode in (False, True):
            for step in range(1, 25):
                lengths = torch.tensor([step, step + 3, step + 6])
                starts = lengths - 1 if decode else torch.tensor([0, 0, 4])
                table = (
                    torch.arange(40)[None, :] + torch.tensor([64, 128, 192])[:, None]
                )
                table = table.view(3, 5, 8).flip(1).reshape(3, 40)
                positions = torch.cat(
                    [
                        torch.arange(start, length)
                        for start, length in zip(starts, lengths)
                    ]
                )
                slots = torch.cat(
                    [
                        row[start:length]
                        for row, start, length in zip(table, starts, lengths)
                    ]
                )
                batch = SimpleNamespace(
                    forward_mode=SimpleNamespace(is_decode=lambda: decode),
                    extend_seq_lens=lengths - starts,
                    input_ids=slots,
                )
                writes, *_ = backend._qsa_build_write_plan(
                    forward_batch=batch,
                    speculative_paged=False,
                    token_slot_table=table,
                    sequence_lengths=lengths,
                )
                plan = qwen4_plan(pool, slots, positions)
                expected = writes[writes > 0].long()
                layer = plan[3]
                observed = (
                    layer["index"][1]
                    if "index" in layer
                    else torch.empty(0, dtype=torch.long)
                )
                self.assertTrue(
                    torch.equal(observed, expected),
                    (decode, step, expected, observed),
                )
                self.assertTrue(torch.equal(layer["k"][1], slots))
                self.assertTrue(torch.equal(layer["v"][1], slots))
                cases += 1
        self.assertEqual(cases, 48)

    def test_bad_slots_and_positions_rejected(self):
        pool = _qwen_pool()
        slots = torch.tensor([0, 4], dtype=torch.long)
        positions = torch.tensor([3, 7], dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            qwen4_plan(pool, torch.tensor([], dtype=torch.long), positions)
        with self.assertRaisesRegex(ValueError, "must be 1D"):
            qwen4_plan(pool, torch.tensor([[0, 4]], dtype=torch.long), positions)
        with self.assertRaisesRegex(ValueError, "torch.long"):
            qwen4_plan(pool, torch.tensor([0, 4], dtype=torch.int32), positions)
        with self.assertRaisesRegex(TypeError, "torch.Tensor"):
            qwen4_plan(pool, [0, 4], positions)
        # Positions are required explicitly, never defaulted or taken from MRoPE.
        with self.assertRaises(TypeError):
            qwen4_plan(pool, slots)
        with self.assertRaisesRegex(TypeError, "torch.Tensor"):
            qwen4_plan(pool, slots, None)
        with self.assertRaisesRegex(ValueError, "must be 1D"):
            qwen4_plan(pool, slots, torch.tensor([[3, 7]], dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "torch.long"):
            qwen4_plan(pool, slots, torch.tensor([3, 7], dtype=torch.int32))
        with self.assertRaisesRegex(ValueError, "does not match slots"):
            qwen4_plan(pool, slots, torch.tensor([3], dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "zero-based non-negative"):
            qwen4_plan(pool, slots, torch.tensor([-1, 7], dtype=torch.long))
        meta_positions = torch.empty(2, dtype=torch.long, device="meta")
        with self.assertRaisesRegex(ValueError, "positions are on meta"):
            qwen4_plan(pool, slots, meta_positions)

    def test_bad_layout_rejected(self):
        slots = torch.tensor([0, 4], dtype=torch.long)
        positions = torch.tensor([3, 7], dtype=torch.long)
        pool = _qwen_pool()
        with self.assertRaisesRegex(ValueError, "no full attention layers"):
            qwen4_plan(
                _with(pool, full_attention_layer_id_mapping={}), slots, positions
            )
        for ratio in (0, -4, None, 1.5):
            with self.assertRaisesRegex(ValueError, "qsa_compress_ratio"):
                qwen4_plan(_with(pool, qsa_compress_ratio=ratio), slots, positions)
        with self.assertRaisesRegex(ValueError, "expected full_kv_pool"):
            qwen4_plan(_with(pool, full_kv_pool=None), slots, positions)
        with self.assertRaisesRegex(ValueError, "is out of range"):
            qwen4_plan(_with(pool, qsa_compressed_k_buffer_pool=[]), slots, positions)
        with self.assertRaisesRegex(ValueError, "is out of range"):
            qwen4_plan(
                _with(pool, full_attention_layer_id_mapping={3: 2}), slots, positions
            )
        # The index source device must match the compacted indices' device.
        meta_index_buffers = [torch.empty(20, 4, device="meta") for _ in range(2)]
        with self.assertRaisesRegex(
            ValueError, "source is on meta but indices are on cpu"
        ):
            qwen4_plan(
                _with(pool, qsa_compressed_k_buffer_pool=meta_index_buffers),
                slots,
                positions,
            )


def _ds_kv_pool():
    return SimpleNamespace(
        kv_buffer=[
            torch.arange(16 * 3, dtype=torch.float32).reshape(16, 3) + 10 * i
            for i in range(2)
        ]
    )


def _ds_index_pool(page_size, buffers=2):
    return SimpleNamespace(
        page_size=page_size,
        index_k_with_scale_buffer=[
            torch.arange(16 * 2, dtype=torch.float32).reshape(16, 2) + 20 * i
            for i in range(buffers)
        ],
        uses_aiter_fp4_layout=False,
        index_k_page8=False,
    )


def _ds_pool(*, window=True):
    kv_a = _ds_kv_pool()
    kv_b = _ds_kv_pool()
    stage_start = 4
    layer_mapping = [None] * 8
    # ratio 4: page_size 8 // 4 = 2 index slots/page, index page 1 -> 2 subpages.
    layer_mapping[4] = (4, 0, kv_a)
    # ratio 2: page_size 8 // 2 = 4 index slots/page, index page 4 -> 1 subpage.
    layer_mapping[5] = (2, 0, kv_a)
    # SWA-only layer: no compressed KV and no index.
    layer_mapping[6] = (0, 0, None)
    # ratio 4 again, second index slot of a different compressed KV pool.
    layer_mapping[7] = (4, 1, kv_b)
    state_buffers = [
        torch.arange(5 * 2, dtype=torch.float32).reshape(5, 2) + 100 * local
        for local in range(4)
    ]
    swa_pool_buffers = [
        torch.arange(5 * 2, dtype=torch.float32).reshape(5, 2) + 900 + 100 * local
        for local in range(4)
    ]
    workspace_buffers = [torch.full((1, 2), -1.0)]
    pool = SimpleNamespace(
        _unified_kv=False,
        unified_kv_pool=None,
        enable_hisparse=False,
        hisparse=False,
        kv_pools={},
        stage_layer_ids=(4, 5, 6, 7),
        layer_mapping=layer_mapping,
        page_size=8,
        _stage_start=stage_start,
        index_pools={4: _ds_index_pool(1), 2: _ds_index_pool(4)},
        swa_kv_pool=SimpleNamespace(kv_buffer=swa_pool_buffers),
        request_window=None,
    )
    if window:
        pool.request_window = SimpleNamespace(
            state=SimpleNamespace(kv_buffer=state_buffers),
            workspace=SimpleNamespace(kv_buffer=workspace_buffers),
        )
    return pool


class TestDeepSeekV41Plan(CustomTestCase):
    """DeepSeek-V4.1 plan: nonzero stage, subpages, aliases, windows, SWA."""

    def test_nonzero_stage_maps_local_swa_and_layer_entries(self):
        pool = _ds_pool()
        full_pages = torch.tensor([3, 1, 4], dtype=torch.long)
        swa_pages = torch.tensor([2, 0, 2], dtype=torch.long)
        plan = deepseek_v41_plan(pool, full_pages, swa_pages)
        self.assertEqual(list(plan), [4, 5, 6, 7])
        state_buffers = pool.request_window.state.kv_buffer
        for layer in (4, 5, 6, 7):
            local = layer - pool._stage_start
            swa_src, swa_idx = plan[layer]["swa"]
            self.assertIs(swa_src, state_buffers[local])
            self.assertIs(swa_idx, swa_pages)
            # Each stage layer has its own local SWA backing tensor.
            for other in (4, 5, 6, 7):
                if other != layer:
                    self.assertIsNot(swa_src, plan[other]["swa"][0])
        # Layer 6 is SWA-only.
        self.assertEqual(set(plan[6]), {"swa"})

    def test_ratio_index_subpages_alias_and_tiling(self):
        pool = _ds_pool()
        full_pages = torch.tensor([3, 1, 4], dtype=torch.long)
        swa_pages = torch.tensor([2, 0, 2], dtype=torch.long)
        plan = deepseek_v41_plan(pool, full_pages, swa_pages)

        # subpage == 1: index pages alias the full pages tensor unchanged.
        self.assertIs(plan[5]["index"][1], full_pages)
        self.assertIs(plan[5]["kv"][1], full_pages)
        self.assertIs(
            plan[5]["index"][0], pool.index_pools[2].index_k_with_scale_buffer[0]
        )
        # Shared compressed KV buffer across layers aliases the same source.
        self.assertIs(plan[4]["kv"][0], pool.layer_mapping[4][2].kv_buffer[0])
        self.assertIs(plan[4]["kv"][0], plan[5]["kv"][0])

        # subpage == 2: each full page expands to consecutive index pages.
        expected_pages = torch.tensor([6, 7, 2, 3, 8, 9], dtype=torch.long)
        for layer, i in ((4, 0), (7, 1)):
            entry = plan[layer]
            self.assertEqual(set(entry), {"swa", "kv", "index"})
            self.assertIs(entry["kv"][1], full_pages)
            index_src, index_pages = entry["index"]
            self.assertIs(index_src, pool.index_pools[4].index_k_with_scale_buffer[i])
            self.assertEqual(index_pages.dtype, torch.long)
            self.assertEqual(index_pages.ndim, 1)
            self.assertEqual(index_pages.device, full_pages.device)
            torch.testing.assert_close(index_pages, expected_pages)
            self.assertNotEqual(index_pages.data_ptr(), full_pages.data_ptr())
        self.assertIsNot(plan[4]["index"][0], plan[7]["index"][0])
        self.assertIs(plan[7]["kv"][0], pool.layer_mapping[7][2].kv_buffer[1])

    def test_request_window_state_is_used_not_workspace(self):
        pool = _ds_pool(window=True)
        full_pages = torch.tensor([0, 1], dtype=torch.long)
        swa_pages = torch.tensor([0, 1], dtype=torch.long)
        plan = deepseek_v41_plan(pool, full_pages, swa_pages)
        state_buffers = pool.request_window.state.kv_buffer
        workspace = pool.request_window.workspace.kv_buffer[0]
        for local, layer in enumerate((4, 5, 6, 7)):
            swa_src = plan[layer]["swa"][0]
            self.assertIs(swa_src, state_buffers[local])
            self.assertIsNot(swa_src, workspace)
            self.assertNotEqual(swa_src.data_ptr(), workspace.data_ptr())
            # The fallback SWA pool is ignored when a request window exists.
            self.assertIsNot(swa_src, pool.swa_kv_pool.kv_buffer[local])

    def test_swa_pool_fallback_without_request_window(self):
        pool = _ds_pool(window=False)
        full_pages = torch.tensor([0, 1], dtype=torch.long)
        swa_pages = torch.tensor([0, 1], dtype=torch.long)
        plan = deepseek_v41_plan(pool, full_pages, swa_pages)
        swa_buffers = pool.swa_kv_pool.kv_buffer
        for layer in (4, 5, 6, 7):
            self.assertIs(plan[layer]["swa"][0], swa_buffers[layer - pool._stage_start])

    def test_ratio_layer_without_index_pool_keeps_only_kv(self):
        pool = _ds_pool()
        pool.index_pools = {}
        full_pages = torch.tensor([0, 1], dtype=torch.long)
        swa_pages = torch.tensor([0, 1], dtype=torch.long)
        plan = deepseek_v41_plan(pool, full_pages, swa_pages)
        self.assertEqual(set(plan[4]), {"swa", "kv"})
        self.assertEqual(set(plan[6]), {"swa"})

    def test_bad_pages_rejected(self):
        pool = _ds_pool()
        swa_pages = torch.tensor([0, 1], dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            deepseek_v41_plan(pool, torch.tensor([], dtype=torch.long), swa_pages)
        with self.assertRaisesRegex(ValueError, "must be 1D"):
            deepseek_v41_plan(pool, torch.tensor([[0, 1]], dtype=torch.long), swa_pages)
        with self.assertRaisesRegex(ValueError, "torch.long"):
            deepseek_v41_plan(pool, torch.tensor([0, 1], dtype=torch.int32), swa_pages)
        with self.assertRaisesRegex(TypeError, "torch.Tensor"):
            deepseek_v41_plan(pool, [0, 1], swa_pages)
        with self.assertRaisesRegex(TypeError, "torch.Tensor"):
            deepseek_v41_plan(pool, torch.tensor([0, 1]), "swa")

    def test_bad_layout_rejected(self):
        full_pages = torch.tensor([0, 1], dtype=torch.long)
        swa_pages = torch.tensor([0, 1], dtype=torch.long)

        def raises(pool, pattern):
            with self.assertRaisesRegex(ValueError, pattern):
                deepseek_v41_plan(pool, full_pages, swa_pages)

        pool = _ds_pool()
        raises(_with(pool, _unified_kv=True), "unified KV")
        raises(_with(pool, unified_kv_pool=object()), "unified KV")
        raises(_with(pool, enable_hisparse=True), "hisparse")
        raises(_with(pool, hisparse=True), "hisparse")
        raises(_with(pool, stage_layer_ids=()), "no stage layers")
        raises(_with(pool, layer_mapping=None), "missing layer_mapping")
        raises(_with(pool, page_size=0), "unsupported page_size")
        raises(_with(pool, page_size=None), "unsupported page_size")
        raises(
            _with(pool, request_window=None, swa_kv_pool=None), "no SWA backing pool"
        )
        raises(
            _with(
                pool, request_window=None, swa_kv_pool=SimpleNamespace(kv_buffer=None)
            ),
            "missing SWA kv_buffer",
        )

        split_index = SimpleNamespace(
            page_size=1,
            index_k_with_scale_buffer=[torch.zeros(4, 2)],
            uses_aiter_fp4_layout=True,
            index_k_page8=False,
        )
        raises(_with(pool, index_pools={4: split_index}), "split index buffer")
        page8_index = SimpleNamespace(
            page_size=1,
            index_k_with_scale_buffer=[torch.zeros(4, 2)],
            uses_aiter_fp4_layout=False,
            index_k_page8=True,
        )
        raises(_with(pool, index_pools={4: page8_index}), "page-8 index buffer")
        missing_index = SimpleNamespace(
            page_size=1,
            index_k_with_scale_buffer=None,
            uses_aiter_fp4_layout=False,
            index_k_page8=False,
        )
        raises(
            _with(pool, index_pools={4: missing_index}), "missing fused index buffer"
        )
        raises(
            _with(pool, index_pools={4: _ds_index_pool(3), 2: _ds_index_pool(4)}),
            "does not tile index pages",
        )

        # Layer-specific bad layouts.
        mapping = list(pool.layer_mapping)
        mapping[4] = (4, 0, None)
        raises(_with(pool, layer_mapping=mapping), "has no kv pool")
        mapping = list(pool.layer_mapping)
        mapping[4] = (4, 5, pool.layer_mapping[4][2])
        raises(
            _with(pool, layer_mapping=mapping), r"kv\.kv_buffer\[5\] is out of range"
        )
        # KV pool has the slot but the index pool is too short.
        raises(
            _with(
                pool,
                index_pools={4: _ds_index_pool(1, buffers=1), 2: _ds_index_pool(4)},
            ),
            r"index_k_with_scale_buffer\[1\] is out of range",
        )
        raises(_with(pool, _stage_start=0), r"swa kv_buffer\[4\] is out of range")

        # Device match and source validation.
        meta_pages = torch.empty(2, dtype=torch.long, device="meta")
        with self.assertRaisesRegex(ValueError, "indices are on meta"):
            deepseek_v41_plan(pool, full_pages, meta_pages)
        workspace = pool.request_window.workspace

        def plan_with_swa_state(buf):
            buffers = list(pool.request_window.state.kv_buffer)
            buffers[0] = buf
            window = SimpleNamespace(
                state=SimpleNamespace(kv_buffer=buffers), workspace=workspace
            )
            return deepseek_v41_plan(
                _with(pool, request_window=window), full_pages, swa_pages
            )

        with self.assertRaisesRegex(ValueError, "no row dimension"):
            plan_with_swa_state(torch.tensor(0.0))
        with self.assertRaisesRegex(ValueError, "source is empty"):
            plan_with_swa_state(torch.zeros(0, 2))


class TestMirrorRequestRelease(CustomTestCase):
    """Opt-in mirror release through the real RequestRetirer release helper."""

    def _pool(self):
        return ReqToTokenPool(
            size=4,
            max_context_len=8,
            device="cpu",
            enable_memory_saver=False,
        )

    def _bind(self, pool, idx, generation, request_id, events):
        class Mirror:
            def __init__(self):
                self.closes = 0

            def close(self):
                self.closes += 1
                events.append("close")

        mirror = Mirror()
        binding = SimpleNamespace(
            mirror=mirror,
            req_pool_idx=idx,
            generation=generation,
            request_id=request_id,
        )
        pool.kv_host_mirror_bindings = {idx: binding}
        return binding, mirror

    @staticmethod
    def _req(rid, idx):
        return FakeReq(
            rid=rid,
            finished_reason=FINISH_LENGTH(length=0),
            cache_request_handle=object(),
            kv=SimpleNamespace(
                holds_kv=True,
                holds_mamba=False,
                retraction_backup=None,
                req_pool_idx=idx,
            ),
        )

    def test_release_and_retract_close_mirror_before_kv_free(self):
        for verb in ("release", "retract"):
            events = []
            pool = self._pool()
            idx = pool.alloc_rows(1)[0]
            generation = int(pool.req_generation[idx])
            binding, mirror = self._bind(pool, idx, generation, "rid", events)
            hisparse = SimpleNamespace(
                release_request=lambda req: events.append("hisparse")
            )
            retirer = release_only_retirer(
                SimpleNamespace(req_to_token_pool=pool),
                hisparse_coordinator=hisparse,
            )
            req = self._req("rid", idx)
            if verb == "retract":
                req.resumable_by_reprefill = True
            with (
                patch.object(request_retirer, "get_disagg") as get_disagg,
                patch.object(
                    request_retirer,
                    "release_kv_cache",
                    side_effect=lambda *args, **kwargs: events.append("free"),
                ),
            ):
                get_disagg.return_value = SimpleNamespace(disaggregation_mode="null")
                if verb == "release":
                    retirer.release(req, checkpoint=False)
                else:
                    self.assertTrue(retirer.retract(req, offload_kv=False))
            self.assertEqual(events, ["close", "hisparse", "free"])
            self.assertEqual(mirror.closes, 1)
            self.assertNotIn(idx, vars(pool)["kv_host_mirror_bindings"])
            # Releasing the cleared binding again is a no-op.
            retirer._release_mirror(req)
            self.assertEqual(mirror.closes, 1)
            self.assertEqual(len(events), 3)

    def test_generation_mismatch_and_conflicting_owner_are_rejected(self):
        events = []
        pool = self._pool()
        idx = pool.alloc_rows(1)[0]
        generation = int(pool.req_generation[idx])
        binding, mirror = self._bind(pool, idx, generation, "rid", events)
        retirer = release_only_retirer(SimpleNamespace(req_to_token_pool=pool))

        # Simulate the pool row being reused: its generation advances while the
        # stale binding still names the old request.
        pool.free_rows([idx])
        self.assertEqual(pool.alloc_rows(1)[0], idx)
        self.assertNotEqual(int(pool.req_generation[idx]), generation)
        with self.assertRaisesRegex(RuntimeError, "generation"):
            retirer._release_request_state(self._req("rid", idx))
        self.assertEqual(events, [])
        self.assertEqual(mirror.closes, 0)
        self.assertIs(vars(pool)["kv_host_mirror_bindings"][idx], binding)

        # Same generation but a different request owner is also rejected.
        events = []
        pool = self._pool()
        idx = pool.alloc_rows(1)[0]
        generation = int(pool.req_generation[idx])
        binding, mirror = self._bind(pool, idx, generation, "rid", events)
        retirer = release_only_retirer(SimpleNamespace(req_to_token_pool=pool))
        with self.assertRaisesRegex(RuntimeError, "owner"):
            retirer._release_request_state(self._req("other", idx))
        self.assertEqual(events, [])
        self.assertEqual(mirror.closes, 0)
        self.assertIs(vars(pool)["kv_host_mirror_bindings"][idx], binding)

    def test_normal_request_without_binding_is_unchanged(self):
        events = []
        pool = self._pool()
        idx = pool.alloc_rows(1)[0]
        retirer = release_only_retirer(SimpleNamespace(req_to_token_pool=pool))
        req = self._req("rid", idx)
        with patch.object(
            request_retirer,
            "release_kv_cache",
            side_effect=lambda *args, **kwargs: events.append("free"),
        ):
            retirer.release(req, checkpoint=False)
        self.assertEqual(events, ["free"])


def _cuda_sources(device):
    src0 = torch.arange(24, dtype=torch.float32, device=device).reshape(6, 4)
    src1 = torch.arange(24, 48, dtype=torch.float32, device=device).reshape(6, 4)
    idx0 = torch.tensor([4, 1, 5], dtype=torch.long, device=device)
    idx1 = torch.tensor([0, 3], dtype=torch.long, device=device)
    return {0: (src0, idx0), 1: (src1, idx1)}


def _cuda_plan(sources):
    return {layer: {"kv": pair} for layer, pair in sources.items()}


def _complete_step(pool, layers):
    for layer in layers:
        pool.publish(layer)
        pool.mark_layer_end(layer)
    return pool.finish()


@unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA device")
class TestAsyncKVHostPoolCuda(CustomTestCase):
    """Real CUDA copies, events and streams; no fake time and no patched GPU."""

    def _pool(self):
        sources = _cuda_sources(torch.device("cuda"))
        pool = AsyncKVHostPool(_cuda_plan(sources))
        self.addCleanup(pool.close)
        return pool, sources

    def test_host_data_and_last_layer_slack(self):
        pool, sources = self._pool()
        slack = _complete_step(pool, (0, 1))
        # Every layer reports real event slack, including the last layer.
        self.assertEqual(set(slack), {0, 1})
        self.assertIn(1, slack)
        for value in slack.values():
            self.assertIsInstance(value, float)
            self.assertTrue(math.isfinite(value))
        for layer, (src, idx) in sources.items():
            with pool.read(layer) as outputs:
                self.assertEqual(set(outputs), {"kv"})
                host = outputs["kv"]
                self.assertEqual(host.device.type, "cpu")
                self.assertTrue(host.is_pinned())
                torch.testing.assert_close(host, src.index_select(0, idx).cpu())

    def test_pending_and_incomplete_layers_fail_finish(self):
        pool, _ = self._pool()
        with self.assertRaisesRegex(RuntimeError, "incomplete layers"):
            pool.finish()

        pool, _ = self._pool()
        pool.publish(0)
        pool.mark_layer_end(0)
        with self.assertRaisesRegex(RuntimeError, "incomplete layers"):
            pool.finish()

        pool, _ = self._pool()
        with self.assertRaisesRegex(RuntimeError, "missing publish"):
            pool.mark_layer_end(0)

        pool, _ = self._pool()
        pool.publish(0)
        with self.assertRaisesRegex(RuntimeError, "incomplete layers"):
            pool.finish()

    def test_duplicates_fail(self):
        pool, sources = self._pool()
        pool.publish(0)
        with self.assertRaisesRegex(RuntimeError, "duplicate publish"):
            pool.publish(0)

        pool, _ = self._pool()
        pool.publish(0)
        pool.mark_layer_end(0)
        with self.assertRaisesRegex(RuntimeError, "duplicate mark_layer_end"):
            pool.mark_layer_end(0)

        pool, _ = self._pool()
        with self.assertRaisesRegex(RuntimeError, "stale layer"):
            pool.publish(99)

        pool, _ = self._pool()
        with self.assertRaisesRegex(RuntimeError, "stale layer"):
            pool.mark_layer_end(99)

        # An active step cannot be replaced even when every layer is pending.
        pool, _ = self._pool()
        plan = _cuda_plan(_cuda_sources(torch.device("cuda")))
        with self.assertRaisesRegex(RuntimeError, "while a step is active"):
            pool.begin_step(plan)

    def test_reader_is_single_use_and_blocks_replan(self):
        pool, _ = self._pool()
        with self.assertRaisesRegex(RuntimeError, "requires finish"):
            pool.read(0)

        _complete_step(pool, (0, 1))
        ctx = pool.read(0)
        with ctx as outputs:
            self.assertEqual(set(outputs), {"kv"})
            with self.assertRaisesRegex(RuntimeError, "single-use"):
                with ctx:
                    pass
            with self.assertRaisesRegex(RuntimeError, "readers are active"):
                pool.begin_step(_cuda_plan(_cuda_sources(torch.device("cuda"))))
        with self.assertRaisesRegex(RuntimeError, "single-use"):
            with ctx:
                pass
        # A fresh context is fine once the previous reader exited.
        with pool.read(1) as outputs:
            self.assertIn("kv", outputs)
        with self.assertRaisesRegex(RuntimeError, "stale layer"):
            pool.read(2)

    def test_stale_read_context_rejected_after_plan_replacement(self):
        pool, _ = self._pool()
        _complete_step(pool, (0, 1))
        stale = pool.read(0)
        fresh = _cuda_sources(torch.device("cuda"))
        pool.begin_step(_cuda_plan(fresh))
        _complete_step(pool, (0, 1))
        with self.assertRaisesRegex(RuntimeError, "stale read"):
            with stale:
                pass

    def _assert_native_backed(self, pool, layer, comp, host_view):
        action = pool._actions[layer][comp]
        native = action.pool.data_refs[action.host_layer]
        self.assertEqual(
            host_view.untyped_storage().data_ptr(),
            native.untyped_storage().data_ptr(),
        )
        start = host_view.data_ptr()
        end = start + host_view.numel() * host_view.element_size()
        self.assertGreaterEqual(start, native.data_ptr())
        self.assertLessEqual(
            end, native.data_ptr() + native.numel() * native.element_size()
        )

    def test_reader_reuse_keeps_buffers_and_refreshes_data(self):
        pool, _ = self._pool()
        _complete_step(pool, (0, 1))
        with pool.read(0) as outputs:
            first_ptr = outputs["kv"].data_ptr()
            first = outputs["kv"].clone()
            self._assert_native_backed(pool, 0, "kv", outputs["kv"])
        self.assertEqual(tuple(first.shape), (3, 4))

        # The same physical slots keep their native host rows and pointer.
        refreshed = _cuda_sources(torch.device("cuda"))
        refreshed[0] = (
            refreshed[0][0] + 1000.0,
            torch.tensor([4, 1, 5], dtype=torch.long, device="cuda"),
        )
        pool.begin_step(_cuda_plan(refreshed))
        _complete_step(pool, (0, 1))
        with pool.read(0) as outputs:
            self.assertEqual(outputs["kv"].data_ptr(), first_ptr)
            self._assert_native_backed(pool, 0, "kv", outputs["kv"])
            src, idx = refreshed[0]
            torch.testing.assert_close(outputs["kv"], src.index_select(0, idx).cpu())
            self.assertFalse(torch.equal(outputs["kv"], first))

        # Reordered different rows map to scattered native host rows; the
        # physical row mapping and native storage pointers stay stable, while
        # the typed read gathers from those rows.
        refreshed_action = pool._actions[0]["kv"]
        refreshed_native = refreshed_action.pool.data_refs[refreshed_action.host_layer]
        refreshed_storage_ptr = refreshed_native.untyped_storage().data_ptr()
        refreshed_mapping = dict(
            zip(
                refreshed_action.device_rows.tolist(),
                refreshed_action.host_rows.tolist(),
            )
        )
        reordered = _cuda_sources(torch.device("cuda"))
        reordered[0] = (
            reordered[0][0] + 2000.0,
            torch.tensor([5, 2, 4], dtype=torch.long, device="cuda"),
        )
        pool.begin_step(_cuda_plan(reordered))
        _complete_step(pool, (0, 1))
        reordered_action = pool._actions[0]["kv"]
        self.assertIs(reordered_action.pool, refreshed_action.pool)
        self.assertEqual(reordered_action.host_layer, refreshed_action.host_layer)
        reordered_native = reordered_action.pool.data_refs[reordered_action.host_layer]
        self.assertEqual(
            reordered_native.untyped_storage().data_ptr(), refreshed_storage_ptr
        )
        reordered_mapping = dict(
            zip(
                reordered_action.device_rows.tolist(),
                reordered_action.host_rows.tolist(),
            )
        )
        self.assertEqual(reordered_mapping[5], refreshed_mapping[5])
        self.assertEqual(reordered_mapping[4], refreshed_mapping[4])
        self.assertNotIn(2, refreshed_mapping)
        self.assertEqual(len(set(reordered_mapping.values())), 3)
        with pool.read(0) as outputs:
            self.assertNotEqual(
                outputs["kv"].untyped_storage().data_ptr(),
                reordered_native.untyped_storage().data_ptr(),
            )
            src, idx = reordered[0]
            torch.testing.assert_close(outputs["kv"], src.index_select(0, idx).cpu())
        reordered_again = _cuda_sources(torch.device("cuda"))
        reordered_again[0] = (
            reordered_again[0][0] + 3000.0,
            torch.tensor([5, 2, 4], dtype=torch.long, device="cuda"),
        )
        pool.begin_step(_cuda_plan(reordered_again))
        _complete_step(pool, (0, 1))
        again_action = pool._actions[0]["kv"]
        again_native = again_action.pool.data_refs[again_action.host_layer]
        self.assertEqual(
            again_native.untyped_storage().data_ptr(), refreshed_storage_ptr
        )
        self.assertEqual(
            dict(
                zip(
                    again_action.device_rows.tolist(),
                    again_action.host_rows.tolist(),
                )
            ),
            reordered_mapping,
        )
        with pool.read(0) as outputs:
            src, idx = reordered_again[0]
            torch.testing.assert_close(outputs["kv"], src.index_select(0, idx).cpu())

        # A shape change allocates a new host layout; 6x2 float32 rows stay
        # 8-byte aligned for the native copy kernel.
        resized = _cuda_sources(torch.device("cuda"))
        resized[0] = (
            torch.arange(12, dtype=torch.float32, device="cuda").reshape(6, 2),
            resized[0][1],
        )
        pool.begin_step(_cuda_plan(resized))
        _complete_step(pool, (0, 1))
        with pool.read(0) as outputs:
            self.assertNotEqual(outputs["kv"].data_ptr(), first_ptr)
            self.assertEqual(tuple(outputs["kv"].shape), (3, 2))
            self._assert_native_backed(pool, 0, "kv", outputs["kv"])
            src, idx = resized[0]
            torch.testing.assert_close(outputs["kv"], src.index_select(0, idx).cpu())

    def test_pending_ready_layer_is_readable_before_global_finish(self):
        pool, sources = self._pool()
        pool.publish(0)
        # Synchronize the copy stream (no timing sleep) so layer 0's queued copy
        # is observably complete while the step is still active.
        pool._copy_stream.synchronize()
        self.assertTrue(pool.layer_ready(0))
        self.assertFalse(pool.layer_ready(1))
        with self.assertRaisesRegex(RuntimeError, "requires finish"):
            pool.read(1)
        with pool.read(0) as outputs:
            src, idx = sources[0]
            torch.testing.assert_close(outputs["kv"], src.index_select(0, idx).cpu())
        pool.mark_layer_end(0)
        pool.publish(1)
        pool.mark_layer_end(1)
        slack = pool.finish()
        self.assertEqual(set(slack), {0, 1})
        with pool.read(1) as outputs:
            src, idx = sources[1]
            torch.testing.assert_close(outputs["kv"], src.index_select(0, idx).cpu())

    def test_close_drains_abort_is_idempotent_and_releases_native_rows(self):
        pool, _ = self._pool()
        natives = [state.pool for state in pool._owner._pool_states.values()]
        self.assertTrue(natives)
        for native in natives:
            self.assertLess(native.available_size(), native.num_host_pages)
        # Abort mid-step: only layer 0 has queued copy work and the step never
        # reaches finish().
        pool.publish(0)
        pool.close()
        for native in natives:
            self.assertEqual(native.available_size(), native.num_host_pages)
        # A second close is a no-op and does not release native rows twice.
        pool.close()
        for native in natives:
            self.assertEqual(native.available_size(), native.num_host_pages)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            pool.read(0)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            pool.publish(0)
        self.assertFalse(pool.layer_ready(0))

    def test_in_use_reader_rejects_close(self):
        pool, _ = self._pool()
        _complete_step(pool, (0, 1))
        with pool.read(0) as outputs:
            with self.assertRaisesRegex(RuntimeError, "readers are active"):
                pool.close()
            self.assertIn("kv", outputs)
        # The rejected close left the pool usable; close succeeds afterwards.
        with pool.read(1) as outputs:
            self.assertIn("kv", outputs)
        pool.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            pool.read(0)

    def test_finish_tracks_actual_stream_tails_and_resets_between_steps(self):
        pool, sources = self._pool()
        streams = [torch.cuda.Stream(), torch.cuda.Stream()]
        for stream in streams:
            stream.wait_stream(torch.cuda.current_stream())
        # Reverse the plan order so the copy tail is not the last plan layer.
        for layer in (1, 0):
            with torch.cuda.stream(streams[layer]):
                pool.publish(layer)
                pool.mark_layer_end(layer)
        self.assertIs(pool._last_copy_event, pool._copy_events[0])
        self.assertEqual(set(pool._last_end_events), {s.cuda_stream for s in streams})
        slack = pool.finish()
        self.assertEqual(set(slack), {0, 1})
        for layer, (src, idx) in sources.items():
            self.assertTrue(pool._end_events[layer].query())
            self.assertTrue(pool._copy_events[layer].query())
            with pool.read(layer) as outputs:
                self.assertTrue(
                    torch.equal(outputs["kv"], src.index_select(0, idx).cpu())
                )
        pool.begin_step(_cuda_plan(sources))
        self.assertIsNone(pool._last_copy_event)
        self.assertFalse(pool._last_end_events)
        self.assertFalse(pool._last_early_start_events)
        self.assertEqual(set(_complete_step(pool, (0, 1))), {0, 1})
        self.assertEqual(len(pool._last_end_events), 1)

    def test_producer_stream_must_match_between_publish_and_end(self):
        pool, _ = self._pool()
        publish_stream = torch.cuda.Stream()
        publish_stream.wait_stream(torch.cuda.current_stream())
        end_stream = torch.cuda.Stream()
        with torch.cuda.stream(publish_stream):
            pool.publish(0)
        with torch.cuda.stream(end_stream):
            with self.assertRaisesRegex(RuntimeError, "publish producer stream"):
                pool.mark_layer_end(0)

        # Publishing and ending on the same producer stream succeeds.
        pool, sources = self._pool()
        producer = torch.cuda.Stream()
        producer.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(producer):
            for layer in (0, 1):
                pool.publish(layer)
                pool.mark_layer_end(layer)
        slack = pool.finish()
        self.assertEqual(set(slack), {0, 1})
        with pool.read(0) as outputs:
            src, idx = sources[0]
            torch.testing.assert_close(outputs["kv"], src.index_select(0, idx).cpu())


if __name__ == "__main__":
    unittest.main()
