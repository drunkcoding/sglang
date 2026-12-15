"""Targeted CPU plan tests and CUDA lifecycle tests for the async KV host mirror.

The plan builders are exercised with real CPU tensors (Qwen QSA full/compressed
buffers, DeepSeek-V4.1 stages, index subpages, aliases, request windows and SWA
pools) plus bad-layout rejections. The host pool lifecycle is covered by real
CUDA events/copies only when CUDA is available; no test fakes elapsed time.
"""

import math
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.async_kv_mirror import AsyncKVHostPool, all_layers_hidden
from sglang.srt.mem_cache.kv_mirror_plan import deepseek_v41_plan, qwen4_plan
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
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

    def test_nonconsecutive_layers_and_compressed_index(self):
        pool = _qwen_pool()
        slots = torch.tensor([0, 4, 8, 12, 16], dtype=torch.long)
        plan = qwen4_plan(pool, slots)
        self.assertEqual(list(plan), [3, 7, 11])
        compressed = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)
        for layer, i in {3: 0, 7: 1, 11: 0}.items():
            entry = plan[layer]
            self.assertEqual(set(entry), {"k", "v", "index"})
            self.assertIs(entry["k"][0], pool.full_kv_pool.k_buffer[i])
            self.assertIs(entry["v"][0], pool.full_kv_pool.v_buffer[i])
            self.assertIs(entry["index"][0], pool.qsa_compressed_k_buffer_pool[i])
            # Slots are shared by every component (alias), not recomputed.
            self.assertIs(entry["k"][1], slots)
            self.assertIs(entry["v"][1], slots)
            index_slots = entry["index"][1]
            self.assertEqual(index_slots.dtype, torch.long)
            self.assertEqual(index_slots.ndim, 1)
            self.assertEqual(index_slots.device, slots.device)
            torch.testing.assert_close(index_slots, compressed)
            self.assertNotEqual(index_slots.data_ptr(), slots.data_ptr())
            # Every plan component addresses valid source rows.
            for source, indices in entry.values():
                selected = torch.index_select(source, 0, indices)
                self.assertEqual(selected.shape[0], slots.numel())
                self.assertEqual(selected.shape[1:], source.shape[1:])
                self.assertEqual(selected.device.type, "cpu")
        # Aliased nonconsecutive layers share sources; distinct slots do not.
        self.assertIs(plan[3]["k"][0], plan[11]["k"][0])
        self.assertIs(plan[3]["v"][0], plan[11]["v"][0])
        self.assertIs(plan[3]["index"][0], plan[11]["index"][0])
        self.assertIsNot(plan[3]["k"][0], plan[7]["k"][0])

    def test_ratio_compression_truncates_slots(self):
        pool = _qwen_pool()
        slots = torch.tensor([3, 7, 11], dtype=torch.long)
        plan = qwen4_plan(pool, slots)
        torch.testing.assert_close(
            plan[3]["index"][1], torch.tensor([0, 1, 2], dtype=torch.long)
        )
        torch.testing.assert_close(plan[3]["k"][1], slots)
        for entry in plan.values():
            for source, indices in entry.values():
                selected = torch.index_select(source, 0, indices)
                self.assertEqual(selected.shape[0], slots.numel())
                self.assertEqual(selected.shape[1:], source.shape[1:])

    def test_bad_slots_rejected(self):
        pool = _qwen_pool()
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            qwen4_plan(pool, torch.tensor([], dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "must be 1D"):
            qwen4_plan(pool, torch.tensor([[0, 4]], dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "torch.long"):
            qwen4_plan(pool, torch.tensor([0, 4], dtype=torch.int32))
        with self.assertRaisesRegex(TypeError, "torch.Tensor"):
            qwen4_plan(pool, [0, 4])

    def test_bad_layout_rejected(self):
        slots = torch.tensor([0, 4], dtype=torch.long)
        pool = _qwen_pool()
        with self.assertRaisesRegex(ValueError, "no full attention layers"):
            qwen4_plan(_with(pool, full_attention_layer_id_mapping={}), slots)
        for ratio in (0, -4, None, 1.5):
            with self.assertRaisesRegex(ValueError, "qsa_compress_ratio"):
                qwen4_plan(_with(pool, qsa_compress_ratio=ratio), slots)
        with self.assertRaisesRegex(ValueError, "expected full_kv_pool"):
            qwen4_plan(_with(pool, full_kv_pool=None), slots)
        with self.assertRaisesRegex(ValueError, "is out of range"):
            qwen4_plan(_with(pool, qsa_compressed_k_buffer_pool=[]), slots)
        with self.assertRaisesRegex(ValueError, "is out of range"):
            qwen4_plan(_with(pool, full_attention_layer_id_mapping={3: 2}), slots)
        # Index device must match its source device.
        meta_slots = torch.empty(2, dtype=torch.long, device="meta")
        with self.assertRaisesRegex(
            ValueError, "source is on cpu but indices are on meta"
        ):
            qwen4_plan(pool, meta_slots)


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
        return AsyncKVHostPool(_cuda_plan(sources)), sources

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

    def test_reader_reuse_keeps_buffers_and_refreshes_data(self):
        pool, _ = self._pool()
        _complete_step(pool, (0, 1))
        with pool.read(0) as outputs:
            first_ptr = outputs["kv"].data_ptr()
            first = outputs["kv"].clone()
        self.assertEqual(tuple(first.shape), (3, 4))

        refreshed = _cuda_sources(torch.device("cuda"))
        refreshed[0] = (
            refreshed[0][0] + 1000.0,
            torch.tensor([5, 2, 0], dtype=torch.long, device="cuda"),
        )
        pool.begin_step(_cuda_plan(refreshed))
        _complete_step(pool, (0, 1))
        with pool.read(0) as outputs:
            self.assertEqual(outputs["kv"].data_ptr(), first_ptr)
            src, idx = refreshed[0]
            torch.testing.assert_close(outputs["kv"], src.index_select(0, idx).cpu())
            self.assertFalse(torch.equal(outputs["kv"], first))

        # A shape change reallocates the host buffer instead of reusing it.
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
            src, idx = resized[0]
            torch.testing.assert_close(outputs["kv"], src.index_select(0, idx).cpu())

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
