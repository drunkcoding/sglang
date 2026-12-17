"""Targeted tests for shared V4 paged host rows and HiSparse slot release.

CPU tests drive a real ``DeepSeekV4PagedHostPool`` built with ``__new__`` plus
``clear()`` and real tensors. The per-layer native D2H row copy runs only when
CUDA and the kvcacheio kernel are available.
"""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache import memory_pool_host
from sglang.srt.mem_cache.async_kv_mirror import AsyncKVHostPool
from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool
from sglang.srt.mem_cache.pool_host.layerwise import (
    LayerwiseHostOwner,
    _FactoryGroup,
)
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cuda_ci(est_time=10, stage="nightly", runner_config="1-gpu-small")


def _make_pool(
    *,
    num_host_pages=2,
    page_size=4,
    item_bytes=16,
    num_req_slots=2,
    layer_num=1,
):
    pool = DeepSeekV4PagedHostPool.__new__(DeepSeekV4PagedHostPool)
    pool.pool_name = "test_v4_paged"
    pool.layout = "layer_first"
    pool.slot_page_size = page_size
    pool.page_size = page_size
    pool.num_host_pages = num_host_pages
    pool.size = num_host_pages * page_size
    pool.layer_num = layer_num
    pool.item_bytes = item_bytes
    pool.dtype = torch.uint8
    pool.device = "cpu"
    pool.pin_memory = False
    pool.kv_buffer = [
        torch.zeros((num_host_pages, item_bytes), dtype=torch.uint8)
        for _ in range(layer_num)
    ]
    pool.data_refs = list(pool.kv_buffer)
    pool.device_buffers = [
        torch.zeros((num_host_pages, item_bytes), dtype=torch.uint8)
        for _ in range(layer_num)
    ]
    pool.lock = threading.RLock()
    pool.clear()
    req_to_host_pool = torch.full(
        (num_req_slots, num_host_pages * page_size * 2), -1, dtype=torch.int64
    )
    req_to_host_pool_allocated_len = torch.zeros(num_req_slots, dtype=torch.int64)
    return pool, req_to_host_pool, req_to_host_pool_allocated_len


class TestV4PagedHostTokenSlots(CustomTestCase):
    def test_partial_page_append_allocates_only_missing_pages(self):
        pool, table, lens = _make_pool(num_host_pages=2, page_size=4)
        full_size = pool.available_size()

        first = pool.alloc_paged_token_slots(table, lens, 0, 0, 2)
        self.assertEqual(first.tolist(), [0, 1])
        self.assertEqual(int(lens[0]), 4)
        self.assertEqual(table[0, :4].tolist(), [0, 1, 2, 3])
        self.assertTrue(torch.all(table[0, 4:] == -1))
        self.assertEqual(pool.available_size(), full_size - 4)

        # Finish the same page without touching the free list.
        rest = pool.alloc_paged_token_slots(table, lens, 0, 2, 2)
        self.assertEqual(rest.tolist(), [2, 3])
        self.assertEqual(int(lens[0]), 4)
        self.assertEqual(pool.available_size(), full_size - 4)

        # A single token past the page boundary pulls one whole new page.
        new_page = pool.alloc_paged_token_slots(table, lens, 0, 4, 1)
        self.assertEqual(new_page.tolist(), [4])
        self.assertEqual(int(lens[0]), 8)
        self.assertEqual(table[0, :8].tolist(), [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(pool.available_size(), full_size - 8)

    def test_duplicate_release_is_idempotent(self):
        pool, table, lens = _make_pool(num_host_pages=2, page_size=4)
        full_size = pool.available_size()
        pool.alloc_paged_token_slots(table, lens, 0, 0, 4)
        pool.alloc_paged_token_slots(table, lens, 0, 4, 1)
        self.assertEqual(pool.available_size(), 0)

        pool.release_paged_token_slots(table, lens, 0)
        self.assertEqual(pool.available_size(), full_size)
        self.assertEqual(int(lens[0]), 0)
        self.assertTrue(torch.all(table[0] == -1))
        released_once = pool.num_release_slots

        pool.release_paged_token_slots(table, lens, 0)
        self.assertEqual(pool.available_size(), full_size)
        self.assertEqual(pool.num_release_slots, released_once)
        self.assertEqual(int(lens[0]), 0)
        self.assertTrue(torch.all(table[0] == -1))

    def test_abort_then_reuse_returns_all_pages(self):
        pool, table, lens = _make_pool(num_host_pages=2, page_size=4, num_req_slots=2)
        full_size = pool.available_size()
        pool.alloc_paged_token_slots(table, lens, 0, 0, 2)
        self.assertEqual(pool.available_size(), full_size - 4)

        # Abort request 0.
        pool.release_paged_token_slots(table, lens, 0)
        self.assertEqual(pool.available_size(), full_size)
        self.assertTrue(torch.all(table[0] == -1))
        self.assertEqual(int(lens[0]), 0)

        # Request 1 reuses the freed pages for a full two-page span.
        pool.alloc_paged_token_slots(table, lens, 1, 0, 4)
        pool.alloc_paged_token_slots(table, lens, 1, 4, 4)
        self.assertEqual(int(lens[1]), 8)
        self.assertEqual(pool.available_size(), 0)
        self.assertEqual(sorted(table[1, :8].tolist()), list(range(8)))
        self.assertTrue(torch.all(table[0] == -1))

        pool.release_paged_token_slots(table, lens, 1)
        self.assertEqual(pool.available_size(), full_size)
        self.assertTrue(torch.all(table[1] == -1))
        self.assertEqual(int(lens[1]), 0)

    def test_release_does_not_free_a_live_request(self):
        pool, table, lens = _make_pool(num_host_pages=4, page_size=4, num_req_slots=2)
        full_size = pool.available_size()
        pool.alloc_paged_token_slots(table, lens, 0, 0, 4)
        pool.alloc_paged_token_slots(table, lens, 1, 0, 4)
        self.assertEqual(pool.available_size(), full_size - 8)

        pool.release_paged_token_slots(table, lens, 0)
        self.assertEqual(pool.available_size(), full_size - 4)
        self.assertEqual(pool.release_slots[0].tolist(), [0, 1, 2, 3])
        self.assertEqual(table[1, :4].tolist(), [4, 5, 6, 7])
        self.assertEqual(int(lens[1]), 4)
        self.assertEqual(int(lens[0]), 0)
        self.assertTrue(torch.all(table[0] == -1))

        pool.release_paged_token_slots(table, lens, 1)
        self.assertEqual(pool.available_size(), full_size)
        self.assertTrue(torch.all(table[1] == -1))

    def test_release_frees_only_allocated_slots(self):
        pool, table, lens = _make_pool(num_host_pages=2, page_size=4)
        table[0, :4] = torch.tensor([3, 6, -1, -1], dtype=torch.int64)
        lens[0] = 2
        pool.release_paged_token_slots(table, lens, 0)
        self.assertEqual(pool.release_slots[0].tolist(), [3, 6])
        self.assertTrue(torch.all(table[0] == -1))
        self.assertEqual(int(lens[0]), 0)

    def test_depletion_raises_and_leaves_request_clean(self):
        pool, table, lens = _make_pool(num_host_pages=2, page_size=4, num_req_slots=3)
        pool.alloc_paged_token_slots(table, lens, 0, 0, 1)
        pool.alloc_paged_token_slots(table, lens, 1, 0, 1)
        self.assertEqual(pool.available_size(), 0)

        with self.assertRaisesRegex(RuntimeError, "host mem pool alloc failed"):
            pool.alloc_paged_token_slots(table, lens, 2, 0, 1)
        self.assertEqual(int(lens[2]), 0)
        self.assertTrue(torch.all(table[2] == -1))

        # Releasing one request makes room for the waiting one.
        pool.release_paged_token_slots(table, lens, 0)
        slots = pool.alloc_paged_token_slots(table, lens, 2, 0, 1)
        self.assertEqual(slots.tolist(), [0])
        self.assertEqual(int(lens[2]), 4)
        self.assertEqual(pool.available_size(), 0)


class TestV4PagedHostBackupGuards(CustomTestCase):
    def test_rejects_non_layer_first_layout(self):
        pool, _, _ = _make_pool()
        pool.layout = "page_first"
        with self.assertRaisesRegex(ValueError, "layer_first"):
            pool.backup_rows_per_layer(None, None, 0)

    def test_rejects_layer_out_of_bounds(self):
        pool, _, _ = _make_pool(layer_num=2)
        for layer_id in (-1, 2, True):
            with (
                self.subTest(layer_id=layer_id),
                self.assertRaisesRegex(ValueError, "out of bounds"),
            ):
                pool.backup_rows_per_layer(None, None, layer_id)

    def test_rejects_unaligned_item_bytes(self):
        pool, _, _ = _make_pool(item_bytes=4)
        with self.assertRaisesRegex(ValueError, "divisible by 8"):
            pool.backup_rows_per_layer(None, None, 0)

    def test_rejects_bad_host_storage_layout(self):
        pool, _, _ = _make_pool(layer_num=2)
        pool.data_refs[1] = pool.data_refs[1][:, :8]
        with self.assertRaisesRegex(ValueError, "host layer 1"):
            pool.backup_rows_per_layer(None, None, 1)

    def test_validation_helper_applies_backup_guards(self):
        pool, _, _ = _make_pool(layer_num=2)
        pool.data_refs[1] = pool.data_refs[1][:, :8]
        with self.assertRaisesRegex(ValueError, "host layer 1"):
            pool._validate_backup_rows_per_layer(None, None, 1)
        pool.layout = "page_first"
        with self.assertRaisesRegex(ValueError, "layer_first"):
            pool._validate_backup_rows_per_layer(None, None, 0)

    def test_destroyed_pool_is_rejected_before_cached_host_validation(self):
        pool, _, _ = _make_pool()
        host_layer = pool.data_refs[0]
        pool._validated_host_layers = {
            0: (
                id(host_layer),
                host_layer.data_ptr(),
                host_layer.shape,
                host_layer.stride(),
                host_layer.dtype,
                pool.dtype,
                pool.num_host_pages,
                pool.item_bytes,
            )
        }
        # base.destroy() unregisters the host pages but leaves data_refs
        # intact, so the cached host check would otherwise still pass.
        pool.destroy()
        self.assertIsNotNone(pool.data_refs[0])
        with self.assertRaisesRegex(ValueError, "destroyed"):
            pool._validate_backup_rows_per_layer(None, None, 0)
        with self.assertRaisesRegex(ValueError, "destroyed"):
            pool.backup_rows_per_layer(None, None, 0)


class TestFusedKVBackupGuardsCpu(CustomTestCase):
    def _pair(self, pool_k, pool_v, device_k, device_v, host_k, host_v):
        action_k = SimpleNamespace(
            pool=pool_k, device_rows=device_k, host_rows_cpu=host_k
        )
        action_v = SimpleNamespace(
            pool=pool_v, device_rows=device_v, host_rows_cpu=host_v
        )
        mirror = AsyncKVHostPool.__new__(AsyncKVHostPool)
        mirror._actions = {0: {"k": action_k, "v": action_v}}
        return mirror, (action_k, action_v)

    def test_matching_single_row_kv_fuses_in_either_order(self):
        pool, _, _ = _make_pool(item_bytes=16)
        rows = object()
        mirror, pair = self._pair(pool, pool, rows, rows, (3,), (3,))
        self.assertEqual(mirror._fused_kv_action_pair(0, ["k", "v"]), pair)
        self.assertEqual(mirror._fused_kv_action_pair(0, ["v", "k"]), pair)

    def test_rejects_components_beyond_k_and_v(self):
        pool, _, _ = _make_pool(item_bytes=16)
        rows = object()
        mirror, _ = self._pair(pool, pool, rows, rows, (3,), (3,))
        mirror._actions[0]["index"] = SimpleNamespace()
        for components in (["k", "v", "index"], ["k"], ["kv", "v"], []):
            with self.subTest(components=components):
                self.assertIsNone(mirror._fused_kv_action_pair(0, components))

    def test_divergent_device_mapping_falls_back(self):
        pool, _, _ = _make_pool(item_bytes=16)
        device_k = torch.tensor([4], dtype=torch.int64)
        device_v = torch.tensor([4], dtype=torch.int64)
        mirror, _ = self._pair(pool, pool, device_k, device_v, (3,), (3,))
        self.assertIsNone(mirror._fused_kv_action_pair(0, ["k", "v"]))

    def test_divergent_host_mapping_falls_back(self):
        pool, _, _ = _make_pool(item_bytes=16)
        rows = object()
        mirror, _ = self._pair(pool, pool, rows, rows, (0,), (1,))
        self.assertIsNone(mirror._fused_kv_action_pair(0, ["k", "v"]))

    def test_multi_row_extend_mapping_falls_back(self):
        pool, _, _ = _make_pool(item_bytes=16)
        rows = object()
        mirror, _ = self._pair(pool, pool, rows, rows, (0, 1), (0, 1))
        self.assertIsNone(mirror._fused_kv_action_pair(0, ["k", "v"]))
        large = tuple(range(512))
        mirror, _ = self._pair(pool, pool, rows, rows, large, large)
        self.assertIsNone(mirror._fused_kv_action_pair(0, ["k", "v"]))

    def test_rejects_unsupported_pools_and_width_mismatch(self):
        narrow, _, _ = _make_pool(item_bytes=16)
        wide, _, _ = _make_pool(item_bytes=32)
        rows = object()
        for pool_k, pool_v in (
            (narrow, wide),
            (narrow, SimpleNamespace(item_bytes=16)),
        ):
            with self.subTest(pool_k=type(pool_k), pool_v=type(pool_v)):
                mirror, _ = self._pair(pool_k, pool_v, rows, rows, (3,), (3,))
                self.assertIsNone(mirror._fused_kv_action_pair(0, ["k", "v"]))

    def test_native_helper_declines_non_native_or_mismatched_widths(self):
        narrow, _, _ = _make_pool(item_bytes=16)
        wide, _, _ = _make_pool(item_bytes=32)
        native = memory_pool_host.backup_kv_rows_per_layer
        self.assertFalse(native(narrow, 0, None, wide, 0, None, None, None))
        self.assertFalse(
            native(
                narrow,
                0,
                None,
                SimpleNamespace(item_bytes=16),
                0,
                None,
                None,
                None,
            )
        )


@unittest.skipUnless(
    torch.cuda.is_available()
    and getattr(memory_pool_host, "transfer_kv_per_layer_mla", None) is not None,
    "requires CUDA and the sgl_kernel kvcacheio op",
)
class TestV4PagedHostBackupRowsCuda(CustomTestCase):
    def test_backs_up_nonconsecutive_rows_of_one_layer(self):
        num_host_pages = 6
        device_pages = 10
        item_bytes = 32
        layer_num = 2
        pool = DeepSeekV4PagedHostPool.__new__(DeepSeekV4PagedHostPool)
        pool.pool_name = "test_v4_paged"
        pool.layout = "layer_first"
        pool.slot_page_size = 4
        pool.page_size = 4
        pool.num_host_pages = num_host_pages
        pool.size = num_host_pages * 4
        pool.layer_num = layer_num
        pool.item_bytes = item_bytes
        pool.dtype = torch.uint8
        pool.device = "cpu"
        pool.kv_buffer = [
            torch.zeros((num_host_pages, item_bytes), dtype=torch.uint8).pin_memory()
            for _ in range(layer_num)
        ]
        pool.data_refs = list(pool.kv_buffer)
        pool.device_buffers = [
            torch.arange(device_pages * item_bytes, dtype=torch.int64, device="cuda")
            .remainder(251)
            .to(torch.uint8)
            .reshape(device_pages, item_bytes)
            for _ in range(layer_num)
        ]
        pool.lock = threading.RLock()
        pool.clear()

        host_rows = torch.tensor([4, 1, 5], dtype=torch.int64, device="cuda")
        device_rows = torch.tensor([8, 2, 0], dtype=torch.int64, device="cuda")
        pool.backup_rows_per_layer(host_rows, device_rows, layer_id=1)
        torch.cuda.synchronize()

        host = pool.kv_buffer[1]
        device = pool.device_buffers[1]
        for dst_row, src_row in zip(host_rows.tolist(), device_rows.tolist()):
            self.assertTrue(torch.equal(host[dst_row], device[src_row].cpu()))
        untouched = [row for row in range(num_host_pages) if row not in (4, 1, 5)]
        self.assertTrue(torch.all(host[untouched] == 0))
        self.assertTrue(torch.all(pool.kv_buffer[0] == 0))


def _make_explicit_single_row_pool(sources, *, num_host_pages=8, item_bytes=16):
    """Native layer_first pool whose device layers are the actual CUDA sources."""
    layer_num = len(sources)
    pool = DeepSeekV4PagedHostPool.__new__(DeepSeekV4PagedHostPool)
    pool.pool_name = "test_v4_explicit"
    pool.layout = "layer_first"
    pool.slot_page_size = 1
    pool.page_size = 1
    pool.num_host_pages = num_host_pages
    pool.size = num_host_pages
    pool.layer_num = layer_num
    pool.item_bytes = item_bytes
    pool.dtype = torch.uint8
    pool.device = "cpu"
    pool.pin_memory = True
    pool.kv_buffer = [
        torch.zeros((num_host_pages, item_bytes), dtype=torch.uint8).pin_memory()
        for _ in range(layer_num)
    ]
    pool.data_refs = list(pool.kv_buffer)
    pool.device_buffers = [
        src.detach().view(-1).view(torch.uint8).view(src.shape[0], item_bytes)
        for src in sources
    ]
    pool.device_ptrs = torch.tensor(
        [buf.data_ptr() for buf in pool.device_buffers],
        dtype=torch.int64,
        device="cuda",
    )
    pool.lock = threading.RLock()
    pool.clear()
    return pool


@unittest.skipUnless(
    torch.cuda.is_available()
    and getattr(memory_pool_host, "transfer_kv_per_layer_mla", None) is not None,
    "requires CUDA and the sgl_kernel kvcacheio op",
)
class TestExplicitNativeBindingCuda(CustomTestCase):
    def _sources(self):
        src0 = torch.arange(24, dtype=torch.float32, device="cuda").reshape(6, 4)
        src1 = torch.arange(24, 48, dtype=torch.float32, device="cuda").reshape(6, 4)
        return src0, src1

    def test_two_host_layers_pool_untouched_and_capacity_restored(self):
        src0, src1 = self._sources()
        pool = _make_explicit_single_row_pool([src0, src1])
        full_size = pool.available_size()
        buffers = pool.device_buffers
        buffers_before = list(buffers)
        ptrs_before = [buf.data_ptr() for buf in buffers_before]
        device_ptrs_before = pool.device_ptrs.clone()
        idx0 = torch.tensor([4, 1, 5], dtype=torch.int64, device="cuda")
        idx1 = torch.tensor([0, 3], dtype=torch.int64, device="cuda")
        plan = {0: {"kv": (src0, idx0)}, 1: {"kv": (src1, idx1)}}
        bindings = {0: {"kv": (pool, 0)}, 1: {"kv": (pool, 1)}}

        mirror = AsyncKVHostPool(plan, bindings=bindings)
        self.assertLess(pool.available_size(), full_size)
        try:
            self.assertIs(pool.device_buffers, buffers)
            for after, before in zip(pool.device_buffers, buffers_before):
                self.assertIs(after, before)
            self.assertEqual(
                [buf.data_ptr() for buf in pool.device_buffers], ptrs_before
            )
            torch.testing.assert_close(pool.device_ptrs, device_ptrs_before)
            for layer in (0, 1):
                mirror.publish(layer)
                mirror.mark_layer_end(layer)
            slack = mirror.finish()
            self.assertEqual(set(slack), {0, 1})
            for layer, (src, idx) in enumerate(((src0, idx0), (src1, idx1))):
                with mirror.read(layer) as outputs:
                    torch.testing.assert_close(
                        outputs["kv"], src.index_select(0, idx).cpu()
                    )
        finally:
            mirror.close()

        self.assertEqual(pool.available_size(), full_size)
        self.assertIs(pool.device_buffers, buffers)
        for after, before in zip(pool.device_buffers, buffers_before):
            self.assertIs(after, before)
        self.assertEqual([buf.data_ptr() for buf in pool.device_buffers], ptrs_before)
        torch.testing.assert_close(pool.device_ptrs, device_ptrs_before)

    def test_mismatched_source_is_rejected_without_touching_pool(self):
        src0, src1 = self._sources()
        pool = _make_explicit_single_row_pool([src0, src1])
        full_size = pool.available_size()
        buffers = pool.device_buffers
        buffers_before = list(buffers)
        idx = torch.tensor([4, 1, 5], dtype=torch.int64, device="cuda")
        wrong = torch.zeros((6, 4), dtype=torch.float32, device="cuda")
        plan = {0: {"kv": (wrong, idx)}}
        bindings = {0: {"kv": (pool, 0)}}

        with self.assertRaisesRegex(ValueError, "stale binding|not the plan source"):
            AsyncKVHostPool(plan, bindings=bindings)

        self.assertEqual(pool.available_size(), full_size)
        self.assertIs(pool.device_buffers, buffers)
        for after, before in zip(pool.device_buffers, buffers_before):
            self.assertIs(after, before)


@unittest.skipUnless(
    torch.cuda.is_available()
    and getattr(memory_pool_host, "transfer_kv_per_layer", None) is not None
    and getattr(memory_pool_host, "transfer_kv_per_layer_mla", None) is not None,
    "requires CUDA and the sgl_kernel kvcacheio ops",
)
class TestFusedKVBackupCuda(CustomTestCase):
    def _sources(self):
        src_k = torch.arange(24, dtype=torch.float32, device="cuda").reshape(6, 4)
        src_v = torch.arange(24, 48, dtype=torch.float32, device="cuda").reshape(6, 4)
        return src_k, src_v

    def _run_with_spies(self, mirror, layer=0):
        calls = []
        real_kv = memory_pool_host.transfer_kv_per_layer
        real_mla = memory_pool_host.transfer_kv_per_layer_mla

        def spy_kv(*args, **kwargs):
            calls.append("kv")
            return real_kv(*args, **kwargs)

        def spy_mla(*args, **kwargs):
            calls.append("mla")
            return real_mla(*args, **kwargs)

        with patch.object(
            memory_pool_host, "transfer_kv_per_layer", spy_kv
        ), patch.object(memory_pool_host, "transfer_kv_per_layer_mla", spy_mla):
            mirror.publish(layer)
            mirror.mark_layer_end(layer)
            mirror.finish()
        return calls

    def test_validation_returns_native_layer_storage(self):
        src_k, src_v = self._sources()
        pool = _make_explicit_single_row_pool([src_k, src_v])
        device_rows = torch.tensor([4], dtype=torch.int64, device="cuda")
        host_rows = torch.tensor([2], dtype=torch.int64, device="cuda")
        device_layer, host_layer = pool._validate_backup_rows_per_layer(
            host_rows, device_rows, 1
        )
        self.assertIs(device_layer, pool.device_buffers[1])
        self.assertIs(host_layer, pool.data_refs[1])

    def test_kv_decode_backup_uses_one_fused_launch(self):
        src_k, src_v = self._sources()
        pool = _make_explicit_single_row_pool([src_k, src_v])
        idx = torch.tensor([4], dtype=torch.int64, device="cuda")
        plan = {0: {"k": (src_k, idx), "v": (src_v, idx)}}
        bindings = {0: {"k": (pool, 0), "v": (pool, 1)}}
        mirror = AsyncKVHostPool(plan, bindings=bindings)
        self.addCleanup(mirror.close)
        self.assertIsNotNone(mirror._fused_kv_action_pair(0, ["k", "v"]))
        calls = self._run_with_spies(mirror)
        self.assertEqual(calls, ["kv"])
        with mirror.read(0) as outputs:
            torch.testing.assert_close(outputs["k"], src_k.index_select(0, idx).cpu())
            torch.testing.assert_close(outputs["v"], src_v.index_select(0, idx).cpu())

    def test_divergent_host_rows_fall_back_to_per_layer_launches(self):
        src_k, src_v = self._sources()
        pool_k = _make_explicit_single_row_pool([src_k])
        pool_v = _make_explicit_single_row_pool([src_v])
        reserved = pool_v.alloc(1)
        self.assertEqual(reserved.tolist(), [0])
        idx = torch.tensor([4], dtype=torch.int64, device="cuda")
        plan = {0: {"k": (src_k, idx), "v": (src_v, idx)}}
        bindings = {0: {"k": (pool_k, 0), "v": (pool_v, 0)}}
        mirror = AsyncKVHostPool(plan, bindings=bindings)
        self.addCleanup(mirror.close)
        actions = mirror._actions[0]
        self.assertIs(actions["k"].device_rows, actions["v"].device_rows)
        self.assertEqual(actions["k"].host_rows_cpu, (0,))
        self.assertEqual(actions["v"].host_rows_cpu, (1,))
        self.assertIsNone(mirror._fused_kv_action_pair(0, ["k", "v"]))
        calls = self._run_with_spies(mirror)
        self.assertEqual(calls, ["mla", "mla"])
        with mirror.read(0) as outputs:
            torch.testing.assert_close(outputs["k"], src_k.index_select(0, idx).cpu())
            torch.testing.assert_close(outputs["v"], src_v.index_select(0, idx).cpu())

    def test_separate_device_row_tensors_fall_back(self):
        src_k, src_v = self._sources()
        pool = _make_explicit_single_row_pool([src_k, src_v])
        idx_k = torch.tensor([4], dtype=torch.int64, device="cuda")
        idx_v = torch.tensor([4], dtype=torch.int64, device="cuda")
        plan = {0: {"k": (src_k, idx_k), "v": (src_v, idx_v)}}
        bindings = {0: {"k": (pool, 0), "v": (pool, 1)}}
        mirror = AsyncKVHostPool(plan, bindings=bindings)
        self.addCleanup(mirror.close)
        actions = mirror._actions[0]
        self.assertIsNot(actions["k"].device_rows, actions["v"].device_rows)
        self.assertIsNone(mirror._fused_kv_action_pair(0, ["k", "v"]))
        calls = self._run_with_spies(mirror)
        self.assertEqual(calls, ["mla", "mla"])
        with mirror.read(0) as outputs:
            torch.testing.assert_close(outputs["k"], src_k.index_select(0, idx_k).cpu())
            torch.testing.assert_close(outputs["v"], src_v.index_select(0, idx_v).cpu())

    def test_factory_single_row_pair_prebinds_fused_launch_across_begin_step(self):
        src_k, src_v = self._sources()
        calls = []
        real_kv = memory_pool_host.transfer_kv_per_layer
        real_mla = memory_pool_host.transfer_kv_per_layer_mla

        def spy_kv(*args, **kwargs):
            calls.append("kv")
            return real_kv(*args, **kwargs)

        def spy_mla(*args, **kwargs):
            calls.append("mla")
            return real_mla(*args, **kwargs)

        idx_a = torch.tensor([4], dtype=torch.int64, device="cuda")
        idx_b = torch.tensor([5], dtype=torch.int64, device="cuda")
        with patch.object(
            memory_pool_host, "transfer_kv_per_layer", spy_kv
        ), patch.object(memory_pool_host, "transfer_kv_per_layer_mla", spy_mla):
            mirror = AsyncKVHostPool({0: {"k": (src_k, idx_a), "v": (src_v, idx_a)}})
            try:
                self.assertIn(0, mirror._prebound_fused_kv)
                first_prebound = mirror._prebound_fused_kv[0]
                mirror.publish(0)
                mirror.mark_layer_end(0)
                mirror.finish()
                self.assertEqual(calls, ["kv"])
                with mirror.read(0) as outputs:
                    self.assertTrue(
                        torch.equal(outputs["k"], src_k.index_select(0, idx_a).cpu())
                    )
                    self.assertTrue(
                        torch.equal(outputs["v"], src_v.index_select(0, idx_a).cpu())
                    )

                mirror.begin_step({0: {"k": (src_k, idx_b), "v": (src_v, idx_b)}})
                self.assertIn(0, mirror._prebound_fused_kv)
                self.assertIsNot(mirror._prebound_fused_kv[0], first_prebound)
                mirror.publish(0)
                mirror.mark_layer_end(0)
                mirror.finish()
                self.assertEqual(calls, ["kv", "kv"])
                with mirror.read(0) as outputs:
                    self.assertTrue(
                        torch.equal(outputs["k"], src_k.index_select(0, idx_b).cpu())
                    )
                    self.assertTrue(
                        torch.equal(outputs["v"], src_v.index_select(0, idx_b).cpu())
                    )
            finally:
                mirror.close()
            self.assertEqual(mirror._prebound_fused_kv, {})


class TestLayerwiseSelections(CustomTestCase):
    def test_resolve_selections_owned_snapshot_and_duplicate_collapse(self):
        idx = torch.tensor([4, 1, 4, 5, 1], dtype=torch.int64)
        other = torch.tensor([4, 1, 4, 5, 1], dtype=torch.int64)
        src = torch.zeros(6, 2)
        entry_shape = (5, 2)
        plan = {
            0: {
                "k": (src, idx, entry_shape, torch.float32),
                "v": (src, idx, entry_shape, torch.float32),
            },
            1: {"kv": (src, idx, entry_shape, torch.float32)},
            2: {"kv": (src, other, entry_shape, torch.float32)},
        }
        selections = LayerwiseHostOwner._resolve_selections(plan)
        first = selections[(0, "k")]
        self.assertIs(first, selections[(0, "v")])
        self.assertIs(first, selections[(1, "kv")])
        self.assertIsNot(first, selections[(2, "kv")])
        self.assertEqual(first.rows, (4, 1, 4, 5, 1))
        self.assertEqual(first.unique_rows, (4, 1, 5))
        self.assertEqual(first.device_rows.dtype, torch.int64)
        self.assertEqual(first.device_rows.device, idx.device)
        self.assertTrue(first.device_rows.is_contiguous())
        self.assertEqual(first.device_rows.tolist(), [4, 1, 5])
        self.assertNotEqual(first.device_rows.data_ptr(), idx.data_ptr())
        self.assertNotEqual(
            first.device_rows.untyped_storage().data_ptr(),
            idx.untyped_storage().data_ptr(),
        )
        stored_rows = first.rows
        stored_device = first.device_rows.tolist()
        idx[0] = 0
        idx[1] = 2
        self.assertEqual(first.rows, stored_rows)
        self.assertEqual(first.device_rows.tolist(), stored_device)
        self.assertIsNot(first.device_rows, selections[(2, "kv")].device_rows)

    def test_single_row_derives_rows_from_owned_snapshot_after_mutation(self):
        class _MutatingIndex:
            def __init__(self):
                self.value = 4
                self.dtype = torch.int64
                self.device = torch.device("cpu")

            def numel(self):
                return 1

            def item(self):
                value = self.value
                # Simulate a caller mutating the index at the item() boundary.
                self.value = 2
                return value

            def detach(self):
                return self

            def clone(self):
                return torch.tensor([self.value], dtype=torch.int64)

        src = torch.zeros(6, 2)
        idx = _MutatingIndex()
        plan = {0: {"kv": (src, idx, (1, 2), torch.float32)}}
        selection = LayerwiseHostOwner._resolve_selections(plan)[(0, "kv")]
        self.assertEqual(selection.rows, (4,))
        self.assertEqual(selection.unique_rows, (4,))
        self.assertEqual(selection.device_rows.dtype, torch.int64)
        self.assertEqual(selection.device_rows.tolist(), [4])

        real = torch.tensor([5], dtype=torch.int64)
        selection = LayerwiseHostOwner._resolve_selections(
            {0: {"kv": (src, real, (1, 2), torch.float32)}}
        )[(0, "kv")]
        self.assertEqual(selection.rows, (5,))
        self.assertEqual(selection.device_rows.dtype, torch.int64)
        self.assertEqual(selection.device_rows.tolist(), [5])
        self.assertIsNot(selection.device_rows, real)
        self.assertNotEqual(selection.device_rows.data_ptr(), real.data_ptr())


class TestLayerwiseMultiTokenPool(CustomTestCase):
    def test_owner_allocates_full_pages_and_releases_via_native_pool(self):
        pool, _table, _lens = _make_pool(
            num_host_pages=2, page_size=4, item_bytes=16, num_req_slots=1
        )
        owner = LayerwiseHostOwner("cpu", req_pool_idx=3)
        state = owner._state_for(pool)
        # Private metadata table uses local row 0 and a token-capacity width.
        self.assertEqual(tuple(state.table.shape), (1, 8))
        self.assertEqual(tuple(state.lens.shape), (1,))
        self.assertEqual(state.req_pool_idx, 3)
        full_size = pool.available_size()

        physical_rows = owner._allocate_host_rows(state, [7, 9])
        self.assertEqual(physical_rows, [0, 1])
        self.assertEqual(state.host_for_row, {7: 0, 9: 1})
        self.assertEqual(int(state.lens[0]), 8)
        self.assertEqual(pool.available_size(), full_size - 8)
        self.assertEqual(state.table[0, :8].tolist(), list(range(8)))

        with self.assertRaisesRegex(RuntimeError, "host mem pool alloc failed"):
            owner._allocate_host_rows(state, [11])

        owner.close()
        self.assertEqual(pool.available_size(), full_size)
        self.assertEqual(int(state.lens[0]), 0)
        self.assertTrue(torch.all(state.table == -1))

    def test_factory_pool_destroyed_once_on_close_and_retryable(self):
        pool, _table, _lens = _make_pool(
            num_host_pages=2, page_size=4, item_bytes=16, num_req_slots=1
        )
        owner = LayerwiseHostOwner("cpu")
        state = owner._state_for(pool)
        full_size = pool.available_size()
        owner._allocate_host_rows(state, [0])
        key = ("kv", "factory_layout")
        owner._factory_groups[key] = [
            _FactoryGroup(key, pool, state, {0: 0}, 16),
        ]
        attempts = []
        original_destroy = pool.destroy

        def flaky_destroy():
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError("teardown failed")
            original_destroy()

        pool.destroy = flaky_destroy
        with self.assertRaisesRegex(RuntimeError, "teardown failed"):
            owner.close()
        # Slots were already returned, and the failed destroy stays retryable.
        self.assertEqual(len(attempts), 1)
        self.assertEqual(pool.available_size(), full_size)
        self.assertEqual(int(state.lens[0]), 0)
        self.assertIsNotNone(pool.kv_buffer)
        self.assertEqual(owner._pool_states[id(pool)], state)

        owner.close()
        self.assertEqual(len(attempts), 2)
        self.assertIsNone(pool.kv_buffer)
        self.assertEqual(owner._factory_groups, {})
        self.assertEqual(owner._pool_states, {})
        self.assertEqual(owner._sources, {})
        self.assertEqual(owner._active, {})
        # Closing again is a no-op and never destroys the pool a second time.
        owner.close()
        self.assertEqual(len(attempts), 2)

    def test_close_preserves_externally_bound_pool(self):
        pool, _table, _lens = _make_pool(
            num_host_pages=2, page_size=4, item_bytes=16, num_req_slots=1
        )
        owner = LayerwiseHostOwner("cpu", bindings={0: {"kv": (pool, 0)}})
        state = owner._state_for(pool)
        full_size = pool.available_size()
        owner._allocate_host_rows(state, [0])
        destroyed = []
        pool.destroy = lambda: destroyed.append(1)

        owner.close()
        self.assertEqual(destroyed, [])
        self.assertIsNotNone(pool.kv_buffer)
        self.assertEqual(pool.available_size(), full_size)
        self.assertEqual(int(state.lens[0]), 0)
        self.assertEqual(owner._pool_states, {})
        self.assertEqual(owner._factory_groups, {})
        self.assertEqual(owner._active, {})

    def test_owner_rejects_mismatched_page_sizes(self):
        pool, _, _ = _make_pool(num_host_pages=2, page_size=4, item_bytes=16)
        pool.page_size = 2
        owner = LayerwiseHostOwner("cpu")
        with self.assertRaisesRegex(ValueError, "slot_page_size"):
            owner._state_for(pool)


@unittest.skipUnless(
    torch.cuda.is_available()
    and getattr(memory_pool_host, "transfer_kv_per_layer_mla", None) is not None,
    "requires CUDA and the sgl_kernel kvcacheio op",
)
class TestLayerwiseHostOwnerCuda(CustomTestCase):
    def test_max_rows_rejects_first_step_before_allocating_pool(self):
        src = torch.arange(24, dtype=torch.float32, device="cuda").reshape(6, 4)
        idx = torch.tensor([4, 1, 5], dtype=torch.int64, device="cuda")
        plan = {0: {"kv": (src, idx, (3, 4), torch.float32)}}
        owner = LayerwiseHostOwner("cuda", max_rows=2)

        with self.assertRaisesRegex(RuntimeError, "row bound|max_rows|capacity"):
            owner.prepare(plan)

        self.assertTrue(all(not groups for groups in owner._factory_groups.values()))
        self.assertEqual(owner._pool_states, {})

    def test_max_rows_rejects_growth_beyond_bound(self):
        src = torch.arange(24, dtype=torch.float32, device="cuda").reshape(6, 4)
        idx = torch.tensor([4, 1], dtype=torch.int64, device="cuda")
        pool = _make_explicit_single_row_pool([src])
        full_size = pool.available_size()
        owner = LayerwiseHostOwner(
            "cuda",
            bindings={0: {"kv": (pool, 0)}},
            max_rows=3,
        )
        owner.prepare({0: {"kv": (src, idx, (2, 4), torch.float32)}})
        self.assertEqual(pool.available_size(), full_size - 2)

        with self.assertRaisesRegex(RuntimeError, "max_rows"):
            owner.prepare(
                {
                    0: {
                        "kv": (
                            src,
                            torch.tensor([5, 0], dtype=torch.int64, device="cuda"),
                            (2, 4),
                            torch.float32,
                        )
                    }
                }
            )
        owner.close()
        self.assertEqual(pool.available_size(), full_size)

    def test_duplicate_rows_keep_read_order_but_copy_unique_rows(self):
        src = torch.arange(24, dtype=torch.float32, device="cuda").reshape(6, 4)
        idx = torch.tensor([4, 1, 4, 5, 1], dtype=torch.int64, device="cuda")
        pool = AsyncKVHostPool({0: {"kv": (src, idx)}})
        self.addCleanup(pool.close)
        action = pool._actions[0]["kv"]
        self.assertEqual(action.device_rows.tolist(), [4, 1, 5])
        self.assertEqual(len(action.host_rows.tolist()), 3)
        self.assertEqual(len(set(action.host_rows.tolist())), 3)
        rows_cpu = action.host_rows_cpu
        self.assertEqual(len(rows_cpu), 5)
        self.assertEqual(rows_cpu[0], rows_cpu[2])
        self.assertEqual(rows_cpu[1], rows_cpu[4])
        self.assertEqual(len(set(rows_cpu)), 3)

        pool.publish(0)
        pool.mark_layer_end(0)
        slack = pool.finish()
        self.assertEqual(set(slack), {0})
        with pool.read(0) as outputs:
            torch.testing.assert_close(outputs["kv"], src.index_select(0, idx).cpu())

    def test_mutating_input_ids_after_construction_does_not_change_copy(self):
        src = torch.arange(24, dtype=torch.float32, device="cuda").reshape(6, 4)
        idx = torch.tensor([4, 1, 5], dtype=torch.int64, device="cuda")
        pool = AsyncKVHostPool({0: {"kv": (src, idx)}})
        self.addCleanup(pool.close)
        expected = src.index_select(0, idx).cpu()
        action = pool._actions[0]["kv"]
        self.assertEqual(action.device_rows.tolist(), [4, 1, 5])

        idx.copy_(torch.tensor([0, 2, 3], dtype=torch.int64, device="cuda"))
        pool.publish(0)
        pool.mark_layer_end(0)
        pool.finish()
        with pool.read(0) as outputs:
            torch.testing.assert_close(outputs["kv"], expected)


if __name__ == "__main__":
    unittest.main()
