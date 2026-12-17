"""Qwen4 QSA mirror pipeline: real CUDA eviction/reuse + native async restore.
The CUDA test is a component test (no integrated scheduler resume exists); CPU
negatives pin the gap: real retract closes the mirror and re-prefills, QSA
host-pool retraction is refused, and the plan omits the pending key/RoPE ring."""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.managers.scheduler_components import request_retirer
from sglang.srt.mem_cache import memory_pool_host
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.async_kv_mirror import AsyncKVHostPool
from sglang.srt.mem_cache.kv_mirror_plan import qwen4_plan
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.scheduler_test_utils import FakeReq, release_only_retirer
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cuda_ci(est_time=30, stage="extra-a", runner_config="1-gpu-small")


def _qsa_pool(device="cpu"):
    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

    return QSATokenToKVPool(
        size=8,
        dtype=torch.bfloat16,
        page_size=4,
        head_num=1,
        head_dim=8,
        full_attention_layer_ids=[3],
        device=device,
        mamba_pool=None,
        qsa_index_kv_heads=1,
        qsa_index_head_dim=8,
        qsa_compress_ratio=4,
        qsa_token_topk=8,
        num_request_slots=2,
    )


def _bits(tensor):
    return tensor.detach().cpu().contiguous().view(torch.uint8)


def _bf16(shape, value):
    return torch.full(shape, value, dtype=torch.bfloat16)


def _native_host_pool(sources, pages):
    row_bytes = sources[0][0].numel() * sources[0].element_size()
    pool = DeepSeekV4PagedHostPool.__new__(DeepSeekV4PagedHostPool)
    pool.pool_name, pool.layout = "qwen4_mirror_pipeline", "layer_first"
    pool.slot_page_size = pool.page_size = 1
    pool.num_host_pages = pool.size = pages
    pool.layer_num, pool.item_bytes, pool.dtype, pool.device = (
        len(sources),
        row_bytes,
        torch.uint8,
        "cpu",
    )
    pool.pin_memory = sources[0].is_cuda
    pool.kv_buffer = [
        (
            torch.zeros((pages, row_bytes), dtype=torch.uint8).pin_memory()
            if pool.pin_memory
            else torch.zeros((pages, row_bytes), dtype=torch.uint8)
        )
        for _ in sources
    ]
    pool.data_refs = list(pool.kv_buffer)
    pool.device_buffers = [
        src.detach().view(-1).view(torch.uint8).view(src.shape[0], row_bytes)
        for src in sources
    ]
    pool.lock = threading.RLock()
    pool.clear()
    return pool


class TestSchedulerRetractAndQsaAuxGapCpu(CustomTestCase):
    def test_retract_closes_mirror_and_qsa_aux_state_is_not_restorable(self):
        events = []

        class Mirror:
            def __init__(self):
                self.closes = 0

            def close(self):
                self.closes += 1
                events.append("close")

        # Supported control: actual retract closes the binding before KV free;
        # resumability is only re-prefill (recompute), not a mirror restore.
        req_pool = ReqToTokenPool(
            size=4, max_context_len=8, device="cpu", enable_memory_saver=False
        )
        idx = int(req_pool.alloc_rows(1)[0])
        mirror = Mirror()
        req_pool.kv_host_mirror_bindings = {
            idx: SimpleNamespace(
                mirror=mirror,
                req_pool_idx=idx,
                generation=int(req_pool.req_generation[idx]),
                request_id="rid",
            )
        }
        req = FakeReq(
            rid="rid",
            finished_reason=FINISH_LENGTH(length=0),
            cache_request_handle=object(),
            resumable_by_reprefill=True,
            kv=SimpleNamespace(
                holds_kv=True,
                holds_mamba=False,
                retraction_backup=None,
                req_pool_idx=idx,
            ),
        )
        retirer = release_only_retirer(SimpleNamespace(req_to_token_pool=req_pool))
        with patch.object(request_retirer, "get_disagg") as get_disagg, patch.object(
            request_retirer,
            "release_kv_cache",
            side_effect=lambda *args, **kwargs: events.append("free"),
        ):
            get_disagg.return_value = SimpleNamespace(disaggregation_mode="null")
            self.assertTrue(retirer.retract(req, offload_kv=False))
        self.assertEqual((events, mirror.closes), (["close", "free"], 1))
        self.assertNotIn(idx, vars(req_pool)["kv_host_mirror_bindings"])
        retirer._release_mirror(req)
        self.assertEqual(mirror.closes, 1)

        # Missing feature (negative, no fake scheduler pass): QSA host-pool
        # retraction backup is unsupported and the mirror plan omits the
        # pending key/RoPE ring, so full auxiliary state cannot be restored.
        from sglang.srt.mem_cache.common import retraction_needs_rebootstrap
        from sglang.srt.mem_cache.hicache_storage import PoolName
        from sglang.srt.mem_cache.qsa_kv_pool import QSA_ROPE_STATE_LAYER_ID
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        pool = _qsa_pool("cpu")
        slots = torch.tensor([4, 5, 6, 7, 8], dtype=torch.long)
        plan = qwen4_plan(pool, slots, torch.tensor([0, 1, 2, 3, 4], dtype=torch.long))[
            3
        ]
        self.assertEqual(set(plan), {"k", "v", "index"})
        sources = {plan[c][0] for c in plan}
        self.assertEqual(
            sources,
            {
                pool.full_kv_pool.k_buffer[0],
                pool.full_kv_pool.v_buffer[0],
                pool.qsa_compressed_k_buffer_pool[0],
            },
        )
        pending = set(pool.qsa_key_state_buffer_pool) | {pool.qsa_rope_position_buffer}
        self.assertTrue(sources.isdisjoint(pending))
        self.assertTrue(torch.equal(plan["k"][1], slots))
        # Incomplete tail position 4 is in K/V but has no compressed index row.
        self.assertTrue(torch.equal(plan["index"][1], torch.tensor([1])))
        self.assertEqual(len(pool.get_qsa_pending_state_buf_infos()[1]), 2)
        self.assertEqual(
            pool.get_qsa_pending_state_layer_ids(), [3, QSA_ROPE_STATE_LAYER_ID]
        )
        self.assertEqual(pool.get_qsa_compressed_state_layer_ids(), [3])
        cache = object.__new__(UnifiedRadixCache)
        cache.cache_controller = object()
        cache.host_pool_group = SimpleNamespace(entry_map={PoolName.KV: object()})
        cache.is_mamba_enabled = cache.request_mamba_only = False
        cache.token_to_kv_pool_allocator = SimpleNamespace(get_kvcache=lambda: pool)
        self.assertFalse(UnifiedRadixCache.supports_retraction_backup(cache))
        allocator = PagedTokenToKVPoolAllocator(
            size=8,
            page_size=4,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=pool,
            need_sort=False,
        )
        self.assertFalse(retraction_needs_rebootstrap(allocator))


class TestNativeHostPoolExhaustionCpu(CustomTestCase):
    def test_full_host_pool_rejects_allocation_and_release_reuses_rows(self):
        pool = _native_host_pool([torch.zeros((3, 16), dtype=torch.uint8)], 2)
        table = torch.full((1, 4), -1, dtype=torch.int64)
        lens = torch.zeros(1, dtype=torch.int64)
        full = pool.available_size()
        self.assertEqual(
            pool.alloc_paged_token_slots(table, lens, 0, 0, 1).tolist(), [0]
        )
        self.assertEqual(
            pool.alloc_paged_token_slots(table, lens, 0, 1, 1).tolist(), [1]
        )
        self.assertEqual(pool.available_size(), 0)
        with self.assertRaisesRegex(RuntimeError, "host mem pool alloc failed"):
            pool.alloc_paged_token_slots(table, lens, 0, 2, 1)
        self.assertEqual((int(lens[0]), table[0, :2].tolist()), (2, [0, 1]))
        pool.release_paged_token_slots(table, lens, 0)
        self.assertEqual(
            (pool.available_size(), int(lens[0]), bool((table[0] == -1).all())),
            (full, 0, True),
        )
        self.assertEqual(
            pool.alloc_paged_token_slots(table, lens, 0, 0, 1).tolist(), [0]
        )


_CUDA_KERNEL = (
    torch.cuda.is_available()
    and getattr(memory_pool_host, "transfer_kv_per_layer_mla", None) is not None
)


@unittest.skipUnless(_CUDA_KERNEL, "requires CUDA and the sgl_kernel kvcacheio op")
class TestQwen4MirrorPipelineCuda(CustomTestCase):
    def test_gpu_slot_eviction_reuse_and_native_async_restore(self):
        qsa, layer = _qsa_pool("cuda"), 3
        k_buf, v_buf = qsa.full_kv_pool.k_buffer[0], qsa.full_kv_pool.v_buffer[0]
        idx_buf = qsa.qsa_compressed_k_buffer_pool[0]
        host_rows = 5
        native = _native_host_pool([k_buf, v_buf, idx_buf], host_rows)
        bindings = {
            (layer, "k"): (native, 0),
            (layer, "v"): (native, 1),
            (layer, "index"): (native, 2),
        }
        allocator = PagedTokenToKVPoolAllocator(
            size=8,
            page_size=4,
            dtype=torch.bfloat16,
            device="cuda",
            kvcache=qsa,
            need_sort=False,
        )
        cl = dict(dtype=torch.long, device="cuda")
        a_page = allocator.alloc(4)
        self.assertEqual(a_page.tolist(), [4, 5, 6, 7])
        k_buf[a_page], v_buf[a_page], idx_buf[1] = 1.0, 0.5, 0.25
        mirror = AsyncKVHostPool(
            qwen4_plan(qsa, a_page[:3].contiguous(), torch.tensor([0, 1, 2], **cl)),
            bindings=bindings,
        )
        self.addCleanup(mirror.close)
        mirror.publish(layer)
        mirror.mark_layer_end(layer)
        mirror.finish()
        plan = qwen4_plan(qsa, a_page, torch.arange(4, **cl))
        self.assertEqual(plan[layer]["index"][1].tolist(), [1])
        mirror.begin_step(plan)
        # Two-stage publication: compressed K first, K/V later.
        mirror.publish_compressed_k(layer)
        mirror._copy_stream.synchronize()
        self.assertFalse(mirror.layer_ready(layer))
        self.assertTrue(torch.all(mirror._collect_outputs(layer)["index"] == 0.25))
        mirror.publish(layer)
        mirror._copy_stream.synchronize()
        self.assertTrue(mirror.layer_ready(layer))
        mirror.mark_layer_end(layer)
        mirror.finish()
        with mirror.read(layer) as out:
            self.assertEqual(set(out), {"k", "v", "index"})
            self.assertTrue(
                torch.all(out["k"] == 1.0)
                and torch.all(out["v"] == 0.5)
                and torch.all(out["index"] == 0.25)
            )
            saved = {c: _bits(t).clone() for c, t in out.items()}
        page2 = allocator.alloc(4)
        self.assertEqual(page2.tolist(), [8, 9, 10, 11])
        k_buf[page2], v_buf[page2], idx_buf[2] = -2.0, -0.5, -0.75
        allocator.free(a_page)
        self.assertEqual(allocator.available_size(), 4)
        b_page = allocator.alloc(4)
        self.assertTrue(torch.equal(b_page, a_page))
        self.assertEqual(allocator.available_size(), 0)
        k_buf[b_page], v_buf[b_page], idx_buf[1] = 3.0, 1.5, 0.125
        # Restore request while the GPU pool is full must fail.
        self.assertIsNone(allocator.alloc(4))
        # Host pool is full at the exact 5 mapped rows: a new mirror fails.
        with self.assertRaisesRegex(RuntimeError, "native host row capacity exceeded"):
            AsyncKVHostPool(
                {layer: {"k": (k_buf, torch.tensor([0], **cl))}},
                bindings={(layer, "k"): (native, 0)},
            )
        self.assertEqual(native.available_size(), 0)
        allocator.free(page2)
        new_page = allocator.alloc(4)
        self.assertTrue(torch.equal(new_page, page2))
        self.assertFalse(set(new_page.tolist()) & set(a_page.tolist()))
        # Prior in-flight writer touches the destination on the current stream;
        # restore waits on its event, then fences the consumer with an event.
        k_buf[new_page], v_buf[new_page], idx_buf[2] = -9.0, -8.0, -7.0
        prior = torch.cuda.Event()
        prior.record(torch.cuda.current_stream())
        restore_stream = torch.cuda.Stream()
        restore_stream.wait_event(prior)
        with torch.cuda.stream(restore_stream):
            for comp, dst in (
                ("k", new_page),
                ("v", new_page),
                ("index", new_page[:1] // 4),
            ):
                action = mirror._actions[layer][comp]
                self.assertEqual(
                    (action.host_rows.dtype, action.host_rows.is_contiguous()),
                    (torch.long, True),
                )
                native.load_to_device_per_layer(
                    None,
                    action.host_rows,
                    dst.contiguous(),
                    action.host_layer,
                    "kernel",
                )
            done = torch.cuda.Event()
            done.record(restore_stream)
        torch.cuda.current_stream().wait_event(done)
        restored = {
            "k": k_buf[new_page].cpu(),
            "v": v_buf[new_page].cpu(),
            "index": idx_buf[2].unsqueeze(0).cpu(),
        }
        for comp, expected in saved.items():
            self.assertTrue(torch.equal(_bits(restored[comp]), expected), comp)
        # B's reused page and compressed row stay unchanged; A's old page now
        # holds B, so restored bytes came only from host (no recompute).
        self.assertTrue(torch.equal(k_buf[b_page].cpu(), _bf16((4, 1, 8), 3.0)))
        self.assertTrue(torch.equal(v_buf[b_page].cpu(), _bf16((4, 1, 8), 1.5)))
        self.assertTrue(torch.equal(idx_buf[1].cpu(), _bf16((1, 8), 0.125)))
        self.assertFalse(torch.equal(_bits(restored["k"]), _bits(k_buf[b_page].cpu())))
        mirror.close()
        self.assertEqual(native.available_size(), host_rows)
        mirror.close()
        self.assertEqual(native.available_size(), host_rows)
        allocator.free(b_page)
        allocator.free(new_page)
        self.assertEqual(allocator.available_size(), 8)


if __name__ == "__main__":
    unittest.main()
