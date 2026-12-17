"""Relocating a QSA CPU backup must preserve both QSA address spaces."""

import unittest
from types import SimpleNamespace

import torch
from sglang.srt.mem_cache.memory_pool import MambaPool, MHATokenToKVPool
from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def make_pool(dtype):
    # Use real CPU-copy methods without initializing model weights or kernels.
    pool = object.__new__(QSATokenToKVPool)
    pool.page_size = 8
    pool.qsa_compress_ratio = 4
    pool.qsa_num_request_slots = 4
    pool._mamba_translate = lambda ids: ids
    full = pool.full_kv_pool = object.__new__(MHATokenToKVPool)
    full.layer_num = 2
    full.cpu_offloading_chunk_size = 5
    full.use_hnd = False
    full.kv_cache_layout = "nhd"
    full.k_buffer = [torch.randn(48, 1, 4) for _ in range(2)]
    full.v_buffer = [torch.randn(48, 1, 4) for _ in range(2)]
    pool.qsa_compressed_k_buffer_pool = [
        torch.randn(12, 1, 4).to(dtype) for _ in range(2)
    ]
    pool.qsa_key_state_buffer_pool = [
        torch.randn(16, 1, 4, dtype=torch.bfloat16) for _ in range(2)
    ]
    pool.qsa_rope_position_buffer = torch.arange(48).view(16, 3)
    mamba = pool.mamba_pool = object.__new__(MambaPool)
    mamba._slot_siblings = []
    mamba.mamba_cache = SimpleNamespace(
        conv=[torch.randn(2, 4, 2)], temporal=torch.randn(2, 4, 3)
    )
    return pool


class TestQsaCpuCopy(CustomTestCase):
    def test_move_noncontiguous_pages_and_request_ring(self):
        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            for length in (1, 4, 11, 16):
                with self.subTest(dtype=dtype, length=length):
                    pool = make_pool(dtype)
                    old = torch.cat((torch.arange(24, 32), torch.arange(8, 16)))[
                        :length
                    ]
                    new = torch.cat((torch.arange(16, 24), torch.arange(40, 48)))[
                        :length
                    ]
                    groups, tail = divmod(length, 4)
                    full = pool.full_kv_pool
                    mamba = pool.mamba_pool.mamba_cache
                    moves = [(b, old, new) for b in full.k_buffer + full.v_buffer]
                    moves += [
                        (
                            b.view(torch.uint8),
                            [6, 7, 2, 3][:groups],
                            [4, 5, 10, 11][:groups],
                        )
                        for b in pool.qsa_compressed_k_buffer_pool
                    ]
                    moves += [
                        (b, slice(4, 4 + tail), slice(8, 8 + tail))
                        for b in pool.qsa_key_state_buffer_pool
                        + [pool.qsa_rope_position_buffer]
                    ]
                    moves += [
                        (b.transpose(0, 1), 1, 2) for b in (*mamba.conv, mamba.temporal)
                    ]
                    saved = pool.get_cpu_copy(old, torch.tensor(1), 1)
                    expected = []
                    for buf, src, dst in moves:
                        result = buf.clone()
                        result[dst] = buf[src]
                        result[src] = 0
                        expected.append(result)
                        buf[src] = 0
                        buf[dst] = 0
                    pool.load_cpu_copy(saved, new, torch.tensor(2), 2)
                    for (buf, _, _), result in zip(moves, expected, strict=True):
                        self.assertTrue(torch.equal(buf, result))

    def test_invalid_destination_rejected(self):
        pool = make_pool(torch.bfloat16)
        indices = torch.arange(8, 15)
        backup = pool.get_cpu_copy(indices, torch.tensor(1), 1)
        for slot in (None, 0, 4):
            with self.assertRaisesRegex(ValueError, "live request"):
                pool.load_cpu_copy(backup, indices, torch.tensor(2), slot)
        with self.assertRaisesRegex(ValueError, "committed length"):
            pool.load_cpu_copy(backup, indices[:-1], torch.tensor(2), 2)
        with self.assertRaisesRegex(ValueError, "Mamba state"):
            pool.load_cpu_copy(backup, indices, None, 2)


class TestQsaColocatedRecovery(CustomTestCase):
    def setUp(self):
        from array import array
        from unittest.mock import MagicMock

        from sglang.srt.disaggregation.mode import DisaggregationMode
        from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.managers.scheduler_components.request_list import (
            KeyedReqList,
            ListKind,
        )
        from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
        from sglang.srt.sampling.sampling_params import SamplingParams
        from sglang.srt.server_args import (
            ServerArgs,
            set_global_server_args_for_scheduler,
        )

        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        pool = self.pool = make_pool(torch.bfloat16)
        allocator = PagedTokenToKVPoolAllocator(
            40, 8, torch.bfloat16, "cpu", pool, False
        )
        scheduler = self.s = Scheduler.__new__(Scheduler)
        scheduler.token_to_kv_pool_allocator = allocator
        scheduler.spec_algorithm = SimpleNamespace(is_none=lambda: True)
        scheduler.device = "cpu"
        scheduler.req_to_token_pool = SimpleNamespace(
            device="cpu",
            req_to_token=torch.zeros((4, 32), dtype=torch.int64),
            holds_state_slots=False,
        )
        scheduler.req_to_token_pool.req_to_token[1, :11] = torch.arange(8, 19)
        scheduler.enable_overlap = scheduler.enable_hisparse = scheduler.enable_lora = (
            False
        )
        scheduler.disaggregation_mode = DisaggregationMode.NULL
        scheduler.chunked_reqs = []
        scheduler.dllm_config = None
        scheduler.ngram_embedding_manager = SimpleNamespace(
            enabled=False, engram_hasher=None
        )
        scheduler.model_config = SimpleNamespace(
            is_encoder_decoder=False, vocab_size=32
        )
        scheduler.future_map = MagicMock()
        scheduler.max_running_requests = 3
        scheduler.new_token_ratio_tracker = SimpleNamespace(current=0.1)
        scheduler.page_size = 8
        scheduler.max_prefill_tokens = 2048
        scheduler.tree_cache = MagicMock()
        scheduler.tree_cache.supports_swa.return_value = False
        scheduler.tree_cache.supports_mamba.return_value = False
        scheduler.tree_cache.full_evictable_size.return_value = 0
        scheduler.tree_cache.evictable_size.return_value = 0
        scheduler.tree_cache.window_checkpoint_interval.return_value = 0
        scheduler.tree_cache.window_reprefill_tail_tokens.return_value = 0
        scheduler.get_num_allocatable_reqs = MagicMock(return_value=1)
        scheduler.waiting_queue = KeyedReqList(ListKind.WAITING)
        scheduler.running_reqs = KeyedReqList(ListKind.DECODING)
        self.req = Req(
            "test", "", array("q", range(9)), SamplingParams(top_k=1, max_new_tokens=15)
        )
        self.req.output_ids.extend([11, 12, 13])
        self.req.kv.req_pool_idx = 1
        self.req.kv.set_row_len(11)
        self.req.kv.mamba_pool_idx = torch.tensor([1])
        self.batch = ScheduleBatch(
            reqs=[self.req],
            req_to_token_pool=scheduler.req_to_token_pool,
            token_to_kv_pool_allocator=allocator,
        )
        self.running = ScheduleBatch(reqs=[])

    def park(self):
        from array import array
        from unittest.mock import MagicMock, patch

        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.sampling.sampling_params import SamplingParams

        survivor = Req("keep", "", array("q", [1]), SamplingParams(max_new_tokens=15))
        survivor.output_ids.extend([1, 2, 3, 4])
        self.batch.reqs.append(survivor)
        self.batch.check_decode_mem = MagicMock(return_value=True)
        self.batch.filter_batch = MagicMock()

        def release(req, **kwargs):
            self.assertIs(req, self.req)
            self.assertIsNotNone(req.kv.retraction_backup)
            req.kv.req_pool_idx = None
            req.kv.mark_kv_released()
            return True

        with patch("sglang.srt.managers.schedule_batch.evict_from_tree_cache"):
            parked, _, aborted = self.batch.retract_decode(
                SimpleNamespace(retract=release), backup_qsa=True
            )
        self.assertEqual(parked, [self.req])
        self.assertFalse(aborted)
        self.assertEqual(self.req.retraction_count, 1)
        self.s.invariant_checker = MagicMock()
        self.s._set_or_validate_priority = MagicMock(return_value=True)
        self.s._abort_on_queued_limit = MagicMock(return_value=False)
        self.s._prefetch_kvcache = MagicMock()
        self.s.processed_tokens_counter = 0
        self.s._add_request_to_queue(self.req, is_retracted=True)
        self.s._prefetch_kvcache.assert_not_called()
        self.assertTrue(self.s.qsa_restore_pending)

    def test_wait_for_capacity_or_release_snapshot_when_idle(self):
        from sglang.srt.managers.scheduler_components.qsa_recovery import try_resume

        self.park()
        self.s.get_num_allocatable_reqs.return_value = 0
        blocked, restored = try_resume(self.s, self.batch)
        self.assertIs(blocked, self.batch)
        self.assertFalse(restored)
        self.assertIsNotNone(self.req.kv.retraction_backup)
        _, restored = try_resume(self.s, self.running)
        self.assertFalse(restored)
        self.assertFalse(self.s.qsa_restore_pending)
        self.assertIsNone(self.req.kv.retraction_backup)

    def test_relocate_then_seed_pending_token_without_prefill(self):
        from unittest.mock import MagicMock, patch

        from sglang.srt.managers.scheduler_components.qsa_recovery import (
            restore_candidate,
            supports_qsa_recovery,
        )

        self.assertTrue(supports_qsa_recovery(self.s))
        expected = self.pool.qsa_rope_position_buffer[4:7].clone()
        self.park()
        self.pool.qsa_rope_position_buffer.fill_(-1)
        with patch.object(
            self.s.token_to_kv_pool_allocator, "available_size", return_value=8
        ):
            self.assertIsNone(restore_candidate(self.s, self.running))
        self.assertIs(restore_candidate(self.s, self.running), self.req)

        def allocate(batch):
            self.assertEqual(batch.extend_lens, [11])
            self.req.kv.req_pool_idx = 2
            self.req.kv.mamba_pool_idx = torch.tensor([2])
            self.req.kv.mamba_needs_clear = True
            self.s.req_to_token_pool.req_to_token[2, :11] = torch.arange(24, 35)

        from array import array

        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.managers.scheduler_components.request_list import move
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.sampling.sampling_params import SamplingParams

        s = self.s
        s.scheduler_stage_metrics = None
        s.require_mlp_sync = False
        s.prefill_decode_interval = 0
        s.process_pending_chunked_abort = MagicMock()
        s._process_hicache_events = MagicMock()
        s.get_new_batch_prefill = MagicMock(
            side_effect=AssertionError("unexpected prefill")
        )
        s.update_running_batch = lambda b: b
        s.dp_attn_adapter = SimpleNamespace(
            maybe_prepare_mlp_sync_batch=lambda b, **kwargs: b,
            maybe_convert_decode_to_extend=lambda b: b,
        )
        s.ngram_embedding_manager.prepare_for_forward = lambda b, **kwargs: b
        survivor = Req(
            "survivor",
            "",
            array("q", range(5)),
            SamplingParams(top_k=1, max_new_tokens=15),
        )
        survivor.output_ids.append(9)
        survivor.kv.req_pool_idx = 3
        move([survivor], s.running_reqs)
        with (
            patch(
                "sglang.srt.managers.scheduler_components.qsa_recovery.alloc_for_extend",
                side_effect=allocate,
            ),
        ):
            live = s._build_ready_decode_batch([survivor])
            live.multimodal_inputs = [None]
            live.forward_mode = ForwardMode.DECODE
            ready = s.get_next_batch_to_run(live, None).batch_to_run
        self.assertEqual(ready.multimodal_inputs, [None, None])
        self.assertEqual(list(s.running_reqs), [survivor, self.req])
        self.assertFalse(s.waiting_queue)
        self.assertFalse(s.qsa_restore_pending)
        s.get_new_batch_prefill.assert_not_called()
        self.assertEqual(ready.sampling_info.top_ks.tolist(), [1, 1])
        self.assertTrue(ready.forward_mode.is_decode())
        self.assertEqual(ready.seq_lens.tolist(), [5, 11])
        self.assertEqual(ready.req_pool_indices.tolist(), [3, 2])
        self.assertEqual(
            self.s.future_map.stash.call_args.args[1].bonus_tokens.tolist(), [13]
        )
        self.assertEqual(self.req.kv.kv_committed_len, 11)
        self.assertFalse(self.req.kv.mamba_needs_clear)
        self.assertIsNone(self.req.kv.retraction_backup)
        self.assertTrue(torch.equal(self.pool.qsa_rope_position_buffer[8:11], expected))
        self.s.tree_cache.match_prefix.assert_not_called()

    def test_stale_and_inflight_rows(self):
        from sglang.srt.managers.scheduler_components.qsa_recovery import (
            invalidate_backups,
            snapshot_qsa,
            supports_qsa_recovery,
        )

        self.pool.full_kv_pool.kv_cache_layout = "hnd"
        self.assertFalse(supports_qsa_recovery(self.s))
        self.pool.full_kv_pool.kv_cache_layout = "nhd"
        self.s.enable_overlap = True
        self.assertFalse(supports_qsa_recovery(self.s))
        self.req.inflight_steps = 1
        snapshot_qsa(self.batch, self.req)
        self.assertIsNone(self.req.kv.retraction_backup)
        self.req.inflight_steps = 0
        self.park()
        invalidate_backups(self.s)
        self.assertIsNone(self.req.kv.retraction_backup)
        self.assertFalse(self.s.qsa_restore_pending)


if __name__ == "__main__":
    unittest.main()
