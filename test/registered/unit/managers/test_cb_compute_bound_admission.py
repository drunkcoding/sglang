"""CPU regressions for lookahead accounting and feasible-pack admission."""

from __future__ import annotations

import unittest
from array import array
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.arg_groups.fields.schedule import Schedule
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.validation_hook import validate_cb_compute_bound_admission
from sglang.srt.managers.cb_compute_bound_admission import (
    MAX_DEFERRED_PASSES,
    PrefillPack,
)
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.managers.schedule_policy import PrefillAdder
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from sglang.srt.mem_cache.base_prefix_cache import MatchResult
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestCbComputeBoundAdmissionConfig(CustomTestCase):
    def test_schedule_defaults(self):
        schedule = Schedule()
        self.assertIsNone(schedule.cb_decode_horizon_tokens)
        self.assertEqual(schedule.min_prefill_compute_tokens, 2048)

    def test_default_target_respects_chunk_size_and_explicit_off(self):
        for chunk, target in ((512, 512), (4096, 2048), (-1, 2048)):
            args = ServerArgs(model_path="dummy", chunked_prefill_size=chunk)
            args.resolve_once()
            self.assertEqual(resolving_view(args).min_prefill_compute_tokens, target)
        args = ServerArgs(model_path="dummy", min_prefill_compute_tokens=0)
        args.resolve_once()
        self.assertEqual(resolving_view(args).min_prefill_compute_tokens, 0)

    def test_validate_rejects_non_positive(self):
        bad_horizon = MagicMock(
            cb_decode_horizon_tokens=0, min_prefill_compute_tokens=None
        )
        with patch(
            "sglang.srt.arg_groups.validation_hook.resolving_view",
            return_value=bad_horizon,
        ):
            with self.assertRaisesRegex(ValueError, "cb-decode-horizon-tokens"):
                validate_cb_compute_bound_admission(object())

        bad_x = MagicMock(cb_decode_horizon_tokens=512, min_prefill_compute_tokens=-1)
        with patch(
            "sglang.srt.arg_groups.validation_hook.resolving_view",
            return_value=bad_x,
        ):
            with self.assertRaisesRegex(ValueError, "min-prefill-compute-tokens"):
                validate_cb_compute_bound_admission(object())

    def test_validate_accepts_positive_pair(self):
        good = SimpleNamespace(
            cb_decode_horizon_tokens=512,
            min_prefill_compute_tokens=512,
            chunked_prefill_size=512,
            max_prefill_tokens=8192,
        )
        with patch(
            "sglang.srt.arg_groups.validation_hook.resolving_view",
            return_value=good,
        ):
            validate_cb_compute_bound_admission(object())

    def test_unreachable_target(self):
        with self.assertRaisesRegex(ValueError, "exceeds"):
            ServerArgs(
                model_path="dummy",
                chunked_prefill_size=512,
                min_prefill_compute_tokens=1024,
            ).resolve_once()


class TestCbComputeBoundAdmissionPrefillAdder(CustomTestCase):
    def setUp(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

    def _override_cb(self, *, horizon=512, min_x=512):

        override = get_context().override_server_args(
            cb_decode_horizon_tokens=horizon,
            min_prefill_compute_tokens=min_x,
        )
        override.install()
        self.addCleanup(override.restore)

    def _allocator(self, available: int):
        from sglang.srt.mem_cache.prefill_budget import PrefillBudget

        allocator = MagicMock()
        allocator.pools_share_memory = False
        allocator.has_window_pool = False
        allocator.available_size.return_value = available
        allocator.request_slot_reserve.return_value = 0
        allocator.page_size = 1
        allocator.create_prefill_budget.side_effect = lambda tree_cache, **kwargs: (
            PrefillBudget(allocator, tree_cache, **kwargs)
        )
        return allocator

    def _tree_cache(self):
        tree = MagicMock()
        tree.full_evictable_size.return_value = 0
        tree.evictable_size.return_value = 0
        tree.disable = False
        tree.supports_mamba.return_value = False
        tree.buffer_pipeline = None
        tree.window_checkpoint_interval.return_value = 0
        tree.logical_page_size = 1
        tree.window_reprefill_tail_tokens.return_value = 0
        tree.match_prefix.return_value = MatchResult(0, None, None, None)
        return tree

    def _running_batch(self, n):
        return ScheduleBatch(reqs=[self._req(1, str(i), 4096) for i in range(n)])

    def _req(self, size, rid="wait", max_new=128):
        return Req(
            rid, "", array("q", range(size)), SamplingParams(max_new_tokens=max_new)
        )

    def _adder(
        self,
        *,
        available: int,
        running_bs: int,
        rem_chunk: int = 2048,
        page=1,
        ratio=1.0,
        running=None,
    ):

        tree = self._tree_cache()
        allocator = self._allocator(available)
        tree.logical_page_size = allocator.page_size = page
        return PrefillAdder(
            page_size=page,
            tree_cache=tree,
            token_to_kv_pool_allocator=allocator,
            running_batch=self._running_batch(running_bs)
            if running is None
            else running,
            new_token_ratio=ratio,
            rem_input_tokens=100_000,
            rem_chunk_tokens=rem_chunk,
            num_mixed_decode_tokens=0,
        )

    def test_horizon_ignores_ratio_clip_and_rounds_each_running_row(self):
        self._override_cb()
        with patch("sglang.srt.managers.schedule_policy.CLIP_MAX_NEW_TOKENS", 64):
            adder = self._adder(available=4096, running_bs=2, page=16, ratio=0.01)
            self.assertEqual(adder.memory_budget.total_offset, 1024)
            req = self._req(32, max_new=4096)
            req.init_next_round_input(adder.tree_cache)
            self.assertEqual(adder._prefill_charge(req)[0], 32 + 16 + 512)
            req.output_ids.extend([1] * (4096 - 17))
            self.assertEqual(adder._get_running_request_total_token_offset(req), 32)
            req.output_ids.extend([1] * 17)
            self.assertEqual(adder._get_running_request_total_token_offset(req), 0)

    def test_rolling_admission_survives_512_decode_capacity_checks(self):
        from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator

        self._override_cb()
        page = 16
        free = 2544
        running = self._running_batch(2)
        for req in running.reqs:
            req.kv.kv_committed_len = page
        for index, steps in enumerate((128, 512)):
            adder = self._adder(
                available=free, running_bs=0, running=running, page=page, ratio=0.01
            )
            req = self._req(32, f"accepted{index}", max_new=4096)
            req.init_next_round_input(adder.tree_cache)
            adder.add_one_req(req, False, None)
            self.assertEqual(adder.can_run_list, [req])
            if index:
                # The second candidate fits today's prefill but consumes the
                # pages needed by the already admitted cohort before step 512.
                extra = self._req(64, "unsafe", max_new=4096)
                extra.init_next_round_input(adder.tree_cache)
                adder.add_one_req(extra, False, None)
                self.assertEqual(adder.can_run_list, [req])
            free -= req.extend_len
            req.kv.kv_committed_len = req.extend_len
            req.output_ids.append(1)
            allocator = adder.token_to_kv_pool_allocator
            allocator.check_decode_capacity.side_effect = partial(
                BaseTokenToKVPoolAllocator.check_decode_capacity, allocator
            )
            running = ScheduleBatch(
                reqs=[*running.reqs, req],
                token_to_kv_pool_allocator=allocator,
                tree_cache=adder.tree_cache,
                spec_algorithm=Mock(is_none=lambda: True),
            )
            for step in range(steps):
                allocator.available_size.return_value = free
                self.assertTrue(running.check_decode_mem(), (index, step, free))
                free -= running.new_tokens_required_next_decode()
                for row in running.reqs:
                    row.kv.kv_committed_len += 1
                    row.output_ids.append(1)
        self.assertEqual(free, 48)

    def test_final_chunk_and_ignore_eos_cannot_borrow_decode_pages(self):
        self._override_cb()
        for path in ("chunk", "ignore_eos"):
            for available, admit in ((992, False), (1104, True)):
                with self.subTest(path=path, available=available):
                    adder = self._adder(
                        available=available, running_bs=1, page=16, ratio=0.01
                    )
                    req = self._req(32, max_new=512)
                    req.init_next_round_input(adder.tree_cache)
                    if path == "chunk":
                        adder.add_chunked_req(req)
                        self.assertEqual(adder.chunked_req_waits, not admit)
                    else:
                        adder.tree_cache.disable = True
                        req.sampling_params.ignore_eos = True
                        adder.add_one_req(req, False, None)
                    self.assertEqual(adder.can_run_list, [req] if admit else [])

    def test_running_window_reserve_respects_preallocated_rings(self):
        from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
        from sglang.srt.mem_cache.prefill_budget import SWAPrefillBudget

        self._override_cb()
        for ring in (False, True):
            with self.subTest(ring=ring):
                tree = self._tree_cache()
                tree.window_evictable_size.return_value = 0
                allocator = self._allocator(10000)
                allocator.mock_add_spec(SWATokenToKVPoolAllocator)
                allocator.has_window_pool = True
                allocator.swa_req_ring = ring
                allocator.swa_available_size.return_value = 1200
                budget = SWAPrefillBudget(allocator, tree)
                allocator.create_prefill_budget.side_effect = None
                allocator.create_prefill_budget.return_value = budget
                adder = PrefillAdder(
                    page_size=1,
                    tree_cache=tree,
                    token_to_kv_pool_allocator=allocator,
                    running_batch=self._running_batch(2),
                    new_token_ratio=0.01,
                    rem_input_tokens=8192,
                    rem_chunk_tokens=2048,
                )
                self.assertEqual(adder.memory_budget.total_offset, 1024)
                self.assertEqual(budget.remaining_window_tokens, 1200 if ring else 176)

    def test_horizon_protects_running_rows_from_priority_preemption(self):
        self._override_cb()
        adder = self._adder(available=1024, running_bs=1)
        req = self._req(32, max_new=4096)
        req.init_next_round_input(adder.tree_cache)
        req.priority = 100
        adder.running_batch.reqs[0].priority = 0
        with patch.object(adder.running_batch, "release_req") as release:
            self.assertFalse(adder.preempt_to_schedule(req))
            release.assert_not_called()

    def test_running_offset_capped_to_horizon(self):
        self._override_cb(horizon=512, min_x=512)
        adder = self._adder(available=100_000, running_bs=2)
        self.assertEqual(adder.memory_budget.total_offset, 2 * 512)

    def test_disabled_and_fractional_offset(self):
        adder = self._adder(available=100000, running_bs=1)
        self.assertEqual(adder.memory_budget.total_offset, 4096)
        adder.new_token_ratio = 0.125
        self.assertEqual(
            adder._get_running_request_total_token_offset(self._req(1, max_new=11)),
            1.375,
        )

    def test_beam_group_budget_preserved(self):
        self._override_cb()
        adder = self._adder(available=100000, running_bs=1)
        req = self._req(1)
        req.beam_group = Mock()
        req.beam_group.decode_slot_budget.return_value = 2048
        self.assertEqual(adder._get_running_request_total_token_offset(req), 2048)

    def test_commit_matches_price(self):
        self._override_cb()
        adder = self._adder(available=3500, running_bs=4)
        req = self._req(512, max_new=4096)
        req.init_next_round_input(adder.tree_cache)
        price, _ = adder._prefill_charge(req)
        self.assertEqual(price, 1025)
        adder.add_one_req(req, False, None)
        self.assertEqual(adder.can_run_list, [req])
        self.assertEqual(adder.memory_budget.total_offset, 2048 + price)

    def test_retracted_remaining_and_chunk_deferred(self):
        self._override_cb()
        for chunk in (128, 2048):
            adder = self._adder(available=100000, running_bs=1, rem_chunk=chunk)
            req = self._req(256, max_new=1024)
            req.output_ids.extend([1] * 900)
            req.init_next_round_input(adder.tree_cache)
            with patch.object(
                adder.memory_budget, "reserve", wraps=adder.memory_budget.reserve
            ) as reserve:
                adder.add_one_req(req, False, None)
            self.assertEqual(adder.can_run_list, [req])
            call = reserve.call_args
            self.assertEqual(call.args[1], 0 if chunk == 128 else 124)
            self.assertEqual(
                call.kwargs["deferred_max_new_tokens"], 124 if chunk == 128 else 0
            )

    def test_empty_decode_allows_small_prefill(self):
        self._override_cb()
        adder = self._adder(available=100000, running_bs=0)
        req = self._req(32)
        req.init_next_round_input(adder.tree_cache)
        adder.add_one_req(req, False, None)
        self.assertEqual(adder.can_run_list, [req])
        self.assertEqual(req.extend_len, 32)

    def _scheduler(
        self, lengths, *, rows=16, bounded=False, chunk=2048, available=100000
    ):
        s = Scheduler.__new__(Scheduler)
        s._cb_deferred_passes = 0
        s.grammar_manager = Mock()
        s.grammar_manager.has_waiting_grammars.return_value = False
        s.enable_priority_preemption = s.is_hybrid_swa = s.is_mixed_chunk = False
        s.waiting_queue = IndexedReqList(ListKind.WAITING)
        move([self._req(n, f"w{i}") for i, n in enumerate(lengths)], s.waiting_queue)
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        s.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        s.min_free_slots_delayer = s.dllm_config = s.dynamic_chunk_sizer = None
        s.invariant_checker = Mock()
        s.policy = Mock(_bounded_active=bounded)
        s.policy.calc_priority.side_effect = lambda waiting, *args, **kwargs: list(
            waiting
        )
        s.policy.admission_candidates.side_effect = iter
        s.policy.allows_admission.return_value = True
        s.processed_tokens_counter = 0
        s.chunked_prefill_size = chunk
        s.tp_worker = SimpleNamespace(model_runner=SimpleNamespace(attn_backend=None))
        s.get_prefill_adder_class = lambda: PrefillAdder
        s.get_num_allocatable_reqs = lambda *args, **kwargs: rows
        s.request_retirer = None
        s.page_size = 1
        s.tree_cache = self._tree_cache()
        s.token_to_kv_pool_allocator = self._allocator(available)
        s.new_token_ratio_tracker = SimpleNamespace(current=1.0)
        s.max_prefill_tokens = 8192
        s.priority_scheduling_preemption_threshold = s.max_prefill_bs = 0
        s.max_running_requests = 32
        s.enable_lora = s.enable_hicache_storage = s.enable_lmcache = False
        s.enable_unified_cache_external_linker = s.enable_overlap = False
        s.disagg_prefill_bootstrap_queue = s.truncation_align_size = None
        s.disagg_prefill_transfer_queue = []
        s.model_config = s.spec_algorithm = s.req_to_token_pool = None
        s._maybe_log_schedule_decision = Mock()
        return s

    def _run(self, s, running=1):
        # Stop at batch creation, after real admission and ownership transfer.
        class Built(Exception):
            pass

        with (
            patch.object(ScheduleBatch, "init_new", side_effect=Built),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            try:
                batch, _ = s._get_new_batch_prefill_raw(
                    None, self._running_batch(running)
                )
            except Built:
                return list(s.prefill_launched_reqs) + list(s.chunked_reqs)
            self.assertIsNone(batch)
            return []

    def test_fresh_fcfs_and_lazy_bounded_pack(self):
        self._override_cb()
        for lengths in ([256, 256], [64, 2048], [512], [2048]):
            for bounded in (False, True):
                with self.subTest(lengths=lengths, bounded=bounded):
                    s = self._scheduler(lengths, bounded=bounded)
                    queued = list(s.waiting_queue)
                    self.assertFalse(queued[0].full_untruncated_fill_ids)
                    self.assertEqual(self._run(s), queued)
                    self.assertEqual(
                        sum(r.extend_len for r in queued), min(sum(lengths), 2048)
                    )
                    self.assertEqual(
                        s.tree_cache.finish_storage_prefetch_admission.call_count,
                        len(queued),
                    )

    def test_one_slot_defers_without_leaking(self):
        self._override_cb()
        s = self._scheduler([256, 256], rows=1)
        queued = list(s.waiting_queue)
        slots = s.token_to_kv_pool_allocator.state_slots = MambaSlotAllocator(8, "cpu")
        for _ in range(MAX_DEFERRED_PASSES):
            self.assertEqual(self._run(s), [])
            self.assertEqual(list(s.waiting_queue), queued)
            self.assertIsNone(queued[0].extend_end)
            self.assertIsNone(queued[0].lock)
            self.assertEqual(
                s.tree_cache.lock.call_count, s.tree_cache.unlock.call_count
            )
            s.tree_cache.finish_storage_prefetch_admission.assert_not_called()
            self.assertEqual(slots.available_size(), 8)
        self.assertEqual(self._run(s), queued[:1])

    def test_net_after_hit_and_alignment(self):
        self._override_cb()
        s = self._scheduler([600])
        s.tree_cache.match_prefix.return_value = MatchResult(200, None, None, None)
        self.assertEqual(self._run(s), [])
        s = self._scheduler([1024], chunk=520)
        s.truncation_align_size = 300
        self.assertEqual(self._run(s), [])

    def test_feasible_prefix_and_horizon_only(self):
        self._override_cb()
        s = self._scheduler([512, 2048], available=3500)
        self.assertEqual([r.rid for r in self._run(s, 4)], ["w0"])
        with get_context().override_server_args(min_prefill_compute_tokens=0):
            self.assertEqual(len(self._run(self._scheduler([32]))), 1)

    def test_host_transfer_retains_consumer(self):
        self._override_cb()
        s = self._scheduler([600])
        s.tree_cache.match_prefix.return_value = MatchResult(
            0, None, None, None, host_hit_length=400
        )
        s.tree_cache.init_load_back.return_value = (400, None)
        admitted = self._run(s)
        s.tree_cache.init_load_back.assert_called_once()
        self.assertEqual([r.extend_len for r in admitted], [200])
        self.assertEqual(s._cb_deferred_passes, 0)

    def test_ignore_eos_without_radix_does_not_bypass_gate(self):
        self._override_cb()
        s = self._scheduler([32])
        s.tree_cache.disable = True
        req = next(iter(s.waiting_queue))
        req.sampling_params.ignore_eos = True
        self.assertEqual(self._run(s), [])
        self.assertEqual(s._cb_deferred_passes, 1)
        self.assertIsNone(req.extend_end)

    def test_bounded_fallback_after_storage_skip(self):
        from sglang.srt.managers.schedule_policy import SchedulePolicy
        from sglang.srt.mem_cache.radix_cache import RadixCache

        self._override_cb()
        s = self._scheduler([512] * 129)
        s.policy = SchedulePolicy(
            "lpm", RadixCache.create_simulated(), False, False, False
        )
        s.policy._should_start_bounded_batch = Mock(return_value=True)
        s.policy._compute_prefix_matches = Mock(return_value=set())
        s.policy._touch_waiting_prefixes = Mock()
        s.enable_hicache_storage = True
        s._prefetch_after_device_hit_loss = lambda req: False
        s.tree_cache.pop_prefetch_loaded_span.return_value = (0, 0)
        chosen = list(s.waiting_queue)[64]
        s.tree_cache.check_prefetch_progress.side_effect = lambda handle: (
            handle == chosen.cache_request_handle
        )
        self.assertEqual(self._run(s), [chosen])
        self.assertTrue(s.policy._bounded_next_selected)

    def test_replay_and_irreversible_work(self):
        self._override_cb()
        for replay, must_run, expected in [
            (0, False, False),
            (256, False, True),
            (0, True, True),
        ]:
            a = self._adder(available=100000, running_bs=1)
            req = self._req(256)
            req.init_next_round_input(a.tree_cache)
            pack = a.cb_pack = PrefillPack()
            with patch.object(a, "_replay_len", return_value=replay):
                a.add_one_req(req, False, None)
            pack.record(req, None, must_run)
            drop = Mock()
            self.assertEqual(pack.finish(a, drop), expected)
            self.assertEqual(drop.called, not expected)


if __name__ == "__main__":
    unittest.main()
