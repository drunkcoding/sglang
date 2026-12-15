"""Smoke tests for opt-in compute-bound continuous-batching admission.

Guards the control law from the Project notes:
- short decode horizon H (typical 512) instead of long max_new reserves
- only open a new prefill while decode is running when net tokens >= X
  and free KV covers candidate + H * running_bs
- ServerArgs / Schedule expose the opt-in knobs
"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from sglang.srt.arg_groups.fields.schedule import Schedule
from sglang.srt.arg_groups.validation_hook import validate_cb_compute_bound_admission
from sglang.srt.managers.cb_compute_bound_admission import (
    cap_decode_reserve_tokens,
    decode_horizon_reserve,
    due_for_horizon_check,
    should_open_prefill_pass,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestCbComputeBoundAdmissionPure(CustomTestCase):
    def test_decode_horizon_reserve_scales_with_batch(self):
        self.assertEqual(
            decode_horizon_reserve(running_decode_bs=4, horizon_tokens=512),
            2048,
        )
        self.assertEqual(
            decode_horizon_reserve(running_decode_bs=0, horizon_tokens=512),
            0,
        )
        self.assertEqual(
            decode_horizon_reserve(running_decode_bs=8, horizon_tokens=0),
            0,
        )

    def test_cap_decode_reserve_tokens(self):
        self.assertEqual(cap_decode_reserve_tokens(4096, 512), 512)
        self.assertEqual(cap_decode_reserve_tokens(128, 512), 128)
        self.assertEqual(cap_decode_reserve_tokens(4096, 0), 4096)

    def test_due_for_horizon_check_every_512(self):
        self.assertTrue(
            due_for_horizon_check(tokens_since_check=512, period_tokens=512)
        )
        self.assertTrue(
            due_for_horizon_check(tokens_since_check=600, period_tokens=512)
        )
        self.assertFalse(
            due_for_horizon_check(tokens_since_check=511, period_tokens=512)
        )
        self.assertFalse(
            due_for_horizon_check(tokens_since_check=1000, period_tokens=0)
        )

    def test_should_open_prefill_feature_off(self):
        self.assertTrue(
            should_open_prefill_pass(
                running_decode_bs=8,
                candidate_prefill_tokens=1,
                free_kv_tokens=0,
                horizon_tokens=0,
                min_prefill_compute_tokens=0,
            )
        )

    def test_should_open_prefill_empty_decode_always(self):
        self.assertTrue(
            should_open_prefill_pass(
                running_decode_bs=0,
                candidate_prefill_tokens=1,
                free_kv_tokens=0,
                horizon_tokens=512,
                min_prefill_compute_tokens=512,
            )
        )

    def test_should_open_prefill_rejects_crumb_while_decoding(self):
        self.assertFalse(
            should_open_prefill_pass(
                running_decode_bs=4,
                candidate_prefill_tokens=128,
                free_kv_tokens=100_000,
                horizon_tokens=512,
                min_prefill_compute_tokens=512,
            )
        )

    def test_should_open_prefill_rejects_when_horizon_kv_missing(self):
        # candidate 512 + reserve 4*512 = 2048 => need 2560
        self.assertFalse(
            should_open_prefill_pass(
                running_decode_bs=4,
                candidate_prefill_tokens=512,
                free_kv_tokens=2559,
                horizon_tokens=512,
                min_prefill_compute_tokens=512,
            )
        )
        self.assertTrue(
            should_open_prefill_pass(
                running_decode_bs=4,
                candidate_prefill_tokens=512,
                free_kv_tokens=2560,
                horizon_tokens=512,
                min_prefill_compute_tokens=512,
            )
        )

    def test_cache_hit_shaped_candidate_still_gated_by_x(self):
        # 600 - 200 prefix - 100 host hit = 300 < X
        net = 600 - 200 - 100
        self.assertFalse(
            should_open_prefill_pass(
                running_decode_bs=2,
                candidate_prefill_tokens=net,
                free_kv_tokens=100_000,
                horizon_tokens=512,
                min_prefill_compute_tokens=512,
            )
        )


class TestCbComputeBoundAdmissionConfig(CustomTestCase):
    def test_schedule_defaults_opt_in_unset(self):
        schedule = Schedule()
        self.assertIsNone(schedule.cb_decode_horizon_tokens)
        self.assertIsNone(schedule.min_prefill_compute_tokens)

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
        good = MagicMock(cb_decode_horizon_tokens=512, min_prefill_compute_tokens=512)
        with patch(
            "sglang.srt.arg_groups.validation_hook.resolving_view",
            return_value=good,
        ):
            validate_cb_compute_bound_admission(object())


class TestCbComputeBoundAdmissionPrefillAdder(CustomTestCase):
    """PrefillAdder wiring; skipped when the heavy SRT import graph is unavailable."""

    @classmethod
    def setUpClass(cls):
        try:
            from sglang.srt.managers.schedule_policy import (  # noqa: F401
                AddReqResult,
                PrefillAdder,
            )
            from sglang.srt.server_args import (  # noqa: F401
                ServerArgs,
                set_global_server_args_for_scheduler,
            )
        except Exception as exc:  # pragma: no cover - env without full SRT deps
            raise unittest.SkipTest(f"SRT import unavailable: {exc}") from exc

    def setUp(self):
        from sglang.srt.server_args import (
            ServerArgs,
            set_global_server_args_for_scheduler,
        )

        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

    def _override_cb(self, *, horizon=512, min_x=512):
        from sglang.srt.runtime_context import get_context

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
        return tree

    def _running_batch(self, n: int):
        from types import SimpleNamespace

        batch = MagicMock()
        reqs = []
        for _ in range(n):
            req = MagicMock()
            req.sampling_params = SimpleNamespace(max_new_tokens=4096, ignore_eos=False)
            req.output_ids = []
            req.beam_group = None
            reqs.append(req)
        batch.reqs = reqs
        return batch

    def _req(self, *, fill_len: int, prefix_len: int = 0, host_hit: int = 0):
        from types import SimpleNamespace

        from sglang.srt.managers.schedule_batch import ReqKvInfo
        from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle

        req = MagicMock()
        req.kv = ReqKvInfo()
        req.rid = "r0"
        req.cache_request_handle = CacheRequestHandle("r0", 0)
        req.prefix_len = prefix_len
        req.host_hit_length = host_hit
        req.window_host_hit_lengths = {}
        req.mamba_host_hit_length = 0
        req.full_untruncated_fill_ids = list(range(fill_len))
        req.output_ids = []
        req.sampling_params = SimpleNamespace(max_new_tokens=128, ignore_eos=False)
        req.retracted_stain = False
        req.needs_host_load_back.return_value = False
        req.beam_group = None
        req.last_node = MagicMock()
        req.finished.return_value = False
        return req

    def _adder(self, *, available: int, running_bs: int, rem_chunk: int = 2048):
        from sglang.srt.managers.schedule_policy import PrefillAdder

        return PrefillAdder(
            page_size=1,
            tree_cache=self._tree_cache(),
            token_to_kv_pool_allocator=self._allocator(available),
            running_batch=self._running_batch(running_bs),
            new_token_ratio=1.0,
            rem_input_tokens=100_000,
            rem_chunk_tokens=rem_chunk,
            num_mixed_decode_tokens=0,
        )

    def test_running_offset_capped_to_horizon(self):
        self._override_cb(horizon=512, min_x=512)
        adder = self._adder(available=100_000, running_bs=2)
        self.assertEqual(adder.memory_budget.total_offset, 2 * 512)

    def test_add_one_req_skips_crumb_while_decoding(self):
        from sglang.srt.managers.schedule_policy import AddReqResult

        self._override_cb(horizon=512, min_x=512)
        adder = self._adder(available=100_000, running_bs=4, rem_chunk=2048)
        req = self._req(fill_len=64)
        self.assertIs(adder.add_one_req(req, False, None), AddReqResult.OTHER)
        self.assertEqual(adder.can_run_list, [])

    def test_empty_decode_allows_small_prefill(self):
        from sglang.srt.managers.schedule_policy import AddReqResult

        self._override_cb(horizon=512, min_x=512)
        adder = self._adder(available=100_000, running_bs=0, rem_chunk=2048)
        req = self._req(fill_len=32)
        result = adder.add_one_req(req, False, None)
        self.assertIsNot(result, AddReqResult.OTHER)


if __name__ == "__main__":
    unittest.main()
