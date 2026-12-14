"""Unit tests for rank-invariant DP wave pacing and slot+KV balanced DP routing."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.data_parallel_controller import DPBudget, LoadBalanceMethod
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.dp_wave_pacer import DPWavePacer

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _batch(*, is_extend: bool, global_num_tokens: list[int]):
    return SimpleNamespace(
        is_extend_in_batch=is_extend,
        global_num_tokens=global_num_tokens,
        forward_mode=SimpleNamespace(is_extend=lambda: is_extend),
    )


def _load(
    dp_rank: int,
    *,
    running: int,
    waiting: int = 0,
    total_tokens: int = 0,
    token_usage: float = 0.0,
    max_total_num_tokens: int = 100_000,
    max_running_requests: int = 280,
    ts: float = 1.0,
):
    return SimpleNamespace(
        dp_rank=dp_rank,
        timestamp=ts,
        num_running_reqs=running,
        num_waiting_reqs=waiting,
        num_total_tokens=total_tokens,
        token_usage=token_usage,
        max_total_num_tokens=max_total_num_tokens,
        max_running_requests=max_running_requests,
    )


class TestDPWavePacer(unittest.TestCase):
    def test_disabled_pacer_never_defers(self):
        pacer = DPWavePacer(enabled=False, interval=12, min_decode_tokens=300)
        pacer.observe_and_arm(_batch(is_extend=False, global_num_tokens=[560] * 8))
        pacer.observe_and_arm(_batch(is_extend=True, global_num_tokens=[2048] + [0] * 7))
        self.assertFalse(pacer.should_defer_prefill())
        self.assertEqual(pacer.remaining, 0)

    def test_mtp_separated_micro_extend_arms_in_lockstep_across_8_ranks(self):
        """Under MTP=1, peer decode ranks run IDLE (0 tokens) on micro-extend.

        All 8 ranks must arm identically from `last_decode_min_tokens` and
        count down in lockstep without re-arm livelock.
        """
        pacers = [
            DPWavePacer(
                enabled=True,
                interval=4,
                min_decode_tokens=420,
                max_global_prefill_tokens=16384,
            )
            for _ in range(8)
        ]

        # Ramp-up: decode tokens below 420 -> micro-extend must NOT arm deferral.
        for p in pacers:
            p.observe_and_arm(_batch(is_extend=False, global_num_tokens=[200] * 8))
            p.observe_and_arm(_batch(is_extend=True, global_num_tokens=[1024] + [0] * 7))
            self.assertEqual(p.remaining, 0)
            self.assertFalse(p.should_defer_prefill())

        # Steady-state MTP=1 Verify: 280 reqs/GPU -> 560 tokens/GPU (>= 420).
        for p in pacers:
            p.observe_and_arm(_batch(is_extend=False, global_num_tokens=[560] * 8))
            self.assertEqual(p.last_decode_min_tokens, 560)

        # Rank 0 triggers a micro-extend while ranks 1..7 run IDLE (0 tokens).
        for p in pacers:
            p.observe_and_arm(_batch(is_extend=True, global_num_tokens=[2048] + [0] * 7))
            self.assertEqual(p.remaining, 4)

        # Next 4 steps: every rank defers prefill in strict lockstep.
        for step in range(4):
            decisions = [p.should_defer_prefill() for p in pacers]
            self.assertEqual(decisions, [True] * 8)
            # Even if an extend were observed mid-countdown, it must NOT re-arm.
            if step == 1:
                for p in pacers:
                    p.observe_and_arm(
                        _batch(is_extend=True, global_num_tokens=[512] + [0] * 7)
                    )
                    self.assertEqual(p.remaining, 2)

        # Step 5: prefill window reopens on all 8 ranks simultaneously.
        self.assertEqual([p.should_defer_prefill() for p in pacers], [False] * 8)

    def test_large_chunk_prefill_bypasses_deferral(self):
        pacer = DPWavePacer(
            enabled=True,
            interval=12,
            min_decode_tokens=300,
            max_global_prefill_tokens=16384,
        )
        pacer.observe_and_arm(_batch(is_extend=False, global_num_tokens=[560] * 8))
        # Large multi-chunk prefill (sum == 16384) must not defer next chunk.
        pacer.observe_and_arm(_batch(is_extend=True, global_num_tokens=[2048] * 8))
        self.assertEqual(pacer.remaining, 0)
        self.assertFalse(pacer.should_defer_prefill())

    def test_scheduler_delegates_to_dp_wave_pacer(self):
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.prefill_decode_interval = 0
        scheduler._prefill_decode_interval_remaining = 0
        scheduler.prefill_decode_interval_min_bs = 0
        scheduler.require_mlp_sync = True
        scheduler.prefill_delayer = object()  # must be skipped when wave pacer active
        scheduler.dp_wave_pacer = DPWavePacer(
            enabled=True,
            interval=2,
            min_decode_tokens=300,
            max_global_prefill_tokens=8192,
        )
        running_batch = SimpleNamespace(
            batch_size=lambda: 1,  # local tiny batch must NOT break lockstep
            is_empty=lambda: False,
            is_prefill_only=False,
        )

        scheduler._arm_prefill_decode_interval(
            _batch(is_extend=False, global_num_tokens=[400] * 4)
        )
        scheduler._arm_prefill_decode_interval(
            _batch(is_extend=True, global_num_tokens=[1024, 0, 0, 0])
        )
        self.assertTrue(scheduler._should_defer_prefill(running_batch))
        scheduler._negotiate_prefill_delayer_while_deferring()  # no-op
        self.assertTrue(scheduler._should_defer_prefill(running_batch))
        self.assertFalse(scheduler._should_defer_prefill(running_batch))


class TestSlotKVBalancedDPBudget(unittest.TestCase):
    def test_avoids_high_kv_watermark_rank_even_with_fewer_requests(self):
        budget = DPBudget(num_dp_ranks=4)
        budget.update_budget(
            [
                _load(0, running=200, total_tokens=92_000, token_usage=0.92),
                _load(1, running=235, total_tokens=65_000, token_usage=0.65),
                _load(2, running=238, total_tokens=60_000, token_usage=0.60),
                _load(3, running=239, total_tokens=58_000, token_usage=0.58),
            ]
        )
        target = budget.dispatch(
            LoadBalanceMethod.SLOT_KV_BALANCED,
            estimated_tokens=1024,
            active_workers=[0, 1, 2, 3],
            kv_high_watermark=0.90,
        )
        # Rank 0 has fewest requests (200) but exceeds 0.90 KV watermark -> pick rank 1.
        self.assertEqual(target, 1)

    def test_avoids_over_cap_rank_and_fills_lagging_rank(self):
        budget = DPBudget(num_dp_ranks=4)
        budget.update_budget(
            [
                _load(0, running=280, total_tokens=50_000, token_usage=0.50, max_running_requests=280),
                _load(1, running=279, total_tokens=55_000, token_usage=0.55, max_running_requests=280),
                _load(2, running=275, total_tokens=60_000, token_usage=0.60, max_running_requests=280),
                _load(3, running=280, total_tokens=45_000, token_usage=0.45, max_running_requests=280),
            ]
        )
        target = budget.dispatch(
            LoadBalanceMethod.SLOT_KV_BALANCED,
            estimated_tokens=512,
            active_workers=[0, 1, 2, 3],
            kv_high_watermark=0.90,
        )
        # Lagging rank 2 (275 < 280) gets filled first.
        self.assertEqual(target, 2)

    def test_speculative_burst_spreads_across_ranks_without_thundering_herd(self):
        budget = DPBudget(num_dp_ranks=4)
        budget.update_budget(
            [
                _load(r, running=240, total_tokens=40_000, token_usage=0.40, max_running_requests=280)
                for r in range(4)
            ]
        )
        chosen = [
            budget.dispatch(
                LoadBalanceMethod.SLOT_KV_BALANCED,
                estimated_tokens=2048,
                active_workers=[0, 1, 2, 3],
                kv_high_watermark=0.90,
            )
            for _ in range(4)
        ]
        self.assertEqual(sorted(chosen), [0, 1, 2, 3])
        self.assertEqual(budget.total_requests, [241, 241, 241, 241])


if __name__ == "__main__":
    unittest.main()
