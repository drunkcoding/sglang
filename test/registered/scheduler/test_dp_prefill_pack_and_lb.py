"""CPU unit tests for cross-DP prefill packing and prefill_tokens LPT LB."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_PYTHON = Path(__file__).resolve().parents[3] / "python"


def _load_module_direct(rel_path: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, REPO_PYTHON / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


dp_prefill_pack = _load_module_direct(
    "sglang/srt/managers/dp_prefill_pack.py",
    "_test_dp_prefill_pack",
)
decide_dp_prefill_release = dp_prefill_pack.decide_dp_prefill_release
PrefillPack = dp_prefill_pack.PrefillPack


class TestDecideDpPrefillRelease(unittest.TestCase):
    def test_no_prefill_on_any_rank(self):
        d = decide_dp_prefill_release(
            can_prefill=[0, 0, 0, 0],
            rows=[0, 0, 0, 0],
            must_run=[0, 0, 0, 0],
            has_running_decode=[1, 1, 1, 1],
            min_prefill_compute_tokens=2048,
            min_ratio=0.5,
            deferred_passes=3,
        )
        self.assertFalse(d.release)
        self.assertEqual(d.next_deferred_passes, 0)
        self.assertEqual(d.reason, "no_prefill")

    def test_defers_when_straggler_below_target_and_skewed(self):
        # Total = 9000 >= 2048*4 = 8192, but min=500 < 0.5 * 4000 = 2000 -> defer
        d = decide_dp_prefill_release(
            can_prefill=[1, 1, 1, 1],
            rows=[4000, 2500, 2000, 500],
            must_run=[0, 0, 0, 0],
            has_running_decode=[1, 1, 1, 1],
            min_prefill_compute_tokens=2048,
            min_ratio=0.5,
            deferred_passes=0,
        )
        self.assertFalse(d.release)
        self.assertEqual(d.next_deferred_passes, 1)
        self.assertEqual(d.reason, "defer_for_pack")

    def test_releases_when_total_ready_and_balanced(self):
        # Total = 8400 >= 8192, min=1600 >= int(0.5 * 2600)=1300 -> release
        d = decide_dp_prefill_release(
            can_prefill=[1, 1, 1, 1],
            rows=[2600, 2200, 2000, 1600],
            must_run=[0, 0, 0, 0],
            has_running_decode=[1, 1, 1, 1],
            min_prefill_compute_tokens=2048,
            min_ratio=0.5,
            deferred_passes=2,
        )
        self.assertTrue(d.release)
        self.assertEqual(d.next_deferred_passes, 0)
        self.assertEqual(d.reason, "balanced_total_ready")

    def test_releases_when_all_ranks_meet_x(self):
        d = decide_dp_prefill_release(
            can_prefill=[1, 1, 1, 1],
            rows=[2048, 2100, 2050, 4096],
            must_run=[0, 0, 0, 0],
            has_running_decode=[1, 0, 0, 0],
            min_prefill_compute_tokens=2048,
            min_ratio=0.5,
            deferred_passes=1,
        )
        self.assertTrue(d.release)
        self.assertEqual(d.next_deferred_passes, 0)
        self.assertEqual(d.reason, "all_ranks_ready")

    def test_releases_immediately_on_must_run(self):
        d = decide_dp_prefill_release(
            can_prefill=[1, 0, 0, 0],
            rows=[128, 0, 0, 0],
            must_run=[1, 0, 0, 0],
            has_running_decode=[1, 1, 1, 1],
            min_prefill_compute_tokens=2048,
            min_ratio=0.5,
            deferred_passes=0,
        )
        self.assertTrue(d.release)
        self.assertEqual(d.reason, "must_run")

    def test_releases_immediately_when_no_running_decode(self):
        d = decide_dp_prefill_release(
            can_prefill=[1, 0, 0, 0],
            rows=[64, 0, 0, 0],
            must_run=[0, 0, 0, 0],
            has_running_decode=[0, 0, 0, 0],
            min_prefill_compute_tokens=2048,
            min_ratio=0.5,
            deferred_passes=0,
        )
        self.assertTrue(d.release)
        self.assertEqual(d.reason, "no_running_decode")

    def test_releases_at_max_deferred_passes(self):
        d = decide_dp_prefill_release(
            can_prefill=[1, 0, 0, 0],
            rows=[512, 0, 0, 0],
            must_run=[0, 0, 0, 0],
            has_running_decode=[1, 1, 1, 1],
            min_prefill_compute_tokens=2048,
            min_ratio=0.5,
            deferred_passes=8,
            max_deferred_passes=8,
        )
        self.assertTrue(d.release)
        self.assertEqual(d.next_deferred_passes, 0)
        self.assertEqual(d.reason, "max_deferred_passes")


class TestPrefillPack(unittest.TestCase):
    def _make_adder(self, reqs, rows, preempt_list=None):
        unlocked = []
        accounted = []

        class FakeCache:
            def unlock(self, lock):
                unlocked.append(lock)

        adder = SimpleNamespace(
            tree_cache=FakeCache(),
            can_run_list=list(reqs),
            new_chunked_req=reqs[-1] if reqs else None,
            preempt_list=list(preempt_list or []),
            log_input_tokens=rows,
            log_replay_tokens=0,
            _account_prefill_cache_admission=lambda req, plen: accounted.append(
                (req.rid, plen)
            ),
        )
        return adder, unlocked, accounted

    def test_rollback_unlocks_in_reverse_and_restores_state(self):
        r1 = SimpleNamespace(rid="r1", prefix_len=16, extend_end=100, lock=None)
        r2 = SimpleNamespace(rid="r2", prefix_len=32, extend_end=200, lock=None)
        adder, unlocked, accounted = self._make_adder([r1, r2], rows=512)
        pack = PrefillPack()
        pack.record(r1, previous_end=None, must_run=False)
        pack.pin(r1, "lock1")
        pack.record(r2, previous_end=64, must_run=False)
        pack.pin(r2, "lock2")

        dropped = []
        pack.rollback(adder, lambda req: dropped.append(req.rid))

        self.assertEqual(unlocked, ["lock2", "lock1"])
        self.assertIsNone(r1.extend_end)
        self.assertEqual(r2.extend_end, 64)
        self.assertIsNone(r1.lock)
        self.assertIsNone(r2.lock)
        self.assertEqual(dropped, ["r1", "r2"])
        self.assertEqual(adder.can_run_list, [])
        self.assertIsNone(adder.new_chunked_req)
        self.assertEqual(accounted, [])

    def test_commit_publishes_locks_and_accounting(self):
        r1 = SimpleNamespace(rid="r1", prefix_len=16, extend_end=100, lock=None)
        r2 = SimpleNamespace(rid="r2", prefix_len=32, extend_end=200, lock=None)
        adder, unlocked, accounted = self._make_adder([r1, r2], rows=3000)
        pack = PrefillPack()
        pack.record(r1, previous_end=None, must_run=False)
        pack.pin(r1, "lock1")
        pack.record(r2, previous_end=None, must_run=False)
        pack.pin(r2, "lock2")

        pack.commit(adder)

        self.assertEqual(unlocked, [])
        self.assertEqual(r1.lock, "lock1")
        self.assertEqual(r2.lock, "lock2")
        self.assertEqual(accounted, [("r1", 16), ("r2", 32)])


class TestDPBudgetPrefillTokensAndLPT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Extract DPBudget, LoadBalanceMethod, and _estimated_req_tokens directly
        # from source without pulling in GPU/ZMQ runtime dependencies.
        src = (
            REPO_PYTHON / "sglang/srt/managers/data_parallel_controller.py"
        ).read_text()
        start = src.index("_LPT_MICROBATCH_LIMIT = 64")
        end = src.index("class DataParallelController:")
        ns = {
            "Enum": __import__("enum").Enum,
            "auto": __import__("enum").auto,
            "Any": __import__("typing").Any,
            "Optional": __import__("typing").Optional,
        }
        exec(src[start:end], ns)
        cls.DPBudget = ns["DPBudget"]
        cls.LoadBalanceMethod = ns["LoadBalanceMethod"]
        cls._estimated_req_tokens = staticmethod(ns["_estimated_req_tokens"])

    def _snap(
        self,
        dp_rank,
        ts,
        waiting_uncached=0,
        used=0,
        max_kv=10000,
        total_tokens=0,
        running=0,
        waiting=0,
    ):
        return SimpleNamespace(
            dp_rank=dp_rank,
            timestamp=ts,
            num_running_reqs=running,
            num_waiting_reqs=waiting,
            num_total_tokens=total_tokens,
            num_waiting_uncached_tokens=waiting_uncached,
            num_used_tokens=used,
            max_total_num_tokens=max_kv,
        )

    def test_routes_by_waiting_prefill_tokens_and_kv_headroom(self):
        budget = self.DPBudget(num_dp_ranks=4, chunk_cap=2048)
        budget.update_budget(
            [
                # Rank 0 has 0 waiting tokens but almost no free KV (500 left)
                self._snap(0, 1.0, waiting_uncached=0, used=9500, max_kv=10000),
                # Rank 1 has 1000 waiting tokens and plenty of free KV
                self._snap(1, 1.0, waiting_uncached=1000, used=2000, max_kv=10000),
                # Rank 2 has 400 waiting tokens and plenty of free KV -> best
                self._snap(2, 1.0, waiting_uncached=400, used=2000, max_kv=10000),
                # Rank 3 has 800 waiting tokens
                self._snap(3, 1.0, waiting_uncached=800, used=2000, max_kv=10000),
            ]
        )
        # 3000-token request: rank 0 filtered out by free_kv=500 < 3000;
        # rank 2 wins with waiting_prefill_tokens=400.
        r = budget.dispatch(self.LoadBalanceMethod.PREFILL_TOKENS, estimated_tokens=3000)
        self.assertEqual(r, 2)
        # Speculative waiting_prefill_tokens capped by chunk_cap=2048: 400 + 2048 = 2448
        self.assertEqual(budget.waiting_prefill_tokens[2], 2448)
        # Speculative free_kv_tokens deducts full 3000: 8000 - 3000 = 5000
        self.assertEqual(budget.free_kv_tokens[2], 5000)

        # Next 1000-token request goes to rank 3 (800 < 1000 < 2448; rank 0 still < 1000 free KV)
        r2 = budget.dispatch(self.LoadBalanceMethod.PREFILL_TOKENS, estimated_tokens=1000)
        self.assertEqual(r2, 3)

    def test_lpt_reduces_makespan_skew_across_dp_ranks(self):
        prompt_lens = [256, 256, 256, 256, 4096, 4096, 2048, 2048]
        # LPT sorted descending
        lpt_budget = self.DPBudget(num_dp_ranks=4)
        for plen in sorted(prompt_lens, reverse=True):
            lpt_budget.dispatch(self.LoadBalanceMethod.PREFILL_TOKENS, estimated_tokens=plen)

        # Every rank gets balanced load: [4096+256, 4096+256, 2048+256+256?, wait:]
        # 4096->r0, 4096->r1, 2048->r2, 2048->r3,
        # 256->r2(2304), 256->r3(2304), 256->r2(2560), 256->r3(2560)
        # Compare vs naive FIFO: 256->0,1,2,3; 4096->0,1; 2048->2,3 (min=2304, max=4352)
        self.assertEqual(sum(lpt_budget.waiting_prefill_tokens), sum(prompt_lens))
        self.assertGreaterEqual(min(lpt_budget.waiting_prefill_tokens), 2560)
        self.assertLessEqual(max(lpt_budget.waiting_prefill_tokens), 4096)

    def test_arg_and_load_snapshot_registrations(self):
        parallel_src = (REPO_PYTHON / "sglang/srt/arg_groups/fields/parallel.py").read_text()
        self.assertIn('"prefill_tokens"', parallel_src)

        load_snap_src = (REPO_PYTHON / "sglang/srt/managers/load_snapshot.py").read_text()
        self.assertIn('"prefill_tokens"', load_snap_src)

        field_order_src = (REPO_PYTHON / "sglang/srt/arg_groups/field_order.py").read_text()
        for name in (
            "min_prefill_compute_tokens",
            "dp_prefill_pack_min_ratio",
            "dp_prefill_pack_max_deferred_passes",
        ):
            self.assertIn(f'"{name}"', field_order_src)


if __name__ == "__main__":
    unittest.main()
