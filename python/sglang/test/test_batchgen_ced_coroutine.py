"""Unit tests for Deliverable 3: Path A BatchGen Asymmetric CED Coroutines."""

from __future__ import annotations

import unittest

from batchgen_ced_proto.asymmetric_ced_coroutine import (
    BatchGenCEDPhaseScheduler,
    CEDSequenceCoroutine,
    CoroutineStatus,
    GLOBAL_KV_BYTES_PER_TOK,
)


class TestPathABatchGenCEDCoroutines(unittest.TestCase):
    def test_partition_yield_combine_resume_and_migrate_invariants(self):
        # Set Host KV capacity so wave 1 (4864 + 2048 + 2048 = 8960 prefix tokens = 7,974,400 B)
        # fills the 85% high-water mark, deferring wave-2 prompts until wave-1 decode drains
        # or triggers B_low=2 straggler MIGRATE!
        wave1_kv_bytes = (4864 + 2048 + 2048) * GLOBAL_KV_BYTES_PER_TOK
        sched = BatchGenCEDPhaseScheduler(
            host_kv_capacity_bytes=int(wave1_kv_bytes / 0.80),
            host_kv_high_watermark_ratio=0.82,
            partition_chunk_tokens=1024,
            combine_prefill_token_budget=2048,
            max_decode_batch=4,
            straggler_low_watermark=2,
        )

        # Verify asymmetric GPU HBM footprint: Phase 1 holds only L0..19 (17.5 GB),
        # Phase 3 holds L0..39 + DSpark (37.0 GB).
        self.assertEqual(sched.active_gpu_weight_bytes, 17_500_000_000)
        sched.switch_phase("decode_ep")
        self.assertEqual(sched.active_gpu_weight_bytes, 37_000_000_000)
        sched.switch_phase("prefill_dp")
        self.assertEqual(sched.d2h_weight_offload_bytes, 0)  # Strictly 0 B D2H!

        coros = [
            CEDSequenceCoroutine("c_straggler", [1] * 5000, max_new_tokens=40),
            CEDSequenceCoroutine("c_fast_1", [2] * 2200, max_new_tokens=5),
            CEDSequenceCoroutine("c_fast_2", [3] * 2200, max_new_tokens=5),
            CEDSequenceCoroutine("c_wave2", [5] * 1600, max_new_tokens=8),
            CEDSequenceCoroutine("c_short", [4] * 100, max_new_tokens=5),
        ]
        self.assertEqual(coros[0].n_prefix, 4864)
        self.assertEqual(coros[0].w_replay, 136)
        self.assertEqual(coros[4].n_prefix, 0)

        sched.submit(coros)
        completed = sched.run_all(tokens_per_decode_step=4)

        self.assertEqual(len(completed), 5)
        for c in completed:
            self.assertEqual(c.status, CoroutineStatus.COMPLETED)
            self.assertEqual(len(c.generated_tokens), c.max_new_tokens)
            self.assertTrue(c.swa_ring_valid)
        self.assertGreaterEqual(sched.migration_events, 1)
        self.assertEqual(sched.d2h_weight_offload_bytes, 0)
        self.assertEqual(sched.host_kv.used_bytes, 0)

    def test_cross_instance_peer_migration(self):
        """Verify MIGRATE transfers active straggler coroutines to a persistent decode peer."""
        inst_a = BatchGenCEDPhaseScheduler(straggler_low_watermark=4)
        inst_b = BatchGenCEDPhaseScheduler(straggler_low_watermark=4)
        inst_a.switch_phase("decode_ep")
        inst_b.switch_phase("decode_ep")

        straggler = CEDSequenceCoroutine("s_peer", [7] * 1024, max_new_tokens=32)
        inst_a.op_yield_at_encoder_l19(straggler)
        inst_a.op_resume_for_decode(inst_a.yielded_pool.popleft(), first_token=77)
        self.assertEqual(len(inst_a.active_decode), 1)

        moved = inst_a.op_migrate_stragglers(peer_scheduler=inst_b)
        self.assertEqual(moved, 1)
        self.assertEqual(len(inst_a.active_decode), 0)
        self.assertEqual(len(inst_b.active_decode), 1)
        self.assertEqual(inst_b.active_decode[0].seq_id, "s_peer")


if __name__ == "__main__":
    unittest.main()
