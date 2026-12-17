"""EventualKVHostPool: real CUDA mirror tests and CPU binding-safety tests."""

import math
import threading
import unittest
from types import SimpleNamespace
import torch
from sglang.srt.mem_cache import memory_pool_host
from sglang.srt.mem_cache.eventual_kv_mirror import (
    EventualKVHostPool,
    prepare_bound_step,
)
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cuda_ci(est_time=30, stage="extra-a", runner_config="1-gpu-small")
_CUDA_KERNEL = (
    torch.cuda.is_available()
    and getattr(memory_pool_host, "transfer_kv_all_layer_mla", None) is not None
)


class _RecordingMirror(EventualKVHostPool):
    def __init__(self):
        self.calls = []

    def submit(self, slots, positions):
        self.calls.append((slots, positions))


class TestPublishBoundStepCpu(CustomTestCase):
    def test_stale_binding_rejected_before_submission(self):
        req_pool = ReqToTokenPool(
            size=4, max_context_len=8, device="cpu", enable_memory_saver=False
        )
        row = req_pool.alloc_rows(1)[0]
        gen = int(req_pool.req_generation[row])
        mirror = _RecordingMirror()
        slots = torch.tensor([4], dtype=torch.int32)
        positions = torch.tensor([7], dtype=torch.int64)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            rids=["rid"],
            out_cache_loc=slots,
            positions=positions,
            kv_host_mirror=None,
            spec_info=None,
        )

        def bind(**changes):
            fields = dict(
                mirror=mirror, req_pool_idx=row, request_id="rid", generation=gen
            )
            fields.update(changes)
            return {row: SimpleNamespace(**fields)}

        target, original_slots, original_positions = prepare_bound_step(
            bind(), req_pool, batch
        )
        batch.out_cache_loc = torch.cat((slots, torch.zeros_like(slots)))
        batch.positions = torch.cat((positions, torch.zeros_like(positions)))
        batch.positions = batch.positions[:1]  # MLP sync trims positions only.
        target.submit(original_slots, original_positions)
        self.assertEqual(len(mirror.calls), 1)
        self.assertTrue(mirror.calls[0][0] is slots and mirror.calls[0][1] is positions)
        for changes in (
            {"generation": gen - 1},
            {"request_id": "old"},
            {"req_pool_idx": row + 1},
        ):
            mirror.calls.clear()
            with self.assertRaisesRegex(RuntimeError, "stale eventual mirror"):
                prepare_bound_step(bind(**changes), req_pool, batch)
            self.assertEqual(mirror.calls, [])
        # Real row reuse advances the pool generation, staling the binding.
        req_pool.free_rows([row])
        self.assertEqual(req_pool.alloc_rows(1)[0], row)
        mirror.calls.clear()
        with self.assertRaisesRegex(RuntimeError, "stale eventual mirror"):
            prepare_bound_step(bind(), req_pool, batch)
        self.assertEqual(mirror.calls, [])


def _bits(tensor):
    return tensor.detach().cpu().contiguous().view(torch.uint8)


def _rows(shape, base):
    return (
        torch.arange(math.prod(shape), dtype=torch.float32, device="cuda").reshape(
            shape
        )
        + base
    )


def _qwen_pool():
    return SimpleNamespace(
        full_attention_layer_id_mapping={3: 0, 7: 1},
        qsa_compress_ratio=4,
        full_kv_pool=SimpleNamespace(
            k_buffer=[_rows((40, 2, 4), 2000 * i) for i in range(2)],
            v_buffer=[_rows((40, 2, 4), 1000 + 2000 * i) for i in range(2)],
        ),
        qsa_compressed_k_buffer_pool=[
            _rows((16, 4), 10000 + 10000 * i) for i in range(2)
        ],
    )


class _StalledPool(EventualKVHostPool):
    def __init__(self, pool, **kwargs):
        self.entered, self.release = threading.Event(), threading.Event()
        super().__init__(pool, **kwargs)

    def _copy_batch(self, batch):
        self.entered.set()
        if not self.release.is_set():
            self.release.wait(20.0)
        super()._copy_batch(batch)


@unittest.skipUnless(_CUDA_KERNEL, "requires CUDA and kvcacheio")
class TestEventualKVHostPoolCuda(CustomTestCase):
    def test_stall_order_versions_old_reads_and_close_join(self):
        qwen = _qwen_pool()
        pool = _StalledPool(qwen, capacity=12, max_pending=2)
        self.addCleanup(pool.close)
        self.addCleanup(pool.release.set)
        self.assertEqual(set(pool._pools), {"k", "index"})
        self.assertEqual(pool._pools["k"].pool.layer_num, 4)
        t = lambda *v: torch.tensor(v, dtype=torch.int64, device="cuda")
        s1, p1 = t(4, 5, 6, 0), t(0, 1, 2, 3)
        s2, p2 = t(8, 12, 16, 20), t(4, 5, 6, 7)
        self.assertEqual(pool.submit(s1, p1), 1)
        self.assertTrue(pool.entered.wait(20.0))
        self.assertEqual((pool.submitted_version, pool.host_version), (1, 0))
        with self.assertRaisesRegex(RuntimeError, "not ready"):
            pool.read(3, 1)
        # The worker is stalled in the first copy: a second submit completes.
        self.assertEqual(pool.submit(s2, p2), 2)
        self.assertEqual((pool.submitted_version, pool.host_version), (2, 0))
        with self.assertRaises(BufferError):
            pool.submit(t(24), t(8))
        self.assertEqual((pool.submitted_version, pool.host_version), (2, 0))
        pool.release.set()
        pool.wait(2)
        self.assertEqual(pool.host_version, 2)
        for layer in (3, 7):
            off = qwen.full_attention_layer_id_mapping[layer]
            k_buf, v_buf = (
                qwen.full_kv_pool.k_buffer[off],
                qwen.full_kv_pool.v_buffer[off],
            )
            i_buf = qwen.qsa_compressed_k_buffer_pool[off]
            old, new = pool.read(layer, 1), pool.read(layer, 2)
            self.assertEqual(set(old), {"k", "v"})  # padding slot 0 skips index
            for out, slots in ((old, s1), (new, torch.cat((s1, s2)))):
                self.assertTrue(
                    torch.equal(_bits(out["k"]), _bits(k_buf.index_select(0, slots)))
                )
                self.assertTrue(
                    torch.equal(_bits(out["v"]), _bits(v_buf.index_select(0, slots)))
                )
            self.assertTrue(
                torch.equal(_bits(new["index"]), _bits(i_buf.index_select(0, t(5))))
            )
        pool.release.clear()
        pool.entered.clear()
        self.assertEqual(pool.submit(t(24, 25), t(8, 9)), 3)
        self.assertTrue(pool.entered.wait(20.0))
        thread = threading.Thread(target=pool.close, daemon=True)
        thread.start()
        queue = pool._queue
        with queue._cond:
            self.assertTrue(queue._cond.wait_for(lambda: queue._closed, timeout=5))
        self.assertTrue(queue._closed)
        self.assertTrue(thread.is_alive())  # close waits for the stalled copy
        self.assertEqual(pool.host_version, 2)
        pool.release.set()
        thread.join(20.0)
        self.assertFalse(thread.is_alive())
        self.assertEqual(pool.host_version, 3)
        self.assertFalse(pool._queue._thread.is_alive())
        with self.assertRaisesRegex(RuntimeError, "closed"):
            pool.read(3, 3)

    def test_decode_staging_reuse_and_snapshot_ownership(self):
        qwen = _qwen_pool()
        pool = EventualKVHostPool(qwen, capacity=12)
        self.addCleanup(pool.close)
        self.assertEqual(pool._queue._batch_delay_s, 0)
        self.assertTrue(pool._pools["k"].dense)
        for pos, dtype in enumerate([torch.int32, torch.int64] * 2):
            slots = torch.tensor([4 + pos], dtype=dtype, device="cuda")
            version = pool.submit(
                slots, torch.tensor([pos], dtype=dtype, device="cuda")
            )
            slots.zero_()
            pool.wait(version)
            snapshot = pool.read(3, version)
            snapshot["k"].zero_()
            self.assertTrue(
                torch.equal(
                    _bits(pool.read(3, version)["k"]),
                    _bits(qwen.full_kv_pool.k_buffer[0][4 : 5 + pos]),
                )
            )
        self.assertTrue(
            torch.equal(
                _bits(pool.read(3, version)["index"]),
                _bits(qwen.qsa_compressed_k_buffer_pool[0][1:2]),
            )
        )

    def test_asymmetric_value_width_uses_separate_pool(self):
        qwen = _qwen_pool()
        qwen.full_kv_pool.v_buffer = [_rows((40, 2, 8), 3000 * i) for i in range(2)]
        pool = EventualKVHostPool(qwen, capacity=12)
        self.addCleanup(pool.close)
        self.assertIn("v", pool._pools)
        slots = torch.tensor([4, 5, 6, 7], dtype=torch.int32, device="cuda")
        version = pool.submit(slots, torch.arange(4, dtype=torch.int32, device="cuda"))
        slots.zero_()
        pool.wait(version)
        for i, layer in enumerate((3, 7)):
            actual = pool.read(layer, version)
            for key, source in (
                ("k", qwen.full_kv_pool.k_buffer),
                ("v", qwen.full_kv_pool.v_buffer),
            ):
                self.assertTrue(torch.equal(_bits(actual[key]), _bits(source[i][4:8])))

    def test_invalid_slots_poison_worker_and_close_drains(self):
        t = lambda *v: torch.tensor(v, dtype=torch.int64, device="cuda")
        cases = (([5, 8], "append-only"), ([10, 99], "invalid source row"))
        for bad, message in cases:
            pool = EventualKVHostPool(_qwen_pool(), capacity=12, max_pending=2)
            self.addCleanup(pool.close)
            self.assertEqual(pool.submit(t(4, 5), t(0, 1)), 1)
            pool.wait(1)
            self.assertEqual(pool.host_version, 1)
            self.assertEqual(pool.submit(t(*bad), t(2, 3)), 2)
            with self.assertRaises(RuntimeError) as caught:
                pool.wait(2)
            self.assertIsInstance(caught.exception.__cause__, ValueError)
            self.assertRegex(str(caught.exception.__cause__), message)
            self.assertEqual(pool.host_version, 1)
            with self.assertRaises(RuntimeError) as caught:
                pool.submit(t(12), t(4))
            self.assertIsInstance(caught.exception.__cause__, ValueError)
            self.assertEqual(pool.submitted_version, 2)
            with self.assertRaisesRegex(RuntimeError, "not ready"):
                pool.read(3, 2)
            with self.assertRaises(RuntimeError) as caught:
                pool.close()
            self.assertIsInstance(caught.exception.__cause__, ValueError)
            for append_pool in pool._pools.values():
                native = append_pool.pool
                self.assertEqual(native.available_size(), native.num_host_pages)
            self.assertFalse(pool._queue._thread.is_alive())
            with self.assertRaisesRegex(RuntimeError, "closed"):
                pool.read(3, 1)


if __name__ == "__main__":
    unittest.main()
