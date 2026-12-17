"""CPU tests for the ordered background mirror queue (stdlib only, no torch).

All synchronization uses threading.Event / threading.Barrier; no test sleeps.
"""

import gc
import threading
import time
import unittest
import weakref

from sglang.srt.mem_cache.mirror_queue import MirrorQueue
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _close_quietly(queue):
    try:
        queue.close()
    except RuntimeError:
        pass


class TestMirrorQueue(unittest.TestCase):
    def test_delayed_first_copy_does_not_block_submits(self):
        entered = threading.Event()
        release = threading.Event()
        batches = []
        landed = []
        caller_threads = set()

        def copy_batch(payloads):
            caller_threads.add(threading.get_ident())
            batches.append(list(payloads))
            if len(batches) == 1:
                entered.set()
                release.wait(10.0)
            landed.extend(payloads)

        q = MirrorQueue(copy_batch, max_pending=8, batch_size=4)
        self.addCleanup(_close_quietly, q)
        self.assertEqual((q.submitted_version, q.host_version, q.pending), (0, 0, 0))

        self.assertEqual(q.submit("p1"), 1)
        self.assertTrue(entered.wait(5.0))
        # The first copy is stalled in flight; later submits still return.
        self.assertEqual([q.submit(f"p{i}") for i in range(2, 6)], [2, 3, 4, 5])
        self.assertEqual(q.submitted_version, 5)
        self.assertEqual(q.host_version, 0)
        self.assertEqual(q.pending, 5)  # in-flight payload is counted
        release.set()
        q.wait(5)
        self.assertEqual(q.host_version, 5)
        self.assertEqual(q.pending, 0)
        self.assertEqual(landed, ["p1", "p2", "p3", "p4", "p5"])
        self.assertEqual([len(batch) for batch in batches], [1, 4])
        # A single background thread, not the caller, runs every copy.
        self.assertEqual(len(caller_threads), 1)
        self.assertNotIn(threading.get_ident(), caller_threads)

    def test_batches_respect_batch_size_in_fifo_order(self):
        entered = threading.Event()
        release = threading.Event()
        batches = []
        landed = []

        def copy_batch(payloads):
            batches.append(list(payloads))
            if len(batches) == 1:
                entered.set()
                release.wait(10.0)
            landed.extend(payloads)

        q = MirrorQueue(copy_batch, max_pending=16, batch_size=3)
        self.addCleanup(_close_quietly, q)
        self.assertEqual(q.submit("p1"), 1)
        self.assertTrue(entered.wait(5.0))
        self.assertEqual([q.submit(f"p{i}") for i in range(2, 8)], [2, 3, 4, 5, 6, 7])
        release.set()
        q.wait(7)
        self.assertEqual(landed, [f"p{i}" for i in range(1, 8)])
        self.assertEqual([len(batch) for batch in batches], [1, 3, 3])
        self.assertEqual(q.host_version, 7)
        self.assertEqual(q.pending, 0)

    def test_wait_rejects_invalid_versions(self):
        entered = threading.Event()
        release = threading.Event()

        def copy_batch(payloads):
            entered.set()
            release.wait(10.0)

        q = MirrorQueue(copy_batch, max_pending=4, batch_size=2)
        self.addCleanup(_close_quietly, q)
        # Nothing submitted yet: only version 0 is valid and already ready.
        q.wait(0)
        with self.assertRaises(ValueError):
            q.wait(1)
        with self.assertRaises(ValueError):
            q.wait(-1)
        for bad in (True, False, 1.0, "1", None):
            with self.assertRaises(TypeError):
                q.wait(bad)
        version = q.submit("p")
        self.assertTrue(entered.wait(5.0))
        q.wait(0)
        with self.assertRaises(ValueError):
            q.wait(version + 1)
        with self.assertRaises(ValueError):
            q.wait(-version)
        release.set()
        q.wait(version)
        self.assertEqual(q.host_version, version)

    def test_capacity_fails_closed_including_in_flight(self):
        entered = threading.Event()
        release = threading.Event()
        landed = []

        def copy_batch(payloads):
            if not entered.is_set():
                entered.set()
                release.wait(10.0)
            landed.extend(payloads)

        q = MirrorQueue(copy_batch, max_pending=3, batch_size=2)
        self.addCleanup(_close_quietly, q)
        self.assertEqual(q.submit("a"), 1)
        self.assertTrue(entered.wait(5.0))
        self.assertEqual(q.pending, 1)  # in-flight counts toward the bound
        self.assertEqual(q.submit("b"), 2)
        self.assertEqual(q.submit("c"), 3)
        with self.assertRaises(BufferError):
            q.submit("d")
        # The rejected submit consumed no version and dropped no accepted work.
        self.assertEqual(q.submitted_version, 3)
        self.assertEqual(q.pending, 3)
        release.set()
        q.wait(3)
        self.assertEqual(landed, ["a", "b", "c"])
        self.assertEqual(q.pending, 0)
        self.assertEqual(q.host_version, 3)
        # Capacity frees up again once accepted work lands.
        self.assertEqual(q.submit("e"), 4)
        q.wait(4)
        self.assertEqual(q.host_version, 4)
        self.assertEqual(landed, ["a", "b", "c", "e"])

    def test_ordered_watermark_and_wait_only_for_requested_version(self):
        second_entered = threading.Event()
        second_release = threading.Event()
        landed = []

        def copy_batch(payloads):
            if landed:
                second_entered.set()
                second_release.wait(10.0)
            landed.extend(payloads)

        q = MirrorQueue(copy_batch, max_pending=4, batch_size=1)
        self.addCleanup(_close_quietly, q)
        self.assertEqual(q.submit("p1"), 1)
        q.wait(1)  # returns as soon as version 1 lands
        self.assertEqual(q.host_version, 1)
        self.assertEqual(q.submit("p2"), 2)
        self.assertTrue(second_entered.wait(5.0))
        # Version 2 is in flight: submitted advanced, watermark did not.
        self.assertEqual(q.submitted_version, 2)
        self.assertEqual(q.host_version, 1)
        self.assertEqual(q.pending, 1)
        results = []

        def consumer():
            q.wait(2)
            results.append(q.host_version)

        waiter = threading.Thread(target=consumer)
        waiter.start()
        # A waiter for version 1 is not blocked by the stalled version 2.
        q.wait(1)
        self.assertEqual(results, [])  # version 2 is not ready yet
        second_release.set()
        waiter.join(5.0)
        self.assertFalse(waiter.is_alive())
        self.assertEqual(results, [2])
        self.assertEqual(landed, ["p1", "p2"])
        self.assertEqual(q.host_version, 2)
        self.assertEqual(q.pending, 0)

    def test_close_drains_accepted_work_and_rejects_submits(self):
        entered = threading.Event()
        release = threading.Event()
        landed = []

        def copy_batch(payloads):
            if not entered.is_set():
                entered.set()
                release.wait(10.0)
            landed.extend(payloads)

        q = MirrorQueue(copy_batch, max_pending=1, batch_size=2)
        self.assertEqual(q.submit("only"), 1)
        self.assertTrue(entered.wait(5.0))
        close_returned = threading.Event()
        close_errors = []

        def closer():
            try:
                q.close()
            except BaseException as exc:  # pragma: no cover - asserted empty
                close_errors.append(exc)
            finally:
                close_returned.set()

        closer_thread = threading.Thread(target=closer)
        closer_thread.start()
        # Spin (no sleep) until close() has flipped the queue closed: submit
        # now fails with the closed error instead of the capacity BufferError.
        deadline = time.monotonic() + 5.0
        while True:
            try:
                q.submit("probe")
            except BufferError:
                if time.monotonic() > deadline:
                    self.fail("close() never rejected submits")
                continue
            except RuntimeError:
                break
            else:
                self.fail("submit accepted work beyond capacity")
        # close() must not return before accepted work has drained.
        self.assertFalse(close_returned.is_set())
        self.assertEqual(q.pending, 1)
        # Drain a consumer blocked on an accepted version too.
        wait_results = []

        def consumer():
            q.wait(1)
            wait_results.append(q.host_version)

        waiter = threading.Thread(target=consumer)
        waiter.start()
        release.set()
        closer_thread.join(5.0)
        waiter.join(5.0)
        self.assertFalse(closer_thread.is_alive())
        self.assertFalse(waiter.is_alive())
        self.assertEqual(close_errors, [])
        self.assertTrue(close_returned.is_set())
        self.assertEqual(landed, ["only"])
        self.assertEqual(wait_results, [1])
        self.assertEqual(q.host_version, 1)
        self.assertEqual(q.pending, 0)
        self.assertEqual(q.submitted_version, 1)
        # Idempotent and closed for good.
        q.close()
        with self.assertRaises(RuntimeError):
            q.submit("more")
        self.assertEqual(q.submitted_version, 1)
        self.assertFalse(q._thread.is_alive())

    def test_concurrent_close_is_idempotent_and_joins(self):
        entered = threading.Event()
        release = threading.Event()
        landed = []

        def copy_batch(payloads):
            entered.set()
            release.wait(10.0)
            landed.extend(payloads)

        q = MirrorQueue(copy_batch, max_pending=2, batch_size=2)
        self.assertEqual(q.submit("a"), 1)
        self.assertTrue(entered.wait(5.0))
        self.assertEqual(q.submit("b"), 2)
        count = 6
        barrier = threading.Barrier(count + 1)
        errors = []
        returned = []

        def closer():
            barrier.wait(5.0)
            try:
                q.close()
            except BaseException as exc:  # pragma: no cover - asserted empty
                errors.append(exc)
            else:
                returned.append(True)

        threads = [threading.Thread(target=closer) for _ in range(count)]
        for thread in threads:
            thread.start()
        barrier.wait(5.0)
        release.set()
        for thread in threads:
            thread.join(5.0)
            self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(len(returned), count)
        self.assertEqual(landed, ["a", "b"])
        self.assertEqual(q.host_version, 2)
        self.assertEqual(q.pending, 0)
        self.assertFalse(q._thread.is_alive())
        q.close()  # repeated close after join is a no-op
        with self.assertRaises(RuntimeError):
            q.submit("c")

    def test_callback_error_poisons_queue_without_false_watermark(self):
        class HostCopyError(Exception):
            pass

        failure = HostCopyError("host copy failed")
        entered = threading.Event()
        release = threading.Event()
        calls = []

        def copy_batch(payloads):
            calls.append(list(payloads))
            if not entered.is_set():
                entered.set()
                release.wait(10.0)
            if "bad" in payloads:
                raise failure

        q = MirrorQueue(copy_batch, max_pending=8, batch_size=4)
        self.addCleanup(_close_quietly, q)
        self.assertEqual(q.submit("ok"), 1)
        self.assertTrue(entered.wait(5.0))
        self.assertEqual(q.submit("bad"), 2)
        self.assertEqual(q.submit("later"), 3)
        release.set()
        q.wait(1)
        self.assertEqual(q.host_version, 1)
        # The failing batch ("bad" and the tail "later") lands nowhere: the
        # batch error prevents any partial watermark advance.
        with self.assertRaises(RuntimeError) as ctx:
            q.wait(2)
        self.assertIs(ctx.exception.__cause__, failure)
        self.assertEqual(q.host_version, 1)
        self.assertEqual(q.pending, 2)
        with self.assertRaises(RuntimeError) as ctx:
            q.wait(3)
        self.assertIs(ctx.exception.__cause__, failure)
        self.assertEqual(q.host_version, 1)
        with self.assertRaises(RuntimeError) as ctx:
            q.submit("more")
        self.assertIs(ctx.exception.__cause__, failure)
        self.assertEqual(q.submitted_version, 3)
        # Already-landed versions stay readable through wait().
        q.wait(1)
        # close() propagates the cause and stays idempotent.
        for _ in range(2):
            with self.assertRaises(RuntimeError) as ctx:
                q.close()
            self.assertIs(ctx.exception.__cause__, failure)
        # The worker stopped after the failed callback: nothing else copied.
        self.assertEqual(calls, [["ok"], ["bad", "later"]])
        self.assertFalse(q._thread.is_alive())

    def test_error_in_first_batch_keeps_host_version_zero(self):
        failure = ValueError("boom")
        calls = []

        def copy_batch(payloads):
            calls.append(list(payloads))
            raise failure

        q = MirrorQueue(copy_batch, max_pending=4, batch_size=2)
        self.addCleanup(_close_quietly, q)
        self.assertEqual(q.submit("a"), 1)
        self.assertEqual(q.submit("b"), 2)
        with self.assertRaises(RuntimeError) as ctx:
            q.wait(1)
        self.assertIs(ctx.exception.__cause__, failure)
        self.assertEqual(q.host_version, 0)
        self.assertEqual(q.submitted_version, 2)
        self.assertEqual(q.pending, 2)
        self.assertTrue(calls)
        self.assertLessEqual({p for batch in calls for p in batch}, {"a", "b"})
        with self.assertRaises(RuntimeError) as ctx:
            q.close()
        self.assertIs(ctx.exception.__cause__, failure)
        self.assertFalse(q._thread.is_alive())

    def test_payload_not_retained_after_completion(self):
        class Payload:
            pass

        copied = []

        def copy_batch(payloads):
            copied.extend(payloads)

        q = MirrorQueue(copy_batch, max_pending=4, batch_size=2)
        self.addCleanup(q.close)
        payload = Payload()
        ref = weakref.ref(payload)
        self.assertEqual(q.submit(payload), 1)
        del payload
        q.wait(1)
        # Drop the callback's own reference; the queue must hold none.
        copied.clear()
        gc.collect()
        self.assertIsNone(ref())
        self.assertEqual(q.pending, 0)
        self.assertEqual(q.host_version, 1)

    def test_constructor_validation_and_read_only_properties(self):
        with self.assertRaises(TypeError):
            MirrorQueue(None)
        for kwargs in (
            {"max_pending": 0},
            {"max_pending": -1},
            {"max_pending": True},
            {"max_pending": 1.5},
            {"batch_size": 0},
            {"batch_size": -2},
            {"batch_size": False},
            {"batch_size": 2.5},
        ):
            with self.assertRaises(ValueError):
                MirrorQueue(lambda payloads: None, **kwargs)
        q = MirrorQueue(lambda payloads: None)
        self.addCleanup(q.close)
        for name in ("submitted_version", "host_version", "pending"):
            with self.assertRaises(AttributeError):
                setattr(q, name, 5)
        self.assertEqual((q.submitted_version, q.host_version, q.pending), (0, 0, 0))

    def test_count_only_batch_flush_and_retirement(self):
        with self.assertRaises(ValueError):
            MirrorQueue(list, batch_delay_s=0.1, coalesce_until_full=True)
        batches = []
        done = threading.Event()

        def copy(items):
            batches.append(items)
            done.set()

        q = MirrorQueue(copy, batch_size=4, coalesce_until_full=True)
        self.addCleanup(q.close)
        for i in range(3):
            q.submit(i)
        self.assertFalse(done.wait(0.05))
        q.submit(3)
        self.assertTrue(done.wait(5))  # no consumer wakeup
        q.wait(4)
        q.submit(4)
        q.wait(5)
        q.submit(5)
        q.submit(6, flush=True)
        q.wait(7)
        q.submit(7)
        q.close()
        self.assertEqual(batches, [[0, 1, 2, 3], [4], [5, 6], [7]])
        self.assertEqual(q.host_version, 8)

    def test_batch_delay_groups_until_batch_size(self):
        batches = []

        def copy_batch(payloads):
            batches.append(list(payloads))

        q = MirrorQueue(copy_batch, max_pending=8, batch_size=4, batch_delay_s=30.0)
        self.addCleanup(q.close)
        started = time.monotonic()
        self.assertEqual([q.submit(p) for p in ("a", "b", "c")], [1, 2, 3])
        self.assertEqual((q.submitted_version, q.host_version, q.pending), (3, 0, 3))
        self.assertEqual(batches, [])  # Below batch_size, deadline far away.
        self.assertEqual(q.submit("d"), 4)
        q.wait(4)
        self.assertEqual(batches, [["a", "b", "c", "d"]])
        self.assertEqual((q.host_version, q.pending), (4, 0))
        self.assertLess(time.monotonic() - started, 5.0)

    def test_wait_flush_max_pending_and_close_bypass_deadline(self):
        # wait(version) flushes a held batch.
        batches = []
        q = MirrorQueue(
            lambda payloads: batches.append(list(payloads)),
            max_pending=8,
            batch_size=8,
            batch_delay_s=30.0,
        )
        self.addCleanup(q.close)
        self.assertEqual(q.submit("a"), 1)
        self.assertEqual(batches, [])
        started = time.monotonic()
        q.wait(1)
        self.assertEqual(batches, [["a"]])
        self.assertEqual((q.host_version, q.pending), (1, 0))
        self.assertLess(time.monotonic() - started, 5.0)

        # submit(flush=True) flushes this and earlier held payloads.
        batches = []
        q = MirrorQueue(
            lambda payloads: batches.append(list(payloads)),
            max_pending=8,
            batch_size=8,
            batch_delay_s=30.0,
        )
        self.addCleanup(q.close)
        self.assertEqual([q.submit("a"), q.submit("b")], [1, 2])
        self.assertEqual(batches, [])
        started = time.monotonic()
        self.assertEqual(q.submit("c", flush=True), 3)
        q.wait(3)
        self.assertEqual(batches, [["a", "b", "c"]])
        self.assertEqual((q.host_version, q.pending), (3, 0))
        self.assertLess(time.monotonic() - started, 5.0)

        # Reaching max_pending flushes without wait or flush.
        copied = threading.Event()
        batches = []

        def copy_capacity(payloads):
            batches.append(list(payloads))
            copied.set()

        q = MirrorQueue(copy_capacity, max_pending=2, batch_size=8, batch_delay_s=30.0)
        self.addCleanup(q.close)
        self.assertEqual([q.submit("a"), q.submit("b")], [1, 2])
        self.assertTrue(copied.wait(5.0))
        q.wait(2)
        self.assertEqual(batches, [["a", "b"]])
        self.assertEqual((q.host_version, q.pending), (2, 0))

        # close() drains a held batch promptly.
        landed = []

        def copy_close(payloads):
            landed.extend(payloads)

        q = MirrorQueue(copy_close, max_pending=8, batch_size=8, batch_delay_s=30.0)
        self.assertEqual(q.submit("a"), 1)
        self.assertEqual(landed, [])
        started = time.monotonic()
        q.close()
        self.assertEqual(landed, ["a"])
        self.assertEqual((q.host_version, q.pending), (1, 0))
        self.assertLess(time.monotonic() - started, 5.0)

    def test_batch_delay_deadline_makes_progress(self):
        copied = threading.Event()
        batches = []

        def copy_batch(payloads):
            batches.append(list(payloads))
            copied.set()

        q = MirrorQueue(copy_batch, max_pending=8, batch_size=8, batch_delay_s=0.05)
        self.addCleanup(q.close)
        self.assertEqual([q.submit("a"), q.submit("b")], [1, 2])
        # Neither batch_size, max_pending, flush, wait nor close fires here.
        self.assertTrue(copied.wait(5.0))
        q.wait(2)
        self.assertEqual(batches, [["a", "b"]])
        self.assertEqual((q.host_version, q.pending), (2, 0))

    def test_constructor_rejects_invalid_batch_delay(self):
        for bad in (
            -1,
            -0.5,
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            "1",
            None,
        ):
            with self.assertRaises(ValueError):
                MirrorQueue(lambda payloads: None, batch_delay_s=bad)
        q = MirrorQueue(lambda payloads: None, batch_delay_s=0)
        self.addCleanup(q.close)
        self.assertEqual(q.submit("a"), 1)
        q.wait(1)
        self.assertEqual((q.host_version, q.pending), (1, 0))


if __name__ == "__main__":
    unittest.main()
