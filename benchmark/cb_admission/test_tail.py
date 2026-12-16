import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tail import select


class TailTests(unittest.TestCase):
    def test_unique_waves_by_measured_length(self):
        data = [
            {"usage": {"completion_tokens": n}, "body": {"max_tokens": 65536}}
            for n in (list(range(980, 1060)) + [5000] * 45 + list(range(10220, 10260)))
        ]
        waves = select(data)
        self.assertEqual(len(waves), 8)
        self.assertEqual(len({i for wave in waves for i in wave}), 96)
        for wave in waves:
            lens = [data[i]["usage"]["completion_tokens"] for i in wave]
            self.assertTrue(all(n > 10000 for n in lens[:4]))
            self.assertTrue(all(n < 1100 for n in lens[4:]))
        with self.assertRaises(ValueError):
            select(data[:80])

    def test_delay_until_quota(self):
        import os
        import sys

        import tail_policy

        class Batch:
            def __init__(self, rows):
                self.reqs = rows

            def is_empty(self):
                return not self.reqs

            def filter_batch(self, reqs_to_exclude):
                self.reqs = [r for r in self.reqs if r not in reqs_to_exclude]

        def req(i, n):
            return SimpleNamespace(
                rid=f"T-{i}",
                output_ids=range(n),
                inflight_steps=0,
                seqlen=n + 3,
                kv=SimpleNamespace(kv_committed_len=n + 2, holds_kv=True),
            )

        module = SimpleNamespace(
            KeyedReqList=lambda _: [],
            ListKind=SimpleNamespace(TAIL_PARKED=1),
            move=lambda rows, dest: dest.extend(rows),
        )
        scheduler = SimpleNamespace(running_reqs=[], _build_ready_decode_batch=Batch)
        with (
            patch.dict(
                sys.modules,
                {"sglang.srt.managers.scheduler_components.request_list": module},
            ),
            patch.dict(os.environ, {"TAIL_ARM": "delay"}),
            patch.object(tail_policy, "record") as record,
        ):
            active = Batch([req(i, 1536 if i < 32 else 500) for i in range(96)])
            self.assertEqual(len(tail_policy.schedule(scheduler, active).reqs), 64)
            self.assertEqual(len(scheduler._tail_parked), 32)
            self.assertEqual(len(tail_policy.schedule(scheduler, active).reqs), 64)
            merged = tail_policy.schedule(scheduler, Batch([]))
            self.assertEqual(len(merged.reqs), 32)
            self.assertIs(tail_policy.schedule(scheduler, merged), merged)
            self.assertEqual(
                [c.args[1] for c in record.call_args_list], ["park", "resume"]
            )
