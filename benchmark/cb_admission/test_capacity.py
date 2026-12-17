"""CPU tests for the capacity replay, without an engine or request data."""

import asyncio
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
with patch.object(sys, "path", [str(HERE), *sys.path]):
    replay = runpy.run_path(str(HERE / "capacity.py"))


class Engine:
    def __init__(self, different=False):
        self.different = different

    async def async_generate(self, input_ids, sampling_params, stream, cache_salt):
        n = sampling_params["max_new_tokens"]
        ids = [1] * n
        if cache_salt == "copy-1" and n == 544:
            ids[3] = 3 if self.different else 2
        return {
            "output_ids": ids,
            "meta_info": dict(
                prompt_tokens=len(input_ids), completion_tokens=n, cached_tokens=0
            ),
        }


class TestCapacity(unittest.TestCase):
    def test_coverage_and_distinct_references(self):
        prompts = {key: [5] for key in replay["LENGTHS"]}
        ref = {
            key: dict(output_hash=replay["digest"]([1] * n))
            for key, n in replay["LENGTHS"].items()
        }
        with tempfile.TemporaryDirectory() as root:
            for stage in ("off1", "off2", "Bdet"):
                result = asyncio.run(
                    replay["cohort"](
                        Engine(stage == "Bdet"),
                        prompts,
                        2,
                        ref,
                        Path(root),
                        stage,
                        "timed",
                    )
                )
                self.assertEqual(result["matched"], 11)
                self.assertEqual(result["requests"], 12)
                self.assertEqual(result["output"], 1328)
                self.assertEqual(
                    result["equal_by_position"],
                    {"off1": None, "off2": 12, "Bdet": 11}[stage],
                )
                self.assertEqual(
                    result["divergence_positions"], [(3, 1)] if stage == "Bdet" else []
                )

    def test_startup_limit(self):
        line = "max_total_num_tokens=2136640, chunked_prefill_size=2048, max_prefill_tokens=16384, max_running_requests=634, context_len=8192"
        self.assertEqual(replay["limits"](line), (2136640, 634))
        with self.assertRaises(RuntimeError):
            replay["limits"](line + "\n" + line.replace("634, context", "630, context"))
        with self.assertRaises(RuntimeError):
            replay["limits"]("max_running_requests=8")


class TestHorizon(unittest.TestCase):
    def test_pressure_and_coverage(self):
        check = replay["check_horizon"]
        prompts = {k: range(2500) for k in range(6)}
        text = (
            "Decode batch, #running-req: 5\n" * 512
            + "Decode batch, #running-req: 1\n" * 512
        )
        ok = [0] * 6
        report = check(text, prompts, 16384, 6, ok)
        self.assertEqual(report["row_steps"], 3072)
        for log, pool, counts in [
            (text, 16384, [0] * 5 + [1]),
            (text, 16384, [None] * 6),
            (text, 20000, ok),
            (text[50:], 16384, ok),
            (text + "KV cache pool is full", 16384, ok),
            ("Decode batch, #running-req: 6\n" * 512, 16384, ok),
        ]:
            with self.assertRaises(RuntimeError):
                check(log, prompts, pool, 6, counts)


if __name__ == "__main__":
    unittest.main()
