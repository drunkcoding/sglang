import json
import tempfile
import unittest
from pathlib import Path

from knee import SIZES, plan
from knee_report import plateau, summarize


class SweepTest(unittest.TestCase):
    def test_sustained(self):
        rows = [{"n": i, "tps": v} for i, v in enumerate([100, 88, 93, 95, 99, 97])]
        self.assertEqual(plateau(rows, 0.90), 2)
        self.assertEqual(plateau(rows, 0.95), 3)
        self.assertIsNone(plateau(rows, 0.99))

    def test_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls = list(plan())
            (root / "calls.jsonl").write_text(
                "".join(
                    json.dumps(
                        {"cycle": c, "key": k, "n": n, "output_hash": k, "e2e_ms": 40}
                    )
                    + "\n"
                    for c, k, n in calls
                )
            )
            for i in range(4):
                events = [
                    {
                        "rank": i,
                        "rows": n,
                        "batch": 1,
                        "ms": i + 1 if c else 1000,
                        "SM_UTIL": 50,
                        "ANY_TENSOR_UTIL": 20,
                        "DRAM_BW_UTIL": 30,
                    }
                    for c, k, n in calls
                ]
                path = root / f"rank{i}.jsonl"
                path.write_text("".join(json.dumps(e) + "\n" for e in events))
            rows = summarize(root)
            self.assertEqual(len(rows), len(SIZES))
            self.assertTrue(
                all(r["samples"] == 15 and r["tps"] == 250 * r["n"] for r in rows)
            )
            path.write_text(path.read_text().split("\n", 1)[1])
            with self.assertRaises(ValueError):
                summarize(root)
