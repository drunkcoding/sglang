"""Validate request coverage and pooled metrics without a model."""

import runpy
import unittest
from pathlib import Path

c = runpy.run_path(str(Path(__file__).with_name("corpus.py")))


class TestCorpus(unittest.TestCase):
    def test_coverage_and_rates(self):
        rows = [
            dict(
                index=i, start=i, end=i + 2, finish="stop", input=8, output=3, cached=2
            )
            for i in range(2)
        ]
        result = c["summarize"](rows, 2)
        self.assertEqual(result["e2e_s"], 3)
        self.assertEqual(result["output_tps"], 2)
        self.assertEqual(result["uncached_input_tps"], 4)
        with self.assertRaises(ValueError):
            c["summarize"]([rows[0], rows[0]], 2)
        rows[1]["finish"] = "abort"
        with self.assertRaises(ValueError):
            c["summarize"](rows, 2)

    def test_variable_lengths(self):
        reports = [
            dict(
                stage=k,
                source=c["SOURCE"],
                effort="medium",
                inputs_hash="fixed",
                concurrency=192,
                requests=1361,
                e2e_s=t,
                output_tokens=n,
            )
            for k, t, n in [
                ("A1", 1, 3000),
                ("B1", 3, 4000),
                ("B2", 2, 6000),
                ("A2", 3, 5000),
            ]
        ]
        self.assertEqual(c["aggregate"](reports)["gain_pct"], 0)
        reports[2]["inputs_hash"] = "different"
        with self.assertRaises(ValueError):
            c["aggregate"](reports)


if __name__ == "__main__":
    unittest.main()
