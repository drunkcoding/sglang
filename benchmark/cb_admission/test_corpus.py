"""Validate request coverage and pooled metrics without a model."""

import json
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

c = runpy.run_path(str(Path(__file__).with_name("corpus.py")))


class TestCorpus(unittest.TestCase):
    def test_medium_is_low_without_probing_or_fallback(self):
        tok = Mock()
        tok.apply_chat_template.return_value = [1]
        body = dict(
            thinking_enabled=True, reasoning_effort="medium", messages=[], max_tokens=2
        )
        rows = [dict(body=body), dict(body=dict(body, thinking_enabled=False))]
        self.assertEqual(c["encode"](rows, tok), ([[1], [1]], "low"))
        first, second = tok.apply_chat_template.call_args_list
        self.assertEqual(first.kwargs["reasoning_effort"], "low")
        self.assertFalse(second.kwargs["enable_thinking"])
        self.assertNotIn("reasoning_effort", second.kwargs)
        self.assertEqual(body["reasoning_effort"], "medium")
        tok.apply_chat_template.side_effect = ValueError("unsupported effort")
        with self.assertRaisesRegex(ValueError, "unsupported effort"):
            c["encode"](rows, tok)
        self.assertEqual(tok.apply_chat_template.call_count, 3)

    def test_reference_effort(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "det1.json"
            for value in ("high", None):
                path.write_text(json.dumps(dict(effort=value, requests={})))
                with self.assertRaisesRegex(ValueError, "Regenerate"):
                    c["load_reference"](path, "low")
            path.write_text(json.dumps(dict(effort="low", requests={})))
            self.assertEqual(c["load_reference"](path, "low"), {})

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
                effort="low",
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
