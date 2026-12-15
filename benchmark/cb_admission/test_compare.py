"""CPU-only tests for the replay gates."""

import os
import runpy
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

module = runpy.run_path(str(Path(__file__).with_name("compare.py")))
compare = module["compare"]


def sample(stage, seconds):
    return dict(
        stage=stage,
        options=dict(cb_decode_horizon_tokens=512, min_prefill_compute_tokens=512)
        if stage.startswith("B")
        else {},
        requests={
            key: dict(output_ids=[1] * n, input_hash=key, cached=0, ttft_ms=5)
            for key, n in module["LENGTHS"].items()
        },
        e2e_s=seconds,
        warmup_s=10,
        output_tokens=664,
    )


class TestComparison(unittest.TestCase):
    def test_deterministic_matmul_configuration(self):
        configure = runpy.run_path(str(Path(__file__).with_name("replay.py")))[
            "configure_matmul"
        ]
        keys = (
            "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM",
            "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT",
        )
        with patch.dict(os.environ, dict.fromkeys(keys, "1")):
            configure(False)
            self.assertEqual([os.environ[k] for k in keys], ["1", "1"])
            configure(True)
            self.assertEqual([os.environ[k] for k in keys], ["0", "0"])

        pair = [sample(stage, 1) for stage in ("det1", "Bdet")]
        for record in pair:
            record["options"]["enable_deterministic_inference"] = True
            record["invariant_mm"] = "triton"
        self.assertTrue(compare(pair)["consistent"])
        pair[1]["invariant_mm"] = "default"
        with self.assertRaisesRegex(ValueError, "matmul"):
            compare(pair)

    def test_aggregate_denominator(self):
        samples = [
            sample(name, t)
            for name, t in zip(("off1", "A1", "B1", "B2", "A2"), (90, 10, 8, 10, 12))
        ]
        result = compare(samples)
        self.assertAlmostEqual(result["gain_pct"], 100 * (22 / 18 - 1))
        self.assertAlmostEqual(result["A"]["output_tps"], 1328 / 22)
        self.assertAlmostEqual(result["B"]["qps"], 12 / 18)
        changed = deepcopy(samples)
        changed[2]["requests"]["small"]["output_ids"][3] = 4
        bad = compare(changed)
        self.assertEqual(bad["first_diff_zero_based"], {"B1": {"small": 3}})
        self.assertNotIn("gain_pct", bad)

    def test_fail_closed(self):
        for field, value in (("input_hash", "other"), ("output_ids", [])):
            second = sample("off2", 2)
            second["requests"]["a"][field] = value
            with self.assertRaises(ValueError):
                compare([sample("off1", 1), second])
        second = sample("off2", 2)
        second["options"]["enable_deterministic_inference"] = True
        with self.assertRaises(ValueError):
            compare([sample("off1", 1), second])


if __name__ == "__main__":
    unittest.main()
