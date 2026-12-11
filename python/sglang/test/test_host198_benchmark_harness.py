"""Unit tests for host198 8x RTX PRO 5000 SM120 A/B Benchmark Suite."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

WORK_ROOT = pathlib.Path("/tmp/sglang-batchgen-dsv41-offline")
for _p in (WORK_ROOT / "benchmarks", WORK_ROOT / "overlay"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bench_host198_dsv41_ced_vs_baseline as bench


class TestHost198BenchmarkHarness(unittest.TestCase):
    def test_analytical_and_mock_sim_ab_metrics(self) -> None:
        report = bench.run_suite(
            mode="mock-sim",
            arms=("baseline_v4", "fullstack_v41_fp4", "ced_v41_fp4"),
            num_requests=256,
            prompt_len=4096,
            output_len=256,
            straggler_fraction=0.10,
            host_kv_pool_gib=128.0,
        )
        by_arm = {r["arm"]: r for r in report["results"]}
        v4 = by_arm["baseline_v4"]
        fp4 = by_arm["fullstack_v41_fp4"]
        ced = by_arm["ced_v41_fp4"]

        # Exact KV byte footprints & 128 GiB 4K prompt capacities:
        # - baseline_v4: 137,438,953,472 // (4096 * 1630) = 20,585
        # - fullstack_v41_fp4: 137,438,953,472 // (4096 * 890) = 37,700 (137438953472 // 3645440)
        # - ced_v41_fp4: 137,438,953,472 // (3840 * 890) = 40,215 (tail [3840,4096) retained as IDs)
        self.assertEqual(v4["kv_bytes_per_token"], 1630)
        self.assertEqual(fp4["kv_bytes_per_token"], 890)
        self.assertEqual(ced["kv_bytes_per_token"], 890)
        self.assertEqual(v4["host_dram_4k_prompt_capacity"], 20585)
        self.assertEqual(fp4["host_dram_4k_prompt_capacity"], 37701)
        self.assertEqual(ced["host_dram_4k_prompt_capacity"], 40215)
        self.assertAlmostEqual(
            fp4["host_dram_4k_prompt_capacity"] / v4["host_dram_4k_prompt_capacity"],
            1630 / 890,
            places=2,
        )

        # Phase-1 HBM liberation: 19.5 GB/GPU freed -> 156.0 GB across 8x RTX PRO 5000
        self.assertEqual(v4["phase1_gpu_weights_gb_per_gpu"], 39.0)
        self.assertEqual(ced["phase1_gpu_weights_gb_per_gpu"], 19.5)
        self.assertEqual(ced["freed_phase1_hbm_gb_cluster"], 156.0)

        # Monotonic throughput ordering: CED V41_FP4 > Full-Stack V41_FP4 > Baseline V4
        self.assertGreater(fp4["output_tok_per_s"], v4["output_tok_per_s"])
        self.assertGreater(ced["output_tok_per_s"], fp4["output_tok_per_s"])
        self.assertGreater(ced["speedup_vs_baseline_v4"], 1.25)

        # Mock-sim wave diagnostics
        diag = report["mock_sim_diagnostics"]
        self.assertIsNotNone(diag)
        self.assertEqual(diag["completed_requests"], 256)
        self.assertGreater(diag["encoder_prefill_tokens"], 0)
        self.assertGreater(diag["replay_extend_tokens"], 0)
        self.assertGreater(diag["decoded_tokens"], 0)

    def test_cli_json_report_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            out_json = pathlib.Path(tmpd) / "report.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(WORK_ROOT / "benchmarks/bench_host198_dsv41_ced_vs_baseline.py"),
                    "--mode",
                    "dry-run-analytical",
                    "--num-requests",
                    "512",
                    "--prompt-len",
                    "4096",
                    "--output-len",
                    "512",
                    "--output-json",
                    str(out_json),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("ced_v41_fp4", proc.stdout)
            payload = json.loads(out_json.read_text())
            self.assertEqual(len(payload["results"]), 3)


if __name__ == "__main__":
    unittest.main()
