"""Gate exact token equality and pool output tokens over complete E2E windows."""

import argparse
import json
import math
from pathlib import Path

LENGTHS = dict(anchor=544, a=24, b=24, small=24, large=24, warm=24)


def compare(records):
    first = records[0]
    differences = {}
    rows = {}
    for r in records:
        stage = r["stage"]
        if r.get("effort") != first.get("effort"):
            raise ValueError("unmatched reasoning effort")
        if stage in rows or set(r["requests"]) != set(LENGTHS):
            raise ValueError("duplicate stage or missing requests")
        det = r["options"].get("enable_deterministic_inference", False)
        expected = {"enable_deterministic_inference": True} if det else {}
        expected["min_prefill_compute_tokens"] = 0
        policy = r.get("invariant_mm", "default")
        allowed = ("runtime", "triton") if det else ("default",)
        if policy not in allowed or policy != first.get("invariant_mm", "default"):
            raise ValueError("unmatched batch-invariant matmul configuration")
        if stage.startswith("B"):
            expected.update(
                cb_decode_horizon_tokens=512, min_prefill_compute_tokens=2048
            )
        if r["options"] != expected or det != first["options"].get(
            "enable_deterministic_inference", False
        ):
            raise ValueError("unmatched settings")
        total = 0
        for key, n in LENGTHS.items():
            ref = first["requests"][key]
            req = r["requests"][key]
            if req["input_hash"] != ref["input_hash"] or len(req["output_ids"]) != n:
                raise ValueError("input or completion length mismatch")
            total += n
            for i, (a, b) in enumerate(zip(ref["output_ids"], req["output_ids"])):
                if a != b:
                    differences.setdefault(stage, {})[key] = i
                    break
        elapsed = r["e2e_s"]
        if not math.isfinite(elapsed) or elapsed <= 0 or total != r["output_tokens"]:
            raise ValueError("invalid denominator or token count")
        rows[stage] = dict(
            e2e_s=elapsed,
            output_tps=total / elapsed,
            qps=len(LENGTHS) / elapsed,
            output_tokens=total,
            cached=sum(x["cached"] or 0 for x in r["requests"].values()),
            warmup_s=r["warmup_s"],
            small_ttft_ms=r["requests"]["small"]["ttft_ms"],
        )
    report = dict(
        reference=first["stage"],
        effort=first.get("effort"),
        rows=rows,
        first_diff_zero_based=differences,
        consistent=not differences,
    )
    if not differences and [r["stage"] for r in records][-4:] == [
        "A1",
        "B1",
        "B2",
        "A2",
    ]:
        for arm in "AB":
            pair = [rows[arm + i] for i in "12"]
            duration = sum(p["e2e_s"] for p in pair)
            report[arm] = dict(
                total_s=duration,
                mean_s=duration / 2,
                output_tps=sum(p["output_tokens"] for p in pair) / duration,
                qps=12 / duration,
            )
        report["gain_pct"] = 100 * (
            report["B"]["output_tps"] / report["A"]["output_tps"] - 1
        )
        report["throughput_improved"] = (
            report["B"]["output_tps"] > report["A"]["output_tps"]
        )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("stages", nargs="+")
    args = p.parse_args()
    records = []
    for stage in args.stages:
        r = json.loads((args.directory / (stage + ".json")).read_text())
        if r["stage"] != stage:
            raise ValueError("stage identity mismatch")
        records.append(r)
    report = compare(records)
    print(json.dumps(report, allow_nan=False))
    if not report["consistent"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
