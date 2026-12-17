"""Reject unmatched forward events. Report empirical knees, not roofline claims."""

import csv
import json
import math
import statistics
import sys
from pathlib import Path

from knee import SIZES, plan


def summarize(root):
    def read(name):
        return [
            json.loads(line)
            for line in (root / (name + ".jsonl")).read_text().splitlines()
        ]

    calls = read("calls")
    ranks = [read(f"rank{i}") for i in range(4)]
    if [(c["cycle"], c["key"], c["n"]) for c in calls] != list(plan()):
        raise ValueError("Incomplete or reordered sweep")
    groups = {n: [] for n in SIZES}
    seen = {}
    for call, *events in zip(calls, *ranks, strict=True):
        n = call["n"]
        for i, e in enumerate(events):
            if (e["rank"], e["batch"], e["rows"]) != (i, 1, n) or not (
                0 < e["ms"] < math.inf
            ):
                raise ValueError("Rank/shape mismatch")
        key = (call["key"], n)
        if seen.setdefault(key, call["output_hash"]) != call["output_hash"]:
            raise ValueError("One-token output divergence")
        if not call["cycle"]:
            continue
        ms = max(e["ms"] for e in events)
        row = {"ms": ms, "tps": n * 1000 / ms, "e2e_ms": call["e2e_ms"]}
        for field in ("SM_UTIL", "ANY_TENSOR_UTIL", "DRAM_BW_UTIL"):
            vals = [e[field] for e in events]
            row[field] = statistics.mean(vals) if None not in vals else None
        groups[n].append(row)
    result = []
    for n, rows in groups.items():
        out = {"n": n, "samples": len(rows)}
        for field in rows[0]:
            vals = [r[field] for r in rows]
            out[field] = statistics.median(vals) if None not in vals else None
        out["p10"], *_, out["p90"] = statistics.quantiles(
            [r["tps"] for r in rows], n=10, method="inclusive"
        )
        result.append(out)
    return result


def plateau(rows, fraction):
    cutoff = max(r["tps"] for r in rows) * fraction
    for i, r in enumerate(rows[:-2]):
        if all(s["tps"] >= cutoff for s in rows[i:]):
            return r["n"]
    return None


if __name__ == "__main__":
    root = Path(sys.argv[1])
    result = summarize(root)
    with (root / "curve.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    for fraction in (0.9, 0.95):
        print("Sustained fraction of tested peak", fraction, plateau(result, fraction))
