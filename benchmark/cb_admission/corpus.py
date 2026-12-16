"""Qwen4 request corpus validation and end-to-end engine measurements."""

import asyncio
import hashlib
import json
import math
import time
from pathlib import Path

SOURCE = "532cdccda184b9fd88a80a8bd949cd3ff32f0ec97a4f0980fd1436f92d3a5bea"
COUNT = 1361
MEDIUM_EFFORT = "low"
# Full prompts, including all three non-thinking requests.
PILOT = dict(anchor=0, small=67, a=1, b=2, large=405, warm=829)
CONCURRENCY = 192
CONTEXT = 81920


def load(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE:
        raise ValueError("Qwen4 corpus SHA256 mismatch")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != COUNT or len({r["id"] for r in rows}) != COUNT:
        raise ValueError("Incomplete corpus or duplicate IDs")
    for r in rows:
        body = r["body"]
        if body["model"] != "qwen4-35b-a3b" or body["stream"] or "ignore_eos" in body:
            raise ValueError("Unexpected request contract")
    return rows


def effective_effort(body):
    if not body.get("thinking_enabled", False):
        return None
    effort = body.get("reasoning_effort")
    return MEDIUM_EFFORT if effort == "medium" else effort


def render(body, tokenizer):
    thinking = bool(body.get("thinking_enabled", False))
    kwargs = {"enable_thinking": thinking}
    effort = effective_effort(body)
    if effort is not None:
        kwargs["reasoning_effort"] = effort
    return list(
        tokenizer.apply_chat_template(
            body["messages"],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
            **kwargs,
        )
    )


def load_reference(path, effort):
    record = json.loads(Path(path).read_text())
    if record.get("effort") != effort:
        raise ValueError(f"Regenerate det1.json with reasoning effort {effort}")
    return record["requests"]


def encode(rows, tokenizer):
    inputs = []
    for row in rows:
        body = row["body"]
        ids = render(body, tokenizer)
        if not ids or len(ids) + body["max_tokens"] > CONTEXT:
            raise ValueError("Request outside context budget")
        inputs.append(ids)
    efforts = {effective_effort(row["body"]) for row in rows}
    efforts.discard(None)
    return inputs, next(iter(efforts), None) if len(efforts) <= 1 else "mixed"


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def summarize(records, expected=COUNT):
    if len(records) != expected or {r["index"] for r in records} != set(
        range(expected)
    ):
        raise ValueError("Incomplete or duplicated requests")
    elapsed = max(r["end"] for r in records) - min(r["start"] for r in records)
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("Invalid cohort duration")
    times = sorted(r["end"] - r["start"] for r in records)
    for r in records:
        if (
            r["finish"] not in ("stop", "length")
            or r["output"] <= 0
            or not 0 <= r["cached"] <= r["input"]
        ):
            raise ValueError("Invalid completion")
    generated = sum(r["output"] for r in records)
    prompt = sum(r["input"] for r in records)
    cached = sum(r["cached"] for r in records)
    return dict(
        requests=expected,
        e2e_s=elapsed,
        output_tokens=generated,
        input_tokens=prompt,
        cached_tokens=cached,
        output_tps=generated / elapsed,
        input_tps=prompt / elapsed,
        uncached_input_tps=(prompt - cached) / elapsed,
        qps=expected / elapsed,
        p50_s=times[math.ceil(0.5 * expected) - 1],
        p95_s=times[math.ceil(0.95 * expected) - 1],
        length_stops=sum(r["finish"] == "length" for r in records),
    )


async def measure(engine, rows, inputs, output):
    limit = asyncio.Semaphore(CONCURRENCY)

    async def one(i):
        async with limit:
            body = rows[i]["body"]
            params = dict(
                temperature=body["temperature"],
                top_p=body["top_p"],
                max_new_tokens=body["max_tokens"],
                sampling_seed=42 + i,
            )
            t = time.perf_counter()
            value = await engine.async_generate(
                input_ids=inputs[i], sampling_params=params, stream=False
            )
            end = time.perf_counter()
            meta = value["meta_info"]
            ids = value["output_ids"]
            if meta["prompt_tokens"] != len(inputs[i]) or meta[
                "completion_tokens"
            ] != len(ids):
                raise ValueError("Token accounting mismatch")
            record = dict(
                index=i,
                start=t,
                end=end,
                input=len(inputs[i]),
                output=len(ids),
                cached=meta["cached_tokens"],
                finish=meta["finish_reason"]["type"],
                input_hash=digest(inputs[i]),
                output_hash=digest(ids),
            )
            output.write(json.dumps(record) + "\n")
            output.flush()
            return record

    records = await asyncio.gather(*(one(i) for i in range(len(rows))))
    return summarize(records)


def aggregate(reports):
    if [r["stage"] for r in reports] != ["A1", "B1", "B2", "A2"]:
        raise ValueError("Expected ABBA order")
    if (
        len(
            {
                (r["source"], r["effort"], r["inputs_hash"], r["concurrency"])
                for r in reports
            }
        )
        != 1
    ):
        raise ValueError("Incomparable workloads")
    if any(r["requests"] != COUNT or r["source"] != SOURCE for r in reports):
        raise ValueError("Incomplete corpus")
    out = {}
    for arm in ("A", "B"):
        pair = [r for r in reports if r["stage"].startswith(arm)]
        seconds = sum(r["e2e_s"] for r in pair)
        tokens = sum(r["output_tokens"] for r in pair)
        out[arm] = dict(
            mean_e2e_s=seconds / 2,
            output_tps=tokens / seconds,
            output_tokens=tokens,
            qps=2 * COUNT / seconds,
        )
    out["gain_pct"] = 100 * (out["B"]["output_tps"] / out["A"]["output_tps"] - 1)
    return out


if __name__ == "__main__":
    import sys

    root = Path(sys.argv[1])
    reports = [
        json.loads((root / (stage + ".summary")).read_text())
        for stage in ("A1", "B1", "B2", "A2")
    ]
    print(json.dumps(aggregate(reports), allow_nan=False))
