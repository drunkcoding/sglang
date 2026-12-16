"""Replay historical prompt and completion lengths with generation-triggered arrivals."""

import asyncio
import functools
import json
import operator
import os
import statistics
import sys
import time
from pathlib import Path

import corpus
from replay import digest, replay


def select(rows):
    def nearest(target, n):
        return sorted(
            sorted(
                range(len(rows)),
                key=lambda i: abs(rows[i]["usage"]["completion_tokens"] - target),
            )[:n]
        )

    short, long = nearest(1024, 64), nearest(10240, 32)
    waves = [long[i * 4 : i * 4 + 4] + short[i * 8 : i * 8 + 8] for i in range(8)]
    if (
        len(set(short + long)) != 96
        or not all(0 < rows[k]["usage"]["completion_tokens"] <= 1536 for k in short)
        or not all(rows[k]["usage"]["completion_tokens"] > 1536 for k in long)
    ):
        raise ValueError("Bad length distribution")
    return waves


async def measure(engine, items, root, stage):
    rows = {}
    waves = [asyncio.Event() for _ in range(8)]
    waves[0].set()
    origin = time.perf_counter()

    async def one(index, ids, n, pulse):
        begin = time.perf_counter()
        response = await engine.async_generate(
            input_ids=ids,
            rid=f"T-{index}",
            sampling_params={
                "temperature": 0,
                "top_k": 1,
                "max_new_tokens": n,
                "ignore_eos": True,
            },
            stream=pulse,
        )
        if pulse:
            async for chunk in response:
                count = chunk["meta_info"]["completion_tokens"]
                if count % 192 == 0 and count // 192 < 8:
                    waves[count // 192].set()
                if count % 1024 == 0:
                    print(
                        "PROGRESS",
                        stage,
                        count,
                        round(time.perf_counter() - origin, 2),
                        flush=True,
                    )
            response = chunk
        end = time.perf_counter()
        m = response["meta_info"]
        generated = response["output_ids"]
        if (
            len(generated) != n
            or m["completion_tokens"] != n
            or m["prompt_tokens"] != len(ids)
            or m["num_retractions"]
        ):
            raise RuntimeError(f"Unexpected output length or retraction on {index}")
        rows[index] = {
            "start": begin,
            "finish": end,
            "e2e": end - begin,
            "input": len(ids),
            "tokens": n,
            "cached": m["cached_tokens"],
            "input_hash": digest(ids),
            "output_hash": digest(generated),
        }

    async def wave(i):
        await waves[i].wait()
        print("WAVE", stage, i, round(time.perf_counter() - origin, 3), flush=True)
        await asyncio.gather(
            *(one(*items[j], j == 0) for j in range(i * 12, (i + 1) * 12))
        )

    await asyncio.gather(*(wave(i) for i in range(8)))
    start = min(r["start"] for r in rows.values())
    elapsed = max(r["finish"] for r in rows.values()) - start
    short = [r for r in rows.values() if r["tokens"] <= 1536]
    if len(short) != 64 or len(rows) != 96:
        raise RuntimeError("Incomplete sample")
    return {
        "stage": stage,
        "rows": rows,
        "e2e": elapsed,
        "short_done": max(r["finish"] for r in short) - start,
        "short_mean": statistics.mean(r["e2e"] for r in short),
        "short_p95": statistics.quantiles(
            [r["e2e"] for r in short], n=100, method="inclusive"
        )[94],
        "tps": sum(r["tokens"] for r in rows.values()) / elapsed,
        "cached": sum(r["cached"] for r in rows.values()),
    }


def main():
    import sglang as sgl
    from transformers import AutoTokenizer

    stage = sys.argv[1]
    root = Path(os.environ["CB_OUT"])
    requests = corpus.load(os.environ["CB_REQUESTS"])
    tokenizer = AutoTokenizer.from_pretrained(
        os.environ["CB_TOKENIZER"], trust_remote_code=False
    )
    encoded, effort = corpus.encode(
        [requests[i] for i in corpus.PILOT.values()], tokenizer
    )
    prompts = dict(zip(corpus.PILOT, encoded))
    ref = json.loads(Path(os.environ["CB_REFERENCE"]).read_text())["requests"]
    if not all(digest(x) == ref[k]["input_hash"] for k, x in prompts.items()):
        raise RuntimeError("Input hash mismatch")
    indices = functools.reduce(operator.iadd, select(requests), [])
    encoded, effort = corpus.encode([requests[i] for i in indices], tokenizer)
    items = [
        (i, x, requests[i]["usage"]["completion_tokens"])
        for i, x in zip(indices, encoded, strict=True)
    ]
    if any(len(x) + n > 20480 for i, x, n in items):
        raise ValueError("Input too long")
    print(
        "PLAN",
        len(items),
        sum(len(x) for i, x, n in items),
        sum(n for i, x, n in items),
        effort,
        flush=True,
    )
    engine = sgl.Engine(
        model_path=os.environ["CB_MODEL"],
        tokenizer_path=os.environ["CB_TOKENIZER"],
        tp_size=4,
        dp_size=1,
        attn_dp_size=1,
        language_model_only=True,
        context_length=20480,
        max_running_requests=128,
        max_mamba_cache_size=None,
        mem_fraction_static=0.83,
        cuda_graph_backend_decode="disabled",
        cuda_graph_backend_prefill="disabled",
        disable_overlap_schedule=True,
        dtype="bfloat16",
        attention_backend="triton",
        mamba_ssm_dtype="bfloat16",
        mamba_radix_cache_strategy="extra_buffer",
        mamba_track_interval=128,
        ple_offload_embedding=True,
        ple_offload_backend="pinned",
        chunked_prefill_size=2048,
        random_seed=42,
        enable_deterministic_inference=True,
        incremental_streaming_output=False,
        stream_interval=1,
        log_level="info",
        decode_log_interval=128,
        cb_decode_horizon_tokens=512,
        min_prefill_compute_tokens=2048,
    )
    try:
        warm = engine.loop.run_until_complete(replay(engine, prompts))
        if not engine.flush_cache().success:
            raise RuntimeError("Flush failed")
        r = engine.loop.run_until_complete(
            asyncio.wait_for(measure(engine, items, root, stage), timeout=1600)
        )
        r.update(warm_s=warm["e2e_s"], effort=effort, policy=os.environ["TAIL_ARM"])
        if r["policy"] == "delay":
            events = [
                json.loads(l)
                for l in Path(os.environ["TAIL_EVENTS"]).read_text().splitlines()
            ]
            if events[-1]["event"] != "resume" or len(events[-1]["rows"]) != 32:
                raise RuntimeError("Tail release invariant failed")
            r["max_pause"] = events[-1]["t"] - events[0]["t"]
        with (root / f"{stage}.json").open("x") as f:
            json.dump(r, f, indent=2)
        print(
            "RESULT",
            stage,
            r["e2e"],
            r["tps"],
            r["short_done"],
            r.get("max_pause"),
            flush=True,
        )
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
