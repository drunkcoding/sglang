"""Saturate the engine-selected row limit with complete Qwen requests."""

import argparse
import asyncio
import json
import re
import statistics
import time
from collections import Counter
from pathlib import Path

import corpus
from compare import LENGTHS
from replay import digest


def limits(text):
    rows = re.findall(
        r"max_total_num_tokens=(\d+), chunked_prefill_size=.*?max_running_requests=(\d+), context_len=",
        text,
    )
    if not rows or len(set(rows)) != 1:
        raise RuntimeError(f"No unique scheduler capacity: {rows}")
    return tuple(map(int, rows[0]))


async def cohort(engine, prompts, copies, reference, root, stage, window):
    async def single(i, name):
        start = time.perf_counter()
        n = LENGTHS[name]
        out = await engine.async_generate(
            input_ids=prompts[name],
            sampling_params=dict(
                temperature=0, top_k=1, ignore_eos=True, max_new_tokens=n
            ),
            stream=False,
            cache_salt=f"copy-{i}",
        )
        stop = time.perf_counter()
        meta = out["meta_info"]
        ids = out["output_ids"]
        if (
            len(ids) != n
            or meta["completion_tokens"] != n
            or meta["prompt_tokens"] != len(prompts[name])
        ):
            raise RuntimeError("Token accounting mismatch")
        return dict(
            i=i,
            name=name,
            start=start,
            stop=stop,
            generated=n,
            prompt=len(prompts[name]),
            cached=meta["cached_tokens"],
            sequence=ids,
            match=digest(ids) == reference[name]["output_hash"],
        )

    records = await asyncio.gather(
        *(single(i, k) for i in range(copies) for k in prompts)
    )
    elapsed = max(r["stop"] for r in records) - min(r["start"] for r in records)
    generated = sum(r["generated"] for r in records)
    # Reference by (copy index, prompt), not by arrival order.
    seqs = {f"{r['i']}-{r['name']}": r["sequence"] for r in records}
    file = root / f"{stage}-{window}.tokens"
    with file.open("x") as f:
        json.dump(seqs, f, separators=(",", ":"))
    baseline = (
        None
        if stage == "off1"
        else json.loads((root / "off1-timed.tokens").read_text())
    )
    if baseline is None:
        baseline = seqs
    if set(baseline) != set(seqs):
        raise ValueError("cohort mismatch")
    diffs = Counter()
    for key, ids in seqs.items():
        if len(ids) != len(baseline[key]):
            raise ValueError("length mismatch")
        for pos, (a, b) in enumerate(zip(ids, baseline[key])):
            if a != b:
                diffs[pos] += 1
                break
    return dict(
        equal_by_position=None if stage == "off1" else len(seqs) - sum(diffs.values()),
        divergence_positions=diffs.most_common(8),
        cross_match_by_prompt=dict(Counter(r["name"] for r in records if r["match"])),
        distinct_by_prompt={
            k: len({digest(r["sequence"]) for r in records if r["name"] == k})
            for k in prompts
        },
        requests=len(records),
        elapsed=elapsed,
        output=generated,
        output_tps=generated / elapsed,
        qps=len(records) / elapsed,
        input=sum(r["prompt"] for r in records),
        cached=sum(r["cached"] for r in records),
        matched=sum(r["match"] for r in records),
        median_s=statistics.median(r["stop"] - r["start"] for r in records),
    )


async def horizon_probe(engine, prompts):
    # The first token comes from prefill. Each request then needs 512 decodes.
    async def single(name, ids):
        response = await engine.async_generate(
            input_ids=ids,
            sampling_params=dict(
                temperature=0, top_k=1, ignore_eos=True, max_new_tokens=513
            ),
            stream=False,
            cache_salt=f"horizon-{name}",
        )
        m = response["meta_info"]
        if (
            len(response["output_ids"]) != 513
            or m["completion_tokens"] != 513
            or m["prompt_tokens"] != len(ids)
            or m["cached_tokens"]
        ):
            raise RuntimeError("Unexpected horizon probe token counts")
        return m["num_retractions"]

    return await asyncio.gather(*(single(k, v) for k, v in prompts.items()))


def check_horizon(text, prompts, pool, cap, counts):
    total = sum(map(len, prompts.values()))
    batches = [
        int(n)
        for n in re.findall(r"Decode batch(?: \[\d+\])?, #running-req: (\d+)", text)
    ]
    if cap < len(prompts) or not total <= pool < total + 512 * len(prompts):
        raise RuntimeError(
            "Probe must fit prompts but exhaust KV before 512 simultaneous steps"
        )
    if (
        len(counts) != len(prompts)
        or any(n != 0 for n in counts)
        or "KV cache pool is full" in text
    ):
        raise RuntimeError(f"Unexpected retraction counts: {counts}")
    if sum(batches) != 512 * len(prompts) or not 1 < max(batches) < len(prompts):
        raise RuntimeError("Incomplete decode coverage or no admission backpressure")
    return dict(
        pool=pool,
        input_tokens=total,
        peak=max(batches),
        decode_steps=len(batches),
        row_steps=sum(batches),
        retractions=counts,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "control",
            "forced",
            "horizon",
            "off1",
            "off2",
            "Bdet",
            "A1",
            "B1",
            "B2",
            "A2",
        ],
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--requests", required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--cap", type=int)
    args = parser.parse_args()
    if args.cap is not None and args.cap <= 0:
        parser.error("--cap must be positive")
    from transformers import AutoTokenizer

    import sglang as sgl

    stage = args.stage
    root = args.results
    log = root / f"{stage}.log"
    requests = corpus.load(args.requests)
    rows = [requests[i] for i in corpus.PILOT.values()]
    encoded, effort = corpus.encode(
        rows,
        AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=False),
    )
    prompts = dict(zip(corpus.PILOT, encoded))
    ref = json.loads(args.reference.read_text())["requests"]
    if not all(digest(x) == ref[k]["input_hash"] for k, x in prompts.items()):
        raise RuntimeError("Input hash mismatch")
    opts = (
        dict(cb_decode_horizon_tokens=512, min_prefill_compute_tokens=2048)
        if stage.startswith("B")
        else dict(min_prefill_compute_tokens=0)
    )
    if stage == "horizon":
        opts.update(cb_decode_horizon_tokens=512, max_total_tokens=16384)
    engine = sgl.Engine(
        model_path=args.model,
        tokenizer_path=args.tokenizer,
        tp_size=4,
        dp_size=1,
        attn_dp_size=1,
        language_model_only=True,
        context_length=8192,
        max_running_requests=args.cap,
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
        decode_log_interval=1,
        **opts,
    )
    try:
        tokens, cap = limits(log.read_text(errors="replace"))
        if stage in ("control", "forced"):
            from recovery import probe

            probe(engine, prompts, log, root, stage)
            return
        if stage == "horizon":
            offset = log.stat().st_size
            counts = engine.loop.run_until_complete(horizon_probe(engine, prompts))
            with log.open("rb") as f:
                f.seek(offset)
                text = f.read().decode(errors="replace")
            report = check_horizon(text, prompts, tokens, cap, counts)
            (root / "horizon.json").write_text(json.dumps(report))
            print("HORIZON", json.dumps(report), flush=True)
            return
        plan = root / "plan.json"
        if stage == "off1":
            with plan.open("x") as f:
                json.dump(
                    dict(copies=(2 * cap + 5) // 6, initial_cap=cap, effort=effort), f
                )
        settings = json.loads(plan.read_text())
        copies = settings["copies"]
        if (
            cap != settings["initial_cap"]
            or (args.cap is not None and cap != args.cap)
            or settings["effort"] != effort
        ):
            raise RuntimeError(f"Unexpected cap {cap}")
        print("CAPACITY", stage, cap, tokens, copies, effort, flush=True)
        report = dict(
            stage=stage, cap=cap, tokens=tokens, copies=copies, effort=effort, opts=opts
        )
        for window in ("warm", "timed"):
            offset = log.stat().st_size
            r = engine.loop.run_until_complete(
                cohort(engine, prompts, copies, ref, root, stage, window)
            )
            with log.open("rb") as f:
                f.seek(offset)
                text = f.read().decode(errors="replace")
            batches = list(
                map(
                    int,
                    re.findall(r"Decode batch(?: \[\d+\])?, #running-req: (\d+)", text),
                )
            )
            if not batches:
                raise RuntimeError("No decode batch observations")
            r.update(
                peak=max(batches),
                mean=statistics.mean(batches),
                decode_steps=len(batches),
                at_cap=batches.count(cap),
                retractions=len(
                    re.findall(
                        "KV cache pool is full|retract requests|retracted.*requests",
                        text,
                        re.I,
                    )
                ),
            )
            report[window] = r
            (root / f"{stage}.json").write_text(json.dumps(report))
            print("METRICS", stage, window, json.dumps(r), flush=True)
            if (
                window == "timed"
                and stage != "off1"
                and r["equal_by_position"] != r["requests"]
            ):
                raise RuntimeError("Divergence from matched-capacity control")
            if window == "timed" and r["peak"] != cap:
                raise RuntimeError("Did not saturate admission cap")
            if window == "warm" and not engine.flush_cache().success:
                raise RuntimeError("Cache flush failed")
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
