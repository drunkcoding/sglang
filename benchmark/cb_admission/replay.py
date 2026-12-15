"""Replay interleaved Qwen4 requests in one fresh SGLang engine per arm."""

import argparse
import asyncio
import hashlib
import json
import os
import time
from pathlib import Path


def digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def model_check(model):
    from collections import Counter

    import torch
    from safetensors import safe_open

    import sglang

    assert (
        Path(sglang.__file__)
        .resolve()
        .is_relative_to(Path(__file__).resolve().parents[2] / "python/sglang")
    )
    assert torch.cuda.device_count() == 4
    base = Path(model)
    cfg = json.loads((base / "config.json").read_text())
    text = cfg.get("text_config", cfg)
    assert not (text.get("quantization_config") or cfg.get("quantization_config"))
    index = json.loads((base / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    dtypes = Counter()
    for f in sorted(set(index.values())):
        with safe_open(str(base / f), framework="pt", device="cpu") as shard:
            for k in shard.keys():
                if k.endswith(".weight"):
                    dtypes[shard.get_slice(k).get_dtype()] += 1
    print(
        "MODEL",
        cfg.get("architectures"),
        text.get("model_type"),
        len(set(index.values())),
        dtypes,
        flush=True,
    )
    assert dtypes["BF16"] > 0 and set(dtypes) <= {"BF16", "F32"}


def inputs(tokenizer, requests):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer, trust_remote_code=False)
    with open(requests) as f:
        body = json.loads(next(line for line in f if line.strip()))["body"]
    ids = list(
        tok.apply_chat_template(
            body["messages"],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
            enable_thinking=bool(body.get("thinking_enabled", False)),
            reasoning_effort="high",
        )
    )
    assert 4096 <= len(ids) < 7500
    return {
        "anchor": ids,
        "small": ids[700:764],
        "a": ids[1000:1256],
        "b": ids[1500:1756],
        "large": ids[2000:3024],
        "warm": ids[:512] + ids[3300:3556],
    }


async def replay(engine, data):
    signals = [asyncio.Event() for _ in range(3)]
    results = {}
    origin = time.perf_counter()

    async def request(k, n):
        start = time.perf_counter()
        gen = await engine.async_generate(
            input_ids=data[k],
            sampling_params=dict(
                temperature=0, top_k=1, max_new_tokens=n, ignore_eos=True
            ),
            stream=True,
        )
        times = []
        async for out in gen:
            times.append(time.perf_counter())
            if k == "anchor":
                for step, ev in zip((4, 48, 96), signals):
                    if out["meta_info"]["completion_tokens"] >= step:
                        ev.set()
        if not times:
            raise RuntimeError(f"No stream events for {k}")
        meta = out["meta_info"]
        ids = list(out["output_ids"])
        if len(ids) != n or meta["completion_tokens"] != n:
            raise RuntimeError(f"Incomplete {k}: {len(ids)}/{n}")
        results[k] = dict(
            input=len(data[k]),
            input_hash=digest(data[k]),
            output_ids=ids,
            output_hash=digest(ids),
            cached=meta.get("cached_tokens"),
            start_s=start - origin,
            finish_s=times[-1] - origin,
            e2e_s=times[-1] - start,
            ttft_ms=1000 * (times[0] - start),
            max_stream_gap_ms=1000
            * max((b - a for a, b in zip(times, times[1:])), default=0),
            events=len(times),
        )

    async def group(i, keys):
        await signals[i].wait()
        await asyncio.gather(*(request(k, 24) for k in keys))

    await asyncio.gather(
        request("anchor", 544),
        group(0, ["small"]),
        group(1, ["a", "b"]),
        group(2, ["large", "warm"]),
    )
    if any(
        v["finish_s"] >= results["anchor"]["finish_s"]
        for k, v in results.items()
        if k != "anchor"
    ):
        raise RuntimeError("Short request waited until drain")
    elapsed = max(v["finish_s"] for v in results.values()) - min(
        v["start_s"] for v in results.values()
    )
    count = sum(len(v["output_ids"]) for v in results.values())
    return dict(
        e2e_s=elapsed,
        output_tokens=count,
        output_tps=count / elapsed,
        qps=len(results) / elapsed,
        requests=results,
    )


def configure_matmul(deterministic):
    """Set before importing SGLang. The batch-invariant module reads these once."""
    if deterministic:
        # The SM120 TP4 BF16 replay failed in a DeepGEMM JIT for N=16.
        # Keep the invariant Triton path for every matched deterministic arm.
        os.environ["SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM"] = "0"
        os.environ["SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT"] = "0"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--requests", required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=[
            "check",
            "off1",
            "off2",
            "det1",
            "det2",
            "B0",
            "Bdet",
            "A1",
            "B1",
            "B2",
            "A2",
        ],
        required=True,
    )
    parser.add_argument("--deterministic", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--corpus", action="store_true")
    mode.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    if args.stage == "check":
        model_check(args.model)
        return
    configure_matmul(args.deterministic)
    import sglang as sgl

    if args.corpus or args.sample:
        import corpus
        from transformers import AutoTokenizer

        if not args.deterministic:
            raise ValueError(
                "Use the same deterministic configuration for all corpus stages"
            )
        rows = corpus.load(args.requests)
        if args.sample:
            rows = [rows[i] for i in corpus.PILOT.values()]
        prompts, effort = corpus.encode(
            rows, AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=False)
        )
        print("CORPUS", len(rows), effort, flush=True)
        data = (
            dict(zip(corpus.PILOT, prompts))
            if args.sample
            else {k: prompts[i] for k, i in corpus.PILOT.items()}
        )
    else:
        data = inputs(args.tokenizer, args.requests)
    opts = {}
    if args.stage.startswith("B"):
        opts.update(cb_decode_horizon_tokens=512, min_prefill_compute_tokens=512)
    if args.deterministic:
        opts["enable_deterministic_inference"] = True
    print("SETTINGS", args.stage, opts, flush=True)
    engine = sgl.Engine(
        model_path=args.model,
        tokenizer_path=args.tokenizer,
        tp_size=4,
        dp_size=1,
        attn_dp_size=1,
        language_model_only=True,
        context_length=corpus.CONTEXT if args.corpus else 8192,
        max_running_requests=corpus.CONCURRENCY if args.corpus else 8,
        mem_fraction_static=0.83,
        cuda_graph_backend_decode="disabled",
        cuda_graph_backend_prefill="disabled",
        disable_overlap_schedule=True,
        dtype="bfloat16",
        attention_backend="triton",
        mamba_ssm_dtype="bfloat16",
        mamba_radix_cache_strategy="extra_buffer",
        mamba_track_interval=128,
        max_mamba_cache_size=1024 if args.corpus else 128,
        ple_offload_embedding=True,
        ple_offload_backend="pinned",
        chunked_prefill_size=2048,
        random_seed=42,
        incremental_streaming_output=False,
        stream_interval=1,
        **opts,
    )

    try:

        def once():
            return engine.loop.run_until_complete(
                asyncio.wait_for(replay(engine, data), timeout=280)
            )

        warm = once()
        if not engine.flush_cache().success:
            raise RuntimeError("Warmup cache flush failed")
        if args.corpus and args.stage in {"A1", "B1", "B2", "A2"}:
            with (args.results / (args.stage + ".jsonl")).open("x") as out:
                report = engine.loop.run_until_complete(
                    corpus.measure(engine, rows, prompts, out)
                )
            report.update(
                stage=args.stage,
                source=corpus.SOURCE,
                inputs_hash=corpus.digest(prompts),
                effort=effort,
                concurrency=corpus.CONCURRENCY,
                warmup_s=warm["e2e_s"],
                options=opts,
            )
            with (args.results / (args.stage + ".summary")).open("x") as out:
                print(json.dumps(report, allow_nan=False), file=out)
            print(
                "RESULT", args.stage, report["e2e_s"], report["output_tps"], flush=True
            )
            return
        result = once()
        result.update(
            stage=args.stage,
            invariant_mm="triton" if args.deterministic else "default",
            options=opts,
            warmup_s=warm["e2e_s"],
            warmup_hashes={k: v["output_hash"] for k, v in warm["requests"].items()},
        )
        args.results.mkdir(parents=True, exist_ok=True)
        with (args.results / (args.stage + ".json")).open("x") as out:
            json.dump(result, out)
        print("RESULT", args.stage, result["e2e_s"], result["output_tps"], flush=True)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
