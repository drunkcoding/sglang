"""Single-request, cold-prefix sweep. Decode and admission are excluded."""

import json
import os
import random
import time
from pathlib import Path

SIZES = (
    32,
    64,
    96,
    128,
    192,
    256,
    320,
    384,
    448,
    480,
    512,
    544,
    576,
    640,
    768,
    896,
    1024,
    1280,
    1536,
    1792,
    2048,
)
PROMPTS = ("anchor", "a", "b")


def plan():
    rng = random.Random(14)
    for cycle in range(6):
        pairs = [(key, n) for key in PROMPTS for n in SIZES]
        rng.shuffle(pairs)
        for key, n in pairs:
            yield cycle, key, n


def main():
    import corpus
    import sglang as sgl
    from replay import digest
    from transformers import AutoTokenizer

    root = Path(os.environ["CB_OUT"])
    model = os.environ["CB_MODEL"]
    tokenizer = os.environ["CB_TOKENIZER"]
    requests = corpus.load(os.environ["CB_REQUESTS"])
    rows = [requests[i] for i in corpus.PILOT.values()]
    encoded, effort = corpus.encode(
        rows, AutoTokenizer.from_pretrained(tokenizer, trust_remote_code=False)
    )
    prompts = dict(zip(corpus.PILOT, encoded))
    ref = json.loads(Path(os.environ["CB_REFERENCE"]).read_text())["requests"]
    if not all(digest(x) == ref[k]["input_hash"] for k, x in prompts.items()):
        raise RuntimeError("Prompt identity mismatch")
    print("EFFORT", effort, flush=True)
    engine = sgl.Engine(
        min_prefill_compute_tokens=0,
        model_path=model,
        tokenizer_path=tokenizer,
        tp_size=4,
        dp_size=1,
        attn_dp_size=1,
        language_model_only=True,
        context_length=8192,
        max_running_requests=634,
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
    )
    try:
        (root / "ready").touch(exist_ok=False)
        with (root / "calls.jsonl").open("x") as file:
            for i, (cycle, key, n) in enumerate(plan()):
                ids = prompts[key][:n]
                start = time.perf_counter()
                result = engine.loop.run_until_complete(
                    engine.async_generate(
                        input_ids=ids,
                        sampling_params={
                            "temperature": 0,
                            "top_k": 1,
                            "ignore_eos": True,
                            "max_new_tokens": 1,
                        },
                        stream=False,
                        cache_salt=f"sweep-{i}",
                    )
                )
                ms = 1000 * (time.perf_counter() - start)
                meta = result["meta_info"]
                if (
                    meta["cached_tokens"]
                    or meta["prompt_tokens"] != n
                    or meta["completion_tokens"] != 1
                ):
                    raise RuntimeError("Unexpected cache reuse or token count")
                print(
                    json.dumps(
                        {
                            "cycle": cycle,
                            "key": key,
                            "n": n,
                            "e2e_ms": ms,
                            "output_hash": digest(result["output_ids"]),
                        }
                    ),
                    file=file,
                    flush=True,
                )
                if (i + 1) % (len(SIZES) * len(PROMPTS)) == 0:
                    print("CYCLE", cycle, flush=True)
                    if not engine.flush_cache().success:
                        raise RuntimeError("Cache flush failed")
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
