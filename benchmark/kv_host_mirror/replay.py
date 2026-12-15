"""Replay one request on an isolated deployment and validate probe logs.

The isolated deployment copy must wrap ``ModelRunner.forward`` with
``observe_forward`` from this directory. All model, tokenizer and request paths
are provided on the command line; ``--probe-dir`` (or ``KV_PROBE_DIR``) must be
a fresh log directory and the written probe records are validated after the
run: all 8 ranks, extend and decode phases, verified rows, every layer the
model config expects including the first and last, finite non-negative slack,
no missing steps, decode steps equal to ``completion_tokens - 1``, chunked
prefill extend tokens summing to the prompt size with no extend after decode,
and no rank disagreement. Missing probe data fails the run. No warmup request
is issued or measured.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

_RANKS = 8
_PHASES = ("extend", "decode")
_QWEN_ATTENTION_TYPES = frozenset(
    {"attention", "full_attention", "qwen_sparse_attention", "indexed_attention"}
)
_RECORD_KEYS = (
    "rank",
    "step",
    "phase",
    "slack_ms",
    "hidden",
    "tokens",
    "bytes",
    "verified",
)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("qwen", "deepseek"), required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--request-file", required=True)
    parser.add_argument(
        "--probe-dir",
        default=None,
        help="Fresh probe log directory (defaults to $KV_PROBE_DIR).",
    )
    parser.add_argument("--max-new-tokens", type=int, default=16)
    return parser.parse_args(argv)


def _fresh_probe_dir(raw):
    if not raw:
        raise RuntimeError("--probe-dir or KV_PROBE_DIR is required")
    path = Path(raw)
    if path.exists():
        if not path.is_dir():
            raise RuntimeError(f"probe directory is not a directory: {path}")
        if any(path.iterdir()):
            raise RuntimeError(f"probe directory is not fresh: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _load_body(path):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            return json.loads(line)["body"]
    raise RuntimeError(f"request file has no request: {path}")


def _positive_int(value, what):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise RuntimeError(f"invalid {what}: {value!r}")
    return value


def _load_expected_layers(model, model_dir):
    path = Path(model_dir) / "config.json"
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"cannot load model config {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise RuntimeError(f"invalid model config {path}: expected an object")
    if model == "qwen":
        text = config.get("text_config")
        if not isinstance(text, dict):
            raise RuntimeError(f"invalid Qwen config {path}: missing text_config")
        layer_types = text.get("layer_types")
        if layer_types is not None:
            if not isinstance(layer_types, list) or not layer_types:
                raise RuntimeError(f"invalid Qwen layer_types in {path}")
            expected = set()
            for index, layer_type in enumerate(layer_types):
                if not isinstance(layer_type, str):
                    raise RuntimeError(
                        f"invalid Qwen layer type {layer_type!r} at {index} in {path}"
                    )
                if layer_type in _QWEN_ATTENTION_TYPES:
                    expected.add(index)
            count = text.get("num_hidden_layers")
            if count is not None:
                count = _positive_int(count, f"Qwen num_hidden_layers in {path}")
                if count != len(layer_types):
                    raise RuntimeError(
                        f"Qwen num_hidden_layers {count} does not match "
                        f"layer_types length {len(layer_types)} in {path}"
                    )
        else:
            count = _positive_int(
                text.get("num_hidden_layers"), f"Qwen num_hidden_layers in {path}"
            )
            interval = _positive_int(
                text.get("full_attention_interval"),
                f"Qwen full_attention_interval in {path}",
            )
            expected = {index for index in range(count) if (index + 1) % interval == 0}
    else:
        from sglang.srt.configs.deepseek_v41 import normalize_deepseek_v41_config

        try:
            normalized = normalize_deepseek_v41_config(config)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"invalid DeepSeek config {path}: {exc}") from exc
        count = _positive_int(
            normalized.get("num_hidden_layers"),
            f"DeepSeek num_hidden_layers in {path}",
        )
        expected = set(range(count))
    if not expected:
        raise RuntimeError(f"missing expected attention layers in {path}")
    return expected


def _encode_request(model, tok, body):
    if model == "qwen":
        return list(
            tok.apply_chat_template(
                body["messages"],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
                enable_thinking=bool(body.get("thinking_enabled", False)),
                reasoning_effort="high",
            )
        )
    from sglang.srt.parser.deepseek_recipe_renderer import DeepSeekRecipe

    return list(
        DeepSeekRecipe.from_hf_tokenizer("dsv41", tok).encode(
            {"messages": body["messages"], "thinking": False}
        )
    )


def _config(args):
    qwen = args.model == "qwen"
    config = dict(
        model_path=args.model_dir,
        tokenizer_path=args.tokenizer_dir,
        tp_size=_RANKS,
        language_model_only=True,
        context_length=8192,
        max_running_requests=8,
        mem_fraction_static=0.83,
        cuda_graph_backend_decode="disabled",
        cuda_graph_backend_prefill="disabled",
        disable_overlap_schedule=True,
    )
    if qwen:
        config.update(
            dtype="bfloat16",
            attention_backend="triton",
            mamba_ssm_dtype="bfloat16",
            mamba_radix_cache_strategy="extra_buffer",
            mamba_track_interval=128,
            max_mamba_cache_size=128,
            ple_offload_embedding=True,
            ple_offload_backend="pinned",
        )
    else:
        # Keep attention TP8 but make moe_tp_size 1 so the DeepSeek MoE
        # partition (2304 // 1) stays 128-aligned for MXFP4 CUTLASS.
        config["ep_size"] = _RANKS
    return config


def _read_records(probe_dir):
    files = sorted(probe_dir.glob("*.jsonl"))
    if not files:
        raise RuntimeError(f"missing probe data in {probe_dir}")
    records = []
    for path in files:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"invalid JSONL at {path}:{number}") from exc
    if not records:
        raise RuntimeError(f"missing probe data in {probe_dir}")
    return records


def _parse_slack(record, rank, expected_layers):
    slack = record["slack_ms"]
    if not isinstance(slack, dict) or not slack:
        raise RuntimeError(f"rank {rank} step {record['step']} has no slack layers")
    parsed = {}
    for key, value in slack.items():
        try:
            layer = int(key)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"rank {rank} has invalid layer key {key!r}") from exc
        if layer in parsed:
            raise RuntimeError(f"rank {rank} has duplicate layer {layer}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RuntimeError(
                f"rank {rank} layer {layer} slack is not numeric: {value!r}"
            )
        value = float(value)
        if not math.isfinite(value):
            raise RuntimeError(
                f"rank {rank} step {record['step']} layer {layer} slack is not "
                f"finite: {value!r}"
            )
        parsed[layer] = value
    first, last = min(expected_layers), max(expected_layers)
    for label, layer in (("first", first), ("last", last)):
        if layer not in parsed:
            raise RuntimeError(
                f"rank {rank} step {record['step']} is missing {label} layer "
                f"{layer}; got {sorted(parsed)}"
            )
    return parsed


def _report_deadline(values, misses):
    print(
        "KV_OBSERVED",
        "late",
        sum(value < 0 for value, *_ in values),
        "min_slack_rank_step_layer",
        min(values) if values else None,
        flush=True,
    )
    rank, phase, step = misses[0]
    raise RuntimeError(f"layer deadline missed on rank {rank} {phase} step {step}")


def _validate(records, expected_layers, prompt_tokens, completion_tokens):
    if not records:
        raise RuntimeError("missing probe data")
    prompt_tokens = _positive_int(prompt_tokens, "prompt size")
    completion_tokens = _positive_int(completion_tokens, "completion_tokens")
    expected = set()
    for layer in expected_layers:
        if isinstance(layer, bool) or not isinstance(layer, int) or layer < 0:
            raise RuntimeError(f"invalid expected layer {layer!r}")
        if layer in expected:
            raise RuntimeError(f"duplicate expected layer {layer}")
        expected.add(layer)
    if not expected:
        raise RuntimeError("missing expected layers")

    by_rank = {}
    misses = []
    for record in records:
        if not isinstance(record, dict):
            raise RuntimeError(f"invalid probe record: {record!r}")
        for key in _RECORD_KEYS:
            if key not in record:
                raise RuntimeError(f"probe record missing {key!r}: {record!r}")
        rank = record["rank"]
        if isinstance(rank, bool) or not isinstance(rank, int):
            raise RuntimeError(f"invalid rank {rank!r}")
        step = record["step"]
        if isinstance(step, bool) or not isinstance(step, int):
            raise RuntimeError(f"rank {rank} has invalid step {step!r}")
        if record["phase"] not in _PHASES:
            raise RuntimeError(f"unexpected phase {record['phase']!r}")
        if record["hidden"] is not True:
            misses.append((rank, record["phase"], step))
        if isinstance(record["tokens"], bool) or not isinstance(record["tokens"], int):
            raise RuntimeError(f"rank {rank} has invalid tokens {record['tokens']!r}")
        if record["tokens"] <= 0:
            raise RuntimeError(f"rank {rank} has no mirrored tokens")
        if isinstance(record["bytes"], bool) or not isinstance(record["bytes"], int):
            raise RuntimeError(f"rank {rank} has invalid bytes {record['bytes']!r}")
        if record["bytes"] <= 0:
            raise RuntimeError(f"rank {rank} has no mirrored bytes")
        if not isinstance(record["verified"], bool):
            raise RuntimeError(f"rank {rank} has non-bool verified flag")
        by_rank.setdefault(rank, []).append(record)

    if set(by_rank) != set(range(_RANKS)):
        raise RuntimeError(f"incomplete rank coverage: {sorted(by_rank)}")

    expected_decode = completion_tokens - 1
    reference = None
    values = []
    for rank in range(_RANKS):
        rows = by_rank[rank]
        steps = [record["step"] for record in rows]
        if len(set(steps)) != len(steps):
            raise RuntimeError(f"rank {rank} has duplicate steps: {sorted(steps)}")
        ordered = sorted(steps)
        if ordered != list(range(ordered[0], ordered[0] + len(ordered))):
            raise RuntimeError(f"rank {rank} has missing steps: {ordered}")
        step_map = {}
        for record in rows:
            slack = _parse_slack(record, rank, expected)
            layers = frozenset(slack)
            if layers != expected:
                raise RuntimeError(
                    f"layer coverage mismatch on rank {rank} step {record['step']}: "
                    f"missing {sorted(expected - layers)}, "
                    f"extra {sorted(layers - expected)}"
                )
            for layer, value in slack.items():
                values.append((value, rank, record["step"], layer))
            step_map[record["step"]] = (
                record["phase"],
                record["tokens"],
                record["bytes"],
                record["verified"],
            )
        phases = {record["phase"] for record in rows}
        for phase in _PHASES:
            if phase not in phases:
                raise RuntimeError(f"rank {rank} missing {phase} phase")
            if not any(
                record["phase"] == phase and record["verified"] is True
                for record in rows
            ):
                raise RuntimeError(f"rank {rank} {phase} phase was not verified")
        decode_steps = sum(record["phase"] == "decode" for record in rows)
        if decode_steps != expected_decode:
            raise RuntimeError(
                f"rank {rank} has {decode_steps} decode steps, expected "
                f"{expected_decode} (completion_tokens={completion_tokens})"
            )
        extend_tokens = 0
        seen_decode = False
        for record in sorted(rows, key=lambda row: row["step"]):
            if record["phase"] == "decode":
                seen_decode = True
            else:
                if seen_decode:
                    raise RuntimeError(
                        f"rank {rank} has an extend step after decode at step "
                        f"{record['step']}"
                    )
                extend_tokens += record["tokens"]
        if extend_tokens != prompt_tokens:
            raise RuntimeError(
                f"rank {rank} extend tokens {extend_tokens} != prompt size "
                f"{prompt_tokens}"
            )
        if reference is None:
            reference = step_map
        elif step_map != reference:
            raise RuntimeError(
                f"rank {rank} disagrees with rank 0 on steps/phases/layers"
            )

    if misses:
        _report_deadline(values, misses)
    for value, rank, step, layer in values:
        if value < 0:
            raise RuntimeError(
                f"rank {rank} step {step} layer {layer} slack is not finite "
                f"non-negative: {value!r}"
            )
    if not values:
        raise RuntimeError("missing slack samples")
    return values, expected


def main(argv=None):
    args = _parse_args(argv)
    probe_dir = _fresh_probe_dir(args.probe_dir or os.environ.get("KV_PROBE_DIR"))
    os.environ["KV_PROBE_DIR"] = str(probe_dir)
    body = _load_body(args.request_file)
    expected_layers = _load_expected_layers(args.model, args.model_dir)

    import sglang as sgl
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir, trust_remote_code=False)
    input_ids = _encode_request(args.model, tok, body)
    engine = sgl.Engine(**_config(args))
    try:
        result = engine.generate(
            input_ids=list(input_ids),
            sampling_params={
                "max_new_tokens": args.max_new_tokens,
                "temperature": body["temperature"],
                "top_p": body["top_p"],
            },
        )
        completion_tokens = result["meta_info"]["completion_tokens"]
        print(
            "KV_RESULT",
            args.model,
            "prompt",
            len(input_ids),
            "output",
            completion_tokens,
            flush=True,
        )
    finally:
        engine.shutdown()

    records = _read_records(probe_dir)
    values, expected_layers = _validate(
        records, expected_layers, len(input_ids), completion_tokens
    )
    minimum = min(values)
    print(
        "KV_RESULT",
        args.model,
        "rank_steps",
        len(records),
        "layer_samples",
        len(values),
        "late",
        sum(value < 0 for value, *_ in values),
        "min_slack_rank_step_layer",
        minimum,
        "layers",
        sorted(expected_layers),
        flush=True,
    )


if __name__ == "__main__":
    main()
