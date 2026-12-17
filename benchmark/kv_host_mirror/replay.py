"""Replay one request per attention-DP group and validate probe logs.

The isolated deployment copy must wrap ``ModelRunner.forward`` with
``observe_forward`` from this directory. The default is TP=8, with TP=4 available
for Qwen4 and no independent DP replicas (``dp_size=1``);
``--attn-dp-size`` selects 1, 2, 4 or 8 attention-DP groups. All model,
tokenizer and request paths are provided on the command line;
``--probe-dir`` (or ``KV_PROBE_DIR``) must be a fresh log directory and the
written probe records are validated after the run: one request is issued per
attention-DP group (same first prompt, group-specific ``rid`` and
``routed_dp_rank``) and every group is checked separately against its own
completion count. Each group must cover its attention-local ranks, extend and
decode phases, verified rows, every layer the model config expects including
the first and last, no missing/duplicate logical
request steps (gaps in the global ``forward_pass_id`` caused by idle steps for
another group are allowed), decode steps equal to that group's
``completion_tokens - 1`` with exact prompt and decode token totals, chunked
prefill extend tokens summing to the prompt size with no extend after decode,
exact attention-local rank mapping, and correct routing/request identity
without mixing group ids. Missing or misrouted probe data fails the run. By default
there is no warmup. --paired runs a mirror warmup and a control/mirror/mirror/
control sequence on the same engine with a cache flush between requests.
Paired Qwen4 uses eventual publication and verifies every byte at retirement.
It requires matching output tokens and less than 0.1% overhead in both median
decode CUDA and wall intervals. Extend and retirement cost are reported separately. Use
--layerwise or --profile-decode for the legacy per-layer deadline diagnostic.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
from pathlib import Path

_RANKS = 8
_ADP_SIZES = (1, 2, 4, 8)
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
_IDENTITY_KEYS = (
    "tp_rank",
    "dp_rank",
    "attn_dp_rank",
    "attn_tp_rank",
    "group",
    "widths",
    "rid",
)


class _Layout:
    __slots__ = (
        "tp_size",
        "dp_size",
        "ep_size",
        "attn_dp_size",
        "attn_tp_size",
        "groups",
        "mode",
        "world_ranks",
    )

    def __init__(self, attn_dp_size, world_size, ep_size):
        self.tp_size = world_size
        self.dp_size = 1
        self.ep_size = ep_size
        self.attn_dp_size = attn_dp_size
        self.attn_tp_size = world_size // attn_dp_size
        self.groups = attn_dp_size
        self.mode = "adp" if attn_dp_size > 1 else "tp"
        self.world_ranks = world_size


def _make_layout(tp_size=8, dp_size=1, attn_dp_size=1, ep_size=1):
    if isinstance(tp_size, bool) or tp_size not in (4, 8):
        raise RuntimeError(f"invalid layout: tp_size={tp_size!r} must be 4 or 8")
    if isinstance(dp_size, bool) or dp_size != 1:
        raise RuntimeError(
            "invalid layout: independent DP replicas are not supported "
            f"(dp_size={dp_size!r})"
        )
    if isinstance(attn_dp_size, bool) or attn_dp_size not in _ADP_SIZES:
        raise RuntimeError(
            f"invalid layout: attn_dp_size={attn_dp_size!r} must be one of "
            f"{list(_ADP_SIZES)}"
        )
    if tp_size % attn_dp_size:
        raise RuntimeError("attention groups must divide the world size")
    if type(ep_size) is not int or ep_size < 1 or tp_size % ep_size:
        raise RuntimeError("ep_size must be a positive divisor of the world size")
    return _Layout(attn_dp_size, tp_size, ep_size)


def _layout_from_args(args):
    world = getattr(args, "world_size", _RANKS)
    if world == 4 and args.model != "qwen":
        raise RuntimeError("The four-GPU replay is Qwen4 only")
    ep = getattr(args, "ep_size", None)
    if args.model != "qwen":
        if ep is not None and ep != world:
            raise RuntimeError("DeepSeek replay requires full expert parallelism")
        ep = world
    return _make_layout(
        world, 1, getattr(args, "attn_dp_size", 1), 1 if ep is None else ep
    )


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("qwen", "deepseek"), required=True)
    parser.add_argument(
        "--ep-size",
        type=int,
        help="MoE expert parallel width within the TP cell, independent of attention DP",
    )
    parser.add_argument("--world-size", type=int, choices=(4, 8), default=8)
    parser.add_argument(
        "--control",
        action="store_true",
        help="Time the same model without KV publication",
    )
    parser.add_argument("--paired", action="store_true", help="Run a warm ABBA pair")
    parser.add_argument(
        "--profile-decode",
        action="store_true",
        help="Run an extra instrumented mirror request after Qwen4 ABBA",
    )
    parser.add_argument(
        "--layerwise",
        action="store_true",
        help="Use the legacy per-layer deadline diagnostic in paired replay",
    )
    parser.add_argument(
        "--performance-only",
        action="store_true",
        help="Defer generated ID comparison in eventual ABBA. Keep full host byte and latency checks.",
    )
    parser.add_argument(
        "--greedy",
        action="store_true",
        help="Check paired output IDs under greedy sampling",
    )
    parser.add_argument(
        "--canonical-qsa",
        action="store_true",
        help="Greedy diagnostic only: sort selected QSA indices on both arms",
    )
    parser.add_argument(
        "--deterministic-inference",
        action="store_true",
        help="Use the engine's deterministic mode in both greedy arms",
    )
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--request-file", required=True)
    parser.add_argument(
        "--real-request-indices",
        nargs="+",
        type=int,
        help="Zero-based Qwen JSONL rows for non-greedy, unseeded performance replay",
    )
    parser.add_argument(
        "--natural-completion",
        action="store_true",
        help="Use the original output limit and check Host retirement without a latency gate",
    )
    parser.add_argument(
        "--probe-dir",
        default=None,
        help="Fresh probe log directory (defaults to $KV_PROBE_DIR).",
    )
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument(
        "--repeat-new-tokens",
        type=int,
        nargs="+",
        help="Additional complete ABBA rounds in the same engine, one length per round",
    )
    parser.add_argument(
        "--attn-dp-size",
        type=int,
        default=1,
        help="Attention-DP groups over the selected TP cell (1, 2, 4 or 8).",
    )
    args = parser.parse_args(argv)
    if args.natural_completion and not args.real_request_indices:
        parser.error("--natural-completion needs --real-request-indices")
    if args.real_request_indices and (
        not args.performance_only
        or min(args.real_request_indices) < 0
        or args.natural_completion
        and args.repeat_new_tokens
        or not args.natural_completion
        and len(args.real_request_indices) != 1 + len(args.repeat_new_tokens or [])
    ):
        parser.error("real requests require --performance-only and one index per round")
    if args.repeat_new_tokens and (
        not args.paired
        or args.profile_decode
        or args.layerwise
        or min(args.repeat_new_tokens) < 2
    ):
        parser.error("--repeat-new-tokens needs eventual --paired and lengths >= 2")
    if args.deterministic_inference and (
        not args.greedy or args.canonical_qsa or args.layerwise or args.profile_decode
    ):
        parser.error("--deterministic-inference requires plain --paired --greedy")
    if args.canonical_qsa and (
        not args.greedy or args.layerwise or args.profile_decode
    ):
        parser.error("--canonical-qsa requires eventual --paired --greedy")
    if args.greedy and (not args.paired or args.performance_only):
        parser.error("--greedy requires paired output comparison")
    if args.performance_only and (
        not args.paired or args.layerwise or args.profile_decode
    ):
        parser.error("--performance-only requires eventual --paired replay")
    if args.layerwise and not args.paired:
        parser.error("--layerwise requires --paired")
    if args.profile_decode and not args.paired:
        parser.error("--profile-decode requires --paired")
    if args.paired and (args.control or args.model != "qwen"):
        parser.error("--paired requires Qwen4 and cannot be combined with --control")
    _layout_from_args(args)
    return args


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


def _qwen_effort(body):
    # The captured API's medium tier corresponds to native Qwen4 low.
    if not body.get("thinking_enabled", False):
        return None
    effort = body.get("reasoning_effort")
    return "low" if effort == "medium" else effort


def _encode_request(model, tok, body):
    if model == "qwen":
        return list(
            tok.apply_chat_template(
                body["messages"],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
                enable_thinking=bool(body.get("thinking_enabled", False)),
                reasoning_effort=_qwen_effort(body),
            )
        )
    from sglang.srt.parser.deepseek_recipe_renderer import DeepSeekRecipe

    return list(
        DeepSeekRecipe.from_hf_tokenizer("dsv41", tok).encode(
            {"messages": body["messages"], "thinking": False}
        )
    )


def _config(args):
    layout = _layout_from_args(args)
    qwen = args.model == "qwen"
    config = dict(
        model_path=args.model_dir,
        tokenizer_path=args.tokenizer_dir,
        random_seed=42,
        tp_size=layout.tp_size,
        dp_size=layout.dp_size,
        attn_dp_size=layout.attn_dp_size,
        language_model_only=True,
        context_length=8192,
        max_running_requests=8,
        mem_fraction_static=0.83,
        cuda_graph_backend_decode="disabled",
        cuda_graph_backend_prefill="disabled",
        disable_overlap_schedule=True,
    )
    if qwen:
        if layout.ep_size > 1:
            config["ep_size"] = layout.ep_size
        if getattr(args, "deterministic_inference", False):
            config["enable_deterministic_inference"] = True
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
        # No independent DP replicas: all 8 ranks are one EP8 / MoE group and
        # moe_tp_size is 1, so DeepSeek's MoE partition (2304 // 1) stays
        # 128-aligned for MXFP4 CUTLASS.
        config["ep_size"] = layout.tp_size
        # Keep the full prompt at every layer for all attention group sizes.
        config["enable_decoder_swa_bounded_replay"] = False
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


def _group_rank_list(layout, group):
    if layout.mode == "adp":
        start = group * layout.attn_tp_size
        return list(range(start, start + layout.attn_tp_size))
    return list(range(layout.world_ranks))


def _identity_expected(layout, rank):
    """Return (group, tp_rank, attn_dp_rank, attn_tp_rank)."""
    if layout.mode == "adp":
        group = rank // layout.attn_tp_size
        return group, rank, group, rank % layout.attn_tp_size
    return 0, rank, 0, rank


def _int_field(value, what):
    if isinstance(value, bool) or not isinstance(value, int):
        raise RuntimeError(f"invalid {what}: {value!r}")
    return value


def _check_identity(record, layout, rank):
    for key in _IDENTITY_KEYS:
        if key not in record:
            raise RuntimeError(f"probe record missing {key!r}: {record!r}")
    tp_rank = _int_field(record["tp_rank"], f"rank {rank} tp_rank")
    dp_rank = record["dp_rank"]
    if dp_rank is not None:
        dp_rank = _int_field(dp_rank, f"rank {rank} dp_rank")
    attn_dp_rank = _int_field(record["attn_dp_rank"], f"rank {rank} attn_dp_rank")
    attn_tp_rank = _int_field(record["attn_tp_rank"], f"rank {rank} attn_tp_rank")
    group = _int_field(record["group"], f"rank {rank} group")
    rid = record["rid"]
    if isinstance(rid, bool) or not isinstance(rid, (str, int)):
        raise RuntimeError(f"rank {rank} invalid rid {rid!r}")
    widths = record["widths"]
    if not isinstance(widths, dict):
        raise RuntimeError(f"rank {rank} widths is not an object: {widths!r}")
    expected_widths = {
        "tp_size": layout.tp_size,
        "dp_size": layout.dp_size,
        "attn_dp_size": layout.attn_dp_size,
        "attn_tp_size": layout.attn_tp_size,
    }
    for key, expected_value in expected_widths.items():
        if key not in widths:
            raise RuntimeError(f"rank {rank} missing widths.{key}")
        value = widths[key]
        if isinstance(value, bool) or value != expected_value:
            raise RuntimeError(
                f"rank {rank} widths.{key}={value!r} != {expected_value}"
            )
    for key in ("ep_size", "moe_ep_size"):
        if _int_field(widths.get(key), f"rank {rank} widths.{key}") != layout.ep_size:
            raise RuntimeError(f"rank {rank} widths.{key} != {layout.ep_size}")
    if layout.ep_size > 1:
        moe_tp = layout.tp_size // layout.ep_size
        for key, expected in (
            ("moe_ep_rank", rank // moe_tp),
            ("moe_tp_rank", rank % moe_tp),
        ):
            if _int_field(record.get(key), key) != expected:
                raise RuntimeError(f"rank {rank} {key} != {expected}")
    expected_group, expected_tp, expected_adp, expected_atp = _identity_expected(
        layout, rank
    )
    if (
        tp_rank != expected_tp
        or attn_dp_rank != expected_adp
        or attn_tp_rank != expected_atp
        or group != expected_group
    ):
        raise RuntimeError(
            f"rank {rank} misrouted identity: tp_rank={tp_rank}, "
            f"attn_dp_rank={attn_dp_rank}, attn_tp_rank={attn_tp_rank}, "
            f"group={group}; expected tp_rank={expected_tp}, "
            f"attn_dp_rank={expected_adp}, attn_tp_rank={expected_atp}, "
            f"group={expected_group}"
        )
    if layout.mode == "adp":
        # The DP-attention controller publishes the attention-DP group id as
        # the scheduler's dp_rank even with dp_size=1; it is not a replica id.
        if dp_rank != expected_adp:
            raise RuntimeError(
                f"rank {rank} dp_rank={dp_rank!r} != attn_dp_rank="
                f"{expected_adp} for attention-DP layout"
            )
    elif dp_rank not in (None, 0):
        raise RuntimeError(
            f"rank {rank} has replica dp_rank {dp_rank!r}; independent DP "
            "replicas are not supported"
        )
    expected_rid = f"kv-probe-{expected_group}"
    if rid != expected_rid:
        raise RuntimeError(
            f"rank {rank} misrouted rid {rid!r} for group {expected_group}; "
            f"expected {expected_rid!r}"
        )


def _group_completions(value, groups):
    if isinstance(value, dict):
        if any(isinstance(k, bool) or not isinstance(k, int) for k in value):
            raise RuntimeError(f"invalid completion_tokens keys: {sorted(value)}")
        if set(value) != set(range(groups)):
            raise RuntimeError(
                f"completion_tokens groups {sorted(value)} != {list(range(groups))}"
            )
        return {
            group: _positive_int(value[group], f"completion_tokens for group {group}")
            for group in range(groups)
        }
    if isinstance(value, (list, tuple)):
        if len(value) != groups:
            raise RuntimeError(
                f"completion_tokens count {len(value)} != groups {groups}"
            )
        return {
            group: _positive_int(value[group], f"completion_tokens for group {group}")
            for group in range(groups)
        }
    count = _positive_int(value, "completion_tokens")
    return {group: count for group in range(groups)}


def _print_group_summary(report):
    values = report["values"]
    minimum = min(values) if values else None
    print(
        "KV_GROUP",
        "group",
        report["group"],
        "rid",
        report["rid"],
        "ranks",
        f"{report['ranks_present']}/{report['ranks_expected']}",
        "records",
        report["records"],
        "late",
        sum(value < 0 for value, *_ in values),
        "misses",
        len(report["misses"]),
        "min_slack_rank_step_layer",
        minimum,
        "status",
        report["status"],
        flush=True,
    )


def _validate_group(
    rank_rows, expected_ranks, expected, prompt_tokens, completion_tokens, report
):
    present = set(rank_rows)
    expected_set = set(expected_ranks)
    if present != expected_set:
        raise RuntimeError(
            f"group {report['group']} incomplete rank coverage: "
            f"expected {sorted(expected_set)}, got {sorted(present)}"
        )
    expected_decode = completion_tokens - 1
    reference = None
    reference_rank = None
    for rank in expected_ranks:
        rows = rank_rows[rank]
        steps = [record["step"] for record in rows]
        if len(set(steps)) != len(steps):
            raise RuntimeError(f"rank {rank} has duplicate steps: {sorted(steps)}")
        # Step ids come from the global forward_pass_id and may have gaps when
        # another attention-DP group ran idle steps in between; only the
        # logical request sequence below has to be complete.
        ordered = sorted(rows, key=lambda row: row["step"])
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
                report["values"].append((value, rank, record["step"], layer))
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
        decode_tokens = 0
        extend_tokens = 0
        seen_decode = False
        for record in ordered:
            if record["phase"] == "decode":
                seen_decode = True
                if record["tokens"] != 1:
                    raise RuntimeError(
                        f"rank {rank} decode step {record['step']} has "
                        f"{record['tokens']} tokens, expected 1"
                    )
                decode_tokens += record["tokens"]
            else:
                if seen_decode:
                    raise RuntimeError(
                        f"rank {rank} has an extend step after decode at step "
                        f"{record['step']}"
                    )
                extend_tokens += record["tokens"]
        if decode_tokens != expected_decode:
            raise RuntimeError(
                f"rank {rank} decode tokens {decode_tokens} != expected "
                f"{expected_decode} (completion_tokens={completion_tokens})"
            )
        if extend_tokens != prompt_tokens:
            raise RuntimeError(
                f"rank {rank} extend tokens {extend_tokens} != prompt size "
                f"{prompt_tokens}"
            )
        if reference is None:
            reference = step_map
            reference_rank = rank
        elif step_map != reference:
            raise RuntimeError(
                f"rank {rank} disagrees with rank {reference_rank} on "
                "steps/phases/layers"
            )


def _validate(records, expected_layers, prompt_tokens, completion_tokens, layout=None):
    if not records:
        raise RuntimeError("missing probe data")
    prompt_tokens = _positive_int(prompt_tokens, "prompt size")
    strict = layout is not None
    if layout is None:
        layout = _make_layout(_RANKS, 1, 1)
    elif not isinstance(layout, _Layout):
        raise RuntimeError("invalid layout")
    completions = _group_completions(completion_tokens, layout.groups)
    expected = set()
    for layer in expected_layers:
        if isinstance(layer, bool) or not isinstance(layer, int) or layer < 0:
            raise RuntimeError(f"invalid expected layer {layer!r}")
        if layer in expected:
            raise RuntimeError(f"duplicate expected layer {layer}")
        expected.add(layer)
    if not expected:
        raise RuntimeError("missing expected layers")

    by_group_rows = {group: [] for group in range(layout.groups)}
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
        if strict:
            if rank < 0 or rank >= layout.world_ranks:
                raise RuntimeError(f"invalid rank {rank!r} for layout")
            _check_identity(record, layout, rank)
            group = _identity_expected(layout, rank)[0]
        else:
            group = 0
        by_group_rows[group].append(record)

    errors = []
    all_values = []
    all_misses = []
    for group in range(layout.groups):
        expected_ranks = _group_rank_list(layout, group)
        rows = by_group_rows[group]
        rank_rows = {}
        for record in rows:
            rank_rows.setdefault(record["rank"], []).append(record)
        report = {
            "group": group,
            "rid": f"kv-probe-{group}",
            "ranks_expected": len(expected_ranks),
            "ranks_present": len(rank_rows),
            "records": len(rows),
            "values": [],
            "misses": [],
        }
        for record in rows:
            if record["hidden"] is not True:
                report["misses"].append(
                    (record["rank"], record["phase"], record["step"])
                )
        error = None
        try:
            _validate_group(
                rank_rows,
                expected_ranks,
                expected,
                prompt_tokens,
                completions[group],
                report,
            )
        except RuntimeError as exc:
            error = exc
        report["status"] = (
            "error" if error is not None else ("miss" if report["misses"] else "ok")
        )
        _print_group_summary(report)
        if error is not None:
            errors.append(error)
        all_values.extend(report["values"])
        all_misses.extend(report["misses"])

    if errors:
        raise errors[0]
    if all_misses:
        _report_deadline(all_values, all_misses)
    for value, rank, step, layer in all_values:
        if value < 0:
            raise RuntimeError(
                f"rank {rank} step {step} layer {layer} slack is not finite "
                f"non-negative: {value!r}"
            )
    if not all_values:
        raise RuntimeError("missing slack samples")
    return all_values, expected


def _probe_requests(input_ids, sampling_params, attn_dp_size):
    """One request per attention-DP group, same prompt and distinct ids."""
    requests = []
    for group in range(attn_dp_size):
        request = {
            "input_ids": list(input_ids),
            "sampling_params": dict(sampling_params),
            "rid": f"kv-probe-{group}",
        }
        if attn_dp_size > 1:
            request["routed_dp_rank"] = group
        requests.append(request)
    return requests


def _run_requests(engine, requests):
    loop = getattr(engine, "loop", None)
    if loop is None:
        raise RuntimeError("engine has no event loop")
    if loop.is_closed():
        raise RuntimeError("engine event loop is closed")
    if loop.is_running():
        raise RuntimeError("engine event loop is already running")

    async def gather_all():
        return await asyncio.gather(
            *(engine.async_generate(**request) for request in requests)
        )

    return list(loop.run_until_complete(gather_all()))


def _completion_tokens(result, group):
    if not isinstance(result, dict):
        raise RuntimeError(f"group {group} result is not a dict: {result!r}")
    meta = result.get("meta_info")
    if not isinstance(meta, dict):
        raise RuntimeError(f"group {group} result missing meta_info")
    return _positive_int(
        meta.get("completion_tokens"), f"completion_tokens for group {group}"
    )


def _paired_metrics(arms, layout):
    """Require matching work and count every rank in each measured arm."""
    samples = {}
    expected_keys = None
    for arm in ("a1", "b1", "b2", "a2"):
        rows = sorted(arms[arm], key=lambda r: (r["rank"], r["step"]))
        keys = [(r["rank"], r["phase"], r["tokens"]) for r in rows]
        if expected_keys is not None and keys != expected_keys:
            raise RuntimeError(f"unmatched paired workload in {arm}")
        expected_keys = keys
        if len({(r["rank"], r["step"]) for r in rows}) != len(rows):
            raise RuntimeError(f"duplicate paired step in {arm}")
        for r in rows:
            _check_identity(r, layout, r["rank"])
            control = arm.startswith("a")
            if bool(r.get("control")) != control:
                raise RuntimeError("wrong paired arm")
            for metric in ("forward_ms", "wall_ms"):
                value = r[metric]
                if not 0 < value < math.inf:
                    raise RuntimeError("invalid paired timer")
                samples.setdefault((r["phase"], metric, control), []).append(value)
    return {
        (phase, metric): tuple(
            statistics.median(samples[phase, metric, control])
            for control in (True, False)
        )
        for phase in _PHASES
        for metric in ("forward_ms", "wall_ms")
    }


def _decode_diagnostics(arms, outputs, layer_count):
    """Compare equal input prefixes and keep the extra timed arm out of ABBA.

    Output i is consumed on decode step i+1. Once any group differs, all
    ranks may see different MoE routing, so truncate every group together.
    This diagnostic never changes the full-sequence acceptance criteria.
    """
    order = ("a1", "b1", "b2", "a2")
    common = min(len(row) - 1 for row in outputs["a1"])
    for arm in order[1:]:
        for ref, trial in zip(outputs["a1"], outputs[arm]):
            common = min(
                common,
                next((i for i, (a, b) in enumerate(zip(ref, trial)) if a != b), common),
            )

    def medians(name, limit):
        by_rank = {}
        for row in sorted(arms[name], key=lambda r: r["step"]):
            if row["phase"] == "decode":
                by_rank.setdefault(row["rank"], []).append(row)
        return statistics.median(
            r["wall_ms"] for rows in by_rank.values() for r in rows[:limit]
        )

    profile = []
    for row in arms["profile"]:
        if row["phase"] != "decode":
            continue
        count_keys = ("publish_count", "end_count", "early_count", "fused_count")
        t = row["profile_ms"]
        if any(type(t[k]) is not int for k in count_keys):
            raise RuntimeError("invalid profile count")
        if (
            t["publish_count"] != layer_count
            or t["end_count"] != layer_count
            or t["early_count"] != len(row["compressed_timing_ms"])
            or not 0 <= t["fused_count"] <= layer_count
        ):
            raise RuntimeError("incomplete profile coverage")
        if any(not math.isfinite(v) or v < 0 for v in t.values()):
            raise RuntimeError("invalid profile measurement")
        profile.append(t)
    if not profile:
        raise RuntimeError("missing decode profile")
    # The per-call intervals are nested. Subtract them per step before
    # aggregating. finish includes the wait for outstanding model work.
    values = []
    for t in profile:
        hooks = t["publish"] + t["early"] + t["end"]
        values.append(
            dict(
                plan=t["plan"],
                owner=t["owner"],
                hooks=hooks,
                event_and_guard=hooks - t["enqueue"],
                enqueue_other=t["enqueue"] - t["fused"],
                fused=t["fused"],
                finish_wait=t["finish"],
                ready_to_copy_max=t["ready_to_copy_max"],
                fused_count=t["fused_count"],
            )
        )
    if any(v["event_and_guard"] < 0 or v["enqueue_other"] < 0 for v in values):
        raise RuntimeError("invalid nested profile intervals")
    return dict(
        common_decode_steps=common,
        wall_abba_ms=[medians(a, None) for a in order],
        common_wall_abba_ms=[medians(a, common) for a in order] if common else [],
        profile_medians={
            key: statistics.median(v[key] for v in values) for key in values[0]
        },
        by_boundary={
            label: statistics.median(group)
            for boundary, label in ((False, "ordinary"), (True, "compressed"))
            if (
                group := [
                    v["hooks"]
                    for v, t in zip(values, profile)
                    if bool(t["early_count"]) == boundary
                ]
            )
        },
        profile_steps=len(values),
    )


def _validate_eventual(rows, receipts, layout, layers, prompt_tokens, completions, arm):
    """Enforce FIFO publication, final byte checks and complete rank coverage."""
    ranks = set(range(layout.world_ranks))
    if (
        {r["rank"] for r in rows} != ranks
        or {r["rank"] for r in receipts} != ranks
        or len(receipts) != len(ranks)
    ):
        raise RuntimeError("missing or duplicate eventual rank receipts")
    max_lag = 0
    for receipt in receipts:
        rank = receipt["rank"]
        ordered = sorted(
            (r for r in rows if r["rank"] == rank), key=lambda r: r["step"]
        )
        group = _identity_expected(layout, rank)[0]
        decode = completions[group] - 1
        if (
            len({r["step"] for r in ordered}) != len(ordered)
            or decode < 1
            or len(ordered) <= decode
        ):
            raise RuntimeError("incomplete eventual steps")
        ready = 0
        for version, row in enumerate(ordered, 1):
            _check_identity(row, layout, rank)
            is_decode = version > len(ordered) - decode
            if (
                row["phase"] != ("decode" if is_decode else "extend")
                or row["tokens"] <= 0
                or (is_decode and row["tokens"] != 1)
                or row["submitted"] != version
                or not ready <= row["ready"] <= version
                or not 0 < row["forward_ms"] < math.inf
                or not 0 < row["wall_ms"] < math.inf
            ):
                raise RuntimeError("invalid eventual step or watermark")
            ready = row["ready"]
            max_lag = max(max_lag, version - ready)
        if (
            sum(r["tokens"] for r in ordered) != prompt_tokens + decode
            or receipt["tokens"] != prompt_tokens + decode
            or receipt["version"] != len(ordered)
            or receipt["rid"] != f"{arm}/kv-probe-{group}"
            or receipt["layers"] != sorted(layers)
            or receipt["verified"] is not True
            or not 0 <= receipt["drain_ms"] < math.inf
        ):
            raise RuntimeError("incomplete or unverified eventual drain")
    return max_lag


class _LatencyRegression(RuntimeError):
    """A complete paired replay missed its latency gate."""


def _run_paired(
    engine,
    probe_dir,
    layout,
    input_ids,
    params,
    layers,
    *,
    profile_decode=False,
    eventual=False,
    performance_only=False,
    seed=42,
):
    arms = {}
    outputs = {}
    if seed is not None:
        params = dict(params, sampling_seed=seed)
    sequence = ("warmup", "a1", "b1", "b2", "a2")
    if profile_decode:
        sequence += ("profile",)
    for arm in sequence:
        if arm != "warmup" and not engine.flush_cache().success:
            raise RuntimeError("cache flush failed between paired requests")
        requests = _probe_requests(input_ids, params, layout.groups)
        for req in requests:
            req["rid"] = f"{arm}/{req['rid']}"
        results = _run_requests(engine, requests)
        lengths = [_completion_tokens(r, i) for i, r in enumerate(results)]
        if lengths != [params["max_new_tokens"]] * layout.groups:
            raise RuntimeError(f"incomplete paired generation in {arm}")
        outputs[arm] = [r["output_ids"] for r in results]
        if [len(ids) for ids in outputs[arm]] != lengths:
            raise RuntimeError("missing paired output tokens")
        rows = _read_records(probe_dir / arm)
        for row in rows:
            prefix, sep, rid = row["rid"].partition("/")
            if not sep or prefix != arm:
                raise RuntimeError("misrouted paired request")
            row["rid"] = rid
        arms[arm] = rows

    # Save diagnostics even if a later check rejects a deadline or output.
    # Only a successful process exit qualifies the measured arms.
    if profile_decode:
        diagnostics = _decode_diagnostics(arms, outputs, len(layers))
        (probe_dir / "diagnostics.json").write_text(
            json.dumps(diagnostics, allow_nan=False)
        )
    for arm in ("warmup", "b1", "b2"):
        if eventual:
            receipts = _read_records(probe_dir / arm / "drained")
            lag = _validate_eventual(
                arms[arm], receipts, layout, layers, len(input_ids), lengths, arm
            )
            print(
                "KV_DRAIN",
                arm,
                "max_lag_steps",
                lag,
                "max_ms",
                max(r["drain_ms"] for r in receipts),
                flush=True,
            )
        else:
            _validate(arms[arm], layers, len(input_ids), lengths, layout=layout)
    if profile_decode:
        _validate(arms["profile"], layers, len(input_ids), lengths, layout=layout)
    metrics = _paired_metrics(arms, layout)
    for (phase, metric), (base, mirror) in metrics.items():
        print("KV_PAIR", phase, metric, base, mirror, flush=True)
    if performance_only:
        print("KV_OUTPUT_IDS deferred", flush=True)
    else:
        # Compare repeats within each mode as well as across modes. Only report
        # offsets so that private request content stays out of the diagnostics.
        mismatches = []
        for left, right in (("a1", "a2"), ("b1", "b2"), ("a1", "b1")):
            for group, (a, b) in enumerate(zip(outputs[left], outputs[right])):
                if a != b:
                    first = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
                    mismatches.append((left, right, group, first))
        print(
            "KV_OUTPUT_IDS",
            "mismatch" if mismatches else "match",
            "groups",
            layout.groups,
            "tokens",
            lengths,
            flush=True,
        )
        if mismatches:
            raise RuntimeError(f"paired output token sequences differ: {mismatches}")
    if any(
        (mirror >= base * 1.001 if eventual else mirror > base)
        for (phase, _), (base, mirror) in metrics.items()
        if not eventual or phase == "decode"
    ):
        raise _LatencyRegression("paired median latency increased")


def _repeat_paired(
    engine, root, layout, inputs, params, layers, lengths, performance_only
):
    cases = [
        (inputs, dict(params, max_new_tokens=n))
        for n in [params["max_new_tokens"], *lengths]
    ]
    return _paired_cases(engine, root, layout, layers, cases, performance_only)


def _paired_cases(engine, root, layout, layers, cases, performance_only, *, seed=42):
    """Keep each ABBA verdict, including regressions, in its own directory."""
    failures = []
    for i, (inputs, params) in enumerate(cases):
        length = params["max_new_tokens"]
        if i and not engine.flush_cache().success:
            raise RuntimeError("cache flush failed between ABBA rounds")
        directory = root / f"round-{i}-{length}"
        directory.mkdir()
        print("KV_ROUND", i, length, flush=True)
        try:
            _run_paired(
                engine,
                root,
                layout,
                inputs,
                params,
                layers,
                eventual=True,
                performance_only=performance_only,
                seed=seed,
            )
        except _LatencyRegression:
            failures.append(i)
        for arm in ("warmup", "a1", "b1", "b2", "a2"):
            (root / arm).rename(directory / arm)
    if failures:
        raise _LatencyRegression(
            f"paired median latency increased in rounds {failures}"
        )


def _real_input(tok, body, window):
    if (
        body["model"] != "qwen4-35b-a3b"
        or body["stream"] is not False
        or not isinstance(body["thinking_enabled"], bool)
        or body.get("reasoning_effort")
        != ("medium" if body["thinking_enabled"] else None)
    ):
        raise ValueError("expected a Qwen4 medium or non-thinking request")
    ids = _encode_request("qwen", tok, body)
    limit = _positive_int(body["max_tokens"], "max_tokens")
    if window is not None and not 2 <= window <= limit:
        raise ValueError("invalid measurement window")
    return ids, dict(
        temperature=body["temperature"],
        top_p=body["top_p"],
        max_new_tokens=limit if window is None else window,
    )


def _real_replay(args, tok, layout, root, layers, engine_cls):
    indices = args.real_request_indices
    selected = set(indices)
    with open(args.request_file, encoding="utf-8") as f:
        bodies = {
            i: json.loads(line)["body"] for i, line in enumerate(f) if i in selected
        }
    windows = (
        [None] * len(indices)
        if args.natural_completion
        else [args.max_new_tokens, *(args.repeat_new_tokens or [])]
    )
    cases = [_real_input(tok, bodies[i], n) for i, n in zip(indices, windows)]
    for idx, (ids, params) in zip(indices, cases):
        print(
            "KV_REAL",
            idx,
            len(ids),
            params,
            bodies[idx].get("reasoning_effort", "off"),
            "effective",
            _qwen_effort(bodies[idx]) or "off",
            flush=True,
        )
    config = _config(args)
    config.pop("random_seed", None)
    if args.natural_completion:
        config["context_length"] = max(
            8192,
            max(len(ids) + params["max_new_tokens"] for ids, params in cases) + 256,
        )
        os.environ["KV_PROBE_NATURAL_ROWS"] = str(config["context_length"])
    engine = engine_cls(**config)
    try:
        if not args.natural_completion:
            return _paired_cases(engine, root, layout, layers, cases, True, seed=None)
        for i, (ids, params) in enumerate(cases):
            if i and not engine.flush_cache().success:
                raise RuntimeError("cache flush failed between natural requests")
            requests = _probe_requests(ids, params, layout.groups)
            # Keep the probe arm stable but never reuse a retired request ID.
            prefix = f"b1/natural-{i}"
            for req in requests:
                req["rid"] = f"{prefix}/{req['rid']}"
            results = _run_requests(engine, requests)
            lengths = [_completion_tokens(r, g) for g, r in enumerate(results)]
            rows = _read_records(root / "b1")
            for row in rows:
                if not row["rid"].startswith(prefix + "/"):
                    raise RuntimeError("misrouted natural replay request")
                row["rid"] = row["rid"].removeprefix(prefix + "/")
            _validate_eventual(
                rows,
                _read_records(root / "b1" / "drained"),
                layout,
                layers,
                len(ids),
                lengths,
                prefix,
            )
            print(
                "KV_NATURAL",
                lengths,
                [r["meta_info"]["finish_reason"]["type"] for r in results],
                flush=True,
            )
            (root / "b1").rename(root / f"natural-{i}")
    finally:
        engine.shutdown()


def main(argv=None):
    args = _parse_args(argv)
    layout = _layout_from_args(args)
    probe_dir = _fresh_probe_dir(args.probe_dir or os.environ.get("KV_PROBE_DIR"))
    os.environ["KV_PROBE_DIR"] = str(probe_dir)
    os.environ["KV_PROBE_CONTROL"] = "1" if args.control else "0"
    os.environ["KV_PROBE_PAIRED"] = "1" if args.paired else "0"
    os.environ["KV_PROBE_PROFILE"] = "1" if args.profile_decode else "0"
    eventual = args.paired and not (args.layerwise or args.profile_decode)
    os.environ["KV_PROBE_EVENTUAL"] = "1" if eventual else "0"
    os.environ["KV_PROBE_CANONICAL_QSA"] = "1" if args.canonical_qsa else "0"
    os.environ.pop("KV_PROBE_NATURAL_ROWS", None)
    body = _load_body(args.request_file)
    expected_layers = _load_expected_layers(args.model, args.model_dir)

    from transformers import AutoTokenizer

    import sglang as sgl

    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir, trust_remote_code=False)
    if args.real_request_indices:
        return _real_replay(args, tok, layout, probe_dir, expected_layers, sgl.Engine)
    input_ids = _encode_request(args.model, tok, body)
    sampling_params = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": body["temperature"],
        "top_p": body["top_p"],
    }
    if args.greedy:
        sampling_params.update(temperature=0.0, top_k=1, top_p=1.0)
    engine = sgl.Engine(**_config(args))
    try:
        if args.repeat_new_tokens:
            return _repeat_paired(
                engine,
                probe_dir,
                layout,
                input_ids,
                sampling_params,
                expected_layers,
                args.repeat_new_tokens,
                args.performance_only,
            )
        if args.paired:
            return _run_paired(
                engine,
                probe_dir,
                layout,
                input_ids,
                sampling_params,
                expected_layers,
                profile_decode=args.profile_decode,
                eventual=eventual,
                performance_only=args.performance_only,
            )
        requests = _probe_requests(input_ids, sampling_params, layout.groups)
        results = _run_requests(engine, requests)
        completions = [
            _completion_tokens(result, group) for group, result in enumerate(results)
        ]
        for group, completion in enumerate(completions):
            print(
                "KV_RESULT",
                args.model,
                "prompt",
                len(input_ids),
                "group",
                group,
                "rid",
                f"kv-probe-{group}",
                "output",
                completion,
                flush=True,
            )
    finally:
        engine.shutdown()

    records = _read_records(probe_dir)
    if args.control:
        if {r["rank"] for r in records} != set(range(layout.world_ranks)):
            raise RuntimeError("Incomplete control ranks")
        for record in records:
            _check_identity(record, layout, record["rank"])
            if not record.get("control") or not 0 < record["forward_ms"] < math.inf:
                raise RuntimeError("Invalid control measurement")
        print("KV_CONTROL", len(records), "rank steps", flush=True)
        return
    values, expected_layers = _validate(
        records, expected_layers, len(input_ids), completions, layout=layout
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
        "groups",
        layout.groups,
        "tp_size",
        layout.tp_size,
        "dp_size",
        layout.dp_size,
        "attn_dp_size",
        layout.attn_dp_size,
        flush=True,
    )


if __name__ == "__main__":
    main()
