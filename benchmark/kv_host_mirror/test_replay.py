import asyncio
import copy
import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

_REPO_PYTHON = Path(__file__).resolve().parents[2] / "python"
if _REPO_PYTHON.is_dir() and str(_REPO_PYTHON) not in sys.path:
    sys.path.insert(0, str(_REPO_PYTHON))

_SPEC = importlib.util.spec_from_file_location(
    "kv_host_mirror_replay", Path(__file__).with_name("replay.py")
)
replay = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(replay)

_PROBE_SPEC = importlib.util.spec_from_file_location(
    "kv_host_mirror_probe", Path(__file__).with_name("probe.py")
)
probe = importlib.util.module_from_spec(_PROBE_SPEC)
_PROBE_SPEC.loader.exec_module(probe)

from sglang.srt.runtime_context import derive_attention_ranks  # noqa: E402

_RANKS = range(8)
_LAYERS = (0, 1, 2)
_PROMPT = 5
_COMPLETION = 3  # one extend record plus two decode records per rank
_CLI = [
    "--model",
    "qwen",
    "--model-dir",
    "/model",
    "--tokenizer-dir",
    "/tokenizer",
    "--request-file",
    "/request.jsonl",
]


def _record(rank, step, phase, slack, *, hidden=True, tokens=_PROMPT):
    return {
        "rank": rank,
        "step": step,
        "phase": phase,
        "slack_ms": {str(layer): value for layer, value in slack.items()},
        "hidden": hidden,
        "tokens": tokens,
        "bytes": 32,
        "verified": True,
    }


def _records(layers=_LAYERS):
    slack = {layer: 1.0 for layer in layers}
    rows = []
    for rank in _RANKS:
        rows.append(_record(rank, 1, "extend", slack))
        rows.extend(
            _record(rank, step, "decode", slack, tokens=1)
            for step in range(2, _COMPLETION + 1)
        )
    return rows


def _identity_record(
    rank,
    step,
    phase,
    slack,
    *,
    layout,
    rid=None,
    hidden=True,
    tokens=1,
    bytes_=32,
):
    attn_tp_size = layout.attn_tp_size
    group = rank // attn_tp_size
    return {
        "rank": rank,
        "tp_rank": rank,
        # The DP-attention controller publishes the attention-DP group id as
        # the scheduler dp_rank even with dp_size=1.
        "dp_rank": group if layout.mode == "adp" else None,
        "attn_dp_rank": group,
        "attn_tp_rank": rank % attn_tp_size,
        "group": group,
        "widths": {
            "tp_size": layout.tp_size,
            "dp_size": layout.dp_size,
            "attn_dp_size": layout.attn_dp_size,
            "attn_tp_size": attn_tp_size,
            "ep_size": 1,
            "moe_ep_size": 1,
        },
        "rid": f"kv-probe-{group}" if rid is None else rid,
        "step": step,
        "phase": phase,
        "slack_ms": {str(layer): value for layer, value in slack.items()},
        "hidden": hidden,
        "tokens": tokens,
        "bytes": bytes_,
        "verified": True,
    }


def _layout_records(
    layout,
    completions,
    *,
    layers=_LAYERS,
    starts=None,
    strides=None,
    bytes_by_group=None,
):
    if isinstance(completions, int):
        completions = [completions] * layout.groups
    slack = {layer: 1.0 for layer in layers}
    rows = []
    for group in range(layout.groups):
        start = 1 + group if starts is None else starts[group]
        stride = 1 if strides is None else strides[group]
        size = 32 if bytes_by_group is None else bytes_by_group[group]
        for rank in replay._group_rank_list(layout, group):
            rows.append(
                _identity_record(
                    rank,
                    start,
                    "extend",
                    slack,
                    layout=layout,
                    tokens=_PROMPT,
                    bytes_=size,
                )
            )
            for offset in range(completions[group] - 1):
                rows.append(
                    _identity_record(
                        rank,
                        start + stride * (offset + 1),
                        "decode",
                        slack,
                        layout=layout,
                        bytes_=size,
                    )
                )
    return rows


def test_cli_defaults_and_attn_dp_constraints():
    args = replay._parse_args(_CLI)
    assert args.attn_dp_size == 1
    assert args.max_new_tokens == 16
    assert not hasattr(args, "tp_size")
    assert not hasattr(args, "dp_size")
    for size in (1, 2, 4, 8):
        args = replay._parse_args(_CLI + ["--attn-dp-size", str(size)])
        layout = replay._layout_from_args(args)
        assert (layout.tp_size, layout.dp_size) == (8, 1)
        assert layout.attn_dp_size == size
        assert layout.attn_tp_size == 8 // size
        assert layout.groups == size
        assert layout.mode == ("adp" if size > 1 else "tp")
    for bad in (0, 3, 6, 16):
        with pytest.raises(RuntimeError):
            replay._parse_args(_CLI + ["--attn-dp-size", str(bad)])
    for removed in (["--tp-size", "4"], ["--dp-size", "2"]):
        with pytest.raises(SystemExit):
            replay._parse_args(_CLI + removed)
    with pytest.raises(RuntimeError, match="replicas"):
        replay._make_layout(8, 2, 1)
    with pytest.raises(RuntimeError):
        replay._make_layout(4, 1, 8)


def test_config_fixed_tp8_dp1():
    def config(model, attn_dp_size=1):
        return replay._config(
            SimpleNamespace(
                model=model,
                model_dir="/model",
                tokenizer_dir="/tokenizer",
                attn_dp_size=attn_dp_size,
            )
        )

    qwen = config("qwen", 2)
    assert (qwen["tp_size"], qwen["dp_size"], qwen["attn_dp_size"]) == (8, 1, 2)
    assert "ep_size" not in qwen
    assert qwen["language_model_only"] is True
    assert qwen["cuda_graph_backend_decode"] == "disabled"
    assert qwen["disable_overlap_schedule"] is True
    assert qwen["ple_offload_backend"] == "pinned"
    deepseek = config("deepseek", 8)
    assert (deepseek["tp_size"], deepseek["dp_size"], deepseek["attn_dp_size"]) == (
        8,
        1,
        8,
    )
    assert deepseek["ep_size"] == 8
    assert "ple_offload_backend" not in deepseek

    from sglang.srt.runtime_context import derive_parallel_widths

    widths = derive_parallel_widths(
        tp_size=deepseek["tp_size"],
        attn_cp_size=1,
        attn_dp_size=1,
        moe_ep_size=deepseek["ep_size"],
        moe_dp_size=1,
        dcp_size=1,
        dcp_enabled=False,
    )
    assert widths["attn_tp_size"] == 8
    assert widths["moe_tp_size"] == 1
    assert 2304 // widths["moe_tp_size"] % 128 == 0


def test_all_four_attn_dp_shapes_validated(capsys):
    shapes = {
        1: ([3], [1], [1]),
        2: ([2, 4], [1, 10], [1, 2]),
        4: ([2, 3, 5, 4], [1, 10, 4, 18], [1, 2, 3, 1]),
        8: (
            [2, 3, 4, 2, 5, 3, 4, 2],
            [1, 10, 4, 18, 7, 25, 2, 13],
            [1, 2, 3, 1, 2, 1, 3, 2],
        ),
    }
    for attn_dp_size, (completions, starts, strides) in shapes.items():
        layout = replay._make_layout(8, 1, attn_dp_size)
        # Groups differ in decode count, step ids (global forward_pass_id gaps
        # from idle steps of another group) and payload bytes; only within-group
        # consistency is required.
        records = _layout_records(
            layout,
            completions,
            starts=starts,
            strides=strides,
            bytes_by_group=[32 + group for group in range(attn_dp_size)],
        )
        replay._validate(records, set(_LAYERS), _PROMPT, completions, layout=layout)
        out = capsys.readouterr().out
        assert out.count("KV_GROUP") == attn_dp_size
        assert out.count("status ok") == attn_dp_size
        for group in range(attn_dp_size):
            assert f"rid kv-probe-{group}" in out
            assert f"ranks {layout.attn_tp_size}/{layout.attn_tp_size}" in out
        groups_seen = {row["group"] for row in records}
        assert groups_seen == set(range(attn_dp_size))
        assert all(row["rid"] == f"kv-probe-{row['group']}" for row in records)


def test_later_group_short_completion_is_not_a_missing_step(capsys):
    # Group 0 finishes earlier; group 1 has idle steps recorded only as gaps in
    # its forward_pass_id sequence, which must not be treated as missing steps.
    layout = replay._make_layout(8, 1, 4)
    completions = [2, 4, 2, 5]
    records = _layout_records(
        layout,
        completions,
        starts=[1, 12, 3, 30],
        strides=[1, 3, 2, 4],
    )
    replay._validate(records, set(_LAYERS), _PROMPT, completions, layout=layout)
    out = capsys.readouterr().out
    assert out.count("KV_GROUP") == 4
    assert out.count("status ok") == 4


def test_within_group_disagreement_rejected():
    layout = replay._make_layout(8, 1, 2)
    completions = [3, 3]
    records = _layout_records(layout, completions)
    bad = [dict(row) for row in records]
    for row in bad:
        if row["rank"] == 5 and row["phase"] == "decode":
            row["bytes"] = 64
            break
    with pytest.raises(RuntimeError, match="disagrees"):
        replay._validate(bad, set(_LAYERS), _PROMPT, completions, layout=layout)


def test_wrong_rank_mapping_and_group_ids_rejected():
    layout = replay._make_layout(8, 1, 2)
    completions = [3, 3]
    records = _layout_records(layout, completions)

    def mutated(rank_, **changes):
        bad = [dict(row) for row in records]
        for row in bad:
            if row["rank"] == rank_:
                row.update(changes)
        return bad

    # Rank 5 belongs to attention-DP group 1: never route it as group 0.
    with pytest.raises(RuntimeError, match="misrouted rid"):
        replay._validate(
            mutated(5, rid="kv-probe-0"),
            set(_LAYERS),
            _PROMPT,
            completions,
            layout=layout,
        )
    with pytest.raises(RuntimeError, match="misrouted identity"):
        replay._validate(
            mutated(5, attn_dp_rank=0),
            set(_LAYERS),
            _PROMPT,
            completions,
            layout=layout,
        )
    with pytest.raises(RuntimeError, match="misrouted identity"):
        replay._validate(
            mutated(5, attn_tp_rank=0),
            set(_LAYERS),
            _PROMPT,
            completions,
            layout=layout,
        )
    with pytest.raises(RuntimeError, match="misrouted identity"):
        replay._validate(
            mutated(2, tp_rank=6), set(_LAYERS), _PROMPT, completions, layout=layout
        )
    # ADP publishes the attention-DP group id as dp_rank; a mismatched claim
    # is rejected. A replica dp_rank is still impossible on plain TP.
    with pytest.raises(RuntimeError, match="dp_rank"):
        replay._validate(
            mutated(5, dp_rank=0), set(_LAYERS), _PROMPT, completions, layout=layout
        )
    tp_layout = replay._make_layout(8, 1, 1)
    tp_completions = [3]
    tp_bad = [
        dict(row, dp_rank=1) for row in _layout_records(tp_layout, tp_completions)
    ]
    with pytest.raises(RuntimeError, match="independent DP replicas"):
        replay._validate(
            tp_bad, set(_LAYERS), _PROMPT, tp_completions, layout=tp_layout
        )
    with pytest.raises(RuntimeError, match="misrouted identity"):
        replay._validate(
            mutated(5, group=0), set(_LAYERS), _PROMPT, completions, layout=layout
        )
    # Wrong record rank moves the row into the wrong group.
    with pytest.raises(RuntimeError, match="misrouted identity"):
        replay._validate(
            mutated(5, rank=0), set(_LAYERS), _PROMPT, completions, layout=layout
        )
    # Wrong attention-local TP width.
    bad_widths = [
        dict(row, widths=dict(row["widths"], attn_tp_size=8)) for row in records
    ]
    with pytest.raises(RuntimeError, match="widths.attn_tp_size"):
        replay._validate(bad_widths, set(_LAYERS), _PROMPT, completions, layout=layout)


def test_missing_active_step_and_totals_rejected():
    layout = replay._make_layout(8, 1, 4)
    completions = [2, 3, 4, 5]
    records = _layout_records(
        layout, completions, starts=[1, 10, 4, 18], strides=[1, 2, 3, 1]
    )

    # One active decode step missing on a single rank must not pass silently.
    missing = [
        row
        for row in records
        if not (
            row["rank"] == 4
            and row["group"] == 2
            and row["phase"] == "decode"
            and row["step"] == 10
        )
    ]
    with pytest.raises(RuntimeError, match="decode steps"):
        replay._validate(missing, set(_LAYERS), _PROMPT, completions, layout=layout)

    # A whole group missing its last decode step is caught by its completion.
    short = [row for row in records if not (row["group"] == 3 and row["step"] == 22)]
    with pytest.raises(RuntimeError, match="completion_tokens=5"):
        replay._validate(short, set(_LAYERS), _PROMPT, completions, layout=layout)

    # Wrong per-group completion count.
    with pytest.raises(RuntimeError, match="decode steps"):
        replay._validate(records, set(_LAYERS), _PROMPT, [2, 3, 3, 5], layout=layout)

    # Wrong prompt total in one group.
    bad_prompt = [dict(row) for row in records]
    for row in bad_prompt:
        if row["group"] == 1 and row["phase"] == "extend":
            row["tokens"] = _PROMPT + 1
    with pytest.raises(RuntimeError, match="prompt size"):
        replay._validate(bad_prompt, set(_LAYERS), _PROMPT, completions, layout=layout)

    # Decode token totals must be exactly one token per completion step.
    bad_decode = [dict(row) for row in records]
    for row in bad_decode:
        if row["group"] == 0 and row["phase"] == "decode":
            row["tokens"] = 2
            break
    with pytest.raises(RuntimeError, match="expected 1"):
        replay._validate(bad_decode, set(_LAYERS), _PROMPT, completions, layout=layout)

    # Extend after decode is rejected even with matching totals.
    reordered = []
    for rank in _RANKS:
        reordered.append(
            _identity_record(
                rank, 1, "extend", {0: 1.0, 1: 1.0, 2: 1.0}, layout=layout, tokens=2
            )
        )
        reordered.append(
            _identity_record(rank, 2, "decode", {0: 1.0, 1: 1.0, 2: 1.0}, layout=layout)
        )
        reordered.append(
            _identity_record(
                rank, 3, "extend", {0: 1.0, 1: 1.0, 2: 1.0}, layout=layout, tokens=3
            )
        )
    with pytest.raises(RuntimeError, match="extend step after decode"):
        replay._validate(reordered, set(_LAYERS), _PROMPT, [2], layout=None)


def test_strict_layer_coverage_and_duplicates():
    layout = replay._make_layout(8, 1, 4)
    completions = [3, 3, 3, 3]
    records = _layout_records(layout, completions)
    missing = copy.deepcopy(records)
    for row in missing:
        if row["rank"] == 7 and row["phase"] == "extend":
            del row["slack_ms"]["2"]
            break
    with pytest.raises(RuntimeError, match="missing last layer 2"):
        replay._validate(missing, set(_LAYERS), _PROMPT, completions, layout=layout)
    extra = copy.deepcopy(records)
    for row in extra:
        if row["rank"] == 1 and row["phase"] == "decode":
            row["slack_ms"]["3"] = 1.0
            break
    with pytest.raises(RuntimeError, match="layer coverage mismatch"):
        replay._validate(extra, set(_LAYERS), _PROMPT, completions, layout=layout)
    duplicate = copy.deepcopy(records)
    duplicate.append(dict(records[0]))
    with pytest.raises(RuntimeError, match="duplicate steps"):
        replay._validate(duplicate, set(_LAYERS), _PROMPT, completions, layout=layout)
    missing_rank = [row for row in records if row["rank"] != 6]
    with pytest.raises(RuntimeError, match="rank coverage"):
        replay._validate(
            missing_rank, set(_LAYERS), _PROMPT, completions, layout=layout
        )


def test_missing_last_layer_all_ranks_rejected(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"num_hidden_layers": 3}), encoding="utf-8"
    )
    expected = replay._load_expected_layers("deepseek", tmp_path)
    assert expected == {0, 1, 2}
    records = _records(layers=(0, 1))
    with pytest.raises(RuntimeError, match="missing last layer 2"):
        replay._validate(records, expected, _PROMPT, _COMPLETION)


def test_missed_deadline_reports_worst_margin(capsys):
    records = _records()
    records[0]["slack_ms"]["1"] = -0.25
    records[0]["hidden"] = False
    with pytest.raises(RuntimeError, match="deadline missed on rank 0 extend step 1"):
        replay._validate(records, set(_LAYERS), _PROMPT, _COMPLETION)
    out = capsys.readouterr().out
    assert "late 1" in out
    assert "(-0.25, 0, 1, 1)" in out


def test_missing_phase_and_rank_rejected():
    records = [
        row for row in _records() if not (row["rank"] == 2 and row["phase"] == "decode")
    ]
    with pytest.raises(RuntimeError, match="decode phase"):
        replay._validate(records, set(_LAYERS), _PROMPT, _COMPLETION)
    records = [row for row in _records() if row["rank"] != 7]
    with pytest.raises(RuntimeError, match="rank coverage"):
        replay._validate(records, set(_LAYERS), _PROMPT, _COMPLETION)


def test_decode_step_count_and_extend_tokens_rejected():
    records = [row for row in _records() if not (row["rank"] == 1 and row["step"] == 3)]
    with pytest.raises(RuntimeError, match="decode steps"):
        replay._validate(records, set(_LAYERS), _PROMPT, _COMPLETION)
    records = _records()
    for row in records:
        if row["phase"] == "extend":
            row["tokens"] = _PROMPT + 1
    with pytest.raises(RuntimeError, match="prompt size"):
        replay._validate(records, set(_LAYERS), _PROMPT, _COMPLETION)


def test_chunked_prefill_extend_tokens_sum_and_order():
    slack = {layer: 1.0 for layer in _LAYERS}
    records = []
    for rank in _RANKS:
        records.append(_record(rank, 1, "extend", slack, tokens=2))
        records.append(_record(rank, 2, "extend", slack, tokens=3))
        records.append(_record(rank, 3, "decode", slack, tokens=1))
        records.append(_record(rank, 4, "decode", slack, tokens=1))
    replay._validate(records, set(_LAYERS), _PROMPT, _COMPLETION)

    bad_sum = [dict(row) for row in records]
    bad_sum[0]["tokens"] = 3
    with pytest.raises(RuntimeError, match="prompt size"):
        replay._validate(bad_sum, set(_LAYERS), _PROMPT, _COMPLETION)

    # An extend step after decode is rejected even when the token sum matches.
    reordered = []
    for rank in _RANKS:
        reordered.append(_record(rank, 1, "extend", slack, tokens=2))
        reordered.append(_record(rank, 2, "decode", slack, tokens=1))
        reordered.append(_record(rank, 3, "extend", slack, tokens=3))
    with pytest.raises(RuntimeError, match="extend step after decode"):
        replay._validate(reordered, set(_LAYERS), _PROMPT, 2)


def test_nonfinite_slack_rejected():
    records = _records()
    records[0]["slack_ms"]["0"] = float("nan")
    with pytest.raises(RuntimeError, match="finite"):
        replay._validate(records, set(_LAYERS), _PROMPT, _COMPLETION)


def test_compressed_timing_telemetry_is_accepted():
    records = _records()
    for row in records:
        row["compressed_timing_ms"] = {
            "0": {
                "start_to_publish_ms": 0.25,
                "done_to_layer_end_ms": 0.5,
                "copy_ms": 0.1,
            }
        }
    replay._validate(records, set(_LAYERS), _PROMPT, _COMPLETION)
    for row in records:
        row["compressed_timing_ms"] = {}
    replay._validate(records, set(_LAYERS), _PROMPT, _COMPLETION)


def test_expected_layers_loaded_from_config(tmp_path):
    def load(model, config):
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        return replay._load_expected_layers(model, tmp_path)

    qwen = {
        "text_config": {
            "layer_types": [
                "full_attention",
                "linear_attention",
                "qwen_sparse_attention",
            ]
        }
    }
    assert load("qwen", qwen) == {0, 2}
    qwen = {"text_config": {"num_hidden_layers": 6, "full_attention_interval": 2}}
    assert load("qwen", qwen) == {1, 3, 5}
    assert load("deepseek", {"num_hidden_layers": 4}) == {0, 1, 2, 3}
    with pytest.raises(RuntimeError):
        load("qwen", {"text_config": {"num_hidden_layers": 0}})


def test_deepseek_expected_layers_follow_v41_normalization(tmp_path):
    def load(config):
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        return replay._load_expected_layers("deepseek", tmp_path)

    assert load(
        {"num_hidden_layers": 3, "vision_config": {"num_hidden_layers": 9}}
    ) == {0, 1, 2}
    assert load(
        {
            "text_config": {"num_hidden_layers": 4},
            "vision_config": {"num_hidden_layers": 9},
        }
    ) == {0, 1, 2, 3}
    assert load({"text_config": {"num_hidden_layers": 4}, "num_hidden_layers": 2}) == {
        0,
        1,
    }
    for bad in (
        {"model_type": "deepseek_v41"},
        {"text_config": {}},
        {"vision_config": {"num_hidden_layers": 9}},
        {"num_hidden_layers": 0},
        {
            "text_config": {"num_hidden_layers": 0},
            "vision_config": {"num_hidden_layers": 3},
        },
        {"num_hidden_layers": -1},
        {"num_hidden_layers": "4"},
        {"num_hidden_layers": True},
        {"text_config": 4},
    ):
        with pytest.raises(RuntimeError):
            load(bad)
    (tmp_path / "config.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(RuntimeError):
        replay._load_expected_layers("deepseek", tmp_path)


def test_deepseek_encoder_arguments(monkeypatch):
    calls = {}

    class FakeRecipe:
        @classmethod
        def from_hf_tokenizer(cls, name, tok):
            calls["factory"] = (name, tok)
            return cls()

        def encode(self, payload):
            calls["payload"] = payload
            return [7, 8, 9]

    for name in ("sglang", "sglang.srt", "sglang.srt.parser"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    module = types.ModuleType("sglang.srt.parser.deepseek_recipe_renderer")
    module.DeepSeekRecipe = FakeRecipe
    monkeypatch.setitem(
        sys.modules, "sglang.srt.parser.deepseek_recipe_renderer", module
    )
    tok = object()
    messages = [{"role": "user", "content": "hi"}]
    assert replay._encode_request("deepseek", tok, {"messages": messages}) == [7, 8, 9]
    assert calls["factory"] == ("dsv41", tok)
    assert calls["payload"] == {"messages": messages, "thinking": False}


def test_probe_requests_and_engine_loop():
    calls = []

    class FakeLoop:
        def __init__(self):
            self.loop = asyncio.new_event_loop()
            self.used = 0

        def is_closed(self):
            return self.loop.is_closed()

        def is_running(self):
            return self.loop.is_running()

        def run_until_complete(self, coro):
            self.used += 1
            return self.loop.run_until_complete(coro)

        def close(self):
            self.loop.close()

    class FakeEngine:
        def __init__(self):
            self.loop = FakeLoop()
            self.active = 0
            self.max_active = 0

        async def async_generate(self, **kwargs):
            calls.append(kwargs)
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            await asyncio.sleep(0.01)
            self.active -= 1
            return {"meta_info": {"completion_tokens": 3}}

    engine = FakeEngine()
    try:
        requests = replay._probe_requests([1, 2, 3], {"temperature": 0, "top_p": 1}, 1)
        results = replay._run_requests(engine, requests)
        assert engine.loop.used == 1
        assert len(calls) == 1
        assert calls[0]["rid"] == "kv-probe-0"
        assert "routed_dp_rank" not in calls[0]
        assert calls[0]["input_ids"] == [1, 2, 3]
        assert replay._completion_tokens(results[0], 0) == 3
    finally:
        engine.loop.close()

    calls.clear()
    engine = FakeEngine()
    try:
        requests = replay._probe_requests([1, 2, 3], {"temperature": 0, "top_p": 1}, 4)
        results = replay._run_requests(engine, requests)
        assert engine.loop.used == 1
        assert engine.max_active == 4
        assert [call["rid"] for call in calls] == [
            f"kv-probe-{group}" for group in range(4)
        ]
        assert [call["routed_dp_rank"] for call in calls] == [0, 1, 2, 3]
        assert all(call["input_ids"] == [1, 2, 3] for call in calls)
        assert len({id(call["input_ids"]) for call in calls}) == 4
        assert [replay._completion_tokens(r, i) for i, r in enumerate(results)] == [
            3,
            3,
            3,
            3,
        ]
    finally:
        engine.loop.close()

    with pytest.raises(RuntimeError, match="no event loop"):
        replay._run_requests(SimpleNamespace(async_generate=None), [])


def _fake_parallel(
    tp_size=8,
    dp_size=1,
    attn_dp_size=1,
    *,
    tp_rank=0,
    dp_rank=None,
    attn_dp_rank=0,
    attn_tp_rank=0,
    ep_size=1,
    **overrides,
):
    base = {
        "tp_size": tp_size,
        "dp_size": dp_size,
        "attn_dp_size": attn_dp_size,
        "attn_tp_size": (
            tp_size // attn_dp_size
            if attn_dp_size > 0 and tp_size % attn_dp_size == 0
            else 1
        ),
        "attn_cp_size": 1,
        "attn_dcp_size": 1,
        "pp_size": 1,
        "ep_size": ep_size,
        "moe_ep_size": ep_size,
        "tp_rank": tp_rank,
        "dp_rank": dp_rank,
        "attn_dp_rank": attn_dp_rank,
        "attn_tp_rank": attn_tp_rank,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


_UNSET = object()


def _real_parallel(attn_dp_size, tp_rank, *, dp_rank=_UNSET):
    """Build a parallel view from the runtime's real rank derivation."""
    attn_tp_rank, attn_dp_rank = derive_attention_ranks(
        tp_rank=tp_rank, attn_tp_size=8 // attn_dp_size, attn_cp_size=1
    )
    if dp_rank is _UNSET:
        # The DP-attention controller publishes the attention-DP group id as
        # the scheduler dp_rank even with dp_size=1.
        dp_rank = attn_dp_rank if attn_dp_size > 1 else None
    return _fake_parallel(
        8,
        1,
        attn_dp_size,
        tp_rank=tp_rank,
        dp_rank=dp_rank,
        attn_dp_rank=attn_dp_rank,
        attn_tp_rank=attn_tp_rank,
    )


def test_probe_attn_dp_shapes_and_rank_mapping():
    for attn_dp_size in (1, 2, 4, 8):
        attn_tp = 8 // attn_dp_size
        for tp_rank in range(8):
            attn_tp_rank, attn_dp_rank = derive_attention_ranks(
                tp_rank=tp_rank, attn_tp_size=attn_tp, attn_cp_size=1
            )
            info = probe._parallel_info(_real_parallel(attn_dp_size, tp_rank))
            assert info["rank"] == tp_rank
            assert info["tp_rank"] == tp_rank
            assert info["group"] == attn_dp_rank == tp_rank // attn_tp
            assert info["attn_dp_rank"] == attn_dp_rank == tp_rank // attn_tp
            assert info["attn_tp_rank"] == attn_tp_rank == tp_rank % attn_tp
            if attn_dp_size > 1:
                assert info["dp_rank"] == attn_dp_rank == tp_rank // attn_tp
            else:
                assert info["dp_rank"] is None
                zero = probe._parallel_info(_real_parallel(1, tp_rank, dp_rank=0))
                assert zero["dp_rank"] == 0
            assert info["widths"] == {
                "tp_size": 8,
                "dp_size": 1,
                "attn_dp_size": attn_dp_size,
                "attn_tp_size": attn_tp,
                "ep_size": 1,
                "moe_ep_size": 1,
            }


def test_real_adp_rank_contract_probe_and_replay():
    for attn_dp_size in (1, 2, 4, 8):
        layout = replay._make_layout(8, 1, attn_dp_size)
        attn_tp = 8 // attn_dp_size
        for rank in range(8):
            attn_tp_rank, attn_dp_rank = derive_attention_ranks(
                tp_rank=rank, attn_tp_size=attn_tp, attn_cp_size=1
            )
            info = probe._parallel_info(_real_parallel(attn_dp_size, rank))
            assert info["tp_rank"] == rank
            assert info["attn_dp_rank"] == attn_dp_rank == rank // attn_tp
            assert info["attn_tp_rank"] == attn_tp_rank == rank % attn_tp
            assert info["group"] == attn_dp_rank
            if attn_dp_size > 1:
                assert info["dp_rank"] == attn_dp_rank == rank // attn_tp
            else:
                assert info["dp_rank"] is None
            record = {
                "tp_rank": info["tp_rank"],
                "dp_rank": info["dp_rank"],
                "attn_dp_rank": info["attn_dp_rank"],
                "attn_tp_rank": info["attn_tp_rank"],
                "group": info["group"],
                "widths": info["widths"],
                "rid": f"kv-probe-{info['group']}",
            }
            assert record["rid"] == f"kv-probe-{attn_dp_rank}"
            replay._check_identity(record, layout, rank)

            bad_rid = (
                f"kv-probe-{(attn_dp_rank + 1) % attn_dp_size}"
                if attn_dp_size > 1
                else "kv-probe-1"
            )
            with pytest.raises(RuntimeError, match="misrouted rid"):
                replay._check_identity(dict(record, rid=bad_rid), layout, rank)

            if attn_dp_size > 1:
                wrong = (attn_dp_rank + 1) % attn_dp_size
                with pytest.raises(RuntimeError, match="dp_rank="):
                    probe._parallel_info(
                        _real_parallel(attn_dp_size, rank, dp_rank=wrong)
                    )
                with pytest.raises(RuntimeError, match="dp_rank="):
                    replay._check_identity(dict(record, dp_rank=wrong), layout, rank)
                with pytest.raises(RuntimeError, match="dp_rank="):
                    probe._parallel_info(
                        _real_parallel(attn_dp_size, rank, dp_rank=None)
                    )
                with pytest.raises(RuntimeError, match="dp_rank="):
                    replay._check_identity(dict(record, dp_rank=None), layout, rank)
            else:
                with pytest.raises(RuntimeError, match="independent DP replicas"):
                    probe._parallel_info(_real_parallel(1, rank, dp_rank=1))
                with pytest.raises(RuntimeError, match="independent DP replicas"):
                    replay._check_identity(dict(record, dp_rank=1), layout, rank)


def test_probe_wrong_mapping_and_replicas_rejected():
    for bad in (
        # attention rank does not match tp_rank layout
        _fake_parallel(8, 1, 2, tp_rank=6, attn_dp_rank=0, attn_tp_rank=2),
        _fake_parallel(8, 1, 2, tp_rank=6, attn_dp_rank=1, attn_tp_rank=1),
        _fake_parallel(8, 1, 4, tp_rank=3, attn_dp_rank=0, attn_tp_rank=1),
        # ADP dp_rank must match the attention-DP group id, never None
        _real_parallel(2, 6, dp_rank=None),
        _real_parallel(8, 5, dp_rank=4),
        # a replica dp_rank is still impossible on plain TP
        _fake_parallel(8, 1, 1, tp_rank=0, attn_tp_rank=0, dp_rank=1),
        # independent DP replicas are rejected outright
        _fake_parallel(8, 2, 1, tp_rank=0, dp_rank=0, attn_tp_rank=0),
        _fake_parallel(4, 2, 1, tp_rank=1, dp_rank=1, attn_tp_rank=1),
        # attention groups must fit the selected world
        _fake_parallel(4, 1, 8, tp_rank=0, attn_tp_rank=0),
        _fake_parallel(8, 1, 3, tp_rank=0, attn_tp_rank=0),
        _fake_parallel(8, 1, 16, tp_rank=0, attn_tp_rank=0),
        # CP / DCP / PP unsupported
        _fake_parallel(8, 1, 1, tp_rank=0, attn_tp_rank=0, attn_cp_size=2),
        _fake_parallel(8, 1, 1, tp_rank=0, attn_tp_rank=0, attn_dcp_size=2),
        _fake_parallel(8, 1, 1, tp_rank=0, attn_tp_rank=0, pp_size=2),
    ):
        with pytest.raises(RuntimeError):
            probe._parallel_info(bad)

    runner = SimpleNamespace(is_draft_worker=False, spec_algorithm=None)
    batch = SimpleNamespace(spec_info=None)
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(
            probe,
            "_parallel_config",
            lambda: _real_parallel(2, 5),
        )
        assert probe._check_parallel(runner, batch)["group"] == 1
        monkeypatch.setattr(
            probe,
            "_parallel_config",
            lambda: _fake_parallel(
                8,
                1,
                2,
                tp_rank=5,
                dp_rank=1,
                attn_dp_rank=1,
                attn_tp_rank=1,
                pp_size=2,
            ),
        )
        with pytest.raises(RuntimeError, match="pp_size"):
            probe._check_parallel(runner, batch)
    finally:
        monkeypatch.undo()


def test_probe_idle_steps_are_ignored():
    idle = SimpleNamespace(
        is_idle=lambda: True, is_decode=lambda: False, is_extend=lambda: False
    )
    assert probe._phase(SimpleNamespace(forward_mode=idle)) is None
    decode = SimpleNamespace(
        is_idle=lambda: False, is_decode=lambda: True, is_extend=lambda: False
    )
    assert probe._phase(SimpleNamespace(forward_mode=decode)) == "decode"
    extend = SimpleNamespace(
        is_idle=lambda: False, is_decode=lambda: False, is_extend=lambda: True
    )
    assert probe._phase(SimpleNamespace(forward_mode=extend)) == "extend"


@pytest.mark.parametrize("adp", (1, 2, 4))
def test_four_gpu_coverage(adp):
    layout = replay._make_layout(4, 1, adp)
    assert layout.attn_tp_size == 4 // adp
    rows = _layout_records(layout, _COMPLETION)

    def validate():
        return replay._validate(
            rows, set(_LAYERS), _PROMPT, [_COMPLETION] * adp, layout=layout
        )

    validate()
    rows[-1]["slack_ms"]["2"] = -0.001
    with pytest.raises(RuntimeError):
        validate()
    rows[-1]["slack_ms"].pop("2")
    with pytest.raises(RuntimeError):
        validate()
    rows[:] = [r for r in rows if r["rank"] != 3]
    with pytest.raises(RuntimeError):
        validate()


def test_paired_timing_keeps_setup_and_rejects_unmatched_work():
    layout = replay._make_layout(4, 1, 2)
    arms = {}
    for name in ("a1", "b1", "b2", "a2"):
        control = name.startswith("a")
        arms[name] = [
            dict(row, control=control, forward_ms=10, wall_ms=11 if control else 12)
            for row in _layout_records(layout, 3)
        ]
    metrics = replay._paired_metrics(arms, layout)
    assert metrics["decode", "forward_ms"] == (10, 10)
    assert metrics["decode", "wall_ms"] == (11, 12)
    arms["b1"][0]["wall_ms"] = float("nan")
    with pytest.raises(RuntimeError, match="invalid paired timer"):
        replay._paired_metrics(arms, layout)
    arms["b1"].pop(0)
    with pytest.raises(RuntimeError, match="unmatched paired workload"):
        replay._paired_metrics(arms, layout)


@pytest.mark.parametrize("extra_wall,diverge", [(0, False), (0.001, False), (0, True)])
def test_paired_replay_flushes_and_gates_wall_time(
    monkeypatch, tmp_path, extra_wall, diverge
):
    layout = replay._make_layout(4, 1, 2)
    calls = []

    def generate(engine, requests):
        arm = requests[0]["rid"].split("/")[0]
        assert [r["rid"] for r in requests] == [f"{arm}/kv-probe-{i}" for i in range(2)]
        calls.append(arm)
        directory = tmp_path / arm
        directory.mkdir()
        with (directory / "rank.jsonl").open("w") as log:
            for row in _layout_records(layout, 3):
                control = arm.startswith("a")
                row.update(
                    rid=f"{arm}/{row['rid']}",
                    control=control,
                    forward_ms=10,
                    wall_ms=11 if control else 11 + extra_wall,
                )
                print(json.dumps(row), file=log)
        assert all(r["sampling_params"]["sampling_seed"] == 42 for r in requests)
        return [
            {
                "meta_info": {"completion_tokens": 3},
                "output_ids": [1, 2, 4 if diverge and arm == "a2" and i == 1 else 3],
            }
            for i, _ in enumerate(requests)
        ]

    def flush_cache():
        calls.append("flush")
        return SimpleNamespace(success=True)

    monkeypatch.setattr(replay, "_run_requests", generate)
    args = (
        SimpleNamespace(flush_cache=flush_cache),
        tmp_path,
        layout,
        list(range(_PROMPT)),
        {"max_new_tokens": 3},
        _LAYERS,
    )
    if diverge:
        with pytest.raises(RuntimeError, match="'a1', 'a2', 1, 2"):
            replay._run_paired(*args)
    elif extra_wall:
        with pytest.raises(RuntimeError, match="latency increased"):
            replay._run_paired(*args)
    else:
        replay._run_paired(*args)
    assert calls == [
        "warmup",
        "flush",
        "a1",
        "flush",
        "b1",
        "flush",
        "b2",
        "flush",
        "a2",
    ]


def test_profile_separates_nested_times_and_common_prefix():
    outputs = {arm: [[1, 2, 3], [1, 2, 3]] for arm in ("a1", "a2", "b1", "b2")}
    arms = {
        arm: [
            dict(phase="decode", rank=r, step=s, wall_ms=10 * s)
            for r in (0, 1)
            for s in (2, 1)
        ]
        for arm in outputs
    }
    t = dict(
        plan=0.2,
        owner=0.4,
        publish=1,
        end=0.5,
        early=0,
        enqueue=0.75,
        fused=0.25,
        finish=0.2,
        ready_to_copy_max=0.5,
    )
    t.update(publish_count=2, end_count=2, early_count=0, fused_count=2)
    arms["profile"] = [dict(phase="decode", profile_ms=t, compressed_timing_ms={})]
    outputs["a2"][1][1] = 4
    d = replay._decode_diagnostics(arms, outputs, 2)
    assert d["common_decode_steps"] == 1
    assert d["common_wall_abba_ms"] == [10] * 4
    assert d["wall_abba_ms"] == [15] * 4
    assert d["profile_medians"]["enqueue_other"] == 0.5
    assert d["profile_medians"]["event_and_guard"] == 0.75
    outputs["b1"][0][0] = 5
    assert not replay._decode_diagnostics(arms, outputs, 2)["common_wall_abba_ms"]
    t["fused"] = 1
    with pytest.raises(RuntimeError, match="nested"):
        replay._decode_diagnostics(arms, outputs, 2)
    t["end_count"] = 1
    with pytest.raises(RuntimeError, match="coverage"):
        replay._decode_diagnostics(arms, outputs, 2)


def test_eventual_requires_ordered_watermarks_and_verified_retirement():
    layout = replay._make_layout(4, 1, 2)
    rows = _layout_records(layout, 3)
    receipts = []
    for rank in range(4):
        steps = [r for r in rows if r["rank"] == rank]
        for i, r in enumerate(steps):
            r.update(submitted=i + 1, ready=i, forward_ms=1, wall_ms=2)
            r.pop("slack_ms")
        receipts.append(
            dict(
                rank=rank,
                rid=f"b1/kv-probe-{rank//2}",
                version=3,
                tokens=_PROMPT + 2,
                layers=list(_LAYERS),
                verified=True,
                drain_ms=0.5,
            )
        )

    def check():
        return replay._validate_eventual(
            rows, receipts, layout, _LAYERS, _PROMPT, [3, 3], "b1"
        )

    assert check() == 1
    rows[2]["ready"] = 0
    with pytest.raises(RuntimeError, match="watermark"):
        check()
    rows[2]["ready"] = 3
    receipts[0]["version"] = 2
    with pytest.raises(RuntimeError, match="drain"):
        check()
    receipts[0]["version"] = 3
    receipts[0]["verified"] = False
    with pytest.raises(RuntimeError, match="drain"):
        check()
    receipts.pop()
    with pytest.raises(RuntimeError, match="receipts"):
        check()


def test_decode_reuses_extend_identity_without_reading_device_row():
    import torch

    pool = SimpleNamespace(req_generation=torch.tensor([0, 7]))
    runner = SimpleNamespace(req_to_token_pool=pool)
    batch = SimpleNamespace(rids=["r"], req_pool_indices_cpu=torch.tensor([1]))
    target = probe._request_target(runner, batch)
    batch.req_pool_indices_cpu = None
    batch.req_pool_indices = torch.empty(1, device="meta")
    assert probe._request_target(runner, batch, extend_target=target) is target
    pool.req_generation[1] += 1
    with pytest.raises(RuntimeError, match="stale decode"):
        probe._request_target(runner, batch, extend_target=target)


@pytest.mark.parametrize("extra", [0.0, 0.00099, 0.001, 0.01])
def test_performance_only_defers_output_comparison_but_checks_decode(
    tmp_path, monkeypatch, extra
):
    layout = replay._make_layout(4, 1, 2)

    def generate(engine, requests):
        arm = requests[0]["rid"].split("/")[0]
        root = tmp_path / arm
        (root / "drained").mkdir(parents=True)
        control = arm.startswith("a")
        steps = {}
        with (root / "rank.jsonl").open("w") as log, (root / "drained/rank.jsonl").open(
            "w"
        ) as receipts:
            for row in _layout_records(layout, 3):
                rank = row["rank"]
                version = steps[rank] = steps.get(rank, 0) + 1
                row.update(
                    rid=f"{arm}/{row['rid']}",
                    control=control,
                    submitted=version,
                    ready=version - 1,
                    forward_ms=1.0,
                    wall_ms=1.0 if control else 1.0 + extra,
                )
                print(json.dumps(row), file=log)
                if version == 3:
                    print(
                        json.dumps(
                            dict(
                                rank=rank,
                                rid=row["rid"],
                                verified=True,
                                layers=list(_LAYERS),
                                version=3,
                                tokens=_PROMPT + 2,
                                drain_ms=0.1,
                            )
                        ),
                        file=receipts,
                    )
        return [
            dict(
                meta_info=dict(completion_tokens=3),
                output_ids=[1, 2, 3 if control else 4],
            )
            for _ in requests
        ]

    monkeypatch.setattr(replay, "_run_requests", generate)

    def run():
        replay._run_paired(
            SimpleNamespace(flush_cache=lambda: SimpleNamespace(success=True)),
            tmp_path,
            layout,
            list(range(_PROMPT)),
            {"max_new_tokens": 3},
            _LAYERS,
            eventual=True,
            performance_only=True,
        )

    if extra >= 0.001:
        with pytest.raises(RuntimeError, match="latency increased"):
            run()
    else:
        run()


def test_greedy_requires_paired_id_comparison():
    assert replay._parse_args(_CLI + ["--paired", "--greedy"]).greedy
    for flags in (["--greedy"], ["--paired", "--greedy", "--performance-only"]):
        with pytest.raises(SystemExit):
            replay._parse_args(_CLI + flags)


def test_canonical_qsa_preserves_padding_multiplicity_and_input():
    import torch

    with pytest.raises(SystemExit):
        replay._parse_args(_CLI + ["--paired", "--canonical-qsa"])
    for dtype in (torch.int32, torch.int64):
        ids = torch.tensor([[4, 2, 4, -1], [2, -1, 1, 0], [-1] * 4], dtype=dtype)
        orig = ids.clone()
        assert probe._canonical_indices(ids).tolist() == [
            [2, 4, 4, -1],
            [0, 1, 2, -1],
            [-1] * 4,
        ]
        assert torch.equal(orig, ids)


def test_deterministic_greedy_uses_engine_flag_only_when_requested():
    args = _CLI + ["--paired", "--greedy"]
    assert "enable_deterministic_inference" not in replay._config(
        replay._parse_args(args)
    )
    flags = args + ["--deterministic-inference"]
    assert (
        replay._config(replay._parse_args(flags))["enable_deterministic_inference"]
        is True
    )
    with pytest.raises(SystemExit):
        replay._parse_args(flags + ["--canonical-qsa"])


def test_repeat_keeps_first_latency_failure_and_all_arms(tmp_path, monkeypatch):
    calls = []

    def run(engine, root, layout, inputs, params, layers, **kwargs):
        calls.append(params["max_new_tokens"])
        for arm in ("warmup", "a1", "b1", "b2", "a2"):
            (root / arm).mkdir()
        if len(calls) == 1:
            raise replay._LatencyRegression("failed first")

    monkeypatch.setattr(replay, "_run_paired", run)
    with pytest.raises(replay._LatencyRegression, match=r"rounds \[0\]"):
        replay._repeat_paired(
            SimpleNamespace(flush_cache=lambda: SimpleNamespace(success=True)),
            tmp_path,
            None,
            [],
            {"max_new_tokens": 16},
            [],
            [64, 64],
            False,
        )
    assert calls == [16, 64, 64]
    assert len(list(tmp_path.glob("round-*/*"))) == 15
    with pytest.raises(SystemExit):
        replay._parse_args(_CLI + ["--repeat-new-tokens", "64"])


def test_count_only_default_is_scoped_to_tp1_attention_dp4(monkeypatch):
    monkeypatch.delenv("KV_PROBE_BATCH_FOUR", raising=False)
    for tp, dp in [(4, 1), (2, 2), (1, 4), (1, 8), (2, 4)]:
        widths = dict(attn_tp_size=tp, attn_dp_size=dp)
        assert probe._batch_four(widths) == ((tp, dp) == (1, 4))
    for value in ("0", "1"):
        monkeypatch.setenv("KV_PROBE_BATCH_FOUR", value)
        assert probe._batch_four(widths) == (value == "1")
    monkeypatch.setenv("KV_PROBE_BATCH_FOUR", "invalid")
    with pytest.raises(ValueError, match="KV_PROBE_BATCH_FOUR"):
        probe._batch_four(widths)


def test_real_sampling_maps_medium_to_native_low_and_keeps_original_limit():
    messages = [{"role": "user", "content": "sample"}]
    body = dict(
        model="qwen4-35b-a3b",
        stream=False,
        messages=messages,
        thinking_enabled=True,
        reasoning_effort="medium",
        max_tokens=65536,
        temperature=1.0,
        top_p=0.95,
    )

    def encode(actual, **kwargs):
        assert actual == messages and kwargs["enable_thinking"]
        assert kwargs["reasoning_effort"] == "low"
        assert "chat_template" not in kwargs
        return [1, 2, 3]

    tok = SimpleNamespace(
        chat_template="('xhigh', 'high', 'low', 'off')", apply_chat_template=encode
    )
    for n in (None, 64):
        assert replay._real_input(tok, body, n) == (
            [1, 2, 3],
            dict(temperature=1.0, top_p=0.95, max_new_tokens=n or 65536),
        )
    with pytest.raises(ValueError):
        replay._real_input(tok, body, 65537)
    assert body["reasoning_effort"] == "medium"
    assert "medium" not in tok.chat_template


def test_real_replay_rejects_greedy_and_inconsistent_windows():
    cli = _CLI + ["--paired", "--performance-only", "--real-request-indices", "0"]
    assert replay._parse_args(cli + ["--natural-completion"]).natural_completion
    for extra in (
        ["--greedy"],
        ["--repeat-new-tokens", "64"],
        ["--real-request-indices", "-1"],
    ):
        with pytest.raises(SystemExit):
            replay._parse_args(cli + extra)


def test_real_non_thinking_request_keeps_effort_unset():
    def encode(messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        assert kwargs["reasoning_effort"] is None
        return [1]

    body = dict(
        model="qwen4-35b-a3b",
        messages=[],
        stream=False,
        thinking_enabled=False,
        max_tokens=65536,
        temperature=1.0,
        top_p=0.95,
    )
    tok = SimpleNamespace(chat_template="native", apply_chat_template=encode)
    assert replay._real_input(tok, body, None)[1]["max_new_tokens"] == 65536
    with pytest.raises(ValueError):
        replay._real_input(tok, dict(body, reasoning_effort="medium"), None)


def test_natural_consecutive_requests_have_distinct_ids(tmp_path, monkeypatch):
    path = tmp_path / "in.jsonl"
    path.write_text('{"body":{}}\n')
    args = replay._parse_args(
        _CLI
        + [
            "--paired",
            "--performance-only",
            "--natural-completion",
            "--real-request-indices",
            "0",
            "0",
        ]
    )
    args.request_file = str(path)
    seen = []

    def run(engine, requests):
        rid = requests[0]["rid"]
        seen.append(rid)
        (tmp_path / "b1").mkdir()
        return [
            dict(meta_info=dict(completion_tokens=2, finish_reason={"type": "stop"}))
        ]

    def check(rows, receipts, layout, layers, n, lengths, prefix):
        assert seen[-1] == prefix + "/kv-probe-0"
        assert rows[0]["rid"] == "kv-probe-0"

    monkeypatch.setattr(
        replay, "_real_input", lambda *a: ([1], dict(max_new_tokens=65536))
    )
    monkeypatch.setattr(replay, "_run_requests", run)
    monkeypatch.setattr(replay, "_read_records", lambda path: [dict(rid=seen[-1])])
    monkeypatch.setattr(replay, "_validate_eventual", check)
    monkeypatch.setenv("KV_PROBE_NATURAL_ROWS", "8192")
    replay._real_replay(
        args,
        None,
        replay._make_layout(4, 1, 1),
        tmp_path,
        set(),
        lambda **kw: SimpleNamespace(
            flush_cache=lambda: SimpleNamespace(success=True), shutdown=lambda: None
        ),
    )
    assert len(set(seen)) == 2


@pytest.mark.parametrize("dp", [1, 2, 4])
@pytest.mark.parametrize("ep", [2, 4])
def test_qwen_attention_dp_expert_parallel_mesh(dp, ep):
    args = replay._parse_args(
        _CLI + ["--world-size", "4", "--attn-dp-size", str(dp), "--ep-size", str(ep)]
    )
    layout = replay._layout_from_args(args)
    cfg = replay._config(args)
    assert (cfg["tp_size"], cfg["attn_dp_size"], cfg["ep_size"], cfg["dp_size"]) == (
        4,
        dp,
        ep,
        1,
    )
    for rank in range(4):
        group, local = divmod(rank, 4 // dp)
        expert, moe_tp = divmod(rank, 4 // ep)
        parallel = _fake_parallel(
            4,
            1,
            dp,
            tp_rank=rank,
            attn_dp_rank=group,
            attn_tp_rank=local,
            dp_rank=group if dp > 1 else None,
            ep_size=ep,
            moe_dp_size=1,
            moe_ep_rank=expert,
            moe_tp_rank=moe_tp,
        )
        row = dict(probe._parallel_info(parallel), rid=f"kv-probe-{group}")
        replay._check_identity(row, layout, rank)
        for key in ("moe_ep_rank", "moe_tp_rank"):
            with pytest.raises(RuntimeError, match=key):
                replay._check_identity(dict(row, **{key: row[key] + 1}), layout, rank)
        for key in ("moe_ep_size", "ep_size"):
            with pytest.raises(RuntimeError, match=key):
                replay._check_identity(
                    dict(row, widths=dict(row["widths"], **{key: 1})), layout, rank
                )


@pytest.mark.parametrize("ep", [0, -1, 3, 8])
def test_qwen_rejects_invalid_ep_width(ep):
    with pytest.raises(RuntimeError, match="ep_size"):
        replay._parse_args(_CLI + ["--world-size", "4", "--ep-size", str(ep)])
