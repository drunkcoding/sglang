import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "kv_host_mirror_replay", Path(__file__).with_name("replay.py")
)
replay = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(replay)

_RANKS = range(8)
_LAYERS = (0, 1, 2)
_PROMPT = 5
_COMPLETION = 3  # one extend record plus two decode records per rank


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
            _record(rank, step, "decode", slack) for step in range(2, _COMPLETION + 1)
        )
    return rows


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
    # DeepSeek / off-boundary steps carry an empty mapping.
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

    # Flat config with an unrelated vision depth.
    assert load(
        {"num_hidden_layers": 3, "vision_config": {"num_hidden_layers": 9}}
    ) == {0, 1, 2}
    # Nested text_config wins over the vision tower.
    assert load(
        {
            "text_config": {"num_hidden_layers": 4},
            "vision_config": {"num_hidden_layers": 9},
        }
    ) == {0, 1, 2, 3}
    # Top-level num_hidden_layers overrides the nested text_config value.
    assert load(
        {"text_config": {"num_hidden_layers": 4}, "num_hidden_layers": 2}
    ) == {0, 1}

    # No default count and no fallback to the vision tower.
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


def test_launch_flags():
    def args(model):
        return SimpleNamespace(
            model=model, model_dir="/model", tokenizer_dir="/tokenizer"
        )

    qwen = replay._config(args("qwen"))
    assert qwen["tp_size"] == 8
    assert qwen["language_model_only"] is True
    assert qwen["cuda_graph_backend_decode"] == "disabled"
    assert qwen["cuda_graph_backend_prefill"] == "disabled"
    assert qwen["disable_overlap_schedule"] is True
    assert qwen["ple_offload_backend"] == "pinned"
    deepseek = replay._config(args("deepseek"))
    assert deepseek["tp_size"] == 8
    assert deepseek["language_model_only"] is True
    assert deepseek["cuda_graph_backend_decode"] == "disabled"
    assert deepseek["disable_overlap_schedule"] is True
    assert "ple_offload_backend" not in deepseek
    assert "ep_size" not in qwen
    assert deepseek["ep_size"] == 8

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
