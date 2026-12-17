"""CPU unit tests for SM120 Qwen4 BF16 Triton fallback tile gating."""

from __future__ import annotations

import ast
import os
import sys
import types
import unittest
from unittest import mock


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
CONFIG_PATH = (
    "python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py"
)
FUSED_MOE_PATH = "python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py"
ENVIRON_PATH = "python/sglang/srt/environ.py"
TRITON_UTILS_MODULE = "sglang.srt.layers.moe.moe_runner.triton_utils"

W1_SHAPE = (512, 512, 2560)
W2_SHAPE = (512, 2560, 256)
DEVICE_NAME = "NVIDIA RTX PRO 5000 72GB Blackwell"
TILE = {
    "BLOCK_SIZE_M": 64,
    "BLOCK_SIZE_N": 128,
    "BLOCK_SIZE_K": 64,
    "GROUP_SIZE_M": 4,
}
DEFAULT = {
    "BLOCK_SIZE_M": 64,
    "BLOCK_SIZE_N": 64,
    "BLOCK_SIZE_K": 32,
    "GROUP_SIZE_M": 8,
}
BF16 = object()
FP16 = object()


def _load_source(rel_path: str, func_names: list[str], assign_names: set[str], ns: dict):
    path = os.path.join(REPO_ROOT, rel_path)
    with open(path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=path)
    body = [ast.parse("from __future__ import annotations").body[0]]
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in func_names:
            body.append(node)
        elif isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if names & assign_names:
                body.append(node)
    mod = ast.Module(body=body, type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, path, "exec"), ns)
    return ns


class _EnvVal:
    def __init__(self, value):
        self._value = value

    def get(self):
        return self._value


class _Logger:
    def warning_once(self, *args, **kwargs):
        pass


def _base_state() -> dict:
    return {
        "enabled": True,
        "override": None,
        "lookup": None,
        "deterministic": False,
        "batch_invariant": False,
        "sm120": True,
        "device": DEVICE_NAME,
        "current_device": 2,
        "device_calls": [],
        "config_calls": [],
        "tuned_up": None,
        "tuned_down": None,
    }


_RESOLVE_DEFAULTS = {
    "w1_shape": W1_SHAPE,
    "w2_shape": W2_SHAPE,
    "top_k": 10,
    "dtype": None,
    "M": 1024,
    "is_marlin": False,
    "block_shape": None,
    "per_channel_quant": False,
    "return_down_config": False,
    "input_dtype": BF16,
}


def _resolve(state: dict, **overrides):
    def fake_get_device_name(device_id=0):
        state["device_calls"].append(device_id)
        if device_id == state["current_device"]:
            return state["device"]
        return "NVIDIA RTX PRO 6000 Blackwell"

    def fake_get_moe_configs(*args, **kwargs):
        down_moe = kwargs.get("down_moe")
        state["config_calls"].append((args, tuple(sorted(kwargs.items()))))
        return state["tuned_down"] if down_moe else state["tuned_up"]

    ns = {
        "envs": types.SimpleNamespace(
            SGLANG_SM120_QWEN4_TRITON_TILE=_EnvVal(state["enabled"])
        ),
        "torch": types.SimpleNamespace(
            bfloat16=BF16,
            cuda=types.SimpleNamespace(current_device=lambda: state["current_device"]),
        ),
        "is_sm120": lambda: state["sm120"],
        "get_device_name": fake_get_device_name,
        "is_batch_invariant_mode_enabled": lambda: state["batch_invariant"],
        "get_exec": lambda: types.SimpleNamespace(
            deterministic=types.SimpleNamespace(
                enable_deterministic_inference=state["deterministic"]
            )
        ),
        "logger": _Logger(),
        "get_moe_configs": fake_get_moe_configs,
        "get_default_config": lambda *args, **kwargs: dict(DEFAULT),
    }
    _load_source(
        CONFIG_PATH,
        ["_should_use_sm120_qwen4_triton_tile", "try_get_optimal_moe_config"],
        {"_SM120_QWEN4_TRITON_TILE", "_SM120_QWEN4_DEVICE_NAME"},
        ns,
    )
    fake = types.ModuleType(TRITON_UTILS_MODULE)
    fake.get_config = lambda: state["override"]
    fake.get_config_lookup = lambda: state["lookup"]
    params = dict(_RESOLVE_DEFAULTS)
    params.update(overrides)
    with mock.patch.dict(sys.modules, {TRITON_UTILS_MODULE: fake}):
        return ns["try_get_optimal_moe_config"](**params)


class _FakeTensor:
    def __init__(self, shape, dtype):
        self.shape = shape
        self.dtype = dtype

    def element_size(self):
        return 2

    def stride(self):
        return (self.shape[-1], 1)


def _prepare_capture(hidden_dtype, w1_dtype, w2_dtype, **quant):
    calls = []

    def fake_try(w1_shape, w2_shape, top_k, dtype, M, **kwargs):
        calls.append({"w1_shape": w1_shape, "kwargs": kwargs})
        return dict(DEFAULT), (None, None)

    ns = {
        "padding_size": 0,
        "_use_aiter": False,
        "logger": _Logger(),
        "torch": types.SimpleNamespace(bfloat16=BF16),
        "get_config_dtype_str": lambda **kwargs: (
            "fp8_w8a8" if kwargs.get("use_fp8_w8a8") else None
        ),
        "try_get_optimal_moe_config": fake_try,
        "_moe_support_tma": lambda: False,
        "moe_align_block_size": lambda *args, **kwargs: (None, None, None),
    }
    _load_source(FUSED_MOE_PATH, ["_prepare_fused_moe_run"], set(), ns)
    flags = {
        "use_fp8_w8a8": False,
        "use_int8_w8a8": False,
        "use_int8_w8a16": False,
        "use_int4_w4a16": False,
    }
    flags.update(quant)
    ns["_prepare_fused_moe_run"](
        _FakeTensor((1024, 2560), hidden_dtype),
        _FakeTensor(W1_SHAPE, w1_dtype),
        _FakeTensor(W2_SHAPE, w2_dtype),
        _FakeTensor((1024, 10), None),
        per_channel_quant=False,
        block_shape=None,
        **flags,
    )
    return calls[0]["kwargs"]


class TestSm120Qwen4TritonTile(unittest.TestCase):
    def test_env_flag_declared_false(self):
        path = os.path.join(REPO_ROOT, ENVIRON_PATH)
        with open(path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=path)
        found = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "SGLANG_SM120_QWEN4_TRITON_TILE"
                ):
                    self.assertIsInstance(node.value, ast.Call)
                    self.assertEqual(node.value.func.id, "EnvBool")
                    self.assertEqual(len(node.value.args), 1)
                    self.assertIsInstance(node.value.args[0], ast.Constant)
                    self.assertIs(node.value.args[0].value, False)
                    found = True
        self.assertTrue(found)

    def test_tile_boundaries_and_default_fallback(self):
        state = _base_state()
        for m in (513, 1024, 3276):
            self.assertEqual(_resolve(state, M=m), TILE)
        for m in (0, 512, 3277):
            self.assertEqual(_resolve(state, M=m), DEFAULT)

    def test_wrong_shape_topk_dtype_and_quant_fall_back(self):
        state = _base_state()
        cases = [
            {"w1_shape": (512, 512, 2048)},
            {"w1_shape": (512, 256, 2560)},
            {"w2_shape": (512, 2560, 128)},
            {"w2_shape": (512, 2048, 256)},
            {"top_k": 9},
            {"top_k": 11},
            {"dtype": "fp8_w8a8"},
            {"dtype": "int8_w8a8"},
            {"dtype": "int8_w8a16"},
            {"dtype": "int4_w4a16"},
            {"dtype": "float32"},
            {"input_dtype": None},
            {"input_dtype": FP16},
            {"block_shape": [128, 128]},
            {"per_channel_quant": True},
            {"is_marlin": True},
        ]
        for case in cases:
            with self.subTest(case=case):
                self.assertEqual(_resolve(state, **case), DEFAULT)

    def test_disabled_platform_and_mode_gates(self):
        cases = [
            ("enabled", False),
            ("sm120", False),
            ("device", "NVIDIA RTX PRO 6000 Blackwell"),
            ("device", "NVIDIA B200"),
            ("deterministic", True),
            ("batch_invariant", True),
        ]
        for key, value in cases:
            state = _base_state()
            state[key] = value
            with self.subTest(key=key, value=value):
                self.assertEqual(_resolve(state), DEFAULT)

    def test_overrides_lookup_and_tuned_configs_win(self):
        state = _base_state()
        override = {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64}
        state["override"] = override
        self.assertIs(_resolve(state), override)

        state = _base_state()
        state["lookup"] = (1000, 10)
        self.assertEqual(_resolve(state), DEFAULT)
        self.assertEqual(_resolve(state, M=1000), DEFAULT)

        tuned = {1024: {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 64}}
        state = _base_state()
        state["tuned_up"] = tuned
        self.assertEqual(_resolve(state), tuned[1024])

        # A tuned down config alone also blocks the tile in either direction.
        state = _base_state()
        state["tuned_down"] = tuned
        self.assertEqual(_resolve(state), DEFAULT)
        config, (down_cfg, max_block_m) = _resolve(state, return_down_config=True)
        self.assertEqual(config, DEFAULT)
        self.assertEqual(down_cfg["BLOCK_SIZE_N"], 32)
        self.assertEqual(down_cfg["BLOCK_SIZE_M"], DEFAULT["BLOCK_SIZE_M"])
        self.assertEqual(max_block_m, 16)

        config, (down_cfg, max_block_m) = _resolve(
            _base_state(), return_down_config=True
        )
        self.assertEqual(config, TILE)
        self.assertIsNone(down_cfg)
        self.assertIsNone(max_block_m)

    def test_device_gate_uses_current_cuda_device(self):
        state = _base_state()
        state["current_device"] = 3
        self.assertEqual(_resolve(state, M=1024), TILE)
        self.assertTrue(state["device_calls"])
        self.assertEqual(set(state["device_calls"]), {3})

        # The default device 0 is not the target name; the gate must inspect
        # the current device only and fall back when it is not the target.
        state = _base_state()
        state["current_device"] = 2
        state["device"] = "NVIDIA RTX PRO 6000 Blackwell"
        self.assertEqual(_resolve(state, M=1024), DEFAULT)
        self.assertEqual(state["device_calls"], [2])

    def test_down_config_requested_at_most_once(self):
        state = _base_state()
        _resolve(state, return_down_config=True)
        down_calls = [c for c in state["config_calls"] if ("down_moe", True) in c[1]]
        self.assertEqual(len(down_calls), 1)

        state = _base_state()
        _resolve(state)
        down_calls = [c for c in state["config_calls"] if ("down_moe", True) in c[1]]
        self.assertEqual(len(down_calls), 1)

        tuned = {1024: {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 64}}
        state = _base_state()
        state["tuned_up"] = tuned
        _resolve(state)
        down_calls = [c for c in state["config_calls"] if ("down_moe", True) in c[1]]
        self.assertEqual(len(down_calls), 0)

    def test_prepare_fused_moe_run_forwards_bf16_input_dtype(self):
        kwargs = _prepare_capture(BF16, BF16, BF16)
        self.assertIs(kwargs["input_dtype"], BF16)

        for hidden_dtype, w1_dtype, w2_dtype, quant in [
            (BF16, BF16, BF16, {"use_fp8_w8a8": True}),
            (BF16, BF16, BF16, {"use_int8_w8a8": True}),
            (BF16, BF16, BF16, {"use_int8_w8a16": True}),
            (BF16, BF16, BF16, {"use_int4_w4a16": True}),
            (FP16, FP16, FP16, {}),
            (BF16, FP16, BF16, {}),
        ]:
            with self.subTest(
                hidden=hidden_dtype, w1=w1_dtype, w2=w2_dtype, quant=quant
            ):
                self.assertIsNone(
                    _prepare_capture(hidden_dtype, w1_dtype, w2_dtype, **quant)[
                        "input_dtype"
                    ]
                )


if __name__ == "__main__":
    unittest.main()
