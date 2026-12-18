# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Pure-Python unit tests for repetition-loop truncation (1A) and fallback (1B)."""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
UTIL_PATH = REPO_ROOT / "python/sglang/srt/utils/repetition_loop_fallback.py"
ENVIRON_PATH = REPO_ROOT / "python/sglang/srt/environ.py"
REQ_TYPES_PATH = REPO_ROOT / "python/sglang/srt/managers/req_types.py"
SCHEDULE_BATCH_PATH = REPO_ROOT / "python/sglang/srt/managers/schedule_batch.py"
TOKENIZER_MGR_PATH = REPO_ROOT / "python/sglang/srt/managers/tokenizer_manager.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


rlf = _load_module("_test_repetition_loop_fallback_mod", UTIL_PATH)
env_mod = _load_module("_test_environ_mod", ENVIRON_PATH)


class _FakeTokenizer:
    def decode(self, ids, skip_special_tokens=True):
        return " ".join(f"t{i}" for i in ids)


class _FakeReqInput:
    def __init__(
        self,
        rid="req-1",
        text="hello",
        input_ids=None,
        sampling_params=None,
        stream=False,
        return_logprob=False,
        return_hidden_states=False,
        return_sampling_mask=False,
        input_embeds=None,
        positional_embed_overrides=None,
        session_params=None,
        mm=False,
    ):
        self.rid = rid
        self.text = text
        self.input_ids = input_ids
        self.sampling_params = sampling_params or {}
        self.stream = stream
        self.is_single = True
        self.return_logprob = return_logprob
        self.return_hidden_states = return_hidden_states
        self.return_sampling_mask = return_sampling_mask
        self.input_embeds = input_embeds
        self.positional_embed_overrides = positional_embed_overrides
        self.session_params = session_params
        self._mm = mm

    def contains_mm_input(self):
        return self._mm


class TestRepetitionLoopEnvDefaults(unittest.TestCase):
    def test_env_defaults_and_from_envs(self):
        envs = env_mod.envs
        self.assertEqual(envs.SGLANG_REPETITION_LOOP_FALLBACK.get(), "off")
        cfg_off = rlf.RepetitionLoopConfig.from_envs(envs)
        self.assertFalse(cfg_off.enabled)
        self.assertEqual(cfg_off.fallback_max_retries, 0)

        with envs.SGLANG_REPETITION_LOOP_FALLBACK.override("truncate"):
            cfg_1a = rlf.RepetitionLoopConfig.from_envs(envs)
            self.assertTrue(cfg_1a.enabled)
            self.assertEqual(cfg_1a.fallback_max_retries, 0)

        for val in ("1", "retry", "on"):
            with envs.SGLANG_REPETITION_LOOP_FALLBACK.override(val):
                cfg_1b = rlf.RepetitionLoopConfig.from_envs(envs)
                self.assertTrue(cfg_1b.enabled)
                self.assertEqual(cfg_1b.fallback_max_retries, 1)
                self.assertEqual(cfg_1b.window, 512)
                self.assertAlmostEqual(cfg_1b.fallback_repetition_penalty, 1.08)
                self.assertAlmostEqual(cfg_1b.fallback_presence_penalty, 0.2)

        with envs.SGLANG_REPETITION_LOOP_FALLBACK.override("bogus"):
            with self.assertRaises(ValueError):
                rlf.RepetitionLoopConfig.from_envs(envs)


class TestRepetitionLoopDetector(unittest.TestCase):
    def setUp(self):
        self.cfg = rlf.RepetitionLoopConfig(
            enabled=True,
            window=512,
            check_interval=32,
            max_period=128,
            min_repeats=4,
            min_total_tokens=128,
        )

    def test_disabled_returns_none(self):
        cfg = rlf.RepetitionLoopConfig(enabled=False)
        self.assertIsNone(rlf.detect_repetition_loop([7] * 300, cfg))

    def test_non_repeating_and_false_positive_guards(self):
        # Strictly increasing normal tokens
        self.assertIsNone(rlf.detect_repetition_loop(list(range(400)), self.cfg))
        # Short repeated separator (< min_total_tokens=128)
        self.assertIsNone(
            rlf.detect_repetition_loop(list(range(200)) + [42] * 60, self.cfg)
        )
        # Only 3 repeats of a 50-token phrase (< min_repeats=4)
        phrase = list(range(1000, 1050))
        self.assertIsNone(rlf.detect_repetition_loop(phrase * 3, self.cfg))
        # Earlier repetition that recovered into fresh tokens
        recovered = [9] * 160 + list(range(500, 520))
        self.assertIsNone(rlf.detect_repetition_loop(recovered, self.cfg))

    def test_detects_fundamental_periods_and_exact_truncation(self):
        prefix = list(range(1, 51))  # 50 clean tokens
        for period, repeats in [(1, 140), (8, 20), (32, 5), (64, 4)]:
            unit = [1000 + i for i in range(period)]
            seq = prefix + unit * repeats
            m = rlf.detect_repetition_loop(seq, self.cfg)
            self.assertIsNotNone(m, f"failed for period={period}")
            self.assertEqual(m.period, period)
            self.assertEqual(m.repeats, repeats)
            self.assertEqual(m.loop_start, len(prefix))
            self.assertEqual(m.truncate_len, len(prefix) + period)
            self.assertEqual(m.original_len, len(seq))
            # Kept sequence equals prefix + single copy of unit
            self.assertEqual(seq[: m.truncate_len], prefix + unit)

    def test_detects_loop_beyond_window_offset(self):
        long_prefix = list(range(1, 901))  # 900 tokens > window=512
        unit = [2000 + i for i in range(16)]
        seq = long_prefix + unit * 10  # 160 repeated tokens at tail
        m = rlf.detect_repetition_loop(seq, self.cfg)
        self.assertIsNotNone(m)
        self.assertEqual(m.period, 16)
        self.assertEqual(m.repeats, 10)
        self.assertEqual(m.loop_start, 900)
        self.assertEqual(m.truncate_len, 916)


class TestNonStreamingFallback1B(unittest.TestCase):
    def setUp(self):
        self.cfg = rlf.RepetitionLoopConfig(
            enabled=True,
            fallback_max_retries=1,
            fallback_repetition_penalty=1.08,
            fallback_presence_penalty=0.2,
        )
        self.tok = _FakeTokenizer()

    def test_trim_response_reconciles_force_stream_overflush(self):
        full_ids = [1, 2, 3, 10, 11, 10, 11, 10, 11]
        out = {
            "text": self.tok.decode(full_ids),
            "output_ids": list(full_ids),
            "meta_info": {
                "id": "r1",
                "completion_tokens": len(full_ids),
                "finish_reason": {
                    "type": "stop",
                    "matched": "repetition_loop",
                    "period": 2,
                    "repeats": 3,
                    "truncate_len": 5,
                    "original_len": 9,
                },
            },
        }
        self.assertTrue(rlf.is_repetition_loop_finish(out["meta_info"]["finish_reason"]))
        trimmed, kept = rlf.trim_response_to_truncate_len(
            out, full_ids, tokenizer=self.tok
        )
        self.assertEqual(kept, [1, 2, 3, 10, 11])
        self.assertEqual(trimmed["output_ids"], [1, 2, 3, 10, 11])
        self.assertEqual(trimmed["meta_info"]["completion_tokens"], 5)
        self.assertEqual(trimmed["text"], "t1 t2 t3 t10 t11")

    def test_build_fallback_retry_input_adjusts_budget_and_penalties(self):
        orig = _FakeReqInput(
            rid="req-42",
            text="original prompt",
            sampling_params={
                "max_new_tokens": 100,
                "temperature": 0.7,
                "repetition_penalty": 1.0,
                "presence_penalty": 0.0,
            },
        )
        retry = rlf.build_fallback_retry_input(
            orig_obj=orig,
            prompt_ids=[100, 101, 102],
            truncated_output_ids=[1, 2, 3, 4],
            config=self.cfg,
            retry_index=1,
            max_context_len=500,
        )
        self.assertIsNotNone(retry)
        self.assertEqual(retry.rid, "req-42_repfb1")
        self.assertIsNone(retry.text)
        self.assertEqual(retry.input_ids, [100, 101, 102, 1, 2, 3, 4])
        self.assertEqual(retry.sampling_params["max_new_tokens"], 96)
        self.assertAlmostEqual(retry.sampling_params["repetition_penalty"], 1.08)
        self.assertAlmostEqual(retry.sampling_params["presence_penalty"], 0.2)
        self.assertAlmostEqual(retry.sampling_params["temperature"], 0.7)
        # Original sampling_params dict must not be mutated
        self.assertEqual(orig.sampling_params["max_new_tokens"], 100)

        # Higher user-supplied penalties must be preserved, not lowered
        orig_high = _FakeReqInput(
            rid="req-43",
            sampling_params={
                "max_new_tokens": 50,
                "repetition_penalty": 1.25,
                "presence_penalty": 0.5,
            },
        )
        retry_high = rlf.build_fallback_retry_input(
            orig_high, [10], [1, 2], self.cfg, retry_index=1
        )
        self.assertAlmostEqual(retry_high.sampling_params["repetition_penalty"], 1.25)
        self.assertAlmostEqual(retry_high.sampling_params["presence_penalty"], 0.5)

    def test_build_fallback_retry_input_rejects_ineligible_or_exhausted(self):
        # Streaming
        self.assertIsNone(
            rlf.build_fallback_retry_input(
                _FakeReqInput(stream=True), [1], [2], self.cfg
            )
        )
        # Multimodal
        self.assertIsNone(
            rlf.build_fallback_retry_input(
                _FakeReqInput(mm=True), [1], [2], self.cfg
            )
        )
        # Logprobs
        self.assertIsNone(
            rlf.build_fallback_retry_input(
                _FakeReqInput(return_logprob=True), [1], [2], self.cfg
            )
        )
        # Multi-sample / beam
        self.assertIsNone(
            rlf.build_fallback_retry_input(
                _FakeReqInput(sampling_params={"n": 2}), [1], [2], self.cfg
            )
        )
        self.assertIsNone(
            rlf.build_fallback_retry_input(
                _FakeReqInput(sampling_params={"beam_width": 2}), [1], [2], self.cfg
            )
        )
        # Budget exhausted
        self.assertIsNone(
            rlf.build_fallback_retry_input(
                _FakeReqInput(sampling_params={"max_new_tokens": 3}),
                [1],
                [2, 3, 4],
                self.cfg,
            )
        )
        # Retries disabled (1A-only mode)
        cfg_1a = rlf.RepetitionLoopConfig(enabled=True, fallback_max_retries=0)
        self.assertIsNone(
            rlf.build_fallback_retry_input(_FakeReqInput(), [1], [2], cfg_1a)
        )

    def test_merge_fallback_response_stitches_cleanly(self):
        prefix_out = {
            "text": "t1 t2",
            "output_ids": [1, 2],
            "meta_info": {
                "id": "orig-1",
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "cached_tokens": 8,
                "e2e_latency": 0.4,
                "finish_reason": {
                    "type": "stop",
                    "matched": "repetition_loop",
                    "truncate_len": 2,
                },
            },
        }
        retry_out = {
            "text": "t3 t4",
            "output_ids": [3, 4],
            "meta_info": {
                "id": "orig-1_repfb1",
                "prompt_tokens": 12,
                "completion_tokens": 2,
                "cached_tokens": 12,
                "e2e_latency": 0.25,
                "finish_reason": {"type": "stop", "matched": 151645},
            },
        }
        merged = rlf.merge_fallback_response(
            prefix_out=prefix_out,
            retry_out=retry_out,
            prefix_output_ids=[1, 2],
            retry_output_ids=[3, 4],
            orig_rid="orig-1",
            orig_prompt_tokens=10,
            retry_count=1,
            tokenizer=self.tok,
        )
        self.assertEqual(merged["text"], "t1 t2 t3 t4")
        self.assertEqual(merged["output_ids"], [1, 2, 3, 4])
        meta = merged["meta_info"]
        self.assertEqual(meta["id"], "orig-1")
        self.assertEqual(meta["prompt_tokens"], 10)
        self.assertEqual(meta["completion_tokens"], 4)
        self.assertEqual(meta["cached_tokens"], 8)
        self.assertAlmostEqual(meta["e2e_latency"], 0.65)
        self.assertEqual(meta["finish_reason"], {"type": "stop", "matched": 151645})
        self.assertEqual(
            meta["repetition_loop_fallback"],
            {
                "retries": 1,
                "prefix_tokens": 2,
                "retry_tokens": 2,
                "recovered": True,
            },
        )


class TestWiringAST(unittest.TestCase):
    def test_finish_repetition_loop_in_req_types(self):
        tree = ast.parse(REQ_TYPES_PATH.read_text(encoding="utf-8"))
        classes = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
        self.assertIn("FINISH_REPETITION_LOOP", classes)

    def test_schedule_batch_wiring(self):
        src = SCHEDULE_BATCH_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src)
        funcs = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        self.assertIn("_check_repetition_loop_finish", funcs)
        self.assertIn("self._check_repetition_loop_finish()", src)
        self.assertIn("self._last_repetition_check_len = 0", src)

    def test_tokenizer_manager_wiring(self):
        src = TOKENIZER_MGR_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src)
        async_funcs = {
            n.name for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef)
        }
        self.assertIn("_generate_single_with_repetition_fallback", async_funcs)
        self.assertIn("self._generate_single_with_repetition_fallback(", src)


if __name__ == "__main__":
    unittest.main()
