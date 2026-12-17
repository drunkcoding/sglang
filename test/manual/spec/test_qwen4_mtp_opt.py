# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Qwen4-Exp MTP=1 optimizations under DP-Attention + EP.

Designed to run both in full PyTorch/CUDA environments and in lightweight
host-only environments (without torch installed) via AST + mocked-runtime tests.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import pathlib
import sys
import types
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SRT_ROOT = REPO_ROOT / "python" / "sglang" / "srt"


def _read_text(rel_path: str) -> str:
    return (SRT_ROOT / rel_path).read_text(encoding="utf-8")


@contextlib.contextmanager
def _patched_modules(stubs: dict):
    saved = {}
    try:
        for name, mod in stubs.items():
            saved[name] = sys.modules.get(name)
            sys.modules[name] = mod
        yield
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


def _load_module(module_name: str, file_path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeEnv:
    def __init__(self, val: bool):
        self._val = val

    def get(self) -> bool:
        return self._val


class TestQwen4MtpOpt(unittest.TestCase):
    def test_eagle_worker_v2_allows_attn_dp_post_verify_graph(self):
        src = _read_text("speculative/eagle_worker_v2.py")
        tree = ast.parse(src)
        target_fn = None
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.FunctionDef)
                and node.name == "_init_post_verify_graphs"
            ):
                target_fn = node
                break
        self.assertIsNotNone(target_fn)
        fn_src = ast.get_source_segment(src, target_fn)
        assert fn_src is not None
        self.assertNotIn("attn_dp_enabled", fn_src)
        self.assertIn("self.topk != 1", fn_src)
        self.assertIn("not _is_cuda", fn_src)

    def test_sampling_batch_info_fast_copy_allows_ep(self):
        src = _read_text("sampling/sampling_batch_info.py")
        tree = ast.parse(src)
        target_fn = None
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "_fast_copy_enabled":
                target_fn = node
                break
        self.assertIsNotNone(target_fn)
        fn_src = ast.get_source_segment(src, target_fn)
        assert fn_src is not None
        self.assertNotIn("moe_ep_size", fn_src)
        self.assertIn("SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH", fn_src)

    def test_sharded_verify_whitelist_includes_qwen4_exp(self):
        src = _read_text("speculative/eagle_worker_common.py")
        tree = ast.parse(src)
        whitelist = None
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Name)
                        and target.id == "_SHARDED_VERIFY_TARGET_MODEL_CLASSES"
                    ):
                        whitelist = ast.literal_eval(node.value.args[0])
        self.assertIsNotNone(whitelist)
        self.assertIn("Qwen4ExpForConditionalGeneration", whitelist)

    def test_post_verify_graphs_dp_key_and_local_capture(self):
        events = []

        class FakeCUDAGraph:
            pass

        class FakeStream:
            def wait_stream(self, _other):
                events.append("wait_stream")

        class FakeEvent:
            def record(self, *_args):
                pass

        @contextlib.contextmanager
        def fake_cuda_graph(_graph, *, pool, stream, capture_error_mode):
            events.append(("torch.cuda.graph", capture_error_mode))
            yield

        @contextlib.contextmanager
        def fake_parallel_graph_capture(stream=None):
            events.append("parallel_state.graph_capture")
            yield types.SimpleNamespace(stream=stream)

        fake_cuda = types.SimpleNamespace(
            CUDAGraph=FakeCUDAGraph,
            Stream=FakeStream,
            Event=FakeEvent,
            graph_pool_handle=lambda: "pool0",
            current_stream=lambda: FakeStream(),
            graph=fake_cuda_graph,
        )
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = fake_cuda
        fake_torch.Generator = object
        fake_torch.Tensor = object
        fake_torch.device = object

        parallel_state_obj = types.SimpleNamespace(attn_dp_enabled=True, attn_tp_size=1)

        stubs = {
            "torch": fake_torch,
            "sglang": types.ModuleType("sglang"),
            "sglang.kernels": types.ModuleType("sglang.kernels"),
            "sglang.kernels.ops": types.ModuleType("sglang.kernels.ops"),
            "sglang.kernels.ops.memory": types.ModuleType("sglang.kernels.ops.memory"),
            "sglang.kernels.ops.memory.small_field_copy": types.SimpleNamespace(
                SmallFieldCopyPlan=object
            ),
            "sglang.srt": types.ModuleType("sglang.srt"),
            "sglang.srt.configs": types.ModuleType("sglang.srt.configs"),
            "sglang.srt.configs.hybrid_arch": types.SimpleNamespace(
                mambaish_config=lambda _cfg: None
            ),
            "sglang.srt.environ": types.SimpleNamespace(
                envs=types.SimpleNamespace(
                    SGLANG_OPT_SPEC_POST_VERIFY_ONE_LAUNCH_LOAD=_FakeEnv(False)
                )
            ),
            "sglang.srt.layers": types.ModuleType("sglang.srt.layers"),
            "sglang.srt.layers.attention": types.ModuleType(
                "sglang.srt.layers.attention"
            ),
            "sglang.srt.layers.attention.mamba": types.ModuleType(
                "sglang.srt.layers.attention.mamba"
            ),
            "sglang.srt.layers.attention.mamba.mamba2_metadata": types.SimpleNamespace(
                ForwardStateSlots=object
            ),
            "sglang.srt.speculative": types.ModuleType("sglang.srt.speculative"),
            "sglang.srt.speculative.eagle_worker_common": types.SimpleNamespace(
                STOCK_SPECULATIVE_RUNTIME_HOOKS=object(),
                make_post_verify_io=lambda **kwargs: kwargs,
            ),
            "sglang.srt.speculative.spec_utils": types.SimpleNamespace(
                SIMULATE_ACC_LEN=0
            ),
            "sglang.srt.runtime_context": types.SimpleNamespace(
                get_parallel=lambda: parallel_state_obj
            ),
            "sglang.srt.distributed": types.ModuleType("sglang.srt.distributed"),
            "sglang.srt.distributed.parallel_state": types.SimpleNamespace(
                graph_capture=fake_parallel_graph_capture
            ),
        }

        with _patched_modules(stubs):
            mod = _load_module(
                "_test_eagle_post_verify_graphs",
                SRT_ROOT / "speculative/eagle_post_verify_graphs.py",
            )

            target_worker = types.SimpleNamespace(
                model_runner=types.SimpleNamespace(watermark_state=None)
            )

            # Case 1: DP-Attention with attn_tp_size=1 -> local_capture_only=True
            graphs = mod.EaglePostVerifyGraphs(
                target_worker=target_worker,
                simulated_acc_len_rng=None,
            )
            self.assertTrue(graphs._attn_dp_enabled)
            self.assertTrue(graphs._graphs._local_capture_only)

            fake_logits = types.SimpleNamespace(data_ptr=lambda: 0x1234)
            batch = types.SimpleNamespace(
                seq_lens=[10, 20],
                forward_mode=types.SimpleNamespace(is_idle=lambda: False),
                has_grammar=False,
                hisparse_coordinator=None,
                return_logprob=False,
                mamba_track_indices=None,
                sampling_info=types.SimpleNamespace(
                    acc_additive_penalties=None,
                    acc_scaling_penalties=None,
                    logit_bias=None,
                    sampling_seed=None,
                    need_min_p_sampling=False,
                    has_watermark_candidates=False,
                    is_all_greedy=True,
                    need_top_k_sampling=False,
                    need_top_p_sampling=False,
                ),
            )
            verify_input = types.SimpleNamespace(
                topk=1,
                draft_probs=None,
                draft_token_num=2,
                max_tree_depth=2,
            )

            # Unsharded logits allowed under DP-Attention
            key_ok = graphs._key(
                batch,
                verify_input,
                types.SimpleNamespace(
                    next_token_logits=fake_logits, next_token_logits_vocab_shard=None
                ),
                can_run_cuda_graph=True,
            )
            self.assertIsNotNone(key_ok)

            # Sharded logits rejected under DP-Attention (avoids global-TP collective)
            key_blocked = graphs._key(
                batch,
                verify_input,
                types.SimpleNamespace(
                    next_token_logits=fake_logits,
                    next_token_logits_vocab_shard=object(),
                ),
                can_run_cuda_graph=True,
            )
            self.assertIsNone(key_blocked)

            # Local capture bypasses parallel_state.graph_capture()
            events.clear()
            pv = mod._PostVerifyGraphs(
                body=lambda _slot: ("out",),
                commit=lambda _slot, _out: None,
                sim_rng=None,
                local_capture_only=True,
            )
            pv._capture(types.SimpleNamespace(num_requests=4))
            self.assertNotIn("parallel_state.graph_capture", events)
            self.assertEqual(
                events.count(("torch.cuda.graph", "thread_local")),
                2,
            )

            # Non-local capture (e.g. pure TP or DP+attn_tp>1) still enters graph_capture()
            events.clear()
            parallel_state_obj.attn_tp_size = 2
            graphs_tp2 = mod.EaglePostVerifyGraphs(
                target_worker=target_worker,
                simulated_acc_len_rng=None,
            )
            self.assertFalse(graphs_tp2._graphs._local_capture_only)
            pv_tp = mod._PostVerifyGraphs(
                body=lambda _slot: ("out",),
                commit=lambda _slot, _out: None,
                sim_rng=None,
                local_capture_only=False,
            )
            pv_tp._capture(types.SimpleNamespace(num_requests=4))
            self.assertIn("parallel_state.graph_capture", events)

    def test_qwen4_ple_verify_fast_path_structure_and_equivalence(self):
        src = _read_text("models/qwen4_exp.py")
        self.assertIn("use_verify_fast_path: bool", src)
        self.assertIn("elif use_verify_fast_path:", src)
        self.assertIn("elif batch.use_verify_fast_path:", src)
        self.assertIn("if batch.use_verify_fast_path:", src)
        self.assertIn(
            "if not (batch.use_decode_fast_path or batch.use_verify_fast_path):",
            src,
        )

        # Verify pure-index equivalence between [req_indices, token_offsets] gather
        # and dense reshape for fixed-width verify rows (B sequences x W tokens).
        seq_count, row_width, ngram_size = 5, 2, 3
        total_tokens = seq_count * row_width
        history = [
            [100 * b + h for h in range(ngram_size - 1)] for b in range(seq_count)
        ]
        tokens = [1000 + i for i in range(total_tokens)]

        # Legacy scatter into [B, W]
        padded_legacy = [[-1] * row_width for _ in range(seq_count)]
        for pos in range(total_tokens):
            r = pos // row_width
            o = pos % row_width
            padded_legacy[r][o] = tokens[pos]

        # Fast-path direct view [B, W]
        padded_fast = [
            tokens[b * row_width : (b + 1) * row_width] for b in range(seq_count)
        ]
        self.assertEqual(padded_legacy, padded_fast)

        # Unfold windows [B, W, ngram_size]
        ngram_ctx = [history[b] + padded_fast[b] for b in range(seq_count)]
        unfolded = [
            [ngram_ctx[b][w : w + ngram_size] for w in range(row_width)]
            for b in range(seq_count)
        ]
        gathered_legacy = [
            unfolded[pos // row_width][pos % row_width] for pos in range(total_tokens)
        ]
        reshaped_fast = [
            unfolded[b][w] for b in range(seq_count) for w in range(row_width)
        ]
        self.assertEqual(gathered_legacy, reshaped_fast)


if __name__ == "__main__":
    unittest.main()
