"""CPU contract and CUDA lifecycle tests for Qwen4 early compressed-index publish.

CPU tests inspect the real ``QSAIndexer._forward_impl`` AST to check that the
mirror hook runs after compression and before MQA selection, and exercise the
probe's early-timing validation helpers. CUDA tests use real aligned tensors and
the two-stage ``publish_compressed_k``/``publish`` path; each pool instance is
closed through cleanup.
"""

import ast
import dataclasses
import importlib.util
import math
import unittest
from pathlib import Path

import torch

from sglang.srt.mem_cache.async_kv_mirror import AsyncKVHostPool
from sglang.srt.model_executor.cuda_graph_buffer_registry import (
    CudaGraphBufferRegistry,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cuda_ci(est_time=20, stage="extra-a", runner_config="1-gpu-small")

_ROOT = Path(__file__).resolve().parents[4]
_INDEXER = _ROOT / "python/sglang/srt/layers/attention/qsa/qsa_indexer.py"
_PROBE = _ROOT / "benchmark/kv_host_mirror/probe.py"

_TIMING_KEYS = ("start_to_publish_ms", "done_to_layer_end_ms", "copy_ms")


def _load_probe():
    spec = importlib.util.spec_from_file_location(
        "kv_host_mirror_probe_early_test", _PROBE
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _call_name(node):
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


class TestEarlyPublishContractCpu(CustomTestCase):
    def test_hook_precedes_mqa_selection(self):
        tree = ast.parse(_INDEXER.read_text(encoding="utf-8"))
        indexer = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "QSAIndexer"
        )
        methods = {
            node.name: node
            for node in indexer.body
            if isinstance(node, ast.FunctionDef)
        }
        forward = methods["_forward_impl"]
        publish = None
        for stmt_index, stmt in enumerate(forward.body):
            if (
                isinstance(stmt, ast.Expr)
                and _call_name(stmt.value) == "_publish_compressed_k"
            ):
                publish = (stmt_index, stmt.lineno)
                break
        self.assertIsNotNone(publish, "missing _publish_compressed_k in _forward_impl")
        publish_stmt_index, publish_line = publish
        compress_lines = [
            node.lineno
            for node in ast.walk(forward)
            if _call_name(node) == "update_key_state_and_compress"
        ]
        self.assertTrue(compress_lines)
        self.assertLess(max(compress_lines), publish_line)
        mqa_names = {
            "select_decode_tokens",
            "select_prefill_tokens",
            "get_decode_mqa_inputs",
            "get_prefill_mqa_inputs",
        }
        mqa_calls = [
            node.lineno
            for node in ast.walk(forward)
            if _call_name(node) in mqa_names
        ]
        self.assertTrue(mqa_calls)
        self.assertLess(publish_line, min(mqa_calls))
        first_mqa_stmt = min(
            stmt_index
            for stmt_index, stmt in enumerate(forward.body)
            if any(_call_name(node) in mqa_names for node in ast.walk(stmt))
        )
        self.assertLess(publish_stmt_index, first_mqa_stmt)
        # The hook is not dead code: the helper calls the mirror method.
        hook = methods["_publish_compressed_k"]
        self.assertTrue(
            any(_call_name(node) == "publish_compressed_k" for node in ast.walk(hook))
        )

    def test_early_timing_helpers_validate_and_record(self):
        probe = _load_probe()
        layers = [0, 2]
        good = {
            0: {key: 0.25 for key in _TIMING_KEYS},
            2: {
                "start_to_publish_ms": 0.0,
                "done_to_layer_end_ms": 1.5,
                "copy_ms": 0.5,
            },
        }
        self.assertTrue(probe._early_hidden(good, layers))
        record = probe._early_record(good, layers)
        self.assertEqual(set(record), {"0", "2"})
        for layer in ("0", "2"):
            self.assertEqual(set(record[layer]), set(_TIMING_KEYS))
            for value in record[layer].values():
                self.assertTrue(math.isfinite(value))

        # Missing or extra layers fail.
        missing = {0: good[0]}
        self.assertFalse(probe._early_hidden(missing, layers))
        extra = {**good, 3: good[0]}
        self.assertFalse(probe._early_hidden(extra, layers))
        # Missing key and non-finite or negative timings fail.
        for key in _TIMING_KEYS:
            lacking = {0: dict(good[0]), 2: dict(good[2])}
            del lacking[0][key]
            self.assertFalse(probe._early_hidden(lacking, layers))
            for bad in (float("nan"), float("inf"), -0.01, True, "0.1"):
                invalid = {0: dict(good[0]), 2: dict(good[2])}
                invalid[0][key] = bad
                self.assertFalse(probe._early_hidden(invalid, layers))
        # No-group / DeepSeek plans have no early layers and empty records.
        self.assertEqual(
            probe._plan_early_layers(
                {0: {"k": ("s", "i"), "v": ("s", "i")}}
            ),
            [],
        )
        self.assertEqual(
            probe._plan_early_layers(
                {0: {"swa": ("s", "i"), "kv": ("s", "i"), "index": ("s", "i")}}
            ),
            [],
        )
        self.assertEqual(
            probe._plan_early_layers(
                {
                    0: {"k": ("s", "i"), "v": ("s", "i"), "index": ("s", "i")},
                    1: {"k": ("s", "i"), "v": ("s", "i")},
                }
            ),
            [0],
        )
        self.assertTrue(probe._early_hidden({}, []))
        self.assertFalse(probe._early_hidden({0: good[0]}, []))
        self.assertEqual(probe._early_record({}, []), {})

    def test_eager_runner_mirror_survives_replace_and_extract_buffer(self):
        registry = CudaGraphBufferRegistry(
            device=torch.device("cpu"), max_bs=1, max_num_tokens=1
        )

        def new_batch(mode):
            ids = torch.ones(1, dtype=torch.long)
            return ForwardBatch(
                forward_mode=mode,
                batch_size=1,
                input_ids=ids,
                req_pool_indices=ids,
                seq_lens=ids,
                out_cache_loc=ids,
                seq_lens_sum=1,
            )

        for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
            with self.subTest(mode=mode):
                sentinel = object()
                fb = new_batch(mode)
                self.assertIsNone(fb.kv_host_mirror)
                fb.kv_host_mirror = sentinel
                self.assertIs(fb.kv_host_mirror, sentinel)
                self.assertNotIn("kv_host_mirror", repr(fb))

                # dataclasses.replace (the eager loader's path) keeps the ref.
                replaced = dataclasses.replace(fb)
                self.assertIs(replaced.kv_host_mirror, sentinel)

                # CudaGraphBufferRegistry.extract_buffer keeps the ref too.
                extracted = registry.extract_buffer(
                    padded_bs=1,
                    padded_num_tokens=1,
                    forward_batch_template=fb,
                )
                self.assertIs(extracted.kv_host_mirror, sentinel)

                # A pristine next batch starts without a mirror.
                next_batch = new_batch(mode)
                self.assertIsNone(next_batch.kv_host_mirror)
                self.assertIsNone(dataclasses.replace(next_batch).kv_host_mirror)
                self.assertIsNone(
                    registry.extract_buffer(
                        padded_bs=1,
                        padded_num_tokens=1,
                        forward_batch_template=next_batch,
                    ).kv_host_mirror
                )


def _pair(offset, columns, rows, indices):
    source = torch.arange(
        offset, offset + rows * columns, dtype=torch.float32, device="cuda"
    ).reshape(rows, columns)
    index = torch.tensor(indices, dtype=torch.long, device="cuda")
    return source, index


def _early_plan():
    return {
        0: {
            "k": _pair(0, 8, 6, [4, 1]),
            "v": _pair(100, 8, 6, [1, 4]),
            "index": _pair(200, 16, 6, [3, 5]),
        }
    }


def _bits(tensor):
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)


@unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA device")
class TestEarlyPublishCuda(CustomTestCase):
    def _pool(self, plan):
        pool = AsyncKVHostPool(plan)
        self.addCleanup(pool.close)
        return pool

    def test_early_index_copies_before_main_publish_and_bytes_match(self):
        plan = _early_plan()
        pool = self._pool(plan)
        self.assertEqual(pool.compressed_timing_ms, {})
        pool.publish_compressed_k(0)
        pool._copy_stream.synchronize()
        # The early index copy has landed, but the layer is not main-readable
        # until publish() queues the remaining components.
        index_src, index_idx = plan[0]["index"]
        expected_index = index_src.index_select(0, index_idx)
        early = pool._collect_outputs(0)["index"]
        self.assertTrue(torch.equal(_bits(early), _bits(expected_index)))
        self.assertFalse(pool.layer_ready(0))
        with self.assertRaisesRegex(RuntimeError, "requires finish"):
            pool.read(0)
        self.assertEqual(pool.compressed_timing_ms, {})

        pool.publish(0)
        pool._copy_stream.synchronize()
        self.assertTrue(pool.layer_ready(0))
        with pool.read(0) as outputs:
            self.assertEqual(set(outputs), {"k", "v", "index"})
            for comp, (src, idx) in plan[0].items():
                expected = src.index_select(0, idx)
                actual = outputs[comp]
                self.assertEqual(actual.dtype, expected.dtype)
                self.assertEqual(tuple(actual.shape), tuple(expected.shape))
                self.assertTrue(torch.equal(_bits(actual), _bits(expected)))
        pool.mark_layer_end(0)
        slack = pool.finish()
        self.assertEqual(set(slack), {0})
        timing = pool.compressed_timing_ms
        self.assertEqual(set(timing), {0})
        self.assertEqual(set(timing[0]), set(_TIMING_KEYS))
        for value in timing[0].values():
            self.assertIsInstance(value, float)
            self.assertTrue(math.isfinite(value))
            self.assertGreaterEqual(value, 0.0)

    def test_missing_and_duplicate_early_reject_on_distinct_instances(self):
        missing_pool = self._pool(_early_plan())
        with self.assertRaisesRegex(
            RuntimeError, "missing early compressed-K publish"
        ):
            missing_pool.publish(0)

        duplicate_pool = self._pool(_early_plan())
        duplicate_pool.publish_compressed_k(0)
        with self.assertRaisesRegex(RuntimeError, "duplicate publish_compressed_k"):
            duplicate_pool.publish_compressed_k(0)

    def test_off_boundary_and_deepseek_plans_stay_one_stage(self):
        # Qwen4 off a group boundary: no index component, no early stage.
        no_group = {0: {"k": _pair(0, 8, 6, [1, 4]), "v": _pair(100, 8, 6, [4, 1])}}
        no_group_pool = self._pool(no_group)
        no_group_pool.publish(0)
        no_group_pool.mark_layer_end(0)
        no_group_pool.finish()
        self.assertEqual(no_group_pool.compressed_timing_ms, {})

        # DeepSeek-V4.1 plan (swa/kv/index) never takes the Qwen index path.
        ds_plan = {
            0: {
                "swa": _pair(200, 8, 6, [0, 2]),
                "kv": _pair(300, 8, 6, [1, 3]),
                "index": _pair(400, 16, 6, [2, 5]),
            }
        }
        ds_pool = self._pool(ds_plan)
        ds_pool.publish_compressed_k(0)
        ds_pool.publish(0)
        ds_pool.mark_layer_end(0)
        ds_pool.finish()
        self.assertEqual(ds_pool.compressed_timing_ms, {})


if __name__ == "__main__":
    unittest.main()
