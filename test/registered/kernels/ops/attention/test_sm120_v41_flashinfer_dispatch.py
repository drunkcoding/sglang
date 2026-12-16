"""CPU-only dispatch tests for the SM120 FlashInfer V41 route.

No GPU, no torch, no triton, no flashinfer: every heavy import is replaced by a
recording stub, so ``flash_mla_sm120.py`` is loaded from disk and its *real*
dispatch logic is exercised.  That is the point -- the change under test is
which branch a given cache geometry takes and which kwargs it passes, and that
is pure Python.

Covered:

1. the gate is off by default and the V4 (584 B/tok) route is byte-for-byte the
   old one (page split still runs, ``kv_scale_format="auto"``),
2. gate on + V41 main cache -> FlashInfer with ``kv_scale_format="ue8m0_g32"``,
   no page split,
3. gate on + a V41_FP4 extra cache -> still Triton (that path has no real-KV-page
   A/B behind it),
4. the version gate fails closed onto Triton,
5. the split-K scratch shapes come from FlashInfer's own
   ``_decode_scratch_heads`` / ``_decode_dsv4_num_splits``, not from a guess.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import types
import unittest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

REPO = pathlib.Path(__file__).resolve().parents[5]
SRC = REPO / "python" / "sglang"


# --------------------------------------------------------------------- stubs


class FakeTensor:
    """Just enough tensor surface for the dispatch helpers under test."""

    def __init__(self, shape, dtype="uint8", device="cuda"):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self.is_cuda = device == "cuda"

    @property
    def ndim(self):
        return len(self.shape)

    def dim(self):
        return len(self.shape)

    def view(self, _dtype):
        return self

    def squeeze(self, axis=None):
        if axis is None:
            return FakeTensor(tuple(d for d in self.shape if d != 1), self.dtype)
        s = list(self.shape)
        if s[axis] == 1:
            s.pop(axis)
        return FakeTensor(s, self.dtype)

    def unsqueeze(self, axis):
        s = list(self.shape)
        s.insert(axis, 1)
        return FakeTensor(s, self.dtype)

    def new_empty(self, shape, dtype=None, device=None):
        return FakeTensor(shape, dtype or self.dtype, device or self.device)

    def __repr__(self):
        return f"FakeTensor{self.shape}"


class FakeTorch(types.ModuleType):
    uint8 = "uint8"
    bfloat16 = "bfloat16"
    float32 = "float32"
    float8_e4m3fn = "float8_e4m3fn"
    Tensor = FakeTensor
    dtype = str

    def __init__(self):
        super().__init__("torch")
        self.empties = []

    def __getattr__(self, name):
        # Module-level annotations reference torch symbols the dispatch never
        # touches (torch.Tensor, torch.dtype, ...); a placeholder keeps the
        # import working without pulling in the real package.
        if name.startswith("_"):
            raise AttributeError(name)
        return type(name, (), {})

    def empty(self, *shape, dtype=None, device=None):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        t = FakeTensor(shape, dtype or "float32", device or "cuda")
        self.empties.append(t.shape)
        return t

    def zeros(self, *shape, dtype=None, device=None):
        return self.empty(*shape, dtype=dtype, device=device)

    def inference_mode(self, _flag):
        class _Ctx:
            def __enter__(self):
                return None

            def __exit__(self, *a):
                return False

        return _Ctx()


def _install_stubs():
    torch = FakeTorch()
    sys.modules["torch"] = torch

    triton = types.ModuleType("triton")
    triton.jit = lambda fn: fn
    triton.autotune = lambda **kw: lambda fn: fn
    triton.cdiv = lambda a, b: -(-a // b)
    triton.next_power_of_2 = lambda n: 1 << (n - 1).bit_length()

    class _TritonLanguage(types.ModuleType):
        """Placeholder for tl.* used only in @triton.jit annotations."""

        def __getattr__(self, name):
            if name.startswith("_"):
                raise AttributeError(name)
            return type(name, (), {})

    tl = _TritonLanguage("triton.language")
    triton.language = tl
    sys.modules["triton"] = triton
    sys.modules["triton.language"] = tl

    for name in (
        "sglang",
        "sglang.srt",
        "sglang.kernels",
        "sglang.kernels.ops",
        "sglang.kernels.ops.attention",
    ):
        sys.modules.setdefault(name, types.ModuleType(name))

    envs = types.SimpleNamespace()
    envs.SGLANG_SM120_FLASHMLA_BACKEND = _Env("flashinfer")
    envs.SGLANG_SM120_V41_FLASHINFER = _Env(False)
    environ = types.ModuleType("sglang.srt.environ")
    environ.envs = envs
    sys.modules["sglang.srt.environ"] = environ

    utils = types.ModuleType("sglang.srt.utils")
    utils.is_hip = lambda: False
    sys.modules["sglang.srt.utils"] = utils

    triton_mod = types.ModuleType("sglang.kernels.ops.attention.flash_mla_sm120_triton")
    triton_mod.calls = []

    def _triton_decode(*args, **kwargs):
        triton_mod.calls.append((args, kwargs))
        return (FakeTensor((1,), "bfloat16"), FakeTensor((1,), "float32"))

    triton_mod.flash_mla_sparse_decode_triton = _triton_decode
    sys.modules["sglang.kernels.ops.attention.flash_mla_sm120_triton"] = triton_mod

    fi = types.ModuleType("flashinfer")
    fi.__version__ = "0.7.1"
    sys.modules["flashinfer"] = fi
    sys.modules["flashinfer.mla"] = types.ModuleType("flashinfer.mla")
    sm120 = types.ModuleType("flashinfer.mla._sparse_mla_sm120")
    sm120._DECODE_MAX_TOKENS = 64
    sm120._MODEL_TYPE_DSV4_1 = 5
    sm120._decode_scratch_heads = lambda h: 8 if h == 8 else ((h + 15) // 16) * 16
    sm120._decode_dsv4_num_splits = lambda topk, extra_topk, model: (
        (topk + 63) // 64 + (extra_topk + 63) // 64
    )
    sm120.calls = []

    def _paged_attention(*args, **kwargs):
        sm120.calls.append((args, kwargs))
        return None

    sm120._sparse_mla_sm120_paged_attention = _paged_attention
    sys.modules["flashinfer.mla._sparse_mla_sm120"] = sm120

    return torch, envs, triton_mod, sm120


class _Env:
    def __init__(self, value):
        self._value = value

    def get(self):
        return self._value

    def set(self, value):
        self._value = value


_TORCH, _ENVS, _TRITON_MOD, _SM120 = _install_stubs()

_spec = importlib.util.spec_from_file_location(
    "sglang.kernels.ops.attention.flash_mla_sm120",
    SRC / "kernels" / "ops" / "attention" / "flash_mla_sm120.py",
)
mod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = mod
_spec.loader.exec_module(mod)


class DispatchTest(unittest.TestCase):
    def setUp(self):
        _ENVS.SGLANG_SM120_V41_FLASHINFER.set(False)
        _SM120.calls.clear()
        _TRITON_MOD.calls.clear()
        _TORCH.empties.clear()
        self.splits = 0
        mod._split_kv_pages_to_64 = _record_split(self)

    # ------------------------------------------------------------ helpers

    def _q(self, b=4, h=8, d=512):
        return FakeTensor((b, 1, h, d), "bfloat16")

    def _run(self, main_bpt, extra_bpt=None, tokens=4):
        q = self._q(b=tokens)
        k = FakeTensor((8, 256, 1, main_bpt))
        extra = FakeTensor((8, 128, 1, extra_bpt)) if extra_bpt else None
        idx = FakeTensor((tokens, 1, 128), "int32")
        extra_idx = FakeTensor((tokens, 1, 512), "int32") if extra_bpt else None
        return mod.flash_mla_with_kvcache_sm120(
            q=q,
            k_cache=k,
            indices=idx,
            topk_length=None,
            attn_sink=None,
            head_dim_v=512,
            softmax_scale=0.044194,
            extra_k_cache=extra,
            extra_indices_in_kvcache=extra_idx,
            extra_topk_length=None,
        )

    # -------------------------------------------------------------- tests

    def test_gate_off_by_default_keeps_v41_on_triton(self):
        self.assertFalse(_ENVS.SGLANG_SM120_V41_FLASHINFER.get())
        self._run(528)
        self.assertEqual(len(_SM120.calls), 0, "V41 must not reach FlashInfer")
        self.assertEqual(len(_TRITON_MOD.calls), 1, "V41 must stay on Triton")

    def test_gate_off_keeps_v4_on_flashinfer_unchanged(self):
        self._run(584)
        self.assertEqual(len(_SM120.calls), 1)
        _, kwargs = _SM120.calls[0]
        self.assertNotIn(
            "kv_scale_format", kwargs, "the V4 call must stay argument-for-argument"
        )
        self.assertNotIn("extra_fp4", kwargs)
        self.assertEqual(self.splits, 1, "the V4 256->64 page split must still run")

    def test_gate_on_routes_v41_main_to_flashinfer(self):
        _ENVS.SGLANG_SM120_V41_FLASHINFER.set(True)
        self._run(528)
        self.assertEqual(len(_TRITON_MOD.calls), 0)
        self.assertEqual(len(_SM120.calls), 1)
        _, kwargs = _SM120.calls[0]
        self.assertEqual(kwargs["kv_scale_format"], "ue8m0_g32")
        self.assertFalse(kwargs["extra_fp4"])
        self.assertEqual(self.splits, 0, "V41 pages need no 256->64 split")

    def test_gate_on_keeps_fp4_extra_on_triton(self):
        _ENVS.SGLANG_SM120_V41_FLASHINFER.set(True)
        self._run(528, extra_bpt=288)
        self.assertEqual(len(_SM120.calls), 0, "V41_FP4 extra has no A/B yet")
        self.assertEqual(len(_TRITON_MOD.calls), 1)

    def test_version_gate_fails_closed_to_triton(self):
        _ENVS.SGLANG_SM120_V41_FLASHINFER.set(True)
        original = sys.modules["flashinfer"].__version__
        sys.modules["flashinfer"].__version__ = "0.6.9"
        try:
            self._run(528)
        finally:
            sys.modules["flashinfer"].__version__ = original
        self.assertEqual(len(_SM120.calls), 0, "old flashinfer must fall back")
        self.assertEqual(len(_TRITON_MOD.calls), 1)

    def test_scratch_shapes_come_from_flashinfer(self):
        _ENVS.SGLANG_SM120_V41_FLASHINFER.set(True)
        self._run(528, extra_bpt=528, tokens=4)
        _, kwargs = _SM120.calls[0]
        mid_out = kwargs["mid_out"]
        mid_lse = kwargs["mid_lse"]
        scratch_heads = _SM120._decode_scratch_heads(8)
        num_splits = _SM120._decode_dsv4_num_splits(128, 512, _SM120._MODEL_TYPE_DSV4_1)
        self.assertEqual(mid_out.shape, (4, scratch_heads, num_splits, 512))
        self.assertEqual(mid_lse.shape, (4, scratch_heads, num_splits))
        self.assertEqual(num_splits, 2 + 8)

    def test_prefill_also_takes_the_v41_route(self):
        _ENVS.SGLANG_SM120_V41_FLASHINFER.set(True)
        self._run(528, tokens=128)  # > SM120_DECODE_MAX_TOKENS -> prefill
        self.assertEqual(len(_SM120.calls), 1)
        _, kwargs = _SM120.calls[0]
        self.assertEqual(kwargs["kv_scale_format"], "ue8m0_g32")
        self.assertIsNone(kwargs["mid_out"])


def _record_split(test):
    def _fake(kv_u8, src_pbs, touched_indices=None):
        test.splits = getattr(test, "splits", 0) + 1
        return kv_u8

    return _fake


if __name__ == "__main__":
    unittest.main(verbosity=2)
