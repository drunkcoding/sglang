"""Lightweight coarse-grained NVTX profiling markers for Qwen4-Exp.

Enabled only when ``SGLANG_QWEN4_NVTX_PROFILE=1``. When disabled, ``nvtx_range``
returns ``contextlib.nullcontext()`` with zero CUDA API calls.

Designed for Nsight Systems (``nsys``) breakdown of the ~40% unattributed GEMM
and elementwise time in Qwen4-Exp Verify replays without requiring NCU hardware
performance counter permissions.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from typing import ContextManager

# Canonical module range names used across Qwen4-Exp decoder layers.
NVTX_PLE = "qwen4:ple"
NVTX_HC_ATTN_PREP = "qwen4:hc_attn_prep"
NVTX_GDN = "qwen4:gdn"
NVTX_QSA_INDEXER = "qwen4:qsa_indexer"
NVTX_QSA_ATTN = "qwen4:qsa_attn"
NVTX_HC_FFN_PREP = "qwen4:hc_ffn_prep"
NVTX_MOE_FFN = "qwen4:moe_ffn"
NVTX_DFLASH_DRAFT = "qwen4:dflash_draft"

ALL_QWEN4_NVTX_RANGES = (
    NVTX_PLE,
    NVTX_HC_ATTN_PREP,
    NVTX_GDN,
    NVTX_QSA_INDEXER,
    NVTX_QSA_ATTN,
    NVTX_HC_FFN_PREP,
    NVTX_MOE_FFN,
    NVTX_DFLASH_DRAFT,
)

_NVTX_ENABLED_CACHE: bool | None = None


def is_qwen4_nvtx_enabled(*, refresh: bool = False) -> bool:
    """Return True if ``SGLANG_QWEN4_NVTX_PROFILE`` is active."""
    global _NVTX_ENABLED_CACHE
    if refresh or _NVTX_ENABLED_CACHE is None:
        from sglang.srt.environ import envs

        _NVTX_ENABLED_CACHE = bool(envs.SGLANG_QWEN4_NVTX_PROFILE.get())
    return _NVTX_ENABLED_CACHE


@contextmanager
def _active_nvtx_range(name: str):
    import torch

    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


def nvtx_range(name: str) -> ContextManager[None]:
    """Coarse-grained NVTX range; zero-cost no-op unless profiling is enabled."""
    if not is_qwen4_nvtx_enabled():
        return nullcontext()
    return _active_nvtx_range(name)
