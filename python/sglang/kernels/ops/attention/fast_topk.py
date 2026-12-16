from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_FAST_TOPK_SUPPORTED_K = (512, 2048)


@cache_once
def _jit_fast_topk_module(topk: int) -> Module:
    """Compile and cache the JIT fast top-k module for a given k."""
    # Checks on the compile key live here, not in `fast_topk`: `cache_once`
    # keys on `topk`, so this runs once per specialisation.
    if topk not in _FAST_TOPK_SUPPORTED_K:
        raise RuntimeError(
            f"Unsupported topk {topk}. Supported: {_FAST_TOPK_SUPPORTED_K}"
        )
    args = make_cpp_args(topk, is_arch_support_pdl())
    return load_jit(
        "fast_topk",
        *args,
        cuda_files=["elementwise/fast_topk.cuh"],
        cuda_wrappers=[("fast_topk", f"FastTopKKernel<{args}>::run")],
    )


def fast_topk(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Per-row top-k selection over a fp32 score matrix.

    Row b selects the `topk` largest values in
    ``score[b, row_starts[b] : row_starts[b] + lengths[b]]`` and returns their
    indices relative to ``row_starts[b]``. Slots beyond ``lengths[b]`` are -1.
    Output order within a row is unspecified (atomic collection order).

    Parameters
    ----------
    score      : CUDA fp32 tensor [B, L]
    lengths    : CUDA int32 tensor [B]
    topk       : number of indices per row; 512 or 2048
    row_starts : optional CUDA int32 tensor [B]; if omitted, every row starts at 0
                 and no tensor is allocated

    Returns
    -------
    CUDA int32 tensor [B, topk]
    """
    batch = score.shape[0]
    indices = score.new_empty((batch, topk), dtype=torch.int32)

    module = _jit_fast_topk_module(topk)
    module.fast_topk(score, row_starts, indices, lengths)
    return indices


@cache_once
def _stable_qsa_module(threads: int, items: int) -> Module:
    args = make_cpp_args(threads, items)
    return load_jit(
        "stable_qsa",
        *args,
        cuda_files=["elementwise/stable_qsa.cuh"],
        cuda_wrappers=[("run", f"StableQSA<{args}>::run")],
    )


def stable_qsa(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    topk: int,
    *,
    index_order: bool = False,
) -> torch.Tensor:
    """Stable descending top-k on valid [start, end) intervals, smaller index first.

    Bounds must satisfy 0 <= start <= end <= width, as in fast_topk.
    Return relative int32 indices with trailing -1 padding. The batch-invariant
    QSA runtime requests the selected indices in ascending index order. CUDA
    fp32 rows up to 4096 columns use a single CTA. Wider rows use torch.
    """
    rows, width = logits.shape
    if topk <= 0 or not logits.is_floating_point():
        raise ValueError("expected floating point scores and positive topk")
    for bounds in (row_starts, row_ends):
        if (
            bounds.shape != (rows,)
            or bounds.device != logits.device
            or bounds.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("expected one integer bound per row on the scores device")
    if not rows or not width:
        return logits.new_full((rows, topk), -1, dtype=torch.int32)
    size = max(topk, width)
    if (
        logits.is_cuda
        and not torch.version.hip
        and logits.dtype == torch.float32
        and logits.stride(1) == 1
        and size <= 4096
    ):
        out = logits.new_empty((rows, topk), dtype=torch.int32)
        threads = 256 if size <= 2048 else 512
        items = 4 if size <= 1024 else 8
        _stable_qsa_module(threads, items).run(
            logits,
            row_starts.int().contiguous(),
            row_ends.int().contiguous(),
            out,
            index_order,
        )
        return out

    # Gather relative columns first so valid -inf values precede padding.
    cols = torch.arange(width, device=logits.device)
    lengths = (row_ends - row_starts)[:, None]
    absolute = row_starts[:, None] + cols
    scores = logits.gather(1, absolute.clamp(max=width - 1))
    scores.masked_fill_(cols >= lengths, -torch.inf)
    order = scores.argsort(dim=1, descending=True, stable=True)[:, :topk]
    n = order.shape[1]
    order = order.masked_fill(cols[:n] >= lengths, width)
    if index_order:
        order = order.sort(dim=1).values
    result = logits.new_full((rows, topk), -1, dtype=torch.int32)
    result[:, :n] = order.masked_fill(order == width, -1)
    return result
