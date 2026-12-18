from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    load_jit,
    make_cpp_args,
)


@dataclass(frozen=True)
class Sm120Nvfp4MoeConfig:
    """Validated shape specification for native SM120 NVFP4 MoE kernels."""

    n1: int
    k1: int
    n2: int
    k2: int
    top_k: int
    num_experts: int = 512
    max_tokens: int = 4

    def is_valid(self) -> bool:
        return (
            self.n1 > 0
            and self.n1 % 64 == 0
            and self.k1 > 0
            and self.k1 % 128 == 0
            and self.n2 > 0
            and self.n2 % 64 == 0
            and self.k2 > 0
            and self.k2 % 128 == 0
            and self.top_k >= 1
            and self.num_experts >= 1
            and self.max_tokens >= 1
        )


DEFAULT_SM120_NVFP4_MOE_CONFIG = Sm120Nvfp4MoeConfig(
    n1=2688, k1=1024, n2=1024, k2=2688, top_k=22, num_experts=512, max_tokens=4
)

# Shapes currently compiled by Sm120Nvfp4MoeMtpMma; extend alongside kernel
# static_asserts when adding new Qwen4-35B-A3B NVFP4 checkpoints.
SUPPORTED_SM120_NVFP4_MOE_CONFIGS: Tuple[Sm120Nvfp4MoeConfig, ...] = (
    DEFAULT_SM120_NVFP4_MOE_CONFIG,
)


def resolve_sm120_nvfp4_moe_config(
    x_shape: Tuple[int, ...],
    w13_shape: Tuple[int, ...],
    w2_shape: Tuple[int, ...],
    ids_shape: Tuple[int, ...],
    configs: Tuple[Sm120Nvfp4MoeConfig, ...] = SUPPORTED_SM120_NVFP4_MOE_CONFIGS,
) -> Optional[Sm120Nvfp4MoeConfig]:
    """Match runtime tensor shapes against supported SM120 NVFP4 MoE configs."""
    if len(x_shape) != 2 or len(w13_shape) != 3 or len(w2_shape) != 3 or len(ids_shape) != 2:
        return None
    m, hidden = x_shape
    for cfg in configs:
        if (
            cfg.is_valid()
            and 1 <= m <= cfg.max_tokens
            and hidden == cfg.k1
            and w13_shape == (cfg.num_experts, cfg.n1, cfg.k1 // 2)
            and w2_shape == (cfg.num_experts, cfg.n2, cfg.k2 // 2)
            and ids_shape == (m, cfg.top_k)
        ):
            return cfg
    return None


@cache_once
def _mtp_module(
    pair_layout: bool = False,
    enable_pdl: bool = False,
    enable_clc: bool = False,
    cfg: Sm120Nvfp4MoeConfig = DEFAULT_SM120_NVFP4_MOE_CONFIG,
):
    args = make_cpp_args(
        cfg.n1, cfg.k1, cfg.n2, cfg.k2, cfg.top_k, enable_pdl, pair_layout
    )
    cflags = ["-O3"]
    if enable_clc:
        cflags.append("-DSGLANG_SM120_MOE_ENABLE_CLC=1")
    return load_jit(
        "sm120_nvfp4_moe_mtp_mma",
        *args,
        "clc" if enable_clc else "static",
        cuda_files=["gemm/sm120_nvfp4_moe_mtp_mma.cuh"],
        cuda_wrappers=[("run", f"sglang::Sm120Nvfp4MoeMtpMma<{args}>::run")],
        extra_cuda_cflags=cflags,
    )


def nvfp4_moe_mtp_mma(
    x,
    w1,
    s1,
    w2,
    s2,
    a1,
    a2,
    g1,
    g2,
    ids,
    routing,
    out=None,
    *,
    pair_layout=False,
    enable_pdl=False,
    enable_clc=False,
    cfg: Sm120Nvfp4MoeConfig = DEFAULT_SM120_NVFP4_MOE_CONFIG,
):
    m = x.shape[0]
    module = _mtp_module(pair_layout, enable_pdl, enable_clc, cfg)
    if out is None:
        out = torch.empty((m, cfg.n2), dtype=torch.bfloat16, device=x.device)
    z = torch.empty(m * cfg.top_k * cfg.n1 // 8, dtype=torch.int32, device=x.device)
    zs = torch.empty(m * cfg.top_k * cfg.n1 // 16, dtype=torch.uint8, device=x.device)
    partial = torch.empty(
        m * cfg.top_k * cfg.n2, dtype=torch.bfloat16, device=x.device
    )
    module.run(
        x,
        w1.view(torch.uint8),
        s1.view(torch.uint8).view(-1),
        w2.view(torch.uint8),
        s2.view(torch.uint8).view(-1),
        a1.view(-1),
        a2.view(-1),
        g1.view(-1),
        g2.view(-1),
        ids.to(torch.int32),
        routing.float(),
        z,
        zs,
        partial,
        out,
    )
    return out


def try_nvfp4_moe(
    x,
    w13,
    w2,
    scales,
    ids,
    routing,
    *,
    output_dtype,
    out=None,
    pair_w2_weight=None,
    use_mtp=True,
    enable_pdl=False,
    enable_clc=False,
):
    """Select native small-M kernels; unsupported shapes retain CUTLASS."""
    cfg = (
        resolve_sm120_nvfp4_moe_config(
            tuple(x.shape), tuple(w13.shape), tuple(w2.shape), tuple(ids.shape)
        )
        if use_mtp and x.dtype == output_dtype == torch.bfloat16
        else None
    )
    if cfg is not None:
        return nvfp4_moe_mtp_mma(
            x,
            w13,
            scales[1],
            pair_w2_weight if pair_w2_weight is not None else w2,
            scales[4],
            scales[2],
            scales[5],
            scales[0],
            scales[3],
            ids,
            routing,
            out=out,
            pair_layout=pair_w2_weight is not None,
            enable_pdl=enable_pdl,
            enable_clc=enable_clc,
            cfg=cfg,
        )
    if pair_w2_weight is not None:
        raise RuntimeError("A paired NVFP4 weight reached an unsupported MoE path")
    return None


@cache_once
def _transpose_module(rows: int, cols: int):
    return load_jit(
        "sm120_nvfp4_weight_transpose",
        rows,
        cols,
        cuda_files=["gemm/sm120_nvfp4_weight_transpose.cuh"],
        cuda_wrappers=[("run", f"sglang::Nvfp4WeightTranspose<{rows},{cols}>::run")],
        extra_cuda_cflags=["-O3"],
    )
