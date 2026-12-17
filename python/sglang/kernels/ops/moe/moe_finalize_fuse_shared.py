from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_finalize_module(
    weight_dtype: torch.dtype,
    top_k: int,
    hidden: int,
    has_shared: bool,
    use_pdl: bool,
) -> Module:
    # Widest bf16 vector dividing the row: the producers (trtllm-gen and our MoE kernels) keep
    # every row aligned to it, and the launcher checks the alignment.
    vec = next(v for v in (8, 4, 2) if hidden % v == 0)
    args = make_cpp_args(weight_dtype, top_k, vec, has_shared, use_pdl)
    return load_jit(
        "moe_finalize_fuse_shared",
        *args,
        cuda_files=["moe/moe_finalize_fuse_shared.cuh"],
        cuda_wrappers=[("run", f"MoeFinalizeKernel<{args}>::run")],
    )


@cache_once
def _jit_shared_gate_module(
    weight_dtype: torch.dtype,
    top_k: int,
    hidden: int,
    use_pdl: bool,
) -> Module:
    vec = next(v for v in (8, 4, 2) if hidden % v == 0)
    args = make_cpp_args(weight_dtype, top_k, vec, True, use_pdl, True)
    return load_jit(
        "moe_finalize_local_shared_gate",
        *args,
        cuda_files=["moe/moe_finalize_fuse_shared.cuh"],
        cuda_wrappers=[("run", f"MoeFinalizeKernel<{args}>::run_shared_gate")],
    )


def moe_finalize_fuse_shared(
    gemm2_out: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    expert_weights: torch.Tensor,
    shared_output: Optional[torch.Tensor],
    top_k: int,
    enable_pdl: bool = False,
    out: Optional[torch.Tensor] = None,
    routing_ready: bool = True,
) -> torch.Tensor:
    """out[t] = sum_k expert_weights[t, k] * gemm2_out[permuted_idx[t * top_k + k]]
    (+ shared_output[t]), accumulated in fp32; rows with index -1 are skipped.

    gemm2_out: [num_permuted_rows, padded_hidden] bf16 (trtllm deferred output);
    expanded_idx_to_permuted_idx: [num_tokens * top_k] int32;
    expert_weights: [num_tokens, top_k] fp32 or bf16;
    shared_output: optional [num_tokens, hidden] bf16, hidden <= padded_hidden
    (without it the output keeps the padded width);
    out: optional [num_tokens, hidden] bf16 destination with unit column stride
    (e.g. a symmetric-memory buffer), allocated when None;
    routing_ready: with enable_pdl, the routing tensors are read before the
    PDL wait (shared_output always after it). Valid when they were complete at
    this kernel's launch, i.e. the kernel producing gemm2_out triggers its
    dependents only after its own griddepcontrol.wait, as the trtllm-gen gemm2
    does (its routing runs in an earlier kernel). Pass False for a producer that triggers before
    it has waited for the routing.
    """
    num_tokens = expert_weights.shape[0]
    hidden_dim = (
        shared_output.shape[1] if shared_output is not None else gemm2_out.shape[1]
    )
    if out is None:
        out = torch.empty(
            num_tokens, hidden_dim, dtype=torch.bfloat16, device=gemm2_out.device
        )
    module = _jit_finalize_module(
        expert_weights.dtype,
        top_k,
        hidden_dim,
        shared_output is not None,
        enable_pdl,
    )
    module.run(
        out,
        gemm2_out,
        expanded_idx_to_permuted_idx,
        expert_weights,
        shared_output,
        routing_ready,
    )
    return out


def moe_finalize_shared_gate(
    gemm2_out: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    expert_weights: torch.Tensor,
    shared_output: torch.Tensor,
    shared_gate: torch.Tensor,
    *,
    enable_pdl: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Local gated finalize:
    out[t] = bf16(fmaf(shared_gate[t], float(shared_output[t]),
                       float(bf16(sum_k expert_weights[t, k] *
                                  gemm2_out[permuted_idx[t * top_k + k]]))))
    with index -1 skipped. The routed sum is rounded to bf16 before the FP32
    FMA, matching the kGatedShared epilogue of all_reduce_fusion.cuh.

    gemm2_out: [num_permuted_rows, padded_hidden] bf16;
    expanded_idx_to_permuted_idx: [num_tokens * top_k] int32;
    expert_weights: [num_tokens, top_k] fp32 or bf16;
    shared_output: [num_tokens, hidden] bf16, hidden <= padded_hidden;
    shared_gate: [num_tokens] fp32 sigmoid vector (e.g. shared_expert_gate),
    read after the PDL wait;
    out: optional [num_tokens, hidden] bf16 destination with unit column stride,
    allocated when None.
    """
    if gemm2_out.ndim != 2 or shared_output.ndim != 2 or expert_weights.ndim != 2:
        raise ValueError(
            "moe_finalize_shared_gate: gemm2_out, shared_output and expert_weights must be 2D"
        )
    if expanded_idx_to_permuted_idx.ndim != 1 or shared_gate.ndim != 1:
        raise ValueError(
            "moe_finalize_shared_gate: expanded_idx_to_permuted_idx and shared_gate must be 1D"
        )
    num_tokens, top_k = expert_weights.shape
    hidden_dim = shared_output.shape[1]
    device = gemm2_out.device
    if not (
        gemm2_out.is_cuda
        and shared_output.device == device
        and expert_weights.device == device
        and expanded_idx_to_permuted_idx.device == device
        and shared_gate.device == device
    ):
        raise ValueError(
            "moe_finalize_shared_gate: all tensors must be on the same CUDA device"
        )
    if gemm2_out.dtype != torch.bfloat16 or shared_output.dtype != torch.bfloat16:
        raise ValueError(
            "moe_finalize_shared_gate: gemm2_out and shared_output must be bfloat16"
        )
    if expert_weights.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            "moe_finalize_shared_gate: expert_weights must be bf16 or fp32, "
            f"got {expert_weights.dtype}"
        )
    if expanded_idx_to_permuted_idx.dtype != torch.int32:
        raise ValueError("moe_finalize_shared_gate: permuted indices must be int32")
    if shared_gate.dtype != torch.float32:
        raise ValueError("moe_finalize_shared_gate: shared_gate must be fp32")
    if shared_output.shape[0] != num_tokens or hidden_dim > gemm2_out.shape[1]:
        raise ValueError(
            "moe_finalize_shared_gate: shared_output must be [num_tokens, hidden] "
            "with hidden <= gemm2_out.shape[1]"
        )
    if shared_gate.shape != (num_tokens,):
        raise ValueError(
            f"moe_finalize_shared_gate: shared_gate must be [{num_tokens}], "
            f"got {tuple(shared_gate.shape)}"
        )
    if expanded_idx_to_permuted_idx.shape != (num_tokens * top_k,):
        raise ValueError(
            f"moe_finalize_shared_gate: permuted indices must be [{num_tokens * top_k}], "
            f"got {tuple(expanded_idx_to_permuted_idx.shape)}"
        )
    if not shared_output.is_contiguous() or not shared_gate.is_contiguous():
        raise ValueError(
            "moe_finalize_shared_gate: shared_output and shared_gate must be contiguous"
        )
    if out is None:
        out = torch.empty(
            num_tokens, hidden_dim, dtype=torch.bfloat16, device=device
        )
    elif (
        out.shape != (num_tokens, hidden_dim)
        or out.dtype != torch.bfloat16
        or out.device != device
        or out.stride(1) != 1
    ):
        raise ValueError(
            "moe_finalize_shared_gate: out must be [num_tokens, hidden] bf16 "
            "with unit column stride on gemm2_out's device"
        )
    _jit_shared_gate_module(
        expert_weights.dtype,
        top_k,
        hidden_dim,
        enable_pdl,
    ).run(
        out,
        gemm2_out,
        expanded_idx_to_permuted_idx,
        expert_weights,
        shared_output,
        shared_gate,
    )
    return out
