# Copyright 2023-2024 SGLang Team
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
"""2-Chunk Ping-Pong DP-MoE dual-stream comm-compute overlap for Qwen4-Exp.

Splits each DP rank's local FFN input into two halves (Chunk 0 and Chunk 1) and
overlaps DP gather/combine collectives on a single dedicated communication
stream with MoE compute on the compute stream, using native dtype collectives
(no communication quantization):

    comm_stream:    [Gather 0] -> [Gather 1] -> [Combine 0] -> [Combine 1]
    compute_stream:               [MoE 0   ] -> [MoE 1    ] -> wait(c1)

All four collectives serialize strictly in-order on one comm stream across all
ranks, preventing NCCL deadlocks while hiding Gather 1 behind MoE 0 and
Combine 0 behind MoE 1. Both Eager variable-length (SUM_LEN via all_gatherv /
reduce_scatterv) and equal-length / CUDA Graph (MAX_LEN via
all_gather_into_tensor / reduce_scatter_tensor) paths are supported.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Literal, Optional, Tuple

import torch

from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import (
    can_use_dp_reduce_scatter,
    get_dp_global_num_tokens,
    get_dp_tbo_comm_stream,
    get_global_dp_buffer,
    get_global_dp_buffer_len,
    get_local_dp_buffer,
    get_local_dp_buffer_len,
    is_allocation_symmetric,
    is_dp_attention_enabled,
    is_dp_gatherv_active,
)
from sglang.srt.layers.layer_boundary.adapters.attention import get_attn_tp_context
from sglang.srt.layers.layer_boundary.residual import bind_update
from sglang.srt.layers.layer_boundary.residual.batch import stream_of
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock
from sglang.srt.runtime_context import get_forward, get_parallel
from sglang.srt.utils import is_cuda

_is_cuda = is_cuda()

if TYPE_CHECKING:
    from sglang.srt.layers.layer_boundary.contracts import StagePath
    from sglang.srt.layers.layer_boundary.residual.gated import GatedResidualState
    from sglang.srt.layers.layer_boundary.stage import StageBoundary


# Per-device reusable CUDA events (ev_start, ev_g0, ev_m0, ev_g1, ev_m1, ev_c1).
# Reused across layers and forwards to avoid CUDA/HSA event pool exhaustion.
_PINGPONG_EVENTS: Dict[torch.device, Tuple[torch.cuda.Event, ...]] = {}


def _get_pingpong_events(device: torch.device) -> Tuple[torch.cuda.Event, ...]:
    events = _PINGPONG_EVENTS.get(device)
    if events is None:
        events = tuple(torch.cuda.Event(enable_timing=False) for _ in range(6))
        _PINGPONG_EVENTS[device] = events
    return events


@dataclass(frozen=True)
class PingPongPlan:
    mode: Literal["varlen", "max_len"]
    local_len: int
    my_s0: int
    my_s1: int
    sum_0: int
    sum_1: int
    sizes_0: Optional[List[int]]
    sizes_1: Optional[List[int]]
    steps: "StagePath"


def resolve_qwen4_dp_moe_pingpong_plan(
    mlp: object,
    ffn_boundary: "StageBoundary",
    local_len: int,
    forward_batch: ForwardBatch,
) -> Optional[PingPongPlan]:
    """Return a validated 2-chunk ping-pong plan, or None to fall back."""
    if not _is_cuda or not envs.SGLANG_ENABLE_QWEN4_DP_MOE_PINGPONG.get():
        return None
    if torch.compiler.is_compiling():
        return None
    if not is_dp_attention_enabled():
        return None
    if not isinstance(mlp, Qwen2MoeSparseMoeBlock):
        return None
    if forward_batch.forward_mode.is_idle():
        return None
    if get_forward().sp_active:
        return None
    if get_attn_tp_context().input_scattered:
        return None
    if not get_moe_a2a_backend().is_none():
        return None

    parallel = get_parallel()
    ws = parallel.tp_size
    if (
        parallel.attn_dp_size <= 1
        or parallel.attn_tp_size != 1
        or parallel.attn_cp_size != 1
        or ws != parallel.attn_dp_size
    ):
        return None

    if ffn_boundary.declaration.row_transport is not None:
        return None

    steps = ffn_boundary.plan.path_for(forward_batch)
    if (
        not steps.returns_over_dp
        or steps.output.transform is not None
        or steps.output.sum_impl is not None
        or not steps.output.may_reduce_scatter
    ):
        return None

    min_tokens = envs.SGLANG_QWEN4_DP_MOE_PINGPONG_MIN_TOKENS.get()

    if forward_batch.dp_padding_mode.is_max_len():
        if not can_use_dp_reduce_scatter():
            return None
        if local_len < 2:
            return None
        total_tokens = local_len * ws
        if total_tokens < min_tokens:
            return None
        my_s0 = local_len // 2
        my_s1 = local_len - my_s0
        sum_0 = my_s0 * ws
        sum_1 = my_s1 * ws
        if (
            get_global_dp_buffer_len() < sum_0 + sum_1
            or get_local_dp_buffer_len() < local_len
        ):
            return None
        return PingPongPlan(
            mode="max_len",
            local_len=local_len,
            my_s0=my_s0,
            my_s1=my_s1,
            sum_0=sum_0,
            sum_1=sum_1,
            sizes_0=None,
            sizes_1=None,
            steps=steps,
        )

    # Eager variable-length (SUM_LEN) path via all_gatherv / reduce_scatterv.
    if not (is_dp_gatherv_active() and steps.exit.reduce_scatterv):
        return None
    sizes = get_dp_global_num_tokens()
    if sizes is None or len(sizes) != ws:
        return None
    if min(sizes) < 2:
        return None
    total_tokens = sum(sizes)
    if total_tokens < min_tokens:
        return None
    rank = parallel.attn_dp_rank
    if sizes[rank] != local_len:
        return None

    sizes_0 = [s // 2 for s in sizes]
    sizes_1 = [s - s0 for s, s0 in zip(sizes, sizes_0)]
    sum_0 = sum(sizes_0)
    sum_1 = sum(sizes_1)
    if (
        get_global_dp_buffer_len() < sum_0 + sum_1
        or get_local_dp_buffer_len() < local_len
    ):
        return None
    return PingPongPlan(
        mode="varlen",
        local_len=local_len,
        my_s0=sizes_0[rank],
        my_s1=sizes_1[rank],
        sum_0=sum_0,
        sum_1=sum_1,
        sizes_0=sizes_0,
        sizes_1=sizes_1,
        steps=steps,
    )


def _record_stream_if_eager(
    tensor: torch.Tensor, stream: torch.cuda.Stream, capturing: bool
) -> None:
    if not capturing and tensor.is_cuda:
        tensor.record_stream(stream)


def run_qwen4_dp_moe_pingpong(
    local_ffn_in: torch.Tensor,
    mlp: Qwen2MoeSparseMoeBlock,
    forward_batch: ForwardBatch,
    plan: PingPongPlan,
) -> torch.Tensor:
    """Execute 2-chunk ping-pong gather -> MoE -> reduce-scatter on dual streams."""
    parallel = get_parallel()
    tp_group = parallel.tp_group

    if not local_ffn_in.is_contiguous():
        local_ffn_in = local_ffn_in.contiguous()

    local_0 = local_ffn_in[: plan.my_s0]
    local_1 = local_ffn_in[plan.my_s0 : plan.local_len]

    global_buf = get_global_dp_buffer(tp_group)
    local_out_buf = get_local_dp_buffer(tp_group, hidden_size=local_ffn_in.shape[-1])

    global_0 = global_buf[: plan.sum_0]
    global_1 = global_buf[plan.sum_0 : plan.sum_0 + plan.sum_1]
    local_out_0 = local_out_buf[: plan.my_s0]
    local_out_1 = local_out_buf[plan.my_s0 : plan.local_len]

    compute_stream = torch.cuda.current_stream()
    comm_stream = get_dp_tbo_comm_stream()
    capturing = torch.cuda.is_current_stream_capturing()
    ev_start, ev_g0, ev_m0, ev_g1, ev_m1, ev_c1 = _get_pingpong_events(
        local_ffn_in.device
    )

    _record_stream_if_eager(local_0, comm_stream, capturing)
    _record_stream_if_eager(local_1, comm_stream, capturing)
    _record_stream_if_eager(global_buf, comm_stream, capturing)
    _record_stream_if_eager(local_out_buf, comm_stream, capturing)

    # Fork comm_stream from compute_stream so buffer allocations and local_ffn_in
    # are visible to comm_stream (also anchors CUDA graph capture fork).
    ev_start.record(compute_stream)
    comm_stream.wait_event(ev_start)

    # Enqueue Gather 0 followed immediately by Gather 1 on the single comm stream.
    with torch.cuda.stream(comm_stream):
        if plan.mode == "varlen":
            tp_group.all_gatherv(local_0, sizes=plan.sizes_0, output=global_0)
        else:
            tp_group.all_gather_into_tensor(global_0, local_0)
        ev_g0.record(comm_stream)

        if plan.mode == "varlen":
            tp_group.all_gatherv(local_1, sizes=plan.sizes_1, output=global_1)
        else:
            tp_group.all_gather_into_tensor(global_1, local_1)
        ev_g1.record(comm_stream)

    # MoE Chunk 0 on compute_stream (overlaps with Gather 1 on comm_stream).
    compute_stream.wait_event(ev_g0)
    moe_out_0 = mlp(global_0, forward_batch, defer_finalize=False)
    if not moe_out_0.is_contiguous():
        moe_out_0 = moe_out_0.contiguous()
    _record_stream_if_eager(moe_out_0, comm_stream, capturing)
    ev_m0.record(compute_stream)

    # Enqueue Combine 0 on comm_stream after MoE 0 completes (runs after Gather 1).
    with torch.cuda.stream(comm_stream):
        comm_stream.wait_event(ev_m0)
        if plan.mode == "varlen":
            tp_group.reduce_scatterv(moe_out_0, output=local_out_0, sizes=plan.sizes_0)
        else:
            tp_group.reduce_scatter_tensor(local_out_0, moe_out_0)

    # MoE Chunk 1 on compute_stream (overlaps with Combine 0 on comm_stream).
    compute_stream.wait_event(ev_g1)
    moe_out_1 = mlp(global_1, forward_batch, defer_finalize=False)
    if not moe_out_1.is_contiguous():
        moe_out_1 = moe_out_1.contiguous()
    _record_stream_if_eager(moe_out_1, comm_stream, capturing)
    ev_m1.record(compute_stream)

    # Enqueue Combine 1 on comm_stream after MoE 1 completes.
    with torch.cuda.stream(comm_stream):
        comm_stream.wait_event(ev_m1)
        if plan.mode == "varlen":
            tp_group.reduce_scatterv(moe_out_1, output=local_out_1, sizes=plan.sizes_1)
        else:
            tp_group.reduce_scatter_tensor(local_out_1, moe_out_1)
        ev_c1.record(comm_stream)

    # Join comm_stream back to compute_stream before returning local_out.
    compute_stream.wait_event(ev_c1)
    return local_out_buf[: plan.local_len]


def try_run_qwen4_dp_moe_pingpong(
    hidden_states: object,
    mlp: object,
    ffn_boundary: "StageBoundary",
    gated_residual: "GatedResidualState",
    forward_batch: ForwardBatch,
) -> Optional[torch.Tensor]:
    """Run the full Qwen4-Exp FFN stage with 2-chunk ping-pong when eligible.

    Returns the post-FFN residual stream output when executed, or None so the
    caller can fall back cleanly to the standard ffn_boundary path without any
    state mutation.
    """
    if not envs.SGLANG_ENABLE_QWEN4_DP_MOE_PINGPONG.get():
        return None
    if not isinstance(hidden_states, torch.Tensor):
        return None

    stream = stream_of(forward_batch)
    if (
        stream.pending is None
        or stream.pending.owed is not None
        or stream.residual is None
    ):
        return None

    plan = resolve_qwen4_dp_moe_pingpong_plan(
        mlp, ffn_boundary, hidden_states.shape[0], forward_batch
    )
    if plan is None:
        return None

    # 1. Local residual update (_attn_combine) + FFN readout (_ffn_mix).
    attn_out, residual = stream.input(hidden_states)
    with use_symmetric_memory(
        get_parallel().tp_group,
        disabled=not is_allocation_symmetric(),
    ):
        local_ffn_in, residual = gated_residual.update_and_read_ffn_input(
            attn_out, residual, out_norm=ffn_boundary.norm
        )
    stream.write(residual)

    # 2. 2-Chunk Ping-Pong Gather -> MoE -> Reduce-Scatter.
    local_out = run_qwen4_dp_moe_pingpong(local_ffn_in, mlp, forward_batch, plan)

    # 3. Complete FFN exit write-back onto the residual stream.
    update = bind_update(plan.steps.output.update, forward_batch)
    if stream.residual is not None and (
        update.applied_at_exit or plan.steps.writes_at_handoff
    ):
        local_out = update.update(local_out, stream.residual)
        return stream.write(local_out)
    return stream.record(local_out, update)
