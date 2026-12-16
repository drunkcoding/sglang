"""Unit tests for Qwen4-Exp 2-Chunk Ping-Pong DP-MoE dual-stream overlap."""

from __future__ import annotations

import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.dp_attention import DpPaddingMode
from sglang.srt.layers.layer_boundary.residual.gated import GatedResidualState
from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
from sglang.srt.layers.moe import qwen4_dp_moe_pingpong as pp_mod
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.models import qwen4_exp as qwen4_exp_module
from sglang.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakeEvent:
    def __init__(self, name: str, trace: list):
        self.name = name
        self._trace = trace

    def record(self, stream):
        self._trace.append(("record", self.name, stream.name))


class _FakeStream:
    def __init__(self, name: str, trace: list):
        self.name = name
        self._trace = trace

    def wait_event(self, event: _FakeEvent):
        self._trace.append(("wait_event", self.name, event.name))


class _FakeMoE(Qwen2MoeSparseMoeBlock):
    """Lightweight Qwen2MoeSparseMoeBlock stub with deterministic nonlinear map."""

    def __init__(self, rank: int, trace: list):
        torch.nn.Module.__init__(self)
        self.rank = rank
        self.trace = trace
        self.calls = []

    def forward(self, hidden_states, forward_batch, defer_finalize=False):
        self.calls.append((tuple(hidden_states.shape), defer_finalize))
        self.trace.append(("mlp", tuple(hidden_states.shape), defer_finalize))
        # Nonlinear per-rank partial contribution (depends on rank & row values).
        scale = 0.25 * (self.rank + 1)
        return (torch.tanh(hidden_states * scale) + hidden_states * 0.1).contiguous()


def _make_fake_boundary(
    *,
    returns_over_dp: bool = True,
    may_reduce_scatter: bool = True,
    reduce_scatterv: bool = True,
    transform=None,
    sum_impl=None,
    row_transport=None,
    writes_at_handoff: bool = False,
    update=None,
):
    steps = SimpleNamespace(
        returns_over_dp=returns_over_dp,
        writes_at_handoff=writes_at_handoff,
        output=SimpleNamespace(
            transform=transform,
            sum_impl=sum_impl,
            may_reduce_scatter=may_reduce_scatter,
            update=update,
        ),
        exit=SimpleNamespace(reduce_scatterv=reduce_scatterv),
    )
    return SimpleNamespace(
        norm=None,
        declaration=SimpleNamespace(row_transport=row_transport),
        plan=SimpleNamespace(path_for=lambda fb: steps),
    )


def _make_gated_residual():
    def expand(x):
        return torch.cat([x, x], dim=-1)

    def attn_mix(res):
        return res[:, : res.shape[-1] // 2], (res, res * 0.5, None)

    def ffn_mix(res):
        h = res.shape[-1] // 2
        ffn_in = res[:, :h] * 0.75 + res[:, h:] * 0.25
        return ffn_in, (res, res * 0.25, None)

    def attn_combine(attn_out, residuals):
        res, normed, _ = residuals
        h = attn_out.shape[-1]
        out = res.clone()
        out[:, :h] = out[:, :h] + attn_out
        out[:, h:] = out[:, h:] + 0.5 * normed[:, h:]
        return out

    def ffn_combine(ffn_out, residuals):
        res, normed, _ = residuals
        h = ffn_out.shape[-1]
        out = res.clone()
        out[:, :h] = out[:, :h] + ffn_out
        out[:, h:] = out[:, h:] + 0.5 * ffn_out + 0.1 * normed[:, :h]
        return out

    return GatedResidualState(
        expand=expand,
        attn_mix=attn_mix,
        ffn_mix=ffn_mix,
        attn_combine=attn_combine,
        ffn_combine=ffn_combine,
    )


def _make_forward_batch(
    *,
    dp_padding_mode: DpPaddingMode,
    forward_mode: ForwardMode = ForwardMode.EXTEND,
    residual: torch.Tensor | None = None,
    attn_out: torch.Tensor | None = None,
    attn_update=None,
    owed=None,
):
    stream = ResidualStream(residual=residual)
    if attn_out is not None and attn_update is not None:
        stream.record(attn_out, attn_update, declared_sum=owed)
    return SimpleNamespace(
        forward_mode=forward_mode,
        dp_padding_mode=dp_padding_mode,
        residual_stream=stream,
    )


class TestQwen4ExpDpMoePingPong(CustomTestCase):
    def _base_patches(
        self,
        *,
        is_cuda: bool = True,
        enabled: bool = True,
        min_tokens: int = 16,
        dp_enabled: bool = True,
        ws: int = 4,
        rank: int = 0,
        attn_tp_size: int = 1,
        attn_cp_size: int = 1,
        tp_size: int | None = None,
        sp_active: bool = False,
        input_scattered: bool = False,
        a2a_is_none: bool = True,
        gatherv_active: bool = True,
        can_rs: bool = True,
        sizes: list[int] | None = None,
        global_buf_len: int = 1024,
        local_buf_len: int = 256,
        tp_group=None,
    ):
        if tp_size is None:
            tp_size = ws
        parallel = SimpleNamespace(
            attn_dp_size=ws,
            attn_dp_rank=rank,
            attn_tp_size=attn_tp_size,
            attn_cp_size=attn_cp_size,
            tp_size=tp_size,
            tp_group=tp_group,
        )
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(pp_mod, "_is_cuda", is_cuda))
        stack.enter_context(
            mock.patch.object(
                pp_mod.envs.SGLANG_ENABLE_QWEN4_DP_MOE_PINGPONG,
                "get",
                return_value=enabled,
            )
        )
        stack.enter_context(
            mock.patch.object(
                pp_mod.envs.SGLANG_QWEN4_DP_MOE_PINGPONG_MIN_TOKENS,
                "get",
                return_value=min_tokens,
            )
        )
        stack.enter_context(
            mock.patch.object(pp_mod, "is_dp_attention_enabled", return_value=dp_enabled)
        )
        stack.enter_context(
            mock.patch.object(
                pp_mod, "get_forward", return_value=SimpleNamespace(sp_active=sp_active)
            )
        )
        stack.enter_context(
            mock.patch.object(
                pp_mod,
                "get_attn_tp_context",
                return_value=SimpleNamespace(input_scattered=input_scattered),
            )
        )
        stack.enter_context(
            mock.patch.object(
                pp_mod,
                "get_moe_a2a_backend",
                return_value=SimpleNamespace(is_none=lambda: a2a_is_none),
            )
        )
        stack.enter_context(
            mock.patch.object(pp_mod, "get_parallel", return_value=parallel)
        )
        stack.enter_context(
            mock.patch.object(
                pp_mod, "is_dp_gatherv_active", return_value=gatherv_active
            )
        )
        stack.enter_context(
            mock.patch.object(
                pp_mod, "can_use_dp_reduce_scatter", return_value=can_rs
            )
        )
        stack.enter_context(
            mock.patch.object(
                pp_mod, "get_dp_global_num_tokens", return_value=sizes
            )
        )
        stack.enter_context(
            mock.patch.object(
                pp_mod, "get_global_dp_buffer_len", return_value=global_buf_len
            )
        )
        stack.enter_context(
            mock.patch.object(
                pp_mod, "get_local_dp_buffer_len", return_value=local_buf_len
            )
        )
        return stack

    def test_eligibility_gating(self):
        mlp = _FakeMoE(rank=0, trace=[])
        boundary = _make_fake_boundary()
        fb_varlen = _make_forward_batch(dp_padding_mode=DpPaddingMode.SUM_LEN)
        fb_maxlen = _make_forward_batch(dp_padding_mode=DpPaddingMode.MAX_LEN)

        # Disabled by default
        with self._base_patches(enabled=False, sizes=[8, 8, 8, 8]):
            self.assertIsNone(
                pp_mod.resolve_qwen4_dp_moe_pingpong_plan(mlp, boundary, 8, fb_varlen)
            )

        # Below min_tokens
        with self._base_patches(min_tokens=100, sizes=[8, 8, 8, 8]):
            self.assertIsNone(
                pp_mod.resolve_qwen4_dp_moe_pingpong_plan(mlp, boundary, 8, fb_varlen)
            )
            self.assertIsNone(
                pp_mod.resolve_qwen4_dp_moe_pingpong_plan(mlp, boundary, 8, fb_maxlen)
            )

        # Non-MoE MLP, SP active, input_scattered, non-none A2A, idle, attn_tp>1, cp>1
        for kwargs in [
            dict(sp_active=True),
            dict(input_scattered=True),
            dict(a2a_is_none=False),
            dict(attn_tp_size=2),
            dict(attn_cp_size=2),
            dict(tp_size=8, ws=4),
            dict(dp_enabled=False),
            dict(is_cuda=False),
        ]:
            with self._base_patches(sizes=[8, 8, 8, 8], **kwargs):
                self.assertIsNone(
                    pp_mod.resolve_qwen4_dp_moe_pingpong_plan(
                        mlp, boundary, 8, fb_varlen
                    ),
                    f"expected None for {kwargs}",
                )

        # Non-MoE MLP
        with self._base_patches(sizes=[8, 8, 8, 8]):
            self.assertIsNone(
                pp_mod.resolve_qwen4_dp_moe_pingpong_plan(
                    object(), boundary, 8, fb_varlen
                )
            )

        # Idle batch
        fb_idle = _make_forward_batch(
            dp_padding_mode=DpPaddingMode.MAX_LEN, forward_mode=ForwardMode.IDLE
        )
        with self._base_patches():
            self.assertIsNone(
                pp_mod.resolve_qwen4_dp_moe_pingpong_plan(mlp, boundary, 8, fb_idle)
            )

        # min(sizes) < 2 in varlen or local_len < 2 in max_len
        with self._base_patches(min_tokens=4, sizes=[1, 8, 8, 8]):
            self.assertIsNone(
                pp_mod.resolve_qwen4_dp_moe_pingpong_plan(mlp, boundary, 1, fb_varlen)
            )
        with self._base_patches(min_tokens=4):
            self.assertIsNone(
                pp_mod.resolve_qwen4_dp_moe_pingpong_plan(mlp, boundary, 1, fb_maxlen)
            )

        # Valid varlen plan (ws=8, uneven odd/even sizes)
        sizes_8 = [13, 21, 9, 16, 11, 14, 7, 19]
        with self._base_patches(ws=8, rank=3, min_tokens=64, sizes=sizes_8):
            plan = pp_mod.resolve_qwen4_dp_moe_pingpong_plan(
                mlp, boundary, 16, fb_varlen
            )
            self.assertIsNotNone(plan)
            self.assertEqual(plan.mode, "varlen")
            self.assertEqual(plan.sizes_0, [s // 2 for s in sizes_8])
            self.assertEqual(plan.sizes_1, [s - s // 2 for s in sizes_8])
            self.assertEqual(plan.my_s0, 8)
            self.assertEqual(plan.my_s1, 8)

        # Valid max_len plan (ws=4, odd local_len=17 -> 8 + 9)
        with self._base_patches(ws=4, rank=2, min_tokens=32):
            plan = pp_mod.resolve_qwen4_dp_moe_pingpong_plan(
                mlp, boundary, 17, fb_maxlen
            )
            self.assertIsNotNone(plan)
            self.assertEqual(plan.mode, "max_len")
            self.assertEqual(plan.my_s0, 8)
            self.assertEqual(plan.my_s1, 9)
            self.assertEqual(plan.sum_0, 32)
            self.assertEqual(plan.sum_1, 36)

    def _simulate_multi_rank(
        self,
        *,
        ws: int,
        hidden_size: int,
        sizes: list[int],
        dp_padding_mode: DpPaddingMode,
        capturing: bool = False,
    ):
        """Simulate all `ws` ranks in lockstep and compare ping-pong vs baseline."""
        torch.manual_seed(42 + ws + hidden_size)
        is_max_len = dp_padding_mode.is_max_len()

        # Per-rank inputs and residuals (widened hc_count=2)
        attn_outs = [
            torch.randn(s, hidden_size, dtype=torch.float32) for s in sizes
        ]
        residuals = [
            torch.randn(s, 2 * hidden_size, dtype=torch.float32) for s in sizes
        ]

        # ---- Reference baseline (single-chunk) ----
        ref_ffn_ins = []
        ref_gated = []
        for r in range(ws):
            g = _make_gated_residual()
            # Simulate prior attn_mix populating normed
            _, (res_after_attn_mix, _, _) = g.attn_mix(residuals[r])
            g.normed = residuals[r] * 0.5
            ffn_in, res_mid = g.update_and_read_ffn_input(attn_outs[r], res_after_attn_mix)
            ref_ffn_ins.append(ffn_in)
            ref_gated.append((g, res_mid))

        ref_global_in = torch.cat(ref_ffn_ins, dim=0)
        ref_partials = [
            _FakeMoE(r, trace=[])(ref_global_in, None, defer_finalize=False)
            for r in range(ws)
        ]
        ref_global_sum = sum(ref_partials)
        ref_outputs = []
        offset = 0
        for r, s in enumerate(sizes):
            local_out = ref_global_sum[offset : offset + s]
            offset += s
            g, res_mid = ref_gated[r]
            ref_outputs.append(g.apply_ffn_combine(local_out, res_mid))

        # ---- 2-Chunk Ping-Pong across all ranks ----
        # Pre-compute per-rank local_ffn_in for simulated collective exchange
        pp_gated = []
        pp_local_ffn_ins = []
        for r in range(ws):
            g = _make_gated_residual()
            g.normed = residuals[r] * 0.5
            # Peek expected local_ffn_in using an identical copy so the mock
            # collective knows what all peer ranks send in each chunk.
            g_copy = _make_gated_residual()
            g_copy.normed = residuals[r] * 0.5
            ffn_in_r, _ = g_copy.update_and_read_ffn_input(attn_outs[r], residuals[r])
            pp_local_ffn_ins.append(ffn_in_r)
            pp_gated.append(g)

        sizes_0 = [s // 2 for s in sizes]
        sizes_1 = [s - s0 for s, s0 in zip(sizes, sizes_0)]
        global_in_0 = torch.cat(
            [pp_local_ffn_ins[r][: sizes_0[r]] for r in range(ws)], dim=0
        )
        global_in_1 = torch.cat(
            [pp_local_ffn_ins[r][sizes_0[r] :] for r in range(ws)], dim=0
        )
        global_sum_0 = sum(
            _FakeMoE(r, trace=[])(global_in_0, None, defer_finalize=False)
            for r in range(ws)
        )
        global_sum_1 = sum(
            _FakeMoE(r, trace=[])(global_in_1, None, defer_finalize=False)
            for r in range(ws)
        )

        # Run each rank through try_run_qwen4_dp_moe_pingpong and verify output & trace
        for r in range(ws):
            trace: list = []
            compute_stream = _FakeStream("compute", trace)
            comm_stream = _FakeStream("comm", trace)
            current_stream_holder = [compute_stream]

            @contextlib.contextmanager
            def _stream_ctx(s):
                prev = current_stream_holder[0]
                current_stream_holder[0] = s
                try:
                    yield
                finally:
                    current_stream_holder[0] = prev

            fake_events = tuple(
                _FakeEvent(name, trace)
                for name in ("ev_start", "ev_g0", "ev_m0", "ev_g1", "ev_m1", "ev_c1")
            )

            off_0 = sum(sizes_0[:r])
            off_1 = sum(sizes_1[:r])
            collectives_seen = []

            class _FakeTpGroup:
                def all_gatherv(self, input_, sizes=None, output=None):
                    collectives_seen.append(("all_gatherv", current_stream_holder[0].name, tuple(sizes)))
                    trace.append(("all_gatherv", current_stream_holder[0].name, tuple(sizes)))
                    expected = global_in_0 if len(collectives_seen) == 1 else global_in_1
                    # Verify this rank's slice matches input_
                    off = off_0 if len(collectives_seen) == 1 else off_1
                    sz = sizes[r]
                    torch.testing.assert_close(input_, expected[off : off + sz])
                    output.copy_(expected)
                    return output

                def reduce_scatterv(self, input_, output=None, sizes=None):
                    collectives_seen.append(("reduce_scatterv", current_stream_holder[0].name, tuple(sizes)))
                    trace.append(("reduce_scatterv", current_stream_holder[0].name, tuple(sizes)))
                    is_first_rs = sum(1 for c in collectives_seen if c[0] == "reduce_scatterv") == 1
                    expected_sum = global_sum_0 if is_first_rs else global_sum_1
                    off = off_0 if is_first_rs else off_1
                    sz = sizes[r]
                    output.copy_(expected_sum[off : off + sz])
                    return output

                def all_gather_into_tensor(self, output, input_):
                    collectives_seen.append(("all_gather_into_tensor", current_stream_holder[0].name, tuple(output.shape)))
                    trace.append(("all_gather_into_tensor", current_stream_holder[0].name, tuple(output.shape)))
                    expected = global_in_0 if len(collectives_seen) == 1 else global_in_1
                    off = off_0 if len(collectives_seen) == 1 else off_1
                    torch.testing.assert_close(input_, expected[off : off + input_.shape[0]])
                    output.copy_(expected)

                def reduce_scatter_tensor(self, output, input_):
                    collectives_seen.append(("reduce_scatter_tensor", current_stream_holder[0].name, tuple(output.shape)))
                    trace.append(("reduce_scatter_tensor", current_stream_holder[0].name, tuple(output.shape)))
                    is_first_rs = sum(1 for c in collectives_seen if c[0] == "reduce_scatter_tensor") == 1
                    expected_sum = global_sum_0 if is_first_rs else global_sum_1
                    off = off_0 if is_first_rs else off_1
                    output.copy_(expected_sum[off : off + output.shape[0]])

            ops = pp_gated[r].residual_ops()
            boundary = _make_fake_boundary(update=ops.ffn_update)
            fb = _make_forward_batch(
                dp_padding_mode=dp_padding_mode,
                residual=residuals[r],
                attn_out=attn_outs[r],
                attn_update=ops.attn_update,
            )
            mlp = _FakeMoE(r, trace=trace)
            total_global = sum(sizes)
            global_buf = torch.empty((total_global, hidden_size), dtype=torch.float32)
            local_buf = torch.empty((sizes[r], hidden_size), dtype=torch.float32)

            with (
                self._base_patches(
                    ws=ws,
                    rank=r,
                    min_tokens=8,
                    sizes=None if is_max_len else sizes,
                    global_buf_len=total_global,
                    local_buf_len=sizes[r],
                    tp_group=_FakeTpGroup(),
                ),
                mock.patch.object(
                    pp_mod, "use_symmetric_memory", return_value=contextlib.nullcontext()
                ),
                mock.patch.object(
                    pp_mod, "is_allocation_symmetric", return_value=False
                ),
                mock.patch.object(
                    pp_mod, "get_global_dp_buffer", return_value=global_buf
                ),
                mock.patch.object(
                    pp_mod, "get_local_dp_buffer", return_value=local_buf
                ),
                mock.patch.object(
                    pp_mod, "get_dp_tbo_comm_stream", return_value=comm_stream
                ),
                mock.patch.object(
                    pp_mod, "_get_pingpong_events", return_value=fake_events
                ),
                mock.patch.object(
                    torch.cuda, "current_stream", side_effect=lambda: current_stream_holder[0]
                ),
                mock.patch.object(torch.cuda, "stream", side_effect=_stream_ctx),
                mock.patch.object(
                    torch.cuda, "is_current_stream_capturing", return_value=capturing
                ),
            ):
                out = pp_mod.try_run_qwen4_dp_moe_pingpong(
                    attn_outs[r], mlp, boundary, pp_gated[r], fb
                )

            self.assertIsNotNone(out)
            torch.testing.assert_close(out, ref_outputs[r], atol=0.0, rtol=0.0)
            # Residual stream was written and pending cleared; gated coefficients cleared
            self.assertIsNone(fb.residual_stream.pending)
            self.assertIs(fb.residual_stream.residual, out)
            self.assertIsNone(pp_gated[r].normed)

            # Verify exact collective ordering on comm_stream
            if is_max_len:
                self.assertEqual(
                    [c[0] for c in collectives_seen],
                    [
                        "all_gather_into_tensor",
                        "all_gather_into_tensor",
                        "reduce_scatter_tensor",
                        "reduce_scatter_tensor",
                    ],
                )
            else:
                self.assertEqual(
                    [c[0] for c in collectives_seen],
                    [
                        "all_gatherv",
                        "all_gatherv",
                        "reduce_scatterv",
                        "reduce_scatterv",
                    ],
                )
            self.assertTrue(all(c[1] == "comm" for c in collectives_seen))

            # Verify MoE called twice with defer_finalize=False and exact chunk shapes
            self.assertEqual(
                mlp.calls,
                [
                    ((sum(sizes_0), hidden_size), False),
                    ((sum(sizes_1), hidden_size), False),
                ],
            )

            # Verify fork/join & overlap event dependencies
            self.assertIn(("record", "ev_start", "compute"), trace)
            self.assertIn(("wait_event", "comm", "ev_start"), trace)
            self.assertIn(("wait_event", "compute", "ev_g0"), trace)
            self.assertIn(("wait_event", "comm", "ev_m0"), trace)
            self.assertIn(("wait_event", "compute", "ev_g1"), trace)
            self.assertIn(("wait_event", "comm", "ev_m1"), trace)
            self.assertIn(("record", "ev_c1", "comm"), trace)
            self.assertIn(("wait_event", "compute", "ev_c1"), trace)
            # Gather 1 must be enqueued BEFORE MoE 0 starts so they overlap
            idx_g1_rec = trace.index(("record", "ev_g1", "comm"))
            idx_moe0 = next(i for i, e in enumerate(trace) if e[0] == "mlp")
            self.assertLess(idx_g1_rec, idx_moe0)

    def test_varlen_sum_len_exact_equivalence_ws4(self):
        self._simulate_multi_rank(
            ws=4,
            hidden_size=32,
            sizes=[13, 21, 9, 16],
            dp_padding_mode=DpPaddingMode.SUM_LEN,
            capturing=False,
        )

    def test_max_len_odd_tokens_exact_equivalence_ws4_and_ws8(self):
        self._simulate_multi_rank(
            ws=4,
            hidden_size=24,
            sizes=[17, 17, 17, 17],
            dp_padding_mode=DpPaddingMode.MAX_LEN,
            capturing=False,
        )
        self._simulate_multi_rank(
            ws=8,
            hidden_size=16,
            sizes=[15] * 8,
            dp_padding_mode=DpPaddingMode.MAX_LEN,
            capturing=True,
        )

    def test_run_ffn_stage_delegates_when_enabled(self):
        layer = qwen4_exp_module.Qwen4ExpLayerExtensionMixin()
        layer.mlp = object()
        layer.ffn_boundary = mock.MagicMock()
        layer._gated_residual = mock.MagicMock()
        layer._decode_moe_comm = None

        hidden = torch.randn(4, 8)
        fb = mock.MagicMock()
        sentinel = torch.randn(4, 16)

        with (
            mock.patch.object(
                qwen4_exp_module.envs.SGLANG_ENABLE_QWEN4_DP_MOE_PINGPONG,
                "get",
                return_value=True,
            ),
            mock.patch.object(
                pp_mod, "try_run_qwen4_dp_moe_pingpong", return_value=sentinel
            ) as mock_try,
        ):
            out = layer._run_ffn_stage(hidden, fb)

        self.assertIs(out, sentinel)
        mock_try.assert_called_once_with(
            hidden, layer.mlp, layer.ffn_boundary, layer._gated_residual, fb
        )
        layer.ffn_boundary.prepare.assert_not_called()


if __name__ == "__main__":
    unittest.main()
