"""Cross-DP coordinated prefill packing for compute-bound admission.

Holds undersized prefill batches across DP attention ranks until either:
- every DP rank meets the per-rank compute target ``min_prefill_compute_tokens`` (X),
- the cluster total meets ``X * dp_size`` with bounded straggler skew
  (``min_rows >= int(dp_prefill_pack_min_ratio * max_rows)``),
- any DP rank has a must-run request (chunked continuation, retracted, preempted),
- no DP rank has running decode work to hide the delay, or
- the deterministic pass cap ``dp_prefill_pack_max_deferred_passes`` is reached.

Every DP rank executes ``DpPrefillPackCoordinator.negotiate`` unconditionally
once per scheduler step so the collective never deadlocks on asymmetric queues.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.managers.schedule_policy import PrefillAdder

logger = logging.getLogger(__name__)

DEFAULT_MAX_DEFERRED_PASSES = 8
DEFAULT_DP_PREFILL_PACK_MIN_RATIO = 0.5


@dataclass(frozen=True)
class DpPackDecision:
    """Deterministic global decision shared by every DP rank for one step."""

    release: bool
    next_deferred_passes: int
    reason: str
    min_rows: int = 0
    max_rows: int = 0
    total_rows: int = 0


def decide_dp_prefill_release(
    *,
    can_prefill: Sequence[int],
    rows: Sequence[int],
    must_run: Sequence[int],
    has_running_decode: Sequence[int],
    min_prefill_compute_tokens: int,
    min_ratio: float,
    deferred_passes: int,
    max_deferred_passes: int = DEFAULT_MAX_DEFERRED_PASSES,
) -> DpPackDecision:
    """Pure cross-DP release policy (identical outcome on every DP rank)."""
    dp_size = len(rows)
    if dp_size == 0:
        return DpPackDecision(
            release=False,
            next_deferred_passes=0,
            reason="empty",
        )

    effective_rows = [
        int(r) if int(cp) > 0 else 0 for cp, r in zip(can_prefill, rows)
    ]
    min_rows = min(effective_rows)
    max_rows = max(effective_rows)
    total_rows = sum(effective_rows)

    if sum(int(cp) > 0 for cp in can_prefill) == 0:
        return DpPackDecision(
            release=False,
            next_deferred_passes=0,
            reason="no_prefill",
            min_rows=min_rows,
            max_rows=max_rows,
            total_rows=total_rows,
        )

    if min_prefill_compute_tokens <= 0:
        return DpPackDecision(
            release=True,
            next_deferred_passes=0,
            reason="disabled",
            min_rows=min_rows,
            max_rows=max_rows,
            total_rows=total_rows,
        )

    if any(int(m) > 0 for m in must_run):
        return DpPackDecision(
            release=True,
            next_deferred_passes=0,
            reason="must_run",
            min_rows=min_rows,
            max_rows=max_rows,
            total_rows=total_rows,
        )

    if not any(int(d) > 0 for d in has_running_decode):
        return DpPackDecision(
            release=True,
            next_deferred_passes=0,
            reason="no_running_decode",
            min_rows=min_rows,
            max_rows=max_rows,
            total_rows=total_rows,
        )

    if deferred_passes >= max_deferred_passes:
        return DpPackDecision(
            release=True,
            next_deferred_passes=0,
            reason="max_deferred_passes",
            min_rows=min_rows,
            max_rows=max_rows,
            total_rows=total_rows,
        )

    if min_rows >= min_prefill_compute_tokens:
        return DpPackDecision(
            release=True,
            next_deferred_passes=0,
            reason="all_ranks_ready",
            min_rows=min_rows,
            max_rows=max_rows,
            total_rows=total_rows,
        )

    if (
        total_rows >= min_prefill_compute_tokens * dp_size
        and min_rows >= int(min_ratio * max_rows)
    ):
        return DpPackDecision(
            release=True,
            next_deferred_passes=0,
            reason="balanced_total_ready",
            min_rows=min_rows,
            max_rows=max_rows,
            total_rows=total_rows,
        )

    return DpPackDecision(
        release=False,
        next_deferred_passes=deferred_passes + 1,
        reason="defer_for_pack",
        min_rows=min_rows,
        max_rows=max_rows,
        total_rows=total_rows,
    )


class PrefillPack:
    """Tentative prefix pins and extend_end bookmarks for one scheduler pass.

    Prefix locks and cache admission accounting are published only after the
    (local or cross-DP) pack gate decides to release this pass.
    """

    def __init__(self) -> None:
        self.pins: list[tuple[Any, Any]] = []
        self.previous_ends: list[tuple[Any, Optional[int]]] = []
        self.must_run: bool = False

    def record(
        self, req: "Req", previous_end: Optional[int], must_run: bool
    ) -> None:
        self.previous_ends.append((req, previous_end))
        self.must_run |= bool(must_run)

    def pin(self, req: "Req", lock: Any) -> None:
        self.pins.append((req, lock))

    @staticmethod
    def scheduled_rows(adder: "PrefillAdder") -> int:
        return int(adder.log_input_tokens) + int(
            getattr(adder, "log_replay_tokens", 0)
        )

    def is_must_run(self, adder: "PrefillAdder") -> bool:
        return bool(self.must_run or adder.preempt_list)

    def should_defer_local(
        self, adder: "PrefillAdder", min_prefill_compute_tokens: int
    ) -> bool:
        return (
            min_prefill_compute_tokens > 0
            and bool(adder.can_run_list)
            and self.scheduled_rows(adder) < min_prefill_compute_tokens
            and not self.is_must_run(adder)
        )

    def rollback(
        self, adder: "PrefillAdder", drop_match: Callable[["Req"], None]
    ) -> None:
        """Undo tentative prefix locks and staged request mutations."""
        for _, lock in reversed(self.pins):
            adder.tree_cache.unlock(lock)
        for req, previous_end in self.previous_ends:
            req.extend_end = previous_end
            drop_match(req)
        adder.can_run_list.clear()
        adder.new_chunked_req = None

    def commit(self, adder: "PrefillAdder") -> None:
        """Publish tentative prefix locks and cache admission accounting."""
        for req, lock in self.pins:
            req.lock = lock
            adder._account_prefill_cache_admission(req, req.prefix_len)


class DpPrefillPackCoordinator:
    """Cross-DP coordinator for synchronized prefill packing."""

    def __init__(
        self,
        *,
        min_prefill_compute_tokens: int,
        min_ratio: float = DEFAULT_DP_PREFILL_PACK_MIN_RATIO,
        max_deferred_passes: int = DEFAULT_MAX_DEFERRED_PASSES,
    ) -> None:
        import torch

        from sglang.srt.environ import envs
        from sglang.srt.runtime_context import get_parallel, get_schedule

        self.min_prefill_compute_tokens = int(min_prefill_compute_tokens)
        self.min_ratio = float(min_ratio)
        self.max_deferred_passes = int(max_deferred_passes)
        self.deferred_passes: int = 0

        parallel = get_parallel()
        self.num_dp_ranks = parallel.num_dp_ranks
        self.attn_dp_enabled = parallel.attn_dp_enabled
        self._use_collective = self.attn_dp_enabled and self.num_dp_ranks > 1

        if self._use_collective:
            use_nccl = (
                get_schedule().disable_overlap_schedule
                or envs.SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH.get()
            )
            tp_group = parallel.tp_group
            if use_nccl:
                self._gather_group = tp_group.device_group
                self._gather_device = tp_group.device
            else:
                self._gather_group = tp_group.cpu_group
                self._gather_device = "cpu"

            self._global_info_buffer = torch.empty(
                (self.num_dp_ranks, parallel.attn_cp_size * parallel.attn_tp_size, 4),
                dtype=torch.int64,
                device=self._gather_device,
            )
        else:
            self._gather_group = None
            self._gather_device = "cpu"
            self._global_info_buffer = None

        logger.info(
            "DpPrefillPackCoordinator initialized with "
            "min_prefill_compute_tokens=%d, min_ratio=%.3f, "
            "max_deferred_passes=%d, use_collective=%s",
            self.min_prefill_compute_tokens,
            self.min_ratio,
            self.max_deferred_passes,
            self._use_collective,
        )

    def negotiate(
        self,
        *,
        can_prefill: bool,
        rows: int,
        must_run: bool,
        has_running_decode: bool,
    ) -> DpPackDecision:
        """Negotiate whether to release prefill on this scheduler step.

        MUST be called unconditionally once per scheduler step on every DP rank
        whenever ``self._use_collective`` is True.
        """
        if self._use_collective:
            import torch

            from sglang.srt.distributed.utils import all_gather_single

            local_info = torch.tensor(
                [
                    int(can_prefill),
                    int(rows),
                    int(must_run),
                    int(has_running_decode),
                ],
                dtype=torch.int64,
                device=self._gather_device,
            )
            all_gather_single(
                self._global_info_buffer, local_info, group=self._gather_group
            )
            # Every attn_tp / attn_cp rank inside a DP group shares identical
            # scheduler decisions; slice index 0 per DP rank.
            dp_rows = self._global_info_buffer[:, 0, :].cpu().tolist()
            can_prefill_seq = [r[0] for r in dp_rows]
            rows_seq = [r[1] for r in dp_rows]
            must_run_seq = [r[2] for r in dp_rows]
            has_decode_seq = [r[3] for r in dp_rows]
        else:
            can_prefill_seq = [int(can_prefill)]
            rows_seq = [int(rows)]
            must_run_seq = [int(must_run)]
            has_decode_seq = [int(has_running_decode)]

        decision = decide_dp_prefill_release(
            can_prefill=can_prefill_seq,
            rows=rows_seq,
            must_run=must_run_seq,
            has_running_decode=has_decode_seq,
            min_prefill_compute_tokens=self.min_prefill_compute_tokens,
            min_ratio=self.min_ratio,
            deferred_passes=self.deferred_passes,
            max_deferred_passes=self.max_deferred_passes,
        )
        self.deferred_passes = decision.next_deferred_passes
        return decision
