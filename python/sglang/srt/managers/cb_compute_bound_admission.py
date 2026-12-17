"""Admission-time lookahead and minimum compute work for continuous batching."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.managers.schedule_policy import PrefillAdder

# A deterministic pass count keeps ranks in agreement even under clock skew.
MAX_DEFERRED_PASSES = 8


def cap_decode_reserve_tokens(tokens: float, horizon_tokens: int) -> float:
    """Cap a per-sequence estimate without changing fractional legacy offsets."""
    return min(tokens, horizon_tokens) if horizon_tokens > 0 else tokens


class PrefillPack:
    """Tentative prefix pins for one scheduler pass.

    The normal selector owns all shape and capacity checks. Its budget is local
    to the pass. Publish locks and cache accounting only once the pack is kept.
    """

    def __init__(self):
        self.pins = []
        self.previous_ends = []
        self.must_run = False

    def record(self, req: Req, previous_end: int | None, must_run: bool) -> None:
        self.previous_ends.append((req, previous_end))
        self.must_run |= must_run

    def pin(self, req: Req, lock) -> None:
        self.pins.append((req, lock))

    def finish(self, adder: PrefillAdder, drop_match) -> bool:
        """Return False if this pass was deferred. Never discard queued H2D."""
        rows = adder.log_input_tokens + adder.log_replay_tokens
        if (
            adder.can_run_list
            and rows < adder.min_prefill_compute_tokens
            and not self.must_run
            and not adder.preempt_list
        ):
            for _, lock in reversed(self.pins):
                adder.tree_cache.unlock(lock)
            for req, previous_end in self.previous_ends:
                req.extend_end = previous_end
                drop_match(req)
            return False

        for req, lock in self.pins:
            req.lock = lock
            adder._account_prefill_cache_admission(req, req.prefix_len)
        return True
