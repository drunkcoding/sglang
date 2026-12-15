"""Compute-bound continuous-batching admission helpers (opt-in).

Goal: keep running batch size high, only open a new prefill when it is large
enough to be compute-bound, and keep short decode KV headroom so decode stays
large. See Project notes on max-batch / 512-horizon / min-prefill-X.

When both ``cb_decode_horizon_tokens`` and ``min_prefill_compute_tokens`` are
unset (defaults), callers treat the feature as off and keep legacy behavior.
"""

from __future__ import annotations


def decode_horizon_reserve(
    *,
    running_decode_bs: int,
    horizon_tokens: int,
) -> int:
    """KV tokens reserved so the current decode batch can advance ``horizon`` steps.

    Matches the PD-style ``num_reserved_decode_tokens * n_active`` shape: one
    horizon token of headroom per running decode request.
    """
    if horizon_tokens <= 0 or running_decode_bs <= 0:
        return 0
    return int(horizon_tokens) * int(running_decode_bs)


def cap_decode_reserve_tokens(tokens: int, horizon_tokens: int) -> int:
    """Cap a classic max_new-based reserve to the short decode horizon when set."""
    if horizon_tokens <= 0:
        return tokens
    return min(int(tokens), int(horizon_tokens))


def due_for_horizon_check(
    *,
    tokens_since_check: int,
    period_tokens: int,
) -> bool:
    """Whether continuous-batching should re-evaluate the joint prefill+horizon budget."""
    if period_tokens <= 0:
        return False
    return int(tokens_since_check) >= int(period_tokens)


def should_open_prefill_pass(
    *,
    running_decode_bs: int,
    candidate_prefill_tokens: int,
    free_kv_tokens: int,
    horizon_tokens: int,
    min_prefill_compute_tokens: int,
) -> bool:
    """Whether to open a new prefill admission pass under the compute-bound law.

    - Feature off (both knobs unset/zero): always True.
    - Empty decode batch: always True (fill running BS).
    - Active decode: require candidate prefill tokens >= X (when X>0) and
      ``free_kv >= candidate + horizon_reserve``.
    """
    horizon = int(horizon_tokens or 0)
    min_x = int(min_prefill_compute_tokens or 0)
    if horizon <= 0 and min_x <= 0:
        return True
    if running_decode_bs <= 0:
        return True

    candidate = max(0, int(candidate_prefill_tokens))
    if min_x > 0 and candidate < min_x:
        return False

    reserve = decode_horizon_reserve(
        running_decode_bs=running_decode_bs, horizon_tokens=horizon
    )
    return int(free_kv_tokens) >= candidate + reserve
