# Copyright 2023-2026 SGLang Team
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
"""Token-ID repetition-loop early truncation (1A) and non-streaming retry fallback (1B)."""

from __future__ import annotations

import copy
import dataclasses
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclasses.dataclass(frozen=True)
class RepetitionLoopConfig:
    """Configuration for repetition-loop detection, truncation, and fallback."""

    enabled: bool = False
    window: int = 512
    check_interval: int = 32
    max_period: int = 128
    min_repeats: int = 4
    min_total_tokens: int = 128
    fallback_max_retries: int = 1
    fallback_repetition_penalty: float = 1.08
    fallback_presence_penalty: float = 0.2

    @classmethod
    def from_envs(cls, envs_obj: Any = None) -> "RepetitionLoopConfig":
        if envs_obj is None:
            from sglang.srt.environ import envs as envs_obj

        return cls(
            enabled=bool(envs_obj.SGLANG_REPETITION_LOOP_TRUNCATE.get()),
            window=max(16, int(envs_obj.SGLANG_REPETITION_LOOP_WINDOW.get())),
            check_interval=max(
                1, int(envs_obj.SGLANG_REPETITION_LOOP_CHECK_INTERVAL.get())
            ),
            max_period=max(1, int(envs_obj.SGLANG_REPETITION_LOOP_MAX_PERIOD.get())),
            min_repeats=max(2, int(envs_obj.SGLANG_REPETITION_LOOP_MIN_REPEATS.get())),
            min_total_tokens=max(
                8, int(envs_obj.SGLANG_REPETITION_LOOP_MIN_TOTAL_TOKENS.get())
            ),
            fallback_max_retries=max(
                0, int(envs_obj.SGLANG_REPETITION_LOOP_FALLBACK_MAX_RETRIES.get())
            ),
            fallback_repetition_penalty=float(
                envs_obj.SGLANG_REPETITION_LOOP_FALLBACK_REP_PENALTY.get()
            ),
            fallback_presence_penalty=float(
                envs_obj.SGLANG_REPETITION_LOOP_FALLBACK_PRESENCE_PENALTY.get()
            ),
        )


@dataclasses.dataclass(frozen=True)
class RepetitionMatch:
    """Detected trailing periodic repetition loop in generated token IDs."""

    period: int
    repeats: int
    total_repeated_tokens: int
    loop_start: int
    truncate_len: int
    original_len: int


def detect_repetition_loop(
    output_ids: Sequence[int],
    config: RepetitionLoopConfig,
) -> Optional[RepetitionMatch]:
    """Detect an exact trailing periodic cycle in ``output_ids``.

    Inspects at most ``max(config.window, config.min_total_tokens)`` trailing
    tokens for the smallest period ``p`` in ``[1, config.max_period]`` such that
    the tail contains at least ``config.min_repeats`` consecutive full copies
    spanning at least ``config.min_total_tokens`` tokens.

    When detected, ``truncate_len`` keeps the first occurrence of the cycle
    (``loop_start + period``) and drops all subsequent repeated copies.
    """
    if not config.enabled:
        return None

    total_len = len(output_ids)
    if total_len < config.min_total_tokens:
        return None

    window = max(config.window, config.min_total_tokens)
    tail = output_ids[-window:] if total_len > window else output_ids
    tail_len = len(tail)
    max_period = min(config.max_period, tail_len // max(2, config.min_repeats))
    if max_period < 1:
        return None

    last_tok = tail[-1]
    for period in range(1, max_period + 1):
        # Fast 2-point pre-filter before scanning backwards.
        if tail[-1 - period] != last_tok:
            continue
        if period > 1 and tail[-period] != tail[-2 * period]:
            continue

        # Count how many trailing positions match their predecessor ``period`` back.
        max_match = tail_len - period
        matched = 0
        while matched < max_match and tail[-1 - matched] == tail[-1 - matched - period]:
            matched += 1

        span = matched + period
        repeats = span // period
        if repeats < config.min_repeats:
            continue

        total_repeated_tokens = repeats * period
        if total_repeated_tokens < config.min_total_tokens:
            continue

        loop_start = total_len - span
        truncate_len = loop_start + period
        return RepetitionMatch(
            period=period,
            repeats=repeats,
            total_repeated_tokens=total_repeated_tokens,
            loop_start=loop_start,
            truncate_len=truncate_len,
            original_len=total_len,
        )

    return None


def is_repetition_loop_finish(finish_reason: Any) -> bool:
    """Return True if a serialized ``finish_reason`` came from repetition-loop stop."""
    return (
        isinstance(finish_reason, dict)
        and finish_reason.get("type") == "stop"
        and finish_reason.get("matched") == "repetition_loop"
    )


def trim_response_to_truncate_len(
    out: Dict[str, Any],
    state_output_ids: Sequence[int],
    tokenizer: Any = None,
    skip_special_tokens: bool = True,
) -> Tuple[Dict[str, Any], List[int]]:
    """Trim a non-streaming response to ``finish_reason['truncate_len']``.

    Non-streaming requests can flush intermediate token chunks to the detokenizer
    (via ``SGLANG_FORCE_STREAM_INTERVAL``) before the repetition loop is detected,
    so ``TokenizerManager`` may have accumulated tokens past ``truncate_len``.
    This reconciles ``output_ids``, ``text``, and ``completion_tokens``.
    """
    meta_info = out.get("meta_info") or {}
    finish_reason = meta_info.get("finish_reason")
    truncate_len = (
        finish_reason.get("truncate_len") if isinstance(finish_reason, dict) else None
    )

    if truncate_len is not None and 0 <= int(truncate_len) < len(state_output_ids):
        kept_ids = list(state_output_ids[: int(truncate_len)])
    else:
        kept_ids = list(state_output_ids)

    trimmed = dict(out)
    trimmed_meta = dict(meta_info)
    trimmed_meta["completion_tokens"] = len(kept_ids)
    trimmed["meta_info"] = trimmed_meta

    if "output_ids" in trimmed:
        trimmed["output_ids"] = list(kept_ids)

    if "text" in trimmed and tokenizer is not None:
        trimmed["text"] = tokenizer.decode(
            kept_ids, skip_special_tokens=skip_special_tokens
        )

    return trimmed, kept_ids


def _is_fallback_eligible(orig_obj: Any) -> bool:
    """Only plain single-sample non-streaming text requests use 1B continuation."""
    if getattr(orig_obj, "stream", False):
        return False
    if getattr(orig_obj, "input_embeds", None) is not None:
        return False
    if getattr(orig_obj, "positional_embed_overrides", None) is not None:
        return False
    if getattr(orig_obj, "return_logprob", False):
        return False
    if getattr(orig_obj, "return_hidden_states", False):
        return False
    if getattr(orig_obj, "return_sampling_mask", False):
        return False
    if getattr(orig_obj, "session_params", None) is not None:
        return False

    contains_mm = getattr(orig_obj, "contains_mm_input", None)
    if callable(contains_mm) and contains_mm():
        return False

    sp = getattr(orig_obj, "sampling_params", None) or {}
    if isinstance(sp, dict):
        if int(sp.get("n", 1) or 1) > 1:
            return False
        if int(sp.get("beam_width", 1) or 1) > 1:
            return False

    return True


def build_fallback_retry_input(
    orig_obj: Any,
    prompt_ids: Sequence[int],
    truncated_output_ids: Sequence[int],
    config: RepetitionLoopConfig,
    retry_index: int = 1,
    max_context_len: Optional[int] = None,
) -> Optional[Any]:
    """Build a non-streaming continuation request from ``prompt_ids + truncated_output_ids``.

    Raises ``repetition_penalty`` and ``presence_penalty`` to configured floors
    and adjusts ``max_new_tokens`` to the remaining generation budget. Returns
    ``None`` if the request is ineligible or no token budget remains.
    """
    if config.fallback_max_retries <= 0 or not _is_fallback_eligible(orig_obj):
        return None

    retry_input_ids = list(prompt_ids) + list(truncated_output_ids)
    if not retry_input_ids:
        return None

    orig_sp = dict(getattr(orig_obj, "sampling_params", None) or {})
    orig_max_new_tokens = orig_sp.get("max_new_tokens")
    if orig_max_new_tokens is not None:
        remaining = int(orig_max_new_tokens) - len(truncated_output_ids)
        if remaining <= 0:
            return None
    else:
        remaining = None

    if max_context_len is not None:
        ctx_remaining = int(max_context_len) - len(retry_input_ids)
        if ctx_remaining <= 0:
            return None
        remaining = (
            ctx_remaining if remaining is None else min(remaining, ctx_remaining)
        )

    retry_sp = dict(orig_sp)
    if remaining is not None:
        retry_sp["max_new_tokens"] = remaining

    cur_rep_penalty = float(retry_sp.get("repetition_penalty", 1.0) or 1.0)
    retry_sp["repetition_penalty"] = max(
        cur_rep_penalty, config.fallback_repetition_penalty
    )
    cur_presence_penalty = float(retry_sp.get("presence_penalty", 0.0) or 0.0)
    retry_sp["presence_penalty"] = max(
        cur_presence_penalty, config.fallback_presence_penalty
    )

    retry_obj = copy.copy(orig_obj)
    retry_obj.rid = f"{orig_obj.rid}_repfb{retry_index}"
    retry_obj.text = None
    retry_obj.input_ids = retry_input_ids
    retry_obj.sampling_params = retry_sp
    retry_obj.stream = False
    retry_obj.is_single = True
    return retry_obj


def merge_fallback_response(
    prefix_out: Dict[str, Any],
    retry_out: Dict[str, Any],
    prefix_output_ids: Sequence[int],
    retry_output_ids: Sequence[int],
    orig_rid: str,
    orig_prompt_tokens: int,
    retry_count: int,
    tokenizer: Any = None,
    skip_special_tokens: bool = True,
) -> Dict[str, Any]:
    """Stitch the truncated prefix response and the 1B continuation response."""
    combined_ids = list(prefix_output_ids) + list(retry_output_ids)
    merged = copy.deepcopy(retry_out)

    if "output_ids" in prefix_out or "output_ids" in retry_out:
        merged["output_ids"] = combined_ids

    if "text" in prefix_out or "text" in retry_out:
        if tokenizer is not None:
            merged["text"] = tokenizer.decode(
                combined_ids, skip_special_tokens=skip_special_tokens
            )
        else:
            merged["text"] = f"{prefix_out.get('text', '')}{retry_out.get('text', '')}"

    prefix_meta = prefix_out.get("meta_info") or {}
    retry_meta = dict(merged.get("meta_info") or {})
    retry_meta["id"] = orig_rid
    retry_meta["prompt_tokens"] = int(orig_prompt_tokens)
    retry_meta["completion_tokens"] = len(combined_ids)

    if "cached_tokens" in prefix_meta:
        retry_meta["cached_tokens"] = prefix_meta["cached_tokens"]
    if "e2e_latency" in prefix_meta and "e2e_latency" in retry_meta:
        retry_meta["e2e_latency"] = float(prefix_meta["e2e_latency"]) + float(
            retry_meta["e2e_latency"]
        )

    retry_meta["repetition_loop_fallback"] = {
        "retries": int(retry_count),
        "prefix_tokens": len(prefix_output_ids),
        "retry_tokens": len(retry_output_ids),
        "recovered": not is_repetition_loop_finish(retry_meta.get("finish_reason")),
    }
    merged["meta_info"] = retry_meta
    return merged
