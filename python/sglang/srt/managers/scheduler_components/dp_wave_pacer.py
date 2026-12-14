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
"""Rank-invariant global lockstep wave pacer for DP-Attention schedulers.

Upstream ``Scheduler._should_defer_prefill`` checks the local
``running_batch.batch_size() < min_bs`` per rank while
``_arm_prefill_decode_interval`` arms globally on ``batch.is_extend_in_batch``.
Under DP4/DP8, any single rank below ``min_bs`` runs micro-extends every step
and repeatedly re-arms peers above ``min_bs``, livelocking them out of prefill
and forcing the cluster out of Decode CUDA Graph.

``DPWavePacer`` eliminates rank divergence by updating its state **strictly**
from AllGather-synchronized, bit-exact global batch metadata:
- ``batch.is_extend_in_batch``
- ``batch.global_num_tokens``

MTP / speculative decoding compatibility:
When speculative decoding (e.g. MTP=1) runs without
``SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION``, a micro-prefill on one rank
forces peer decode ranks to execute as ``IDLE`` (0 tokens), so
``min(batch.global_num_tokens) == 0`` on the extend step. ``DPWavePacer``
tracks ``last_decode_min_tokens`` from the immediately preceding pure
Decode/Verify step (also rank-invariant) and uses it as the ramp-up floor when
``min(global_num_tokens) == 0``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence


@dataclass
class DPWavePacer:
    enabled: bool = False
    interval: int = 12
    min_decode_tokens: int = 300
    max_global_prefill_tokens: int = 16384

    remaining: int = 0
    last_decode_min_tokens: int = 0

    def should_defer_prefill(self) -> bool:
        """Return True to skip prefill in lockstep across all DP ranks."""
        if not self.enabled or self.remaining <= 0:
            return False
        self.remaining -= 1
        return True

    def observe_and_arm(self, batch: Optional[Any]) -> None:
        """Update rank-invariant decode floor and arm wave deferral after sync."""
        if not self.enabled or self.interval <= 0 or batch is None:
            return

        g_toks: Optional[Sequence[int]] = getattr(batch, "global_num_tokens", None)
        if g_toks is None or len(g_toks) <= 1:
            return

        is_extend = bool(getattr(batch, "is_extend_in_batch", False))
        min_t = min(g_toks)

        if not is_extend:
            # Pure Decode / MTP Verify (or all-idle) step: track rank-invariant
            # per-rank floor so ramp-up / drain stays fast.
            self.last_decode_min_tokens = min_t
            return

        # Never re-arm while already counting down (prevents re-arm livelock).
        if self.remaining > 0:
            return

        # Under MTP separated prefill/decode, idle peer ranks report 0 tokens
        # on the extend step; use the preceding pure Decode/Verify step's floor.
        effective_min_t = self.last_decode_min_tokens if min_t == 0 else min_t
        sum_t = sum(g_toks)

        if (
            effective_min_t >= self.min_decode_tokens
            and sum_t < self.max_global_prefill_tokens
        ):
            self.remaining = self.interval
