"""Reference Implementation of Path A BatchGen Asymmetric CED Coroutines.

Models BatchGen's sequence coroutine runtime (YIELD, RESUME, COMBINE, PARTITION,
MIGRATE) extended with AsymmetricLayerGroup weight descriptors for
DeepSeek-V4.1-Flash (L0..19 Causal Encoder -> 890 B/tok Host KV -> L20..39 Decoder).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Dict, List, Optional, Sequence, Tuple

PAGE_SIZE = 256
SWA_WINDOW = 128
GLOBAL_KV_BYTES_PER_TOK = 890  # 2.5 * (288 B V41_FP4 + 68 B FP4 Indexer)
SWA_DECODER_KV_BYTES_PER_TOK = 20 * 528  # 20 decoder layers * 528 B KVLayout.V41


class WeightGroupRole(str, Enum):
    ENCODER_RESIDENT = "encoder_resident"      # embed + vision + L0..19 (resident in both phases)
    ENGRAM_HOST = "engram_host"                # 196B Engram table in Host DRAM / NVMe
    DECODER_TRANSIENT = "decoder_transient"    # L20..39 + norm + lm_head (HBM only in decode)
    DSPARK_TRANSIENT = "dspark_transient"      # DSpark draft + decode CUDA graphs


@dataclass(frozen=True)
class AsymmetricLayerGroup:
    name: str
    role: WeightGroupRole
    layer_range: Tuple[int, int]
    bytes_per_gpu: int
    pinned_in_host_dram: bool = True

    @property
    def resident_in_prefill(self) -> bool:
        return self.role is WeightGroupRole.ENCODER_RESIDENT

    @property
    def resident_in_decode(self) -> bool:
        return self.role in (
            WeightGroupRole.ENCODER_RESIDENT,
            WeightGroupRole.DECODER_TRANSIENT,
            WeightGroupRole.DSPARK_TRANSIENT,
        )


DEFAULT_DSV41_SM120_GROUPS: Tuple[AsymmetricLayerGroup, ...] = (
    AsymmetricLayerGroup("encoder_l0_l19", WeightGroupRole.ENCODER_RESIDENT, (0, 20), 17_500_000_000),
    AsymmetricLayerGroup("engram_196b", WeightGroupRole.ENGRAM_HOST, (0, 20), 0, pinned_in_host_dram=True),
    AsymmetricLayerGroup("decoder_l20_l39_head", WeightGroupRole.DECODER_TRANSIENT, (20, 40), 17_800_000_000),
    AsymmetricLayerGroup("dspark_and_graphs", WeightGroupRole.DSPARK_TRANSIENT, (40, 41), 1_700_000_000),
)


class CoroutineStatus(str, Enum):
    NEW = "new"
    PARTITIONED_PREFILL = "partitioned_prefill"
    YIELDED_AT_ENCODER_L19 = "yielded_at_encoder_l19"
    ACTIVE_DECODE = "active_decode"
    YIELDED_STRAGGLER = "yielded_straggler"
    COMPLETED = "completed"


@dataclass
class CEDSequenceCoroutine:
    seq_id: str
    prompt_tokens: List[int]
    max_new_tokens: int
    instance_id: int = 0
    status: CoroutineStatus = CoroutineStatus.NEW
    n_prefix: int = field(init=False)
    w_replay: int = field(init=False)
    prefilled_prefix_cursor: int = 0
    generated_tokens: List[int] = field(default_factory=list)
    swa_ring_valid: bool = False
    host_kv_bytes: int = 0

    def __post_init__(self) -> None:
        n = len(self.prompt_tokens)
        if n < SWA_WINDOW + PAGE_SIZE:
            self.n_prefix = 0 if n < SWA_WINDOW else ((n - SWA_WINDOW) // PAGE_SIZE) * PAGE_SIZE
        else:
            self.n_prefix = ((n - SWA_WINDOW) // PAGE_SIZE) * PAGE_SIZE
        self.w_replay = n - self.n_prefix
        assert self.n_prefix % PAGE_SIZE == 0
        assert self.n_prefix % 2 == 0  # Zero odd-token pending ratio-2 state

    @property
    def total_seq_len(self) -> int:
        return len(self.prompt_tokens) + len(self.generated_tokens)


class CEDHostKVStore:
    """Unified pinned Host DRAM store for yielded 890 B/tok global KV + straggler SWA rings."""

    def __init__(self, capacity_bytes: int) -> None:
        self.capacity_bytes = capacity_bytes
        self.used_bytes = 0
        self._allocations: Dict[str, int] = {}

    def can_fit(self, seq_id: str, num_bytes: int) -> bool:
        prev = self._allocations.get(seq_id, 0)
        return (self.used_bytes - prev + num_bytes) <= self.capacity_bytes

    def put_kv(self, seq_id: str, num_bytes: int) -> None:
        prev = self._allocations.get(seq_id, 0)
        if self.used_bytes - prev + num_bytes > self.capacity_bytes:
            raise MemoryError(
                f"CEDHostKVStore capacity exceeded: {self.used_bytes - prev + num_bytes} > {self.capacity_bytes}"
            )
        self.used_bytes = self.used_bytes - prev + num_bytes
        self._allocations[seq_id] = num_bytes

    def pop_kv(self, seq_id: str) -> int:
        freed = self._allocations.pop(seq_id, 0)
        self.used_bytes -= freed
        return freed


class BatchGenCEDPhaseScheduler:
    """Coroutine scheduler implementing PARTITION, COMBINE, YIELD, RESUME, and MIGRATE."""

    def __init__(
        self,
        *,
        host_kv_capacity_bytes: int = 128 * (1024**3),
        host_kv_high_watermark_ratio: float = 0.85,
        layer_groups: Sequence[AsymmetricLayerGroup] = DEFAULT_DSV41_SM120_GROUPS,
        partition_chunk_tokens: int = 4096,
        combine_prefill_token_budget: int = 16384,
        max_decode_batch: int = 512,
        straggler_low_watermark: int = 64,
    ) -> None:
        assert partition_chunk_tokens % PAGE_SIZE == 0
        self.host_kv = CEDHostKVStore(host_kv_capacity_bytes)
        self.host_kv_high_watermark_bytes = int(
            host_kv_capacity_bytes * host_kv_high_watermark_ratio
        )
        self.layer_groups = tuple(layer_groups)
        self.partition_chunk_tokens = partition_chunk_tokens
        self.combine_prefill_token_budget = combine_prefill_token_budget
        self.max_decode_batch = max_decode_batch
        self.straggler_low_watermark = straggler_low_watermark

        self.phase: str = "prefill_dp"
        self.h2d_weight_stream_bytes: int = 0
        self.d2h_weight_offload_bytes: int = 0  # Strictly 0 B invariant!
        self.migration_events: int = 0

        self.ready_prefill: Deque[CEDSequenceCoroutine] = deque()
        self.yielded_pool: Deque[CEDSequenceCoroutine] = deque()
        self.active_decode: List[CEDSequenceCoroutine] = []
        self.completed: List[CEDSequenceCoroutine] = []

    @property
    def active_gpu_weight_bytes(self) -> int:
        if self.phase == "prefill_dp":
            return sum(g.bytes_per_gpu for g in self.layer_groups if g.resident_in_prefill)
        return sum(g.bytes_per_gpu for g in self.layer_groups if g.resident_in_decode)

    def submit(self, coroutines: Sequence[CEDSequenceCoroutine]) -> None:
        for coro in coroutines:
            self.ready_prefill.append(coro)

    # ---- Primitive 1: PARTITION ----
    def partition_next_chunk(self, coro: CEDSequenceCoroutine) -> int:
        """Return next 256-token-aligned chunk length for Phase-1 L0..19 encoder prefill."""
        rem = coro.n_prefix - coro.prefilled_prefix_cursor
        if rem <= 0:
            return 0
        chunk = min(rem, self.partition_chunk_tokens)
        if chunk < rem:
            coro.status = CoroutineStatus.PARTITIONED_PREFILL
        return chunk

    # ---- Primitive 2: COMBINE ----
    def combine_prefill_batch(self) -> List[Tuple[CEDSequenceCoroutine, int]]:
        """Pack ready/partitioned coroutines up to combine_prefill_token_budget and Host KV watermark."""
        batch: List[Tuple[CEDSequenceCoroutine, int]] = []
        tokens = 0
        inflight_reserved = sum(
            c.n_prefix * GLOBAL_KV_BYTES_PER_TOK
            for c in self.ready_prefill
            if c.prefilled_prefix_cursor > 0
        )
        projected_host_kv = self.host_kv.used_bytes + inflight_reserved
        while self.ready_prefill and tokens < self.combine_prefill_token_budget:
            coro = self.ready_prefill[0]
            needed_kv = (
                0
                if coro.prefilled_prefix_cursor > 0
                else coro.n_prefix * GLOBAL_KV_BYTES_PER_TOK
            )
            if (
                needed_kv > 0
                and projected_host_kv + needed_kv > self.host_kv_high_watermark_bytes
                and (self.yielded_pool or inflight_reserved > 0 or batch)
            ):
                break
            if coro.n_prefix == 0:
                self.ready_prefill.popleft()
                self.op_yield_at_encoder_l19(coro)
                continue
            chunk = self.partition_next_chunk(coro)
            if tokens > 0 and tokens + chunk > self.combine_prefill_token_budget:
                break
            self.ready_prefill.popleft()
            batch.append((coro, chunk))
            tokens += chunk
            projected_host_kv += needed_kv
        return batch

    # ---- Primitive 3: YIELD ----
    def op_yield_at_encoder_l19(self, coro: CEDSequenceCoroutine) -> None:
        """Suspend coroutine after L19 prefix KV projection; DMA 890 B/tok to Host DRAM."""
        kv_bytes = coro.n_prefix * GLOBAL_KV_BYTES_PER_TOK
        self.host_kv.put_kv(coro.seq_id, kv_bytes)
        coro.host_kv_bytes = kv_bytes
        coro.swa_ring_valid = False
        coro.status = CoroutineStatus.YIELDED_AT_ENCODER_L19
        self.yielded_pool.append(coro)

    def op_yield_straggler(self, coro: CEDSequenceCoroutine) -> None:
        """Suspend long-tail decode straggler to Host DRAM (global KV + 128-tok SWA ring)."""
        swa_tokens = min(coro.total_seq_len, SWA_WINDOW)
        kv_bytes = (
            coro.total_seq_len * GLOBAL_KV_BYTES_PER_TOK
            + swa_tokens * SWA_DECODER_KV_BYTES_PER_TOK
        )
        self.host_kv.put_kv(coro.seq_id, kv_bytes)
        coro.host_kv_bytes = kv_bytes
        coro.status = CoroutineStatus.YIELDED_STRAGGLER
        self.yielded_pool.appendleft(coro)

    # ---- Phase Swap (Unidirectional Host -> GPU Weight Stream) ----
    def switch_phase(self, target_phase: str) -> None:
        assert target_phase in ("prefill_dp", "decode_ep")
        if self.phase == target_phase:
            return
        if target_phase == "decode_ep":
            stream_bytes = sum(
                g.bytes_per_gpu
                for g in self.layer_groups
                if g.resident_in_decode and not g.resident_in_prefill
            )
            self.h2d_weight_stream_bytes += stream_bytes
        else:
            self.d2h_weight_offload_bytes += 0
        self.phase = target_phase

    # ---- Primitive 4: RESUME ----
    def op_resume_for_decode(self, coro: CEDSequenceCoroutine, first_token: int = 1) -> None:
        """Prefetch Host KV -> GPU HBM and execute [N_prefix, N) SWA bounded replay if needed."""
        assert self.phase == "decode_ep"
        self.host_kv.pop_kv(coro.seq_id)
        coro.host_kv_bytes = 0
        if coro.status == CoroutineStatus.YIELDED_AT_ENCODER_L19:
            coro.swa_ring_valid = True
            coro.generated_tokens.append(first_token)
        elif coro.status == CoroutineStatus.YIELDED_STRAGGLER:
            coro.swa_ring_valid = True
        coro.status = (
            CoroutineStatus.COMPLETED
            if len(coro.generated_tokens) >= coro.max_new_tokens
            else CoroutineStatus.ACTIVE_DECODE
        )
        if coro.status is CoroutineStatus.COMPLETED:
            self.completed.append(coro)
        else:
            self.active_decode.append(coro)

    # ---- Primitive 5: MIGRATE ----
    def op_migrate_stragglers(
        self, peer_scheduler: Optional["BatchGenCEDPhaseScheduler"] = None
    ) -> int:
        """Compact stragglers to a peer decode instance or yield back to Host DRAM."""
        if not self.active_decode:
            return 0
        moved = len(self.active_decode)
        for coro in list(self.active_decode):
            if (
                peer_scheduler is not None
                and peer_scheduler.phase == "decode_ep"
                and len(peer_scheduler.active_decode) < peer_scheduler.max_decode_batch
            ):
                coro.instance_id = id(peer_scheduler)
                peer_scheduler.active_decode.append(coro)
            else:
                self.op_yield_straggler(coro)
            self.migration_events += 1
        self.active_decode.clear()
        return moved

    def run_all(self, tokens_per_decode_step: int = 4) -> List[CEDSequenceCoroutine]:
        """Execute end-to-end multi-wave BatchGen CED coroutine schedule."""
        while self.ready_prefill or self.yielded_pool or self.active_decode:
            if self.ready_prefill and not self.active_decode:
                self.switch_phase("prefill_dp")
                while self.ready_prefill:
                    batch = self.combine_prefill_batch()
                    if not batch:
                        break
                    for coro, chunk in batch:
                        coro.prefilled_prefix_cursor += chunk
                        if coro.prefilled_prefix_cursor >= coro.n_prefix:
                            self.op_yield_at_encoder_l19(coro)
                        else:
                            self.ready_prefill.appendleft(coro)

            self.switch_phase("decode_ep")
            while (
                self.yielded_pool
                and len(self.active_decode) < self.max_decode_batch
            ):
                coro = self.yielded_pool.popleft()
                self.op_resume_for_decode(coro, first_token=101)

            while self.active_decode:
                while (
                    self.yielded_pool
                    and len(self.active_decode) < self.max_decode_batch
                ):
                    self.op_resume_for_decode(self.yielded_pool.popleft(), first_token=101)

                if (
                    not self.yielded_pool
                    and self.ready_prefill
                    and len(self.active_decode) < self.straggler_low_watermark
                ):
                    self.op_migrate_stragglers(peer_scheduler=None)
                    break

                still_active: List[CEDSequenceCoroutine] = []
                for coro in self.active_decode:
                    step = min(
                        tokens_per_decode_step,
                        coro.max_new_tokens - len(coro.generated_tokens),
                    )
                    coro.generated_tokens.extend([202] * step)
                    if len(coro.generated_tokens) >= coro.max_new_tokens:
                        coro.status = CoroutineStatus.COMPLETED
                        self.completed.append(coro)
                    else:
                        still_active.append(coro)
                self.active_decode = still_active

        return self.completed
