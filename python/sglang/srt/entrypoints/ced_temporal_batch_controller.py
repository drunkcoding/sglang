"""Path B Offline Temporal Batch Controller for DeepSeek-V4.1-Flash on SGLang v0.5.22.

Orchestrates the 3-phase BatchGen x DeepSeek-V4.1-Flash CED cycle:
  Phase 1: Encoder-Only Prefill (L0..19) on page-aligned prefix [0, N_prefix)
           + async Host KV accumulation (890 B/tok V41_FP4 + FP4 Indexer in HiCache).
  Phase 2: Zero-D2H Atomic Phase Switch via granular CUDA VMM tag 'decoder_weights'
           + 'cuda_graph' (remap L20..39, norm, lm_head, DSpark draft, CUDA graphs).
  Phase 3: Double-buffered Host -> GPU KV prefetch + [N_prefix, N) SWA Bounded Replay
           through L0..39 to reconstruct local SWA KV, sample token #1, and seed DSpark,
           followed by continuous decoding down to straggler watermark B_low.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple, Union

from sglang.srt.constants import (
    CED_DECODER_PHASE_MEMORY_TYPES,
    GPU_MEMORY_TYPE_CUDA_GRAPH,
    GPU_MEMORY_TYPE_DECODER_WEIGHTS,
)

DSV41_PAGE_SIZE = 256
DSV41_SWA_WINDOW = 128
# 2.5 effective low-ratio sources/token * (288 B V41_FP4 KV + 68 B FP4 Indexer) = 890 B/tok
DSV41_GLOBAL_KV_BYTES_PER_TOKEN = 890


class CEDPhase(str, Enum):
    PHASE1_ENCODER_PREFILL = "phase1_encoder_prefill"
    PHASE2_WEIGHT_TRANSITION = "phase2_weight_transition"
    PHASE3_BOUNDED_REPLAY_DECODE = "phase3_bounded_replay_decode"


@dataclass(frozen=True)
class CEDPrefixSplit:
    """Page-aligned prefix/tail split for DeepSeek-V4.1-Flash Phase-1 -> Phase-3 handoff.

    Invariants:
      1. ``n_prefix % 256 == 0``: aligns with HiCache page_aligned_only=True full pages.
      2. ``n_prefix % 2 == 0``: zero pending even-token state left in ratio-2 CompressStatePool.
      3. ``w_replay == total_len - n_prefix``:
         - For prompts ``total_len >= 128``, ``w_replay in [128, 383]`` so Phase-3
           replay reconstructs the full 128-token local SWA window across L0..39.
         - For short prompts ``total_len < 128``, ``n_prefix == 0`` and ``w_replay == total_len``
           (bypasses Phase-1 Host KV offload directly to Phase-3 extend).
    """

    total_len: int
    n_prefix: int
    w_replay: int

    @property
    def num_full_pages(self) -> int:
        return self.n_prefix // DSV41_PAGE_SIZE

    @property
    def host_kv_bytes(self) -> int:
        return self.n_prefix * DSV41_GLOBAL_KV_BYTES_PER_TOKEN


def compute_ced_prefix_split(
    prompt_len: int,
    *,
    swa_window: int = DSV41_SWA_WINDOW,
    page_size: int = DSV41_PAGE_SIZE,
) -> CEDPrefixSplit:
    if prompt_len <= 0:
        raise ValueError(f"prompt_len must be positive, got {prompt_len}")
    assert page_size % 2 == 0, "page_size must be even for ratio-2 pair completion"
    if prompt_len < swa_window + page_size:
        # Either < swa_window (n_prefix=0) or < 384 (n_prefix=0, replay entire prompt < 384)
        n_prefix = 0 if prompt_len < swa_window else ((prompt_len - swa_window) // page_size) * page_size
    else:
        n_prefix = ((prompt_len - swa_window) // page_size) * page_size
    w_replay = prompt_len - n_prefix
    return CEDPrefixSplit(total_len=prompt_len, n_prefix=n_prefix, w_replay=w_replay)


@dataclass
class OfflinePromptRequest:
    req_id: str
    token_ids: List[int]
    max_new_tokens: int
    split: CEDPrefixSplit = field(init=False)
    generated_ids: List[int] = field(default_factory=list)
    host_kv_accumulated: bool = False
    replayed_tail: bool = False
    finished: bool = False

    def __post_init__(self) -> None:
        self.split = compute_ced_prefix_split(len(self.token_ids))

    @property
    def prefix_token_ids(self) -> List[int]:
        return self.token_ids[: self.split.n_prefix]

    @property
    def tail_token_ids(self) -> List[int]:
        return self.token_ids[self.split.n_prefix :]

    @property
    def remaining_decode_steps(self) -> int:
        return max(0, self.max_new_tokens - len(self.generated_ids))


@dataclass
class CEDControllerConfig:
    host_kv_high_watermark_bytes: int = 128 * (1024**3)  # 128 GiB pinned Host KV pool
    expected_mean_output_tokens: int = 512
    weight_swap_latency_s: float = 0.42  # ~19.5 GB / ~52 GB/s PCIe5 + VMM remap
    per_token_decode_step_s: float = 0.080 / 512.0  # 80 ms TPOT @ B=512 -> 0.156 ms/tok
    min_amortization_factor: float = 20.0  # swap overhead <= 5% of decode wave compute
    max_decode_batch_size: int = 512
    straggler_low_watermark: int = 64  # B_low: compact & cycle back to Phase 1
    prefetch_double_buffer_depth: int = 2

    @property
    def min_accumulated_sequences_for_swap(self) -> int:
        """Amortization threshold: N_seq * L_out * dt_tok >= factor * T_swap."""
        denom = max(1e-9, self.expected_mean_output_tokens * self.per_token_decode_step_s)
        return max(1, math.ceil((self.min_amortization_factor * self.weight_swap_latency_s) / denom))


@dataclass
class WaveMetrics:
    wave_id: int
    prefilled_requests: int = 0
    prefilled_prefix_tokens: int = 0
    accumulated_host_kv_bytes: int = 0
    replayed_tail_tokens: int = 0
    decoded_tokens: int = 0
    completed_requests: int = 0
    compacted_stragglers: int = 0


class EngineRuntimeAdapter:
    """Protocol adapter decoupling CEDTemporalBatchController from live RPC / mock tests."""

    def release_decoder_occupation(self, tags: Sequence[str]) -> None:
        raise NotImplementedError

    def resume_decoder_occupation(self, tags: Sequence[str]) -> None:
        raise NotImplementedError

    def run_encoder_only_prefill_batch(
        self, requests: Sequence[OfflinePromptRequest]
    ) -> None:
        raise NotImplementedError

    def prefetch_host_kv_async(
        self, requests: Sequence[OfflinePromptRequest], buffer_slot: int
    ) -> None:
        raise NotImplementedError

    def run_tail_bounded_replay_and_first_token(
        self, requests: Sequence[OfflinePromptRequest]
    ) -> List[int]:
        raise NotImplementedError

    def run_continuous_decode_step(
        self, active_requests: Sequence[OfflinePromptRequest]
    ) -> Dict[str, Tuple[List[int], bool]]:
        """Returns mapping req_id -> (newly_accepted_tokens, hit_eos)."""
        raise NotImplementedError

    def offload_straggler_kv_to_host(
        self, stragglers: Sequence[OfflinePromptRequest]
    ) -> int:
        """Offload newly generated decode KV pages of stragglers back to Host KV before Phase 1."""
        raise NotImplementedError


class CEDTemporalBatchController:
    """Offline Batch Controller toggling Encoder-Only Prefill and Full-Stack Decode."""

    def __init__(
        self,
        runtime: EngineRuntimeAdapter,
        config: Optional[CEDControllerConfig] = None,
        *,
        prefill_chunk_requests: int = 64,
    ) -> None:
        self.runtime = runtime
        self.config = config or CEDControllerConfig()
        self.prefill_chunk_requests = prefill_chunk_requests
        self.phase: CEDPhase = CEDPhase.PHASE3_BOUNDED_REPLAY_DECODE
        self.decoder_resident: bool = True

        self.input_queue: Deque[OfflinePromptRequest] = deque()
        self.host_kv_pool: Deque[OfflinePromptRequest] = deque()
        self.completed: List[OfflinePromptRequest] = []
        self.host_kv_used_bytes: int = 0
        self.wave_history: List[WaveMetrics] = []

    def submit_all(self, requests: Sequence[OfflinePromptRequest]) -> None:
        for req in requests:
            self.input_queue.append(req)

    def _enter_phase1_encoder_mode(self) -> None:
        if self.decoder_resident:
            self.phase = CEDPhase.PHASE2_WEIGHT_TRANSITION
            self.runtime.release_decoder_occupation(CED_DECODER_PHASE_MEMORY_TYPES)
            self.decoder_resident = False
        self.phase = CEDPhase.PHASE1_ENCODER_PREFILL

    def _enter_phase3_decoder_mode(self) -> None:
        if not self.decoder_resident:
            self.phase = CEDPhase.PHASE2_WEIGHT_TRANSITION
            self.runtime.resume_decoder_occupation(CED_DECODER_PHASE_MEMORY_TYPES)
            self.decoder_resident = True
        self.phase = CEDPhase.PHASE3_BOUNDED_REPLAY_DECODE

    def _should_switch_to_decode(self) -> bool:
        if not self.input_queue:
            return True
        if self.host_kv_used_bytes >= self.config.host_kv_high_watermark_bytes:
            return True
        next_req = self.input_queue[0]
        if (
            self.host_kv_used_bytes + next_req.split.host_kv_bytes
            > self.config.host_kv_high_watermark_bytes
            and len(self.host_kv_pool) > 0
        ):
            return True
        if len(self.host_kv_pool) >= self.config.min_accumulated_sequences_for_swap:
            # Keep ingesting up to high-water mark unless we already have >= 2x max_decode_batch_size
            if len(self.host_kv_pool) >= 2 * self.config.max_decode_batch_size:
                return True
        return False

    def run_until_complete(self) -> List[OfflinePromptRequest]:
        wave_id = 0
        CarryStragglers: List[OfflinePromptRequest] = []
        carried_straggler_host_bytes: int = 0

        while self.input_queue or self.host_kv_pool or CarryStragglers:
            wave_id += 1
            metrics = WaveMetrics(wave_id=wave_id)

            # ---- PHASE 1: Encoder-Only Prefill & Host KV Accumulation ----
            if self.input_queue:
                self._enter_phase1_encoder_mode()
                while self.input_queue and not self._should_switch_to_decode():
                    chunk: List[OfflinePromptRequest] = []
                    while (
                        self.input_queue
                        and len(chunk) < self.prefill_chunk_requests
                    ):
                        cand = self.input_queue[0]
                        if (
                            self.host_kv_used_bytes + cand.split.host_kv_bytes
                            > self.config.host_kv_high_watermark_bytes
                            and (self.host_kv_pool or chunk)
                        ):
                            break
                        self.input_queue.popleft()
                        chunk.append(cand)

                    if not chunk:
                        break

                    long_prompts = [r for r in chunk if r.split.n_prefix > 0]
                    if long_prompts:
                        self.runtime.run_encoder_only_prefill_batch(long_prompts)
                    for req in chunk:
                        req.host_kv_accumulated = True
                        self.host_kv_used_bytes += req.split.host_kv_bytes
                        self.host_kv_pool.append(req)
                        metrics.prefilled_requests += 1
                        metrics.prefilled_prefix_tokens += req.split.n_prefix
                        metrics.accumulated_host_kv_bytes += req.split.host_kv_bytes

            # ---- PHASE 2: Zero-D2H Atomic Decoder Weight Remap + H2D Stream ----
            self._enter_phase3_decoder_mode()

            # ---- PHASE 3: Double-Buffered H2D Prefetch + Bounded Replay + Decode ----
            active_batch: List[OfflinePromptRequest] = list(CarryStragglers)
            if carried_straggler_host_bytes > 0:
                self.host_kv_used_bytes = max(
                    0, self.host_kv_used_bytes - carried_straggler_host_bytes
                )
                carried_straggler_host_bytes = 0
            CarryStragglers.clear()

            # Prime double-buffer slot 0
            prefetch_slot = 0
            prefetched_ready: Deque[OfflinePromptRequest] = deque()

            def _stage_prefetch(max_count: int) -> None:
                nonlocal prefetch_slot
                staged: List[OfflinePromptRequest] = []
                while self.host_kv_pool and len(staged) < max_count:
                    req = self.host_kv_pool.popleft()
                    self.host_kv_used_bytes = max(
                        0, self.host_kv_used_bytes - req.split.host_kv_bytes
                    )
                    staged.append(req)
                if staged:
                    self.runtime.prefetch_host_kv_async(
                        staged,
                        buffer_slot=prefetch_slot % self.config.prefetch_double_buffer_depth,
                    )
                    prefetch_slot += 1
                    prefetched_ready.extend(staged)

            _stage_prefetch(self.config.max_decode_batch_size - len(active_batch))

            while active_batch or prefetched_ready or self.host_kv_pool:
                # Admit prefetched sequences up to max_decode_batch_size
                to_admit: List[OfflinePromptRequest] = []
                while (
                    prefetched_ready
                    and len(active_batch) + len(to_admit)
                    < self.config.max_decode_batch_size
                ):
                    to_admit.append(prefetched_ready.popleft())

                # Overlap next H2D KV prefetch into alternate double-buffer slot
                if self.host_kv_pool and len(prefetched_ready) < self.config.max_decode_batch_size // 2:
                    _stage_prefetch(self.config.max_decode_batch_size // 2)

                # Run SWA Bounded Replay [N_prefix, N) through L0..39 for newly admitted sequences
                need_replay = [r for r in to_admit if not r.replayed_tail]
                if need_replay:
                    first_tokens = self.runtime.run_tail_bounded_replay_and_first_token(
                        need_replay
                    )
                    for req, tok in zip(need_replay, first_tokens):
                        req.replayed_tail = True
                        req.generated_ids.append(tok)
                        metrics.replayed_tail_tokens += req.split.w_replay
                        metrics.decoded_tokens += 1
                        if len(req.generated_ids) >= req.max_new_tokens:
                            req.finished = True
                            self.completed.append(req)
                            metrics.completed_requests += 1

                for req in to_admit:
                    if not req.finished:
                        active_batch.append(req)

                if not active_batch:
                    continue

                # Straggler drain watermark B_low: if Host KV pool is empty, MORE
                # prompts await Phase-1 ingestion, and active decode batch fell below
                # B_low, offload stragglers' newly generated full pages and cycle back!
                if (
                    not self.host_kv_pool
                    and not prefetched_ready
                    and len(self.input_queue) > 0
                    and len(active_batch) < self.config.straggler_low_watermark
                ):
                    offloaded_bytes = self.runtime.offload_straggler_kv_to_host(
                        active_batch
                    )
                    self.host_kv_used_bytes += offloaded_bytes
                    carried_straggler_host_bytes += offloaded_bytes
                    metrics.compacted_stragglers = len(active_batch)
                    CarryStragglers.extend(active_batch)
                    active_batch.clear()
                    break

                # Continuous DSpark / CUDA-graph decode step
                step_out = self.runtime.run_continuous_decode_step(active_batch)
                next_active: List[OfflinePromptRequest] = []
                for req in active_batch:
                    new_toks, hit_eos = step_out[req.req_id]
                    allow = min(len(new_toks), req.remaining_decode_steps)
                    req.generated_ids.extend(new_toks[:allow])
                    metrics.decoded_tokens += allow
                    if hit_eos or len(req.generated_ids) >= req.max_new_tokens:
                        req.finished = True
                        self.completed.append(req)
                        metrics.completed_requests += 1
                    else:
                        next_active.append(req)
                active_batch = next_active

            self.wave_history.append(metrics)

        return self.completed


class ConcreteSGLangEngineAdapter(EngineRuntimeAdapter):
    """Live SGLang v0.5.22 Engine adapter wiring CEDTemporalBatchController to Engine RPCs.

    Connects the 3-phase CED temporal schedule to a live ``sglang.Engine`` (including
    ``DP8+EP8`` single-microbatch deployments on ``host198``):
      - Phase 1: ``engine.release_memory_occupation(tags=['decoder_weights', 'cuda_graph'])``
        followed by ``engine.generate(input_ids=..., max_new_tokens=0, encoder_only_prefill=True)``
        over page-aligned ``[0, N_prefix)`` prefixes so ``RadixCache`` + ``HiCache`` write
        full 256-token ``V41_FP4`` (890 B/tok) global KV pages to pinned host DRAM.
      - Phase 2: ``engine.resume_memory_occupation(tags=['decoder_weights', 'cuda_graph'])``
        restoring L20..39, final norm, ``lm_head``, DSpark draft weights, and CUDA graphs
        from ``CEDPinnedWeightMirror`` (zero D2H weight offload).
      - Phase 3: ``engine.generate(input_ids=..., max_new_tokens=1, encoder_only_prefill=False)``
        hits the ``[0, N_prefix)`` prefix in ``RadixCache`` / ``HiCache`` and runs SWA Bounded
        Replay over ``[N_prefix, N)`` through L0..39 to sample token #1, followed by
        quantum-chunked continuous decode steps with DSpark and CUDA graphs.
    """

    def __init__(
        self,
        engine: object,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop_token_ids: Optional[List[int]] = None,
        decode_step_quantum: int = 64,
    ) -> None:
        if decode_step_quantum <= 0:
            raise ValueError(
                f"decode_step_quantum must be >= 1, got {decode_step_quantum}"
            )
        self.engine = engine
        self.temperature = temperature
        self.top_p = top_p
        self.stop_token_ids = list(stop_token_ids) if stop_token_ids else None
        self.decode_step_quantum = decode_step_quantum
        self.prefetch_events: List[Tuple[int, List[str]]] = []
        self._offloaded_host_bytes_by_req: Dict[str, int] = {}

    def _build_sampling_params(self, max_new_tokens: int) -> Dict[str, object]:
        params: Dict[str, object] = {
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(self.temperature),
            "top_p": float(self.top_p),
        }
        if self.stop_token_ids:
            params["stop_token_ids"] = list(self.stop_token_ids)
        return params

    @staticmethod
    def _extract_output_ids(item: Dict[str, object]) -> List[int]:
        raw = item.get("output_ids")
        if isinstance(raw, list):
            return [int(x) for x in raw]
        meta = item.get("meta_info")
        if isinstance(meta, dict) and isinstance(meta.get("output_ids"), list):
            return [int(x) for x in meta["output_ids"]]
        raise RuntimeError(
            f"Engine.generate output dictionary did not include output_ids: keys={list(item.keys())}"
        )

    @staticmethod
    def _did_hit_eos(item: Dict[str, object], stop_token_ids: Optional[List[int]], out_ids: List[int]) -> bool:
        meta = item.get("meta_info")
        if isinstance(meta, dict):
            finish = meta.get("finish_reason")
            if isinstance(finish, dict):
                ftype = finish.get("type")
                if ftype in ("stop", "eos", "matched"):
                    return True
                if ftype == "length":
                    return False
            elif isinstance(finish, str) and finish in ("stop", "eos", "matched"):
                return True
        if stop_token_ids and out_ids and out_ids[-1] in stop_token_ids:
            return True
        return False

    def release_decoder_occupation(self, tags: Sequence[str]) -> None:
        self.engine.release_memory_occupation(tags=list(tags))

    def resume_decoder_occupation(self, tags: Sequence[str]) -> None:
        self.engine.resume_memory_occupation(tags=list(tags))

    def run_encoder_only_prefill_batch(
        self, requests: Sequence[OfflinePromptRequest]
    ) -> None:
        if not requests:
            return
        prefix_batches = [req.prefix_token_ids for req in requests]
        self.engine.generate(
            input_ids=prefix_batches,
            sampling_params=self._build_sampling_params(max_new_tokens=0),
            encoder_only_prefill=True,
        )
        for req in requests:
            self._offloaded_host_bytes_by_req[req.req_id] = req.split.host_kv_bytes

    def prefetch_host_kv_async(
        self, requests: Sequence[OfflinePromptRequest], buffer_slot: int
    ) -> None:
        if not requests:
            return
        self.prefetch_events.append((int(buffer_slot), [r.req_id for r in requests]))
        prefetch_hook = getattr(self.engine, "prefetch_hicache_prefix", None)
        if callable(prefetch_hook):
            prefetch_hook(
                [r.prefix_token_ids for r in requests if r.split.n_prefix > 0],
                buffer_slot=int(buffer_slot),
            )

    def run_tail_bounded_replay_and_first_token(
        self, requests: Sequence[OfflinePromptRequest]
    ) -> List[int]:
        if not requests:
            return []
        outputs = self.engine.generate(
            input_ids=[req.token_ids for req in requests],
            sampling_params=self._build_sampling_params(max_new_tokens=1),
            encoder_only_prefill=False,
        )
        if isinstance(outputs, dict):
            outputs = [outputs]
        first_tokens: List[int] = []
        for req, item in zip(requests, outputs):
            out_ids = self._extract_output_ids(item)
            if not out_ids:
                raise RuntimeError(
                    f"Tail bounded replay produced 0 output tokens for {req.req_id}"
                )
            first_tokens.append(out_ids[0])
        return first_tokens

    def run_continuous_decode_step(
        self, active_requests: Sequence[OfflinePromptRequest]
    ) -> Dict[str, Tuple[List[int], bool]]:
        if not active_requests:
            return {}
        full_sequences = [
            req.token_ids + req.generated_ids for req in active_requests
        ]
        per_req_params = [
            self._build_sampling_params(
                max_new_tokens=max(
                    1, min(self.decode_step_quantum, req.remaining_decode_steps)
                )
            )
            for req in active_requests
        ]
        outputs = self.engine.generate(
            input_ids=full_sequences,
            sampling_params=per_req_params,
            encoder_only_prefill=False,
        )
        if isinstance(outputs, dict):
            outputs = [outputs]
        results: Dict[str, Tuple[List[int], bool]] = {}
        for req, item in zip(active_requests, outputs):
            out_ids = self._extract_output_ids(item)
            hit_eos = self._did_hit_eos(item, self.stop_token_ids, out_ids)
            results[req.req_id] = (out_ids, hit_eos)
        return results

    def offload_straggler_kv_to_host(
        self, stragglers: Sequence[OfflinePromptRequest]
    ) -> int:
        if not stragglers:
            return 0
        flush_hook = getattr(self.engine, "flush_hicache_writeback", None)
        if callable(flush_hook):
            flush_hook([r.req_id for r in stragglers])
        newly_offloaded = 0
        for req in stragglers:
            total_seq_tokens = len(req.token_ids) + len(req.generated_ids)
            aligned_tokens = (total_seq_tokens // DSV41_PAGE_SIZE) * DSV41_PAGE_SIZE
            total_host_bytes = aligned_tokens * DSV41_GLOBAL_KV_BYTES_PER_TOKEN
            prev_bytes = self._offloaded_host_bytes_by_req.get(
                req.req_id, req.split.host_kv_bytes
            )
            delta = max(0, total_host_bytes - prev_bytes)
            self._offloaded_host_bytes_by_req[req.req_id] = total_host_bytes
            newly_offloaded += delta
        return newly_offloaded


def run_offline_ced_batch(
    engine: object,
    prompts_token_ids: Sequence[Sequence[int]],
    *,
    max_new_tokens: Union[int, Sequence[int]] = 512,
    request_ids: Optional[Sequence[str]] = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    stop_token_ids: Optional[List[int]] = None,
    controller_config: Optional[CEDControllerConfig] = None,
    prefill_chunk_requests: int = 64,
    decode_step_quantum: int = 64,
) -> Tuple[List[OfflinePromptRequest], List[WaveMetrics]]:
    """Run an offline batch workload end-to-end through CEDTemporalBatchController."""
    if isinstance(max_new_tokens, int):
        max_tokens_list = [max_new_tokens] * len(prompts_token_ids)
    else:
        if len(max_new_tokens) != len(prompts_token_ids):
            raise ValueError(
                "max_new_tokens sequence length must match prompts_token_ids length"
            )
        max_tokens_list = [int(x) for x in max_new_tokens]

    if request_ids is not None and len(request_ids) != len(prompts_token_ids):
        raise ValueError("request_ids length must match prompts_token_ids length")

    requests = [
        OfflinePromptRequest(
            req_id=(request_ids[idx] if request_ids is not None else f"ced_req_{idx:05d}"),
            token_ids=[int(t) for t in toks],
            max_new_tokens=max_toks,
        )
        for idx, (toks, max_toks) in enumerate(
            zip(prompts_token_ids, max_tokens_list)
        )
    ]
    adapter = ConcreteSGLangEngineAdapter(
        engine,
        temperature=temperature,
        top_p=top_p,
        stop_token_ids=stop_token_ids,
        decode_step_quantum=decode_step_quantum,
    )
    controller = CEDTemporalBatchController(
        runtime=adapter,
        config=controller_config,
        prefill_chunk_requests=prefill_chunk_requests,
    )
    controller.submit_all(requests)
    completed = controller.run_until_complete()
    return completed, controller.wave_history
