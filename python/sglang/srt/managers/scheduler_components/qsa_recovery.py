"""Restore a conventional colocated QSA decode row without a model prefill."""

import logging

import torch
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.scheduler_components.request_list import move
from sglang.srt.mem_cache.allocation import alloc_for_extend, ensure_mamba_capacity
from sglang.srt.mem_cache.common import discard_kv_cache_backup, release_kv_cache
from sglang.srt.model_executor.forward_mode import ForwardMode

logger = logging.getLogger(__name__)


def supports_qsa_recovery(scheduler):
    from sglang.srt.mem_cache.allocator.page_interleave import (
        PageInterleavePoolAllocator,
    )
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

    allocator = scheduler.token_to_kv_pool_allocator
    if (
        isinstance(allocator, PageInterleavePoolAllocator)
        or not isinstance(allocator, PagedTokenToKVPoolAllocator)
        or not isinstance(allocator.get_kvcache(), QSATokenToKVPool)
    ):
        return False
    from sglang.srt.runtime_context import get_parallel

    # The snapshot must include every committed position, with no step in flight.
    full_pool = allocator.get_kvcache().full_kv_pool
    parallel = get_parallel()
    return (
        type(full_pool) is MHATokenToKVPool
        and full_pool.kv_cache_layout == "nhd"
        and scheduler.disaggregation_mode == DisaggregationMode.NULL
        and not scheduler.enable_overlap
        and scheduler.spec_algorithm.is_none()
        and scheduler.chunked_req is None
        and not scheduler.enable_hisparse
        and (allocator.state is None or allocator.state.backs_up_state)
        and not scheduler.enable_lora
        and not scheduler.tree_cache.supports_swa()
        and scheduler.dllm_config is None
        and scheduler.uocr_runtime is None
        and not scheduler.ngram_embedding_manager.enabled
        and scheduler.ngram_embedding_manager.engram_hasher is None
        and parallel.pp_size == 1
        and parallel.attn_cp_size == 1
        and parallel.dcp_size == 1
        and not parallel.attn_dp_enabled
        and scheduler.kv_shard_widening == 1
    )


def snapshot_qsa(batch, req):
    # A fresh sampling batch cannot reconstruct arbitrary penalizer state.
    params = req.sampling_params
    if (
        not req.output_ids
        or req.inflight_steps
        or req.kv.kv_committed_len != req.seqlen - 1
        or not req.kv.holds_mamba
        or req.session is not None
        or req.multimodal_inputs is not None
        or req.input_embeds is not None
        or req.positional_embed_overrides is not None
        or req.grammar is not None
        or req.beam_group is not None
        or req.return_logprob
        or params.top_k != 1
        or params.frequency_penalty
        or params.presence_penalty
        or params.repetition_penalty != 1
        or params.min_new_tokens
    ):
        return
    req.offload_kv_cache(batch.req_to_token_pool, batch.token_to_kv_pool_allocator)


def invalidate_backups(scheduler):
    if scheduler.qsa_restore_pending:
        for req in scheduler.waiting_queue:
            if req.kv.retraction_backup is not None:
                discard_kv_cache_backup(req, scheduler.tree_cache)
        scheduler.qsa_restore_pending = False


def restore_candidate(scheduler, running):
    """Return a backed row, or wait while existing decodes free more capacity."""
    req = next(
        (r for r in scheduler.waiting_queue if r.kv.retraction_backup is not None),
        None,
    )
    if req is None:
        scheduler.qsa_restore_pending = False
        return None
    bs = running.batch_size()
    if (
        bs >= scheduler.max_running_requests
        or scheduler.get_num_allocatable_reqs(bs, running_batch=running) <= 0
    ):
        return None
    req.refresh_fill_ids()
    allocator = scheduler.token_to_kv_pool_allocator
    tree = scheduler.tree_cache
    adder = scheduler.get_prefill_adder_class()(
        scheduler.page_size,
        tree,
        allocator,
        running,
        scheduler.new_token_ratio_tracker.current,
        scheduler.max_prefill_tokens,
        None,
    )
    length = req.seqlen - 1
    # Restoring does not share a radix prefix. Charge all pages plus at least
    # one new page per running row, even if early EOS was predicted.
    page = scheduler.page_size
    reserve = adder._swa_new_tokens(req) if adder.cb_decode_horizon_tokens else 1
    needed = adder.ceil_paged_tokens(length + reserve)
    if (
        needed > adder.rem_total_tokens
        or needed + bs * page > adder.cur_rem_tokens
        or not ensure_mamba_capacity(
            scheduler.req_to_token_pool, allocator.state, [req], tree
        )
    ):
        return None
    return req


def restore_row(batch):
    """Use the ordinary allocator to rebuild the table, without running extend."""
    (req,) = batch.reqs
    tree = batch.tree_cache
    length = req.seqlen - 1
    req.last_node = tree.root_node_handle(req.extra_key)
    req.best_match_node = req.last_host_node = req.last_node
    req.host_hit_length = 0
    req.prefix_len = 0
    req.extend_end = length
    batch.forward_mode = ForwardMode.EXTEND
    batch.prefix_lens = [0]
    batch.extend_lens = [length]
    batch.extend_num_tokens = length
    batch.seq_lens_cpu = torch.tensor([length], dtype=torch.int64)
    batch.seq_lens = batch.seq_lens_cpu.to(batch.device)
    alloc_for_extend(batch)
    req.kv.set_row_len(length)
    try:
        req.load_kv_cache(batch.req_to_token_pool, batch.token_to_kv_pool_allocator)
    except Exception:
        release_kv_cache(req, tree, checkpoint=False)
        raise
    req.kv.mamba_needs_clear = False
    req.is_retracted = False
    req.already_computed = length
    batch.multimodal_inputs = [req.multimodal_inputs]
    batch.forward_mode = ForwardMode.DECODE
    batch.prefix_lens = batch.extend_lens = None
    batch.extend_num_tokens = 0
    logger.info("QSA restored %d committed tokens directly to decode", length)


def try_resume(scheduler, running):
    # Keep backed requests in the ordinary waiting list for cancellation.
    # While short on memory, let active rows drain before admitting more work.
    req = restore_candidate(scheduler, running)
    if req is None:
        if scheduler.qsa_restore_pending and running.is_empty():
            # No other row can finish. Ordinary admission may still reclaim
            # a slot, reuse a prefix, or reject an oversized request.
            logger.warning(
                "QSA restore cannot fit an idle pool, reverting to re-prefill"
            )
            invalidate_backups(scheduler)
        return running, False

    ready = scheduler._build_ready_decode_batch([req], restore_qsa=True)
    move([req], scheduler.running_reqs)
    if running.is_empty():
        running = ready
    else:
        running.merge_batch(ready)
    scheduler.qsa_restore_pending = any(
        r.kv.retraction_backup is not None for r in scheduler.waiting_queue
    )
    return running, True
