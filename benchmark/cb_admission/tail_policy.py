"""Benchmark-only scheduler hook. Keep KV resident during a bounded arrival wave."""

import json
import os
import time
from pathlib import Path


def record(scheduler, event, reqs):
    from sglang.srt.runtime_context import get_parallel

    if get_parallel().tp_rank == 0:
        item = {
            "event": event,
            "t": time.perf_counter(),
            "rows": {r.rid: len(r.output_ids) for r in reqs},
        }
        with Path(os.environ["TAIL_EVENTS"]).open("a") as f:
            print(json.dumps(item), file=f)


def schedule(scheduler, batch):
    from sglang.srt.managers.scheduler_components.request_list import (
        KeyedReqList,
        ListKind,
        move,
    )

    if os.environ.get("TAIL_ARM") != "delay" or getattr(
        scheduler, "_tail_released", False
    ):
        return batch
    if not hasattr(scheduler, "_tail_parked"):
        scheduler._tail_parked = KeyedReqList(ListKind.TAIL_PARKED)
        scheduler._tail_seen = set()
    parked = scheduler._tail_parked
    # Warm-up has no T- IDs. No maximum output length is consulted here.
    active = [r for r in batch.reqs if r.rid.startswith("T-")]
    scheduler._tail_seen.update(r.rid for r in active)
    newly = [r for r in active if len(r.output_ids) >= 1536]
    if newly:
        if any(
            len(r.output_ids) != 1536
            or r.inflight_steps
            or r.kv.kv_committed_len != r.seqlen - 1
            for r in newly
        ):
            raise RuntimeError("Unexpected tail split point")
        record(scheduler, "park", newly)
        batch.filter_batch(reqs_to_exclude=newly)
        move(newly, parked)
        batch.batch_is_full = False
    if parked and batch.is_empty() and len(scheduler._tail_seen) == 96:
        rows = list(parked)
        if len(rows) != 32 or any(
            len(r.output_ids) != 1536
            or not r.kv.holds_kv
            or r.kv.kv_committed_len != r.seqlen - 1
            for r in rows
        ):
            raise RuntimeError("Parked state changed")
        batch = scheduler._build_ready_decode_batch(rows)
        batch.multimodal_inputs = [None] * len(rows)
        move(rows, scheduler.running_reqs)
        scheduler._tail_released = True
        record(scheduler, "resume", rows)
    return batch
