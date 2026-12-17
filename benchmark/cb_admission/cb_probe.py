"""Isolated eager prefill forward timing and read-only NVIDIA GPM sampling."""

import functools
import json
import math
import os
from pathlib import Path

import pynvml as nv
import torch


class Meter:
    def __init__(self, rank):
        nv.nvmlInit()
        self.device = nv.nvmlDeviceGetHandleByIndex(rank)
        self.keys = ("SM_UTIL", "ANY_TENSOR_UTIL", "DRAM_BW_UTIL")
        q = self.query = nv.c_nvmlGpmMetricsGet_t()
        q.version = nv.NVML_GPM_METRICS_GET_VERSION
        q.numMetrics = len(self.keys)
        for i, k in enumerate(self.keys):
            q.metrics[i].metricId = getattr(nv, "NVML_GPM_METRIC_" + k)
        q.sample1 = nv.nvmlGpmSampleAlloc()
        q.sample2 = nv.nvmlGpmSampleAlloc()

    def start(self):
        nv.nvmlGpmSampleGet(self.device, self.query.sample1)

    def stop(self):
        q = self.query
        nv.nvmlGpmSampleGet(self.device, q.sample2)
        nv.nvmlGpmMetricsGet(q)
        return {
            k: m.value if not m.nvmlReturn and math.isfinite(m.value) else None
            for k, m in zip(self.keys, q.metrics[: q.numMetrics])
        }


def measure(fn):
    meter = None

    @functools.wraps(fn)
    def wrapped(self, forward_batch, *args, **kwargs):
        nonlocal meter
        if (
            not forward_batch.forward_mode.is_extend()
            or not (Path(os.environ["CB_OUT"]) / "ready").exists()
        ):
            return fn(self, forward_batch, *args, **kwargs)
        rank = torch.distributed.get_rank()
        if meter is None:
            meter = Meter(rank)
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        torch.cuda.synchronize()
        meter.start()
        a.record()
        result = fn(self, forward_batch, *args, **kwargs)
        b.record()
        b.synchronize()
        record = meter.stop()
        record.update(
            rank=rank,
            rows=forward_batch.input_ids.numel(),
            batch=forward_batch.batch_size,
            ms=a.elapsed_time(b),
        )
        with (Path(os.environ["CB_OUT"]) / f"rank{rank}.jsonl").open("a") as f:
            print(json.dumps(record), file=f)
        return result

    return wrapped
