# KV host mirror eager benchmark adapter

`probe.py` is a benchmark-only opt-in wrapper that attaches the existing
per-layer `AsyncKVHostPool` mirror to real `ModelRunner.forward` calls. It does
not modify production code and supports only plain unpadded eager TP on CUDA for
Qwen4 QSA and DeepSeek-V4.1 pools.

## Activation

Use an isolated deployment copy (not the shared production tree). Put this
directory on `PYTHONPATH`, add `from probe import observe_forward`, and decorate
the deployment's `ModelRunner.forward` with `@observe_forward`:

```bash
export PYTHONPATH=/path/to/repo/benchmark/kv_host_mirror:$PYTHONPATH
export KV_PROBE_DIR=/tmp/kv_host_mirror_probe
```

```python
from probe import observe_forward

class ModelRunner:
    @observe_forward
    def forward(self, forward_batch, *args, **kwargs):
        ...
```

With `KV_PROBE_DIR` unset or empty, the wrapper is a transparent baseline that
returns the original output unchanged. The decorator uses `functools.wraps` and
returns the original `ModelRunner.forward` result.

## Scope and behavior

- Skipped: `forward_mode.is_idle()` batches.
- Rejected: draft workers, speculative decoding, CUDA graph capture/batches, DP,
  CP, pipeline > 1, padded batches, and unsupported pool layouts.
- Plans are built before the forward (outside layer timing). Qwen4 QSA uses
  `batch.out_cache_loc.long().flatten()`. DeepSeek-V4.1 uses
  `torch.unique(slots // pool.page_size)` for full pages and unique SWA pages
  from `pool.translate_loc_from_full_to_swa(slots)` or
  `request_window.row_loc(...)` (repeat `req_pool_indices` by `extend_seq_lens`
  for extend; direct decode indices).
- One mirror is reused per runner; `batch.kv_host_mirror` is attached before the
  call and detached in `finally`.
- After forward, `finish()` returns per-layer `slack_ms`; every expected layer
  must be covered or the wrapper fails. `hidden` is
  `all_layers_hidden(slack, expected_layers)`.
- On the first completed step per phase per runner, host rows are compared
  bitwise with the same GPU source rows after timing is finished. Later steps
  skip verification and log `"verified": false`; they are not labeled verified.
- JSONL is appended per rank to `rank{rank}.jsonl` in `KV_PROBE_DIR`, using
  `torch.distributed.get_rank()` when initialized (rank 0 otherwise). Keys:
  `rank`, `step`, `phase`, `slack_ms`, `hidden`, `tokens`, `bytes`, `verified`.
  `tokens` is mirrored slots; `bytes` is the host mirror payload copied for that
  step; `slack_ms` maps layer id to event slack milliseconds.

## Limits

`slack_ms` is only the event overlap margin between host-copy completion and
layer end, not an end-to-end speedup measurement. Do not present event slack or
`hidden` alone as a speedup claim. This adapter covers TP-only eager steps, does
not validate graph/speculative/DP/CP paths, only checks bitwise correctness on
the first step per phase, and does not measure host interference or wall-clock
latency. Keep the probe directory free of prompts, secrets, and user data.
