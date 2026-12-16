# Qwen4 TP1 × attention DP4 eventual Mirror

In the isolated eager replay, TP1 × attention DP4 dispatches a batch on the
fourth decode submission. There is no timer. A multi-token prefill, explicit
consumer wait, queue capacity or retirement forces progress on a short batch.
A paused request can hold one to three unpublished steps until one of these
events. Consumers must use the ready watermark and the request owner must
drain before releasing the GPU slots. Generic pool callers still opt in with
`coalesce_until_full=True`.

## Cost model

For the measured BF16 configuration each rank has ten full-attention layers,
two 256-element KV heads and one 128-element compressed head every four
tokens. The native row widths in the retirement receipts confirm the payload.

- Full K/V per token = 10 × 2 × 2 × 256 × 2 = 20,480 bytes.
- Compressed K per four tokens = 10 × 128 × 2 = 2,560 bytes.
- Four-step payload = 84,480 bytes per rank, or 21,120 bytes/token on average.
- At 66.29 ms/step the sustained requirement is 0.319 MB/s per rank,
  1.27 MB/s across four ranks, excluding metadata and protocol overhead.

With step time T and worker service time S, sustained throughput requires
mean S < 4T for full batches. Publishing a completed batch by the next
forward also requires queueing, service and watermark publication to fit
between submission and the next forward entry. That gap can be much shorter
than T because submission occurs at the end of forward. A 0.1% decode
budget corresponds to about 66 µs on the critical path, independent of the
background service budget.

## Reproduction

Use the instrumented ModelRunner described in replay.py, with identical
stable QSA and deterministic Triton MM settings in both arms. Use a fresh
probe directory for each run. Set KV_PROBE_BATCH_FOUR=0 for immediate
dispatch or 1 for count-only batching.

```sh
KV_PROBE_BATCH_FOUR=1 python benchmark/kv_host_mirror/replay.py \
  --model qwen --model-dir "$MODEL" --tokenizer-dir "$TOKENIZER" \
  --request-file "$REQUESTS" --probe-dir "$OUT" --world-size 4 \
  --attn-dp-size 4 --paired --greedy --deterministic-inference \
  --max-new-tokens 16 --repeat-new-tokens 64 64 64
```

Each round uses warmup then OFF/ON/ON/OFF. Both median decode wall and
CUDA forward overhead must be strictly below 0.1% in each round.
For each decode record, entry lag is submitted − 1 − ready_before.
Retirement copy_batches contains pairs of token count and worker time in
nanoseconds, including stream waits and synchronization, excluding queue
residence. Separate prefill and the final short batch from full batches.
