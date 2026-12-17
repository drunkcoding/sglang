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

## Real request sampling

Use the stock Qwen4 chat template. The captured API's `medium` effort maps
to `low` locally, with thinking still enabled. Requests that disable thinking
leave the effort unset. Replay uses the original messages, temperature and
top-p without setting a per-request seed. The engine receives token IDs
directly, so this measures decode and does not include HTTP or chat serving.

For fixed-window ABBA, replace the greedy and deterministic flags in the
command above with `--performance-only --real-request-indices 0 1 2 3`.
Each zero-based JSONL index corresponds to a separate window in order.
Random continuations can differ between arms. Final Host bytes are checked
against the actual GPU state for each request.

For an independent Mirror-on retirement check, remove both length flags
and use `--paired --performance-only --natural-completion --real-request-indices 67 1290`.
This retains the original max_tokens and runs until the model stops or
reaches that limit. Natural completion is not an ABBA latency measurement.

## Attention DP × MoE EP matrix

In the instrumented checkout, export MODEL, TOKENIZER, REQUESTS and a
fresh OUT directory. Run `bash benchmark/kv_host_mirror/run_dp_ep.sh window`
for fixed-length ABBA and `bash benchmark/kv_host_mirror/run_dp_ep.sh natural`
for a separate Mirror-on retirement check. The two modes use different
result names. Each cell has a 250-second timeout and an individual log and
exit code. A failed cell does not suppress later measurements.

The four-rank cell crosses attention TP4, TP2 × DP2 and TP1 × DP4 with
MoE EP2 and EP4. Expert groups share the same four ranks as attention.
MoE TP is 2 or 1 respectively. Both independent replica DP and MoE DP
remain 1. To replay a single cell add `--ep-size 2` or `--ep-size 4` to the
Qwen command and choose `--attn-dp-size` separately. The default Qwen EP
width is 1. Replay checks the actual expert and tensor ranks for every
measured step and rejects an unexpected parallel layout.
