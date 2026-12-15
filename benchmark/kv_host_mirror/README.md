# KV host mirror eager benchmark adapter

## Qwen4 eventual publication

For Qwen4, `--paired` now compares a disabled mirror with an
`EventualKVHostPool` bound to one eager, append-only request per attention
rank. Use the isolated adapter below. The normal server allocates no mirror
unless a caller explicitly binds one. A separate `--paired --layerwise` run
retains the old attention and FFN hooks for diagnostics.

The request owner binds the row and generation before the first forward.
At the end of each active forward, the producer snapshots physical slots and
logical positions and records one CUDA event. A FIFO worker waits on that
event in a side stream, groups queued submissions and uses the native HiCache
all-layer transfer for K, V and positive compressed rows at group boundaries.
The worker publishes a contiguous version only after all components have landed.
A version counts submissions, including individual prefill chunks. It can
represent multiple tokens. Cached prefixes starting above position zero,
slot rewrites, graph replay, speculative execution and independent replicas
are outside this path.

Use `mirror.host_version` and `mirror.read(layer, version)` to get a ready
CPU snapshot. A consumer that needs newer data can call `mirror.wait(version)`.
The producer never calls this fence. A full queue raises `BufferError`
(default 32 outstanding submissions, batches of up to four).
Multi-token prefill, explicit waits and close request an immediate flush.
The oldest queued decode step triggers a flush after 200 ms at most,
subject to worker availability. Capacity is
8192 token rows by default. Queue failures propagate instead of silently
losing rows. Request retirement joins the worker before either the HiSparse
mapping or GPU slots can be recycled.

The paired measurement uses warmup, control, mirror, mirror, control.
The benchmark fences the compute stream for timing in both arms. The mirror
does not wait on host publication during decode. Each mirrored arm checks
all K/V and compressed index bytes at retirement and writes one receipt per
rank in `drained/`. The gate requires complete versions and rank coverage,
matching output token IDs, and non-increasing median decode wall and CUDA
forward times. Add `--performance-only` to defer generated token ID comparison
while retaining workload lengths, host byte checks and both decode gates.
Extend time, observed publication lag and retirement drain time
are separate measurements. This gate does not establish end-to-end service
latency or scheduler-driven restoration of pending QSA and recurrent state.

See the [functional coverage](functional.md) for the Qwen4 restore tests.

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

## Layerwise diagnostic scope and behavior

- Skipped: `forward_mode.is_idle()` batches. An idle step for another
  attention-DP group is ignored and may leave a gap in the global
  `forward_pass_id` sequence; it is never mistaken for a missing active step.
- Rejected: draft workers, speculative decoding, CUDA graph capture/batches,
  independent DP replicas (`dp_size != 1`), attention-DP sizes other than
  1/2/4/8, attention ranks that do not match the attention-local TP layout,
  CP, pipeline > 1, padded batches, and unsupported pool layouts.
- Plans are built before the forward (outside layer timing). Qwen4 QSA uses
  `batch.out_cache_loc.long().flatten()` plus explicit zero-based logical
  `batch.positions` (never MRoPE positions). Full-KV `k`/`v` mirror every slot;
  `index` mirrors only group-ending tokens with `(position + 1) % ratio == 0`
  whose physical compressed row `slot // ratio` is positive (physical padding
  slot 0 is inert and omitted). The `index` component is omitted when no token
  qualifies. Group-ending compaction runs once per forward during setup and may
  synchronize the device, so it stays outside timed layers; aliased layers share
  the same compacted index tensor. DeepSeek-V4.1 uses
  `torch.unique(slots // pool.page_size)` for full pages and unique SWA pages
  from `pool.translate_loc_from_full_to_swa(slots)` or
  `request_window.row_loc(...)` (repeat `req_pool_indices` by `extend_seq_lens`
  for extend; direct decode indices).
- One mirror is tied to one real request id and its request-pool row; a
  multi-request batch or a request switch before release is rejected. Chunked
  prefill chunks of the same request reuse the mirror; total extend tokens must
  equal the prompt length and no extend may follow decode. `batch.kv_host_mirror`
  is attached before the call and detached in `finally`.
- After forward, `finish()` returns per-layer `slack_ms`; every expected layer
  must be covered or the wrapper fails. `hidden` is
  `all_layers_hidden(slack, expected_layers)` and, for Qwen4 early layers, also
  requires exact finite non-negative `compressed_timing_ms` coverage. For Qwen4
  layers with the `k`/`v`/`index` triple, the earlier window starts right after
  compression (`publish_compressed_k`) and ends with the layer/main publication:
  `start_to_publish_ms` spans early start to main publish start,
  `done_to_layer_end_ms` is early copy done to layer end (the early slack), and
  `copy_ms` spans early start to early done on the copy stream, so it is
  queue-inclusive rather than an isolated copy kernel duration. The JSONL
  `compressed_timing_ms` field is empty when the step has no early layers
  (Qwen4 off a group boundary or DeepSeek-V4.1). This is distinct from
  HiSparse's previous-token host backup, which runs on the scheduler/coordinator
  path before forward, not in this per-layer two-stage publication.
- On the first completed step per phase, host rows are compared bitwise with the
  same GPU source rows after timing is finished. For Qwen4 QSA the first
  completed index group is also verified, including when the first decode step
  is off the group boundary (then the first later step whose plan has an
  `index` component is verified). Other steps skip verification and log
  `"verified": false`; they are not labeled verified. Verification is never a
  full-history claim.
- JSONL is appended per rank to `rank{rank}.jsonl` in `KV_PROBE_DIR`, using
  `torch.distributed.get_rank()` when initialized (rank 0 otherwise). Keys:
  `rank`, `tp_rank`, `dp_rank`, `attn_dp_rank`, `attn_tp_rank`, `group`,
  `widths`, `rid`, `step`, `phase`, `slack_ms`, `compressed_timing_ms`,
  `hidden`, `tokens`, `bytes`, `verified`. Rank identity comes from
  `runtime_context` (`tp_rank`, `attn_dp_rank`, `attn_tp_rank`); `group` is the
  attention-DP group id derived from the TP rank. `step` is
  `forward_pass_id + 1` and may have gaps when other attention-DP groups ran
  idle steps. `tokens` is mirrored slots; `bytes` is the host mirror payload
  copied for that step; `slack_ms` maps layer id to event slack milliseconds.

## Mirror lifetime and release

The mirror is bound to the single real request's `(req_pool_idx,
req_generation[req_pool_idx])` on the runner's `req_to_token_pool` (the same
object as the scheduler's `tree_cache.req_to_token_pool`). The binding is stored
as the explicit opt-in attribute `kv_host_mirror_bindings` on that pool, keyed
by request-pool row, holding the mirror, row, generation and request id. Normal
requests have no such attribute and are untouched.

`RequestRetirer.release()` and `RequestRetirer.retract()` both call the
production release helper before `release_kv_cache`. The helper releases
HiSparse request state, then validates the opt-in binding against the current
request row generation and request id, closes the mirror, and clears the
binding only after `close()` succeeds. A stale generation or conflicting owner
raises instead of closing another request's mirror; a second release is a
no-op. Because every normal finish, max-token stop, abort and retract goes
through this path, the mirror lifetime follows the real request lifecycle and
does not rely on token countdown, garbage collection, or process teardown.
`close()` drains the copy stream and releases native host rows exactly once; it
is idempotent and refuses to release while a `read()` context is active.

Any exception inside the probe wrapper (including forward, `finish()`,
host-row verification and JSONL logging) closes and detaches the mirror so no
native reservation is leaked. A request released through retraction ends its
mirror; a resumed request is rejected and needs a fresh run.

Caller responsibility: use an isolated deployment copy, decorate only the
intended `ModelRunner.forward`, keep one real request per runner and probe
directory, and let the normal scheduler request release run to completion. Do
not share the request-pool rows with another mirror owner. Probe setup and
verification run outside the timed layers; the wrapper adds no work inside
layer timing.

## Replay launcher

`replay.py` replays the first request of a JSONL file (its `body` holds
`messages`, `thinking_enabled`, `temperature` and `top_p`) on an isolated
deployment whose `ModelRunner.forward` is decorated as above, then validates
the probe logs. All paths are CLI arguments; no private paths or data are
built in:

```bash
python benchmark/kv_host_mirror/replay.py \
  --model qwen \
  --model-dir /path/to/model \
  --tokenizer-dir /path/to/tokenizer \
  --request-file /path/to/request.jsonl \
  --probe-dir /path/to/fresh_probe_dir
```

`--model` is `qwen` or `deepseek` (or pass `KV_PROBE_DIR` instead of
`--probe-dir`). The probe directory must be fresh (absent or empty) and is
exported as `KV_PROBE_DIR` to the in-process engine. Both models launch
text-only with `language_model_only=True`, which requires an architecture on
the language-model-only allowlist (`Qwen4ExpForConditionalGeneration` for Qwen,
`DeepseekV4ForCausalLM` for DeepSeek) and keeps the existing restrictions:
prefill/decode disaggregation is rejected for non-DeepSeek-V4.1 models, and
`--encoder-only`, `--language-only`, `--enable-prefix-mm-cache`,
`--enable-broadcast-mm-inputs-process` and `--mm-enable-dp-encoder` cannot be
combined with it. Qwen adds explicit high reasoning effort
(`reasoning_effort="high"`); DeepSeek encodes requests with
`DeepSeekRecipe.from_hf_tokenizer("dsv41", tok).encode(..., thinking=False)`.
Both default to TP=8 with no independent DP replicas (`dp_size=1`), eager mode (CUDA
graphs and overlap scheduling disabled).
`--attn-dp-size` (default 1) selects 1, 2, 4 or 8 attention-DP groups inside
the selected world, up to its size. DeepSeek sets `ep_size=8` (expert parallel over the same 8
ranks, `moe_tp_size=1`) so its MoE partition `2304 // moe_tp_size` stays a
multiple of 128, as `Mxfp4FlashinferCutlassMoEMethod` requires; Qwen leaves
`ep_size` unset (EP1). Timings from different EP placements are not
speed-comparable, so do not compare DeepSeek EP8 results against EP1 runs or
against Qwen.

### Attention DP vs independent DP replicas

Attention DP splits the selected world into `attn_dp_size` attention-DP
groups of `attn_tp_size = tp_size // attn_dp_size` ranks each. Every group runs the
same TP forward on its own request across its attention ranks:
`attn_dp_rank = tp_rank // attn_tp_size` and
`attn_tp_rank = tp_rank % attn_tp_size`. The launcher fixes `dp_size=1`.
When Attention DP is active, the controller passes the attention group
number as the scheduler's `dp_rank`. Check it against `attn_dp_rank`.
With a single attention group the scheduler may report `None` or zero.
Both the probe and the launcher reject independent replicas (`dp_size > 1`).

The expected layer set is read independently from `config.json` in
`--model-dir`: Qwen from `text_config.layer_types` (or
`num_hidden_layers` with `full_attention_interval`), DeepSeek through
`sglang.srt.configs.deepseek_v41.normalize_deepseek_v41_config`, so flat and
nested `text_config` layouts resolve the same way, a top-level
`num_hidden_layers` overrides the nested one, and the vision tower's
`num_hidden_layers` is ignored. There is no default layer count: a missing,
zero, negative or non-integer count, or a malformed config, fails the launch.

The launcher issues exactly one request per attention-DP group with the same
first prompt (`input_ids`), a group-specific `rid` (`kv-probe-{group}`) and,
when `attn_dp_size > 1`, `routed_dp_rank = group`; requests are driven through
`engine.loop.run_until_complete(...)`. It fails unless the logs prove, per
group: every attention-local rank present and correctly mapped (`tp_rank`,
`attn_dp_rank`, `attn_tp_rank`, `widths`, group-specific `rid`), both `extend`
and `decode` phases with a verified step per phase and rank, every expected
layer covered in every record including the last layer, finite non-negative
`slack_ms` everywhere, no duplicate or missing logical request steps, chunked
`extend` tokens summing exactly to the prompt length with no `extend` after
`decode`, decode steps equal to that group's `completion_tokens - 1` with
exactly one decode token per step, within-group rank agreement on
steps/phases/layers/bytes, and non-empty probe data. Step ids are global
`forward_pass_id` values and may have gaps from idle steps of another group;
each group may have a different decode count and step set, and comparisons
never cross group ids. No warmup request is issued or measured. Missing or
stale data fails instead of passing vacuously.

## Limits

`slack_ms` is only the event overlap margin between host-copy completion and
layer end, not an end-to-end speedup measurement. `copy_ms` is a queue-inclusive
copy-stream span, not an isolated kernel duration. Do not present event slack,
`compressed_timing_ms` or `hidden` alone as a speedup claim. DeepSeek runs at
EP8 and Qwen at EP1, so event slack is only meaningful within one placement:
never present a speed comparison between runs with different EP sizes. Plan compaction
runs once during setup
outside timed layers and may add a device synchronization there; that setup cost
is not part of the layer timing. This adapter covers eager TP=8 steps with
attention DP 1/2/4/8, does not validate independent-replica DP,
graph/speculative/CP paths, only checks bitwise correctness on
the first step per phase and the first Qwen index group (not full history),
does not support retracted/resumed requests, and does not measure host
interference or wall-clock latency. Native host rows are released through the
real request release path, not garbage collection; if a process is killed before
its request is released, cleanup is left to process teardown and is not
validated here. Keep the probe directory free of prompts, secrets, and user
data.

### Four-card Qwen4 run

Use `--world-size 4` with `--model qwen` and `--attn-dp-size 1`, `2` or `4`.
These select attention TP4, TP2×DP2 and TP1×DP4. The default world size is
eight. Each layout requires every rank and every expected KV layer.

For a matched control, run the same command with `--control` and a fresh
output directory. Both runs record CUDA `forward_ms` around the model runner
call. This includes launch gaps and excludes plan construction, verification,
and logging. A control run has no mirror and cannot establish an overlap pass.
Compare matched phases and token counts separately from the layer deadlines.

## Output divergence diagnostics

After the performance-only measurement, run `--paired --greedy` on the same
request to compare both repeats and both mirror settings using greedy sampling.
A separate `--paired --greedy --canonical-qsa` intervention sorts the logical
indices selected by each QSA indexer on both arms. It preserves multiplicities
and places padding last. It cannot fix a difference in which keys were selected.
The hook checks layer coverage and is removed after each forward. Use
`KV_OUTPUT_IDS` for this diagnostic. Its instrumented timings cannot qualify
the ordinary performance path, and a matching output does not imply equal logits.

For a separate engine-level control, use
`--paired --greedy --deterministic-inference` without the sorting hook.
This changes multiple engine choices, including collective reductions and
batch-invariant kernels. Compare repeats within this mode separately from
the original eager measurements.
