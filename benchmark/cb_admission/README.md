# Continuous batching admission replay

Run from the repository root. The CPU checks use the local source tree and require the SRT test dependencies.

```bash
python3 benchmark/cb_admission/test_compare.py
bash benchmark/cb_admission/cpu.sh
```

## GPU protocol

Use a reserved four-GPU runner with Qwen4-35B-A3B BF16 and an SGLang-compatible environment. Set `CB_MODEL`, `CB_TOKENIZER` and `CB_REQUESTS` to absolute paths. The JSONL input needs a first row with `body.messages` rendering to 4096–7499 tokens. Use a new private results directory. The replay maps medium reasoning effort to low and uses prompt slices, so it is an adapted functional workload. Keep token IDs and request files private.

```bash
benchmark/cb_admission/sequence.sh benchmark/cb_admission/launch.sh "$PWD/cb-results"
```

Each stage launches a fresh TP4 eager engine with deterministic greedy decoding parameters. A leaves H unset and sets X to 0. B sets H to 512 and X to 2048. The first two runs are independent Off controls. A B pilot checks cross-policy equality. On an exact token mismatch only, repeat the two controls and B pilot with SGLang deterministic inference enabled for all three. On SM120/121 the runtime sends BF16 widths below 40 to invariant Triton. Eligible wider projections retain DeepGEMM and fall back to Triton on a recoverable failure. Both arms inherit the same runtime policy without script-level environment overrides. Stop if either comparison still fails. The first differing position is zero-based. Input or length mismatches are errors, never an excuse to change the reference.

Each launch warms the entire six-request workload once and flushes the request cache before measurement. The anchor generates 544 tokens. Five short requests arrive after anchor output positions 4, 48 and 96, generating 24 tokens each. An arm fails if a short request waits until the anchor finishes. Only A1, B1, B2 and A2 contribute to the throughput comparison. Check the generated IDs against the selected control again before reporting a gain.

Batch E2E runs from the first engine request submission to the last streamed output. Initialization, tokenization and warmup are excluded. For each policy divide 1,328 output tokens and 12 requests by the sum of its two E2E times. Report per-request E2E and TTFT as diagnostics. Any positive pooled output throughput change meets the directional performance criterion. A single ABBA cycle cannot establish statistical significance, production capacity or semantic quality.

The CPU script replaces the development worktree's temporary runner. Tests in `test/registered/unit/managers/test_cb_compute_bound_admission.py` cover the constructor, resource cleanup and feasible-pack regressions. No checkout-specific source rewriting or remote credentials are needed.

## Six-request sample

For a bounded run on the Qwen4 file described below, use this command.

```bash
benchmark/cb_admission/corpus.sh benchmark/cb_admission/launch.sh "$PWD/sample-results" --sample
```

Only the six complete pilot prompts are tokenized and submitted. Off/Off, the B pilot and ABBA all use the same six rows, fixed greedy lengths (544 + 5 × 24), running cap 8 and context 8192. Each measured arm must match the reference tokens before a gain is reported. This sample deliberately overrepresents non-thinking requests and measures scheduling behavior, not corpus throughput.

## Full Qwen4 request corpus

Use the same reserved environment and variables, pointing `CB_REQUESTS` to the original `qwen4-35b-a3b_medium.jsonl` from the 2026-12-10 dataset. Run the local CPU checks with `python3 benchmark/cb_admission/test_corpus.py`.

```bash
benchmark/cb_admission/corpus.sh benchmark/cb_admission/launch.sh "$PWD/corpus-results"
```

The driver checks SHA256, unique IDs and request count. It passes whole message lists to the tokenizer. It explicitly maps the source medium reasoning effort to low. A template that rejects low fails the run. Generate a fresh sample det1.json before running the capacity, recovery, knee or tail checks. Older high-effort and unlabelled references are rejected. Three non-thinking rows retain thinking disabled. The selected effort is reported. All stages use TP4 BF16, deterministic inference, invariant Triton matmul, an 81,920-token context and a running cap of 192.

First compare six complete prompts (zero-based rows 0, 67, 1, 2, 405 and 829) with the fixed greedy output lengths above across two independent controls and a B pilot. This is a repeatability check on a sample. Each fresh engine warms on that same six-request schedule and flushes its request cache.

On success, each ABBA stage submits all 1,361 rows exactly once at concurrency 192. The timed path uses pre-tokenized engine requests, original temperature and top-p, a stable per-row sampling seed, non-streaming responses and natural EOS with the source output limit. Tokenization and launch are excluded. Record actual output lengths, stop counts, cohort E2E, request latency percentiles, QPS, logical and uncached input rates and output throughput. A and B use the sum of actual generated tokens over the sum of both measured windows. Compare request throughput too, since sampling can change output lengths. These measurements do not establish exact output equality on the full stochastic corpus.

## Capacity replay

After a successful six-prompt sample, keep its private `det1.json` on the same machine. Use the same environment variables as above. For example, to pin a previously observed cap of 634, run

```bash
benchmark/cb_admission/capacity.sh "$PWD/cap-results" "$PWD/sample-results/det1.json" --cap 634
```

Omit `--cap` to let the runtime size request and Mamba pools. The first startup log sets the capacity for this run. Each stage queues enough complete six-request copies to reach at least twice that limit. One cache salt per copy prevents cross-copy reuse. The measured peak must reach the configured limit, which describes this pool configuration only. Report the arithmetic mean and count at capacity over all logged decode steps, including drain.

This stress workload uses non-streaming requests, a full warmup, cache flush, then one measured cohort per fresh engine. It keeps greedy output lengths and the same prompts. It changes the submission schedule and concurrency, so compare A and B within the same workload. The `matched` field counts exact matches to the original low-load control. A separate `equal_by_position` check compares each timed cohort to the first timed high-load Off control at identical copy and prompt positions. It stops the run on a mismatch. Even a complete matched ABBA cannot establish batch-invariant output when `matched` is below the request count. Keep all generated token files private.

## Measuring a prefill threshold

Use the same model, tokenizer and requests as the six-request sample. Set
`CB_ROOT` to the runtime checkout, `CB_OUT` to a fresh absolute directory
and `CB_REFERENCE` to the sample's det1.json. The checkout must contain
a devices file from the selected four GPUs (index and UUID as the first
two CSV fields, no header). Run `bash benchmark/cb_admission/knee.sh`
inside the container with NVML GPM support on physical GPUs 0 through 3.
The harness checks device identity and instruments a temporary copy of
ModelRunner. It does not change the installed package or enable counters
on the host.

The admission rule counts input plus replay rows. Isolate one uncached
extend per forward with the admission knobs off, one generated token, and
no concurrent decode. Use prefixes of three verified prompts, randomized
within each of six rounds. Discard the first complete round. Check all
four ranks and repeated outputs before summarizing. Each timing is the
maximum of the four CUDA event intervals. Compute median input tokens/s
over 15 observations per size. Report E2E separately since the probe
adds synchronization. GPM samples bracket each forward and are averaged
across ranks. The GPU 0 copy and BF16 matmul measurements are reference
workloads only.

Report the first tested size sustaining at least 90% and 95% of the
highest median through all larger sizes, requiring at least three points
including the candidate. A throughput plateau alone cannot establish
a compute bottleneck. Check tensor and DRAM activity, communication,
and the effect of packing multiple sequences before treating a single
prefix result as an admission default. In particular, an ABBA run that
changes both H and X cannot isolate X.

## Pressure test for 512 decode steps

Use a new output directory, the same environment as the sample, and a
reference from that sample. Run the following inside the test container.

```bash
mkdir horizon-results
python3 -u benchmark/cb_admission/capacity.py horizon \
  --model "$CB_MODEL" --tokenizer "$CB_TOKENIZER" --requests "$CB_REQUESTS" \
  --cap 8 --reference "$CB_REFERENCE" --results horizon-results \
  >horizon-results/horizon.log 2>&1
```

Only H is enabled. The six prompts total 15,071 tokens. All prompts fit in
16,384 slots, but their combined demand after 512 decode iterations would
reach 18,143. Each request generates 513 tokens with EOS ignored, counting
one from prefill. Require zero retractions in every response, zero cache
hits, 3,072 decoded row steps, overlapping requests, and evidence that
the scheduler held back at least one request. A completed run provides
evidence for this fixed mix. It cannot establish safety for other allocators
or for requests that continue beyond the reserved horizon.

## Forced recovery check

Set `CB_OUT` to an empty absolute directory and provide the same input
environment and reference as above. Run `bash benchmark/cb_admission/recovery.sh`
in the target runtime. The first two fresh engines use two complete inputs
and 48 greedy output tokens. The second enables the existing forced
retraction hook at forward 32. Both leave H unset and set X to 0. Require a positive
KV release, a single reported retraction, and concurrent decode before and
after recovery. Count all post-release input and replay rows, even when
the output hashes match. Zero observed rows alone cannot certify complete
state restoration. The last engine independently runs the H-only pressure
test with the forced hook disabled. The forced stage fails unless the log
shows a direct restore, no new prefill or replay rows, and both output
hashes match the control.

Colocated recovery uses synchronous CPU copies on the static paged QSA
pool with standard NHD layout. The sample exercises greedy text requests,
overlap disabled, no speculative decoding, and one pipeline stage.
A restored row owns its entire committed prefix and consumes the last
sampled token as its next decode input. While capacity is tight, survivors
continue decoding. Pause with retraction or a weight-version change
invalidates queued snapshots. Ineligible requests and snapshots that
cannot fit even an idle pool use ordinary admission. CPU transfers can
increase host memory use and latency during retraction.

For a separate CPU fault injection run `python3 benchmark/cb_admission/qsa_roundtrip.py`
from the checkout with the runtime on PYTHONPATH. It calls the PD
`cpu_tensor` backup API on synthetic buffers with an unfinished compression
group. It overwrites both the old and destination slots and restores into
different KV, request and Mamba slots. A nonzero exit names any state
that failed to round-trip. This diagnostic bypasses model construction
and does not exercise network transfer or establish support for PD on a
specific model.

## Closed-cohort decode tail experiment

Use the same input variables as the recovery check and a new CB_OUT.
Run `bash benchmark/cb_admission/tail.sh B1 A1` with TP4 allocated. The
launcher inserts the hook only into a temporary runtime copy. The service
default does not park long requests.

Select 64 distinct records nearest 1,024 historical completion tokens and
32 nearest 10,240. Each replay uses its complete tokenized prompt and
the individual recorded completion length as a fixed greedy output budget
with EOS ignored. These are length replays, not attempts to reproduce
the original generated content. Both arms use H512, X2048, a context of
20,480 and 128 request slots. Each warms the same six-prompt schedule
and flushes the cache. Eight waves of four long and eight short records
start every 192 output tokens of the first long request. That request
streams to trigger arrivals. The others return once at completion.

B parks an unfinished row after 1,536 generated tokens without freeing
its device KV. Once all 96 requests have entered decode and no active
rows remain, the scheduler resumes all 32 parked rows together. This
quota is specific to the gap in the selected output length distribution.
The hook reads progress, never the remaining output length. It may wait
for a late long request to reach the quota after the last short request
ends. A uses ordinary mixed decode. Compare first submission to final
short completion, per-request latency, time parked, complete cohort time,
output hashes, cached inputs and generated tokens per wall second.
This controlled experiment is unsuited to an unbounded arrival stream.
