## Tracking Issue: Qualify DeepSeek-V4.1-Flash CED Temporal Batch Stack & Socket-Local NUMA HiCache on `host198` (`8× RTX PRO 5000 SM120`)

### Context & Objectives
Track live hardware qualification and ABBA promotion of branch `feat/batchgen-dsv41-ced-offline` on `host198` (`Dual AMD EPYC 9965 + 8× NVIDIA RTX PRO 5000 72GB Blackwell SM120`, `DP8+EP8` single-microbatch, TBO disabled):

- [x] **Patch 01**: SM120 `KVLayout.V41_FP4` (`890 B/tok`) + bitwise E2M1/UE8M0 Triton MLA decode kernel.
- [x] **Patch 02**: Granular CUDA VMM `decoder_weights` zero-D2H phase switch + L19 `encoder_only_prefill` cutoff + `CEDTemporalBatchController`.
- [x] **Patch 03**: `CVE-2026-112269` Mooncake ZMQ `PULL` hardening (`MC_AUTH_V1:` HMAC-SHA256, `MAXMSGSIZE`, bounded unpack & peer cap).
- [x] **Patch 04**: Live `Engine` / `Scheduler` / `DP8+EP8` `MLPSyncBatchInfo` wiring + `ConcreteSGLangEngineAdapter`.
- [x] **Patch 05**: Socket-local NUMA `HiCache` & `CEDPinnedWeightMirror` allocator (`SGLANG_HICACHE_NUMA_LOCAL=1`, adapted from `MoEWithCPU` `DefaultSeams` + `numa_audit.py`).
- [ ] **Live `host198` Qualification**:
  1. Run `benchmarks/run_host198_sm120_ab.sh --live --model-path /models/DeepSeek-V4.1-Flash-1017` across Arms A (`baseline_v4`), B (`fullstack_v41_fp4`), and C (`ced_v41_fp4`).
  2. Audit socket-local memory residency (`>= 90%` local pages on Node 0 for GPUs 0–3, Node 1 for GPUs 4–7) via `MoEWithCPU/tools/numa_audit/numa_audit.py --strict --json`.
  3. Record numerical perplexity / token-agreement delta of `[N_prefix, N)` SWA Bounded Replay vs full-stack `V41_FP4` prefill.
