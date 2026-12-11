# Path A Specification: BatchGen Asymmetric CED Sequence Coroutines for DeepSeek-V4.1-Flash

## 1. Scope & Motivation
Standard **BatchGen** (`batchgen-project/batchgen`, USENIX OSDI 2026, `arXiv:2606.21712`) schedules offline LLM inference through five sequence coroutine primitives (`YIELD`, `RESUME`, `COMBINE`, `PARTITION`, `MIGRATE`) over a unified Host DRAM store (`Host Weights` + `Host KV Cache` + `--persistent-phase-instances`). Prior production targets (`DeepSeek-V3/R1`, `GLM-5.2/5.3`, `Kimi-K3.1-Pro`) are **symmetric decoder-only MoEs** where Prefill and Decode require the identical layer stack ($W_{\text{prefill}} = W_{\text{decode}}$).

**DeepSeek-V4.1-Flash** introduces an **asymmetric Causal Encoder-Decoder (CED)** architecture (building on BatchGen PR `#756`):
- **Causal Encoder (`L0..19`)**: 20 layers (`8B` active parameters/token), owning all global KV & Indexer-K producers (`kv_source_layer_ids = (3, 12, 19)` with ratios `(2, 1, 1)` = `2.5` effective compressed slots/token).
- **Causal Decoder (`L20..39`)**: 20 layers (`16B` active parameters/token) + `norm` + `lm_head` + `DSpark` drafter. Every non-zero-ratio late layer reads global KV exclusively from `L19` (`ratio = 1`) plus its own `128`-token local Sliding-Window Attention (`SWA`) ring.
- **Compressed Global KV Footprint**: Under `KVLayout.V41_FP4` (`288 B/slot`) + `FP4 Indexer-K` (`68 B/slot`), global KV requires only **`890 B/tok`** ($2.5 \times 356\text{ B}$), enabling multi-million-token prompt accumulation in pinned Host DRAM per wave.

## 2. Asymmetric Weight Group Descriptors (`AsymmetricLayerGroup`)
Host DRAM holds the single canonical immutable checkpoint. Weight transfers are **strictly unidirectional (`Host -> GPU` DMA, `0 B` `GPU -> Host`)**:

| Group ID | Modules | Phase-1 Residency (`DP` Prefill) | Phase-3 Residency (`DP+EP` / `TP+EP` Decode) | Swap Action |
| :--- | :--- | :--- | :--- | :--- |
| `ENCODER_RESIDENT` | `embed_tokens`, `vision` (ViT + Aligner), `layers[0..19]` (incl. `L3/L12/L19` C2/C1 compressors & FP4 indexers) | GPU HBM (Pinned) | GPU HBM (Pinned) | Never evicted |
| `ENGRAM_HOST` | `196B` Engram conditional N-gram memory tables | Host DRAM / NVMe | Host DRAM / NVMe | Prefetched by N-gram hash ID |
| `DECODER_TRANSIENT` | `layers[20..39]`, `model.norm`, `hc_head_*`, `lm_head` | Unmapped (`0 B` HBM, canonical in Host DRAM) | GPU HBM (Streamed H2D on Phase 2) | Zero-D2H unmap on `Decode -> Prefill` |
| `DSPARK_TRANSIENT` | `DSpark` draft layer + eagle projection heads + decode CUDA graphs | Unmapped (`0 B` HBM) | GPU HBM (Streamed H2D on Phase 2) | Zero-D2H unmap on `Decode -> Prefill` |

During Phase 1, freeing `DECODER_TRANSIENT` + `DSPARK_TRANSIENT` (`~19.5 GB/GPU` on `RTX PRO 5000 72GB` MXFP4/FP8) expands the transient prefill staging & activation buffer so pure `DP8` prefill saturates tensor cores with zero cross-GPU PCIe collective traffic.

## 3. Sequence Coroutine State Machine & CED Primitives

Each sequence coroutine $s$ maintains a compact descriptor `CEDSequenceCoroutine`:
- `seq_id`: Globally unique coroutine identifier.
- `token_ids`: Prompt + generated token buffer.
- `n_prefix`: Page-aligned Phase-1 encoder cutoff, $N_{\text{prefix}} = \lfloor (N - 128) / 256 \rfloor \times 256$ (for $N \ge 384$, else $0$ when $N < 384$), ensuring $N_{\text{prefix}} \equiv 0 \pmod{256}$ (zero partial pages) and $N_{\text{prefix}} \equiv 0 \pmod 2$ (zero pending even-token pair state in `L3` ratio-2 `CompressStatePool`).
- `w_replay`: Bounded tail length $W_{\text{replay}} = N - N_{\text{prefix}} \in [128, 383]$ (or $N$ if $N < 128$).
- `host_kv_handle`: Page table handle in `CEDHostKVStore` (`890 B` $\times N_{\text{prefix}}$).

### Five Coroutine Transitions
1. **`PARTITION(s, chunk_pages)`**: Splits ultra-long prompts ($N_{\text{prefix}} > L_{\text{chunk}}$) into `256`-token-aligned chunks across Phase-1 `DP` microbatches so HBM staging buffers remain bounded ($O(L_{\text{chunk}})$) regardless of prompt length.
2. **`YIELD(s, at_layer=19, pos=N_prefix)`**: Triggered as soon as `L19` finishes writing the `C1`/`C2` `V41_FP4` KV and `FP4` Indexer-K pages for `[0, N_prefix)`. Asynchronously DMAs the `890 B/tok` pages to `CEDHostKVStore`, frees all GPU HBM pages for $s$, and suspends $s$ in `YIELDED_AT_ENCODER_L19` with zero `L20..39` compute and zero SWA state stored.
3. **`COMBINE(coroutines, target_token_budget)`**: Groups compatible `READY_PREFILL` or `YIELDED_AT_ENCODER_L19` coroutines into dense token buckets (`target_token_budget` tokens for Phase-1 `DP` prefill, or `B_max = 512` sequences for Phase-3 `DP8+EP8` MoE expert saturation).
4. **`RESUME(s, double_buffer_slot)`**:
   - **Step A (Double-Buffered H2D Prefetch)**: Asynchronously streams `host_kv_handle` (`890 B/tok`) into GPU `DeepSeekV4TokenToKVPool` on H2D copy stream `double_buffer_slot % 2` while active batch $k$ executes on the compute stream.
   - **Step B (Bounded Tail Replay `[N_prefix, N)`)**: Runs `[N_prefix, N)` (`128..383` tokens) through the **full `L0..39` stack** (`L0..19` appends tail global KV + rebuilds local SWA; `L20..39` reconstructs local SWA attending to `[0, N)` global KV; `lm_head` samples token `#1`; auxiliary hidden states initialize `DSpark`).
   - **Step C (Continuous Decode)**: Transitions $s$ to `ACTIVE_DECODE` inside CUDA-graphed `DSpark` verify/decode steps.
5. **`MIGRATE(s, dst_instance)`**: When long-tail RL rollout or reasoning stragglers cause an instance's active decode batch to fall below $B_{\text{low}}$ (`64` on `8x RTX PRO 5000`), `MIGRATE` either compacts stragglers across `--persistent-phase-instances` peers via RDMA/PCIe host-DRAM descriptors (`890 B/tok` global KV + `128`-tok SWA ring) or yields stragglers back to `CEDHostKVStore` (`YIELDED_STRAGGLER`) so all 8 GPUs immediately cycle back to Phase 1 for the next prompt wave.

## 4. Phase-Switch Amortization Criterion
Let $T_{\text{swap}}$ be the Phase-2 unidirectional H2D weight stream + VMM remap latency (`~0.38 - 0.45 s` for `19.5 GB/GPU` over PCIe Gen5 x16) and $\Delta t_{\text{tok}}$ be the per-output-token decode time at target batch saturation (`4,020.4 tok/s` $\Rightarrow 0.249\text{ ms/tok}$ node-wide on `host198`). Switching from Phase 1 to Phase 2/3 is amortized to $\le \epsilon$ fractional overhead whenever accumulated Host KV sequences $M$ with expected output length $\bar{L}_{\text{out}}$ satisfy:
$$M \cdot \bar{L}_{\text{out}} \ge \frac{T_{\text{swap}}}{\epsilon \cdot \Delta t_{\text{tok}}}$$
For $T_{\text{swap}} = 0.42\text{ s}$, $\Delta t_{\text{tok}} = 0.249\text{ ms}$, $\epsilon = 0.02$ (`2%` swap overhead), and $\bar{L}_{\text{out}} = 512$, $M \ge 165$ sequences (`< 0.6 GB` of Host KV at $4\text{K}$ prompt length!) suffices to amortize the swap to under `2%` wall-clock overhead.
