## Summary: BatchGen × DeepSeek-V4.1-Flash Offline CED Temporal Engine (`SM120` / `host198`)

Implements the 5-patch **Encoder-Only Prefill (L0..19) → Socket-Local NUMA Host KV Accumulate (`890 B/tok` `V41_FP4`) → Zero-D2H VMM Decoder Swap → SWA Bounded Replay & Continuous DSpark Decode** stack on SGLang `v0.5.22` (`internal/feature-v0.5.22-fork`) for `host198` (`2× AMD EPYC 9965 + 8× RTX PRO 5000 72GB Blackwell SM120`, `DP8+EP8` single-microbatch, TBO off).

### Patch Stack Included
1. **`01_sm120_v41_fp4_kv_layout.patch`**: Enables `KVLayout.V41_FP4` (`890 B/tok` global KV vs `1,630 B/tok` `V4`, `-45.4%`) on `sm_120` with branchless bitwise Triton E2M1 + UE8M0 dequantization in `flash_mla_sm120_triton.py`.
2. **`02_path_b_ced_vmm_and_cutoff.patch`**: Adds granular CUDA VMM `decoder_weights` memory tag (`--enable-ced-decoder-vmm-offload`), `CEDPinnedWeightMirror` zero-D2H decoder weight release/remap, Layer-19 `encoder_only_prefill` cutoff in `DeepSeekV4ForCausalLM`, and `CEDTemporalBatchController` (256-token page-aligned prefix split + `B_low` straggler compaction).
3. **`03_cve_2026_112269_mooncake_zmq_hardening.patch`**: Mitigates `CVE-2026-112269` (CVSS 7.1) via bounded `unpack_list_of_buffers` / `unpack_int_lists`, `zmq.MAXMSGSIZE` / `RCVHWM`, optional `MC_AUTH_V1:` HMAC-SHA256 frame authentication (`SGLANG_MOONCAKE_ZMQ_AUTH_TOKEN`), and bounded `decode_kv_args_table` peer eviction.
4. **`04_engine_rpc_ced_wiring.patch`**: Wires `encoder_only_prefill` end-to-end across `Engine.generate`, `GenerateReqInput`, `TokenizedGenerateReqInput`, `Req.is_prefill_only` (DSpark-compatible), `DP8+EP8` `MLPSyncBatchInfo` 12-column sync (`IDLE` rank propagation + CUDA graph guard), `Scheduler.run_batch` (`tp_worker` bypass of DSpark `draft_worker`), and `ConcreteSGLangEngineAdapter`.
5. **`05_numa_socket_local_hicache_and_mirror.patch`**: Adapts `MoEWithCPU`'s Seams-isolated NUMA first-touch & `/proc/self/numa_maps` locality verifier for **100% socket-local PCIe Root-Complex affinity** (`SocketLocalNumaHostTensorAllocator` + `CEDPinnedWeightMirror`), eliminating cross-socket Infinity Fabric (`xGMI`) traffic across `host198`'s two EPYC 9965 sockets.

### Verification & Calibrated `host198` A/B Results (`2,048` Reqs, `4K` In / `512+` Out)
- All 22 unit tests across 7 test suites pass (`python3 -m unittest`).
- `128 GiB` Host DRAM `4K`-prompt capacity increases from **`20,585`** (`V4`) to **`40,215`** (`CED + V41_FP4`, `1.95×`), freeing **`156.0 GB`** cluster GDDR7 during Phase 1 and raising offline job output throughput from **`2,085.7 tok/s` to `3,331.1 tok/s` (`1.60×`, `1.58M` Total TPM)**.
