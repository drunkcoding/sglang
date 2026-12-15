# Qwen4 KV mirror functional checks

Run the [Qwen4 pipeline test](../../test/registered/unit/mem_cache/test_qwen4_mirror_pipeline.py) on one visible CUDA device. To check multiple devices independently, run one process per device.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=python python -m pytest -q \
    test/registered/unit/mem_cache/test_qwen4_mirror_pipeline.py
```

## What the test exercises

The fixture uses two usable GPU pages, a QSA compression ratio of four and one attention layer. It supplies BF16 test values directly to the QSA buffers. The native allocator, mirror and transfer kernels handle the copies.

1. Publish three tokens and then a completed group. Copy compressed K before the full K/V publication and check readiness.
2. Hold the second page, release A's first page, and require B to reuse and overwrite the exact physical slots. Check that a full device or host pool refuses another allocation.
3. Free the second page and reallocate it to A. Fence the restore stream behind a prior write, issue native asynchronous H2D copies for K, V and the compressed index, then wait for the completion event on the consumer stream.
4. Compare restored bytes with the retained host rows, check that B is unchanged and recover both pools' capacities. The constant values distinguish requests and components. They do not detect every possible permutation of rows within a page.

## Scheduler boundary

The CUDA test retains the host rows across manual device release. The normal colocated scheduler closes the mirror on retraction and can re-prefill the request. The CPU tests exercise that release decision with a controlled callback and check the QSA state missing from the mirror, including the pending key and RoPE rings.

A component pass cannot certify a full model resume without recomputation. That requires a scheduler that retains the necessary state, reassigns the device rows, and admits the request only after restoration completes. The separate model replay checks per-layer publication deadlines. Test-only synchronizations here are excluded from that measurement.
