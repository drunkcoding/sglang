#pragma once

#include <cstdint>

namespace sglang {
namespace sm120_clc {

/// Linearized MoE tile coordinates decoded from a 1D work-stealing CTA index.
struct MoeWorkTile {
  uint32_t linear_id;
  uint32_t n_tile;
  uint32_t route_idx;
  bool valid;
};

__device__ __forceinline__ MoeWorkTile decode_moe_tile(
    uint32_t linear_id, uint32_t n_tiles, uint32_t total_tiles) {
  if (linear_id >= total_tiles) {
    return {linear_id, 0u, 0u, false};
  }
  return {linear_id, linear_id % n_tiles, linear_id / n_tiles, true};
}

/// Hardware Cluster Launch Control (CLC) dynamic persistent tile scheduler for
/// SM120 (RTX PRO 5000 / Blackwell workstation) and SM100.
///
/// Each resident CTA first executes its own initial ``blockIdx.x`` tile, then
/// issues ``clusterlaunchcontrol.try_cancel`` to dynamically steal unlaunched
/// CTAs from the grid. Because skewed 512-expert MoE distributions otherwise
/// suffer long tail waves on static grids, CLC flattens tail latency and works
/// naturally inside a Main CUDA Green Context SM partition.
struct ClcTileScheduler {
  struct SharedStorage {
    alignas(16) uint4 clc_response;
    alignas(8) uint64_t clc_mbar;
  };

  uint32_t n_tiles;
  uint32_t total_tiles;
  uint32_t phase;
  uint32_t* fallback_counter;

  __device__ __forceinline__ ClcTileScheduler(
      uint32_t n_tiles_,
      uint32_t total_tiles_,
      uint32_t* fallback_counter_ = nullptr)
      : n_tiles(n_tiles_),
        total_tiles(total_tiles_),
        phase(0u),
        fallback_counter(fallback_counter_) {}

  __device__ __forceinline__ void init(SharedStorage& smem) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    if (threadIdx.x == 0) {
      uint32_t mbar_addr =
          static_cast<uint32_t>(__cvta_generic_to_shared(&smem.clc_mbar));
      asm volatile(
          "mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(mbar_addr)
          : "memory");
    }
    // Make the initialized mbarrier visible to the async proxy before any
    // thread issues a CLC request or waits on it.
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    __syncthreads();
#else
    (void)smem;
#endif
  }

  __device__ __forceinline__ MoeWorkTile initial_tile() const {
    return decode_moe_tile(blockIdx.x, n_tiles, total_tiles);
  }

  /// Issue an asynchronous CLC cancellation request to steal the next unlaunched
  /// CTA. Must be called uniformly by all threads in the CTA.
  __device__ __forceinline__ void prefetch_next(SharedStorage& smem) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    // Order the CTA's prior generic-proxy reads of clc_response before the
    // async proxy overwrites it, then synchronize so no thread is still
    // reading the previous response when the next request is issued.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
      uint32_t resp_addr =
          static_cast<uint32_t>(__cvta_generic_to_shared(&smem.clc_response));
      uint32_t mbar_addr =
          static_cast<uint32_t>(__cvta_generic_to_shared(&smem.clc_mbar));
      asm volatile(
          "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 16;\n"
          "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%1], [%0];\n"
          :
          : "r"(mbar_addr), "r"(resp_addr)
          : "memory");
    }
#else
    (void)smem;
#endif
  }

  /// Wait for the pending CLC response and decode the stolen tile (or invalid
  /// when the grid is drained).
  __device__ __forceinline__ MoeWorkTile wait_next(SharedStorage& smem) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    if (threadIdx.x == 0) {
      uint32_t mbar_addr =
          static_cast<uint32_t>(__cvta_generic_to_shared(&smem.clc_mbar));
      uint32_t complete = 0u;
      while (!complete) {
        asm volatile(
            "{\n"
            "  .reg .pred p;\n"
            "  mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
            "  selp.u32 %0, 1, 0, p;\n"
            "}\n"
            : "=r"(complete)
            : "r"(mbar_addr), "r"(phase)
            : "memory");
      }
    }
    __syncthreads();
    phase ^= 1u;

    // The mbarrier wait is performed by thread 0; order the async-proxy
    // response write before every thread's generic-proxy read.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    uint4 resp = smem.clc_response;
    uint32_t is_canceled = 0u;
    uint32_t next_ctaid_x = 0u;
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  .reg .b128 r;\n"
        "  mov.b128 r, {%2, %3, %4, %5};\n"
        "  clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, r;\n"
        "  selp.u32 %0, 1, 0, p;\n"
        "  @p clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %1, r;\n"
        "}\n"
        : "=r"(is_canceled), "=r"(next_ctaid_x)
        : "r"(resp.x), "r"(resp.y), "r"(resp.z), "r"(resp.w));
    if (!is_canceled) {
      return {0u, 0u, 0u, false};
    }
    return decode_moe_tile(next_ctaid_x, n_tiles, total_tiles);
#else
    (void)smem;
    if (fallback_counter == nullptr) {
      return {0u, 0u, 0u, false};
    }
    __shared__ uint32_t next_id;
    if (threadIdx.x == 0) {
      next_id = atomicAdd(fallback_counter, 1u);
    }
    __syncthreads();
    return decode_moe_tile(next_id, n_tiles, total_tiles);
#endif
  }
};

}  // namespace sm120_clc
}  // namespace sglang
