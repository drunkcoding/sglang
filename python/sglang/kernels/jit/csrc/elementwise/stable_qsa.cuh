#pragma once

#include <cub/block/block_radix_sort.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>

namespace sglang {
namespace stable_qsa_detail {

// Monotone unsigned keys. Signed zero ties, NaNs sort first (as in
// torch.argsort(descending=True)), and even -inf beats padding (key 0).
SGL_DEVICE auto score_key(float score) -> uint32_t {
  const uint32_t bits = __float_as_uint(score);
  const uint32_t magnitude = bits & 0x7fffffffu;
  if (magnitude > 0x7f800000u) return 0xffffffffu;
  if (magnitude == 0) return 0x80000000u;
  return (bits >> 31) ? ~bits : (bits ^ 0x80000000u);
}

template <int Threads, int Items>
__global__ void select_rows(
    const float* scores,
    const int32_t* starts,
    const int32_t* ends,
    int32_t* result,
    int64_t stride,
    int32_t width,
    int32_t k,
    bool index_order) {
  using ScoreSort = cub::BlockRadixSort<uint32_t, Threads, Items, int32_t>;
  using IndexSort = cub::BlockRadixSort<uint32_t, Threads, Items>;
  __shared__ union {
    typename ScoreSort::TempStorage score;
    typename IndexSort::TempStorage index;
  } temp;
  const int64_t row = blockIdx.x;
  const int32_t start = min(max(starts[row], 0), width);
  const int32_t length = max(min(ends[row], width) - start, 0);
  const int32_t base = threadIdx.x * Items;
  int32_t* out = result + row * k;
  if (length == 0 || (index_order && length <= k)) {
    for (int32_t i = threadIdx.x; i < k; i += Threads) out[i] = i < length ? i : -1;
    return;
  }

  // Blocked input order is ascending relative index. CUB's stable radix
  // sort therefore resolves a cutoff tie in favor of the smaller index.
  uint32_t keys[Items];
  int32_t ids[Items];
#pragma unroll
  for (int j = 0; j < Items; ++j) {
    const int32_t i = base + j;
    ids[j] = i < length ? i : -1;
    keys[j] = i < length ? score_key(scores[row * stride + start + i]) : 0;
  }
  ScoreSort(temp.score).SortDescending(keys, ids);
  if (index_order) {
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Items; ++j) {
      keys[j] = base + j < k ? static_cast<uint32_t>(ids[j]) : 0xffffffffu;
    }
    // Valid indices use at most 12 bits. One more bit puts padding last.
    IndexSort(temp.index).Sort(keys, 0, 13);
  }
#pragma unroll
  for (int j = 0; j < Items; ++j) {
    if (base + j < k) out[base + j] = index_order ? static_cast<int32_t>(keys[j]) : ids[j];
  }
}

}  // namespace stable_qsa_detail

template <int Threads, int Items>
struct StableQSA {
  static_assert(Threads * Items <= 4096);
  static void run(
      tvm::ffi::TensorView scores,
      tvm::ffi::TensorView starts,
      tvm::ffi::TensorView ends,
      tvm::ffi::TensorView result,
      bool index_order) {
    using namespace host;
    auto rows = SymbolicSize{"rows"};
    auto width = SymbolicSize{"width"};
    auto stride = SymbolicSize{"stride"};
    auto k = SymbolicSize{"k"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({rows, width}).with_strides({stride, 1}).with_dtype<fp32_t>().with_device(device).verify(scores);
    TensorMatcher({rows}).with_dtype<int32_t>().with_device(device).verify(starts);
    TensorMatcher({rows}).with_dtype<int32_t>().with_device(device).verify(ends);
    TensorMatcher({rows, k}).with_dtype<int32_t>().with_device(device).verify(result);
    CHECK_HOST(width.unwrap() <= Threads * Items && k.unwrap() <= Threads * Items);
    LaunchKernel(static_cast<uint32_t>(rows.unwrap()), Threads, device.unwrap())(
        stable_qsa_detail::select_rows<Threads, Items>,
        static_cast<const float*>(scores.data_ptr()),
        static_cast<const int32_t*>(starts.data_ptr()),
        static_cast<const int32_t*>(ends.data_ptr()),
        static_cast<int32_t*>(result.data_ptr()),
        stride.unwrap(),
        static_cast<int32_t>(width.unwrap()),
        static_cast<int32_t>(k.unwrap()),
        index_order);
  }
};
}  // namespace sglang
