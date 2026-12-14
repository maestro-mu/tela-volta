#pragma once
#include <cuda_fp16.h>
#include <cmath>

namespace pv {
static_assert(PV_K == -1 || PV_K == 8 || PV_K == 12 || PV_K == 14 || PV_K == 15);
constexpr float scale = float(1 << (PV_K < 0 ? 0 : PV_K));
constexpr float inverse = 1.f / scale;

// The error budget stays in the unscaled probability coordinate.
__device__ __forceinline__ float rounded(float p) {
  if constexpr (PV_K < 0) return p;
  return __half2float(__float2half_rn(p * scale)) * inverse;
}

template<class Fragment>
__device__ __forceinline__ void multiply(Fragment& a, float factor) {
#pragma unroll
  for (int i = 0; i < Fragment::kElements; ++i) a[i] *= factor;
}

// Reuse the QK/PV union after softmax. Preserve both iterator layouts, the
// existing rescaled accumulator and key order. No half cast of probabilities.
template<class Query, class Value, class Tile, class Score, class Output>
__device__ __forceinline__ void simt(float* p, const Score& a, Output& b, Tile tile,
                                    const __half* v, int keys, int stride) {
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  auto from = Query::get_lane_offset(lane, warp, tile);
  auto to = Value::get_lane_offset(lane, warp, tile);
  Query::iterateRows(from, [&](int) {}, [&](int row, int col, int i) {
    p[row * 64 + col] = a[i];
  }, [&](int) {});
  __syncthreads();
#pragma unroll 1
  for (int k = 0; k < keys; ++k) {
    Value::iterateRows(to, [&](int) {}, [&](int row, int col, int i) {
      b[i] = __fmaf_rn(p[row * 64 + k], __half2float(v[k * stride + col]), b[i]);
    }, [&](int) {});
  }
  __syncthreads();
}
}  // namespace pv
