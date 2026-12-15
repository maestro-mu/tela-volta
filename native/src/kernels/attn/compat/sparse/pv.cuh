#pragma once
#include <cuda_fp16.h>
#include <cmath>

namespace tela::attn::compat::pv {
constexpr float scale = 0x1p15f;
constexpr float inverse = 1.f / scale;

__device__ __forceinline__ float rounded(float p) {
  return __half2float(__float2half_rn(p * scale)) * inverse;
}

template<class Fragment>
__device__ __forceinline__ void multiply(Fragment& a, float factor) {
#pragma unroll
  for (int i = 0; i < Fragment::kElements; ++i) a[i] *= factor;
}
}
