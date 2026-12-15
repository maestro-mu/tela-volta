#include "kernels/attn/compat/component.h"
#include "core/check.h"

namespace {
__global__ void compare_head(int rows, int heads, const int* scales, int groups,
    const float* a, const float* b, const float* x, const float* y, unsigned* mismatches) {
  const int g = blockIdx.y;
  if (!scales[g] && !scales[groups + g]) return;
  const auto i = (std::size_t(g / heads) * rows + blockIdx.x) * heads + g % heads;
  const auto j = std::size_t(g) * rows + blockIdx.x;
  const auto at = i * 128 + threadIdx.x;
  if (__float_as_uint(a[at]) != __float_as_uint(b[at]) ||
      (threadIdx.x == 0 && __float_as_uint(x[j]) != __float_as_uint(y[j]))) atomicAdd(mismatches, 1u);
}
}

void compare_scaled(tela::attn::compat::Shape s, const int* scales,
    const float* a, const float* b, const float* x, const float* y, unsigned* mismatches, cudaStream_t stream) {
  const int groups = s.heads * s.batches;
  compare_head<<<dim3(s.queries, groups), 128, 0, stream>>>(s.queries, s.heads, scales, groups,
      a, b, x, y, mismatches);
  CUDA_CHECK(cudaGetLastError());
}
