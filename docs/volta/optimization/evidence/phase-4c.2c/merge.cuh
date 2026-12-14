#pragma once
// Adapted from Phase 4C.2B add_summary. Same WMMA layout and common denominator.
#include "scaled.cuh"

namespace experiment {
template<bool diagnostics>
__global__ __launch_bounds__(128) void merge_scaled(const __half* q, Summary s, const int* count,
                                                   float* out, float* lse, int rows, float scale,
                                                   tela::attn::compat::Execution e, const int* ks,
                                                   const float* relative) {
  const int first = int(blockIdx.x) * 16, h = int(blockIdx.y), stride = int(gridDim.y) * channels;
  const int id = h * s.tiles + first / 64;
  if (first >= rows || count[id] == s.tiles) return;  // Includes all sink queries.
  const int tid = int(threadIdx.x), warp = tid / 32, lane = tid % 32;
  const int base = first * stride + h * channels;
  const int width = s.width, offset = h * width;
  const unsigned* bits = s.skip + id * ((s.tiles + 31) / 32);
  __shared__ __align__(32) float work[16 * max_width];
  __shared__ __align__(32) __half probability[16 * max_width];
  __shared__ float exact[16], inverse[16];

  // QK. Q is padded to a whole 64-row tile. K is a row-major list of representatives.
  for (int col = warp * 16; col < width; col += 64) {
    tc::fragment<tc::accumulator, 16, 16, 16, float> z;
    tc::fill_fragment(z, 0.f);
#pragma unroll
    for (int i = 0; i < channels; i += 16) {
      tc::fragment<tc::matrix_a, 16, 16, 16, __half, tc::row_major> a;
      tc::fragment<tc::matrix_b, 16, 16, 16, __half, tc::col_major> b;
      tc::load_matrix_sync(a, q + base + i, stride);
      tc::load_matrix_sync(b, s.key + (offset + col) * channels + i, channels);
      tc::mma_sync(z, a, b, z);
    }
    tc::store_matrix_sync(work + col, z, width, tc::mem_row_major);
  }
  __syncthreads();

  // Treat the entire exact partition as a single item (L_exact, O_exact).
  // Its mass and the unrounded summary denominator share the same maximum.
  for (int r = warp; r < 16; r += 4) {
    const int row = first + r;
    const float old = row < rows ? lse[h * rows + row] : -CUDART_INF_F;
    float top = old, error = 0;
    const int qe = row < rows ? e.memory.qe[row*e.shape.heads+h] : 0;
    float logits[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int t = 32 * j + lane;
      const bool live = t < s.tiles && ((bits[j] >> lane) & 1u);
      float z = -CUDART_INF_F;
      if (live) {
        const float dot = work[r * width + t];
        const int shift = qe + ks[offset+t];
        z = shift ? spark::restore_score(dot, scale, shift, e.admission) + s.bias[offset+t]
                  : fmaf(dot, scale, s.bias[offset+t]);
        if (!isfinite(z)) {
          atomicOr(e.admission, unsigned(tela::attn::compat::arithmetic_overflow));
          z = 0;
        }
      }
      logits[j] = z;
      top = fmaxf(top, logits[j]);
    }
    top = reduce<true>(top);
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int t = 32 * j + lane;
      if (t < width) {
        const float p = expf(logits[j] - top);
        probability[r * width + t] = __float2half_rn(p);
        sum += p;
        if constexpr (diagnostics)
          error += fabsf(p - __half2float(__float2half_rn(p))) +
                   (p > 0 && logits[j] != top ? p*0x1p-22f : 0.f);
      }
    }
    const float weight = expf(old - top);
    const float den = weight + reduce<false>(sum);
    if constexpr (diagnostics) {
      error = reduce<false>(error);
      if (!lane && row < rows &&
          (double(error) + weight*double(relative[h*rows+row]))/den*e.memory.v_peak[h] > .01)
        quality(e, tela::attn::compat::precision_loss);
    }
    if (!lane) {
      if (row < rows && (!(den > 0) || !isfinite(den)))
        atomicOr(e.admission, unsigned(tela::attn::compat::arithmetic_overflow));
      exact[r] = weight;
      inverse[r] = 1.f / den;
      if (row < rows) lse[h * rows + row] = top + logf(den);
    }
  }
  __syncthreads();

  // PV. Reuse the score scratch for a 16 x 128 FP32 numerator.
  tc::fragment<tc::accumulator, 16, 16, 16, float> lo, hi;
  tc::fill_fragment(lo, 0.f);
  tc::fill_fragment(hi, 0.f);
  for (int k = 0; k < width; k += 16) {
    tc::fragment<tc::matrix_a, 16, 16, 16, __half, tc::row_major> a;
    tc::fragment<tc::matrix_b, 16, 16, 16, __half, tc::row_major> b;
    const auto* v = s.value + (offset + k) * channels + warp * 32;
    tc::load_matrix_sync(a, probability + k, width);
    tc::load_matrix_sync(b, v, channels);
    tc::mma_sync(lo, a, b, lo);
    tc::load_matrix_sync(b, v + 16, channels);
    tc::mma_sync(hi, a, b, hi);
  }
  tc::store_matrix_sync(work + warp * 32, lo, channels, tc::mem_row_major);
  tc::store_matrix_sync(work + warp * 32 + 16, hi, channels, tc::mem_row_major);
  __syncthreads();
  for (int r = 0; r < 16 && first + r < rows; ++r) {
    float& x = out[base + r * stride + tid];
    x = fmaf(x, exact[r], work[r * channels + tid]) * inverse[r];
  }
}
}  // namespace experiment
