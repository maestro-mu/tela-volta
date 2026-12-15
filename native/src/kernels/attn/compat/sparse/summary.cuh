#pragma once
#include <cuda_fp16.h>
#include <math_constants.h>
#include <mma.h>

#include "exact.cuh"

namespace tela::attn::compat::sparse {
namespace tc = nvcuda::wmma;

constexpr int channels = 128, max_width = 496;

struct Summary {
  const __half* key;       // [heads, width, 128]
  const __half* value;
  const float* bias;       // [heads, width], natural log
  const unsigned* skip;    // [heads, tiles, ceil(tiles/32)]
  int tiles, width;
};

template<bool maximum>
__device__ __forceinline__ float reduce(float x) {
#pragma unroll
  for (int offset = 16; offset; offset /= 2) {
    const float other = __shfl_xor_sync(0xffffffff, x, offset);
    if constexpr (maximum) x = fmaxf(x, other);
    else x += other;
  }
  return x;
}


template<bool diagnostics>
__device__ __forceinline__ void combine_rows(const __half* q, Summary s, const int* count,
                                                   float* out, float* lse, int rows, float scale,
                                                   tela::attn::compat::Execution e, const int* ks,
                                                   const float* relative, int first, int h, float* work,
                                                   __half* probability, bool reuse) {
  const int stride = e.shape.heads * channels;
  const int id = h * s.tiles + first / 64;
  if (first >= rows || count[id] == s.tiles) return;  // Includes all sink queries.
  const int tid = int(threadIdx.x), warp = tid / 32, lane = tid % 32;
  const int base = first * stride + h * channels;
  const int width = s.width, offset = h * width;
  const unsigned* bits = s.skip + id * ((s.tiles + 31) / 32);
  const int pitch = reuse ? width*2 : width;
  __shared__ float offsets[max_width];
  if (reuse)
    for (int j = tid; j < width; j += 128) offsets[j] = s.bias[offset+j];
  __shared__ float exact[16], inverse[16];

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
        float bias = reuse ? offsets[t] : s.bias[offset+t];
        z = shift ? restore_score(dot, scale, shift, e.admission) + bias
                  : fmaf(dot, scale, bias);
        if (!isfinite(z)) {
          atomicOr(e.admission, unsigned(tela::attn::compat::arithmetic_overflow));
          z = 0;
        }
      }
      logits[j] = z;
      top = fmaxf(top, logits[j]);
    }
    top = reduce<true>(top);
    __syncwarp();
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int t = 32 * j + lane;
      if (t < width) {
        const float p = expf(logits[j] - top);

        probability[r * pitch + t] = __float2half_rn(p * pv::scale);
        sum += p;
        if constexpr (diagnostics)
          error += fabsf(p - pv::rounded(p)) +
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

  tc::fragment<tc::accumulator, 16, 16, 16, float> lo, hi;
  tc::fill_fragment(lo, 0.f);
  tc::fill_fragment(hi, 0.f);
  for (int k = 0; k < width; k += 16) {
    tc::fragment<tc::matrix_a, 16, 16, 16, __half, tc::row_major> a;
    tc::fragment<tc::matrix_b, 16, 16, 16, __half, tc::row_major> b;
    const auto* v = s.value + (offset + k) * channels + warp * 32;
    tc::load_matrix_sync(a, probability + k, pitch);
    tc::load_matrix_sync(b, v, channels);
    tc::mma_sync(lo, a, b, lo);
    tc::load_matrix_sync(b, v + 16, channels);
    tc::mma_sync(hi, a, b, hi);
  }
  __syncthreads();
  tc::store_matrix_sync(work + warp * 32, lo, channels, tc::mem_row_major);
  tc::store_matrix_sync(work + warp * 32 + 16, hi, channels, tc::mem_row_major);
  __syncthreads();
  for (int r = 0; r < 16 && first + r < rows; ++r) {
    float& x = out[base + r * stride + tid];
    x = fmaf(x, exact[r], work[r * channels + tid] * pv::inverse) * inverse[r];
  }
}

template<bool diagnostics, bool reuse>
__global__ __launch_bounds__(128) void apply(const __half* q, Summary s, const int* count,
    float* out, float* lse, int rows, float scale, tela::attn::compat::Execution e,
    const int* ks, const float* relative, bool fused_exact) {
  if (fused_exact && !tela::attn::compat::scaled(e,0,blockIdx.y)) return;
  extern __shared__ __align__(32) float scores[];
  auto* p = reinterpret_cast<__half*>(scores+(reuse ? 0 : 16*max_width));
  combine_rows<diagnostics>(q,s,count,out,lse,rows,scale,e,ks,relative,blockIdx.x*16,blockIdx.y,scores,p,reuse);
}

__global__ __launch_bounds__(128) void fused(FloatSparse::DirectParams p, tela::attn::compat::Execution e,
    Routing map, Schedule plan, Summary s, const int* ks) {
  const int2 coord = plan.tile();
  if (tela::attn::compat::scaled(e,0,coord.y)) return;
  extern __shared__ __align__(32) float scores[];
  static_assert(sizeof(FloatSparse::SharedStorage) <= 16*max_width*sizeof(float));
  auto& shared = *reinterpret_cast<FloatSparse::SharedStorage*>(scores);
  FloatSparse{}.operator()<true>(p,shared,coord);
  const int tid = threadIdx.x, first = coord.x*64;
  if (tid < 64 && first+tid < e.keys)
    e.lse[coord.y*e.keys+first+tid] = shared.mi[tid]*0.6931471805599453f + logf(shared.s_prime[tid]);
  if (!tid) atomicAdd(map.written+coord.y,1u);
  for (int j = 0; j < 64; j += 16) {
    __syncthreads();
    combine_rows<false>(e.memory.half_q,s,map.counts,e.memory.out,e.lse,e.keys,e.scale,e,ks,nullptr,
                        first+j,coord.y,scores,reinterpret_cast<__half*>(scores),true);
  }
}
}  // namespace tela::attn::compat::sparse
