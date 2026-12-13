#include "models/qwen3vl/kernels/qwen3vl_kernels.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/reduce.cuh"
#include "kernels/linear/convrot.cuh"
#include "kernels/linear/input.cuh"
#include "kernels/linear/nvfp4_format.h"
#include "models/qwen3vl/qwen3vl.h"

#include <stdexcept>
#include <string>

namespace tela::text_encoder {
namespace {

constexpr int k_block_threads = 256;

template <bool Stream>
__device__ __forceinline__ float load16_ss(const float* src, std::uint64_t pf, float (&v)[16]) {
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float4 f;
    if constexpr (Stream) {
      const uint4 raw = l2::ld_stream<l2::Evict::first>(src + i * 4, pf);
      f = *reinterpret_cast<const float4*>(&raw);
    } else {
      f = *reinterpret_cast<const float4*>(src + i * 4);
    }
    v[4 * i + 0] = f.x, v[4 * i + 1] = f.y, v[4 * i + 2] = f.z, v[4 * i + 3] = f.w;
    ss = fmaf(f.x, f.x, fmaf(f.y, f.y, fmaf(f.z, f.z, fmaf(f.w, f.w, ss))));
  }
  return ss;
}

__device__ __forceinline__ void rms_scale16_bf16(const float (&v)[16], const __nv_bfloat16* weight, float inv,
                                                 std::uint64_t pl, uint4& o0, uint4& o1) {
  const uint4 w0 = l2::ld_cached<l2::Evict::last>(weight, pl);
  const uint4 w1 = l2::ld_cached<l2::Evict::last>(weight + 8, pl);
  const auto *wp0 = reinterpret_cast<const __nv_bfloat162*>(&w0), *wp1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
  auto *op0 = reinterpret_cast<__nv_bfloat162*>(&o0), *op1 = reinterpret_cast<__nv_bfloat162*>(&o1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f0 = __bfloat1622float2(wp0[i]), f1 = __bfloat1622float2(wp1[i]);
    op0[i] = __floats2bfloat162_rn(v[2 * i] * inv * f0.x, v[2 * i + 1] * inv * f0.y);
    op1[i] = __floats2bfloat162_rn(v[8 + 2 * i] * inv * f1.x, v[8 + 2 * i + 1] * inv * f1.y);
  }
}

__device__ __forceinline__ void rms_scale16_rot(float (&v)[16], const __nv_bfloat16* weight, float inv,
                                                std::uint64_t pl, float* smem_rot, int t, unsigned half_mask) {
  uint4 o0, o1;
  rms_scale16_bf16(v, weight, inv, pl, o0, o1);
  const auto *op0 = reinterpret_cast<const __nv_bfloat162*>(&o0), *op1 = reinterpret_cast<const __nv_bfloat162*>(&o1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 n0 = __bfloat1622float2(op0[i]), n1 = __bfloat1622float2(op1[i]);
    v[2 * i] = n0.x, v[2 * i + 1] = n0.y, v[8 + 2 * i] = n1.x, v[8 + 2 * i + 1] = n1.y;
  }
  linear::rotate_group16(v, smem_rot, t, half_mask);
}

__device__ __forceinline__ void quant16_store(const float (&v)[16], float inv_s, std::int8_t* dst, std::uint64_t pf) {
  std::int8_t out[16];
#pragma unroll
  for (int j = 0; j < 16; ++j)
    out[j] = static_cast<std::int8_t>(fminf(127.0f, fmaxf(-127.0f, rintf(v[j] * inv_s))));
  l2::st16<l2::Evict::first>(dst, *reinterpret_cast<const uint4*>(out), pf);
}

// Hidden/512 warps = Hidden/256 half-warps; single pass over FP32 h, 0 register spills.
template <int Hidden>
__global__ void __launch_bounds__(Hidden / 16, 4)
rms_norm_quantize_int8_kernel(const float* __restrict__ x, const __nv_bfloat16* __restrict__ weight, float eps,
                              std::int8_t* __restrict__ codes, float* __restrict__ scale) {
  static_assert(Hidden % 512 == 0);
  constexpr int k_warps = Hidden / 512, k_hw = k_warps * 2;
  __shared__ float warp_red[k_warps];
  __shared__ float scratch[k_hw * linear::k_convrot_group16_smem_stride];

  const int row = int(blockIdx.x), tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int sub = lane >> 4, t = lane & 15, hw = warp * 2 + sub, col = hw * 256 + 16 * t;
  const unsigned half_mask = (sub == 0) ? 0x0000ffffu : 0xffff0000u;
  const std::uint64_t pf = l2::policy<l2::Evict::first>(), pl = l2::policy<l2::Evict::last>();

  float v[16];
  const float tot =
      kernels::block_reduce_sum<Hidden / 16>(load16_ss<true>(x + std::size_t(row) * Hidden + col, pf, v), warp_red);
  const float inv = rsqrtf(tot * (1.0f / float(Hidden)) + eps);
  rms_scale16_rot(v, weight + col, inv, pl, scratch + hw * linear::k_convrot_group16_smem_stride, t, half_mask);

  float peak = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) peak = fmaxf(peak, fabsf(v[j]));
  const float top = fmaxf(kernels::block_reduce_max<Hidden / 16>(peak, warp_red), 1e-30f);
  if (tid == 0) scale[row] = top / 127.0f;
  quant16_store(v, 127.0f / top, codes + std::size_t(row) * Hidden + col, pf);
}

// 8 warps = 16 half-warps generic fallback for any hidden % 256 == 0, 17.5 KB SMEM, 0 spills.
__global__ void __launch_bounds__(k_block_threads, 2)
rms_norm_quantize_int8_generic_kernel(const float* __restrict__ x, const __nv_bfloat16* __restrict__ weight, int hidden,
                                      float eps, std::int8_t* __restrict__ codes, float* __restrict__ scale) {
  constexpr int k_warps = 8, k_hw = k_warps * 2;
  __shared__ float warp_red[k_warps];
  __shared__ float scratch[k_hw * linear::k_convrot_group16_smem_stride];

  const int row = int(blockIdx.x), tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int sub = lane >> 4, t = lane & 15, local_hw = warp * 2 + sub, num_hw = hidden >> 8;
  const unsigned half_mask = (sub == 0) ? 0x0000ffffu : 0xffff0000u;
  const std::uint64_t pf = l2::policy<l2::Evict::first>(), pl = l2::policy<l2::Evict::last>();
  const float* row_base = x + std::size_t(row) * hidden;

  float ss = 0.0f;
  for (int c = tid * 4; c < hidden; c += k_block_threads * 4) {
    const float4 f = *reinterpret_cast<const float4*>(row_base + c);
    ss = fmaf(f.x, f.x, fmaf(f.y, f.y, fmaf(f.z, f.z, fmaf(f.w, f.w, ss))));
  }
  const float inv = rsqrtf(kernels::block_reduce_sum<k_block_threads>(ss, warp_red) * (1.0f / float(hidden)) + eps);
  float* smem_rot = scratch + local_hw * linear::k_convrot_group16_smem_stride;

  float peak = 0.0f;
  for (int base_hw = 0; base_hw < num_hw; base_hw += k_hw) {
    if (const int hw = base_hw + local_hw; hw < num_hw) {
      const int col = hw * 256 + 16 * t;
      float v[16];
      (void)load16_ss<false>(row_base + col, pf, v);
      rms_scale16_rot(v, weight + col, inv, pl, smem_rot, t, half_mask);
#pragma unroll
      for (int j = 0; j < 16; ++j) peak = fmaxf(peak, fabsf(v[j]));
    }
  }
  const float top = fmaxf(kernels::block_reduce_max<k_block_threads>(peak, warp_red), 1e-30f), inv_s = 127.0f / top;
  if (tid == 0) scale[row] = top / 127.0f;

  for (int base_hw = 0; base_hw < num_hw; base_hw += k_hw) {
    if (const int hw = base_hw + local_hw; hw < num_hw) {
      const int col = hw * 256 + 16 * t;
      float v[16];
      (void)load16_ss<false>(row_base + col, pf, v);
      rms_scale16_rot(v, weight + col, inv, pl, smem_rot, t, half_mask);
      quant16_store(v, inv_s, codes + std::size_t(row) * hidden + col, pf);
    }
  }
}

// Hidden/512 warps x 16 elems = Hidden; single pass over FP32 h, 0 register spills.
template <int Hidden>
__global__ void __launch_bounds__(Hidden / 16, 4)
rms_norm_f32_to_bf16_kernel(const float* __restrict__ x, const __nv_bfloat16* __restrict__ weight, float eps,
                            __nv_bfloat16* __restrict__ out) {
  static_assert(Hidden % 512 == 0);
  constexpr int k_warps = Hidden / 512;
  __shared__ float warp_red[k_warps];

  const int row = int(blockIdx.x), tid = int(threadIdx.x), col = tid * 16;
  const std::uint64_t pf = l2::policy<l2::Evict::first>(), pl = l2::policy<l2::Evict::last>();

  float v[16];
  const float tot =
      kernels::block_reduce_sum<Hidden / 16>(load16_ss<true>(x + std::size_t(row) * Hidden + col, pf, v), warp_red);
  uint4 o0, o1;
  rms_scale16_bf16(v, weight + col, rsqrtf(tot * (1.0f / float(Hidden)) + eps), pl, o0, o1);
  __nv_bfloat16* row_out = out + std::size_t(row) * Hidden + col;
  l2::st16<l2::Evict::first>(row_out, o0, pf);
  l2::st16<l2::Evict::first>(row_out + 8, o1, pf);
}

__global__ void __launch_bounds__(k_block_threads, 4)
rms_norm_f32_to_bf16_generic_kernel(const float* __restrict__ x, const __nv_bfloat16* __restrict__ weight, int hidden,
                                    float eps, __nv_bfloat16* __restrict__ out) {
  constexpr int k_warps = 8;
  __shared__ float warp_red[k_warps];

  const int row = int(blockIdx.x), tid = int(threadIdx.x);
  const std::uint64_t pf = l2::policy<l2::Evict::first>(), pl = l2::policy<l2::Evict::last>();
  const float* row_base = x + std::size_t(row) * hidden;
  __nv_bfloat16* out_base = out + std::size_t(row) * hidden;

  float ss = 0.0f;
  for (int col = tid * 16; col < hidden; col += k_block_threads * 16) {
    float tmp[16];
    ss += load16_ss<false>(row_base + col, pf, tmp);
  }
  const float inv = rsqrtf(kernels::block_reduce_sum<k_block_threads>(ss, warp_red) * (1.0f / float(hidden)) + eps);

  for (int col = tid * 16; col < hidden; col += k_block_threads * 16) {
    float v[16];
    (void)load16_ss<false>(row_base + col, pf, v);
    uint4 o0, o1;
    rms_scale16_bf16(v, weight + col, inv, pl, o0, o1);
    l2::st16<l2::Evict::first>(out_base + col, o0, pf);
    l2::st16<l2::Evict::first>(out_base + col + 8, o1, pf);
  }
}

__global__ void accumulate_col_sq_bf16_kernel(const __nv_bfloat16* __restrict__ x, int rows, int cols,
                                              double* __restrict__ sum_sq) {
  const int col = int(blockIdx.x) * k_block_threads + int(threadIdx.x);
  if (col >= cols) return;
  double acc = 0.0;
  for (int r = 0; r < rows; ++r) {
    const double v = double(__bfloat162float(x[std::size_t(r) * cols + col]));
    acc += v * v;
  }
  sum_sq[col] += acc;
}

template <bool kHadamard16>
__global__ void __launch_bounds__(k_block_threads)
dequantize_coded_nvfp4_kernel(const std::uint8_t* __restrict__ codes, const std::uint32_t* __restrict__ packed_sfs,
                              const float* __restrict__ row_s2, float* __restrict__ out, int cols, int s_stride) {
  const int row = int(blockIdx.x);
  const int blocks_per_row = cols / linear::nvfp4::k_block_elems;
  const float s2 = row_s2[row];
  const std::uint8_t* row_codes = codes + std::size_t(row) * (cols >> 1);
  float* row_out = out + std::size_t(row) * cols;
  for (int b = int(threadIdx.x); b < blocks_per_row; b += k_block_threads) {
    const std::uint32_t sf_word = packed_sfs[std::size_t(b >> 2) * s_stride + row];
    const float eff = linear::nvfp4::decode_ue4m3(static_cast<std::uint8_t>((sf_word >> (8 * (b & 3))) & 0xFFu)) * s2;
    const uint2 raw = *reinterpret_cast<const uint2*>(row_codes + std::size_t(b) * 8);
    float v[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const auto b0 = static_cast<std::uint8_t>((raw.x >> (8 * j)) & 0xFFu);
      const auto b1 = static_cast<std::uint8_t>((raw.y >> (8 * j)) & 0xFFu);
      v[2 * j] = linear::nvfp4::decode_e2m1(linear::nvfp4::unpack_e2m1_lo(b0)) * eff;
      v[2 * j + 1] = linear::nvfp4::decode_e2m1(linear::nvfp4::unpack_e2m1_hi(b0)) * eff;
      v[8 + 2 * j] = linear::nvfp4::decode_e2m1(linear::nvfp4::unpack_e2m1_lo(b1)) * eff;
      v[8 + 2 * j + 1] = linear::nvfp4::decode_e2m1(linear::nvfp4::unpack_e2m1_hi(b1)) * eff;
    }
    if constexpr (kHadamard16) linear::nvfp4::hadamard16(v);
    auto* dst4 = reinterpret_cast<float4*>(row_out + std::size_t(b) * linear::nvfp4::k_block_elems);
#pragma unroll
    for (int i = 0; i < 4; ++i) dst4[i] = make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
  }
}

template <bool kHadamard16>
__global__ void __launch_bounds__(k_block_threads)
dequantize_coded_mxfp8_kernel(const std::uint8_t* __restrict__ codes, const std::uint16_t* __restrict__ packed_sfs,
                              float* __restrict__ out, int cols, int s_stride) {
  const int row = int(blockIdx.x);
  const int blocks32 = cols / linear::nvfp4::k_mxfp8_block;
  const std::uint8_t* row_codes = codes + std::size_t(row) * cols;
  float* row_out = out + std::size_t(row) * cols;
  for (int b = int(threadIdx.x); b < blocks32; b += k_block_threads) {
    const std::uint16_t sf_pair = packed_sfs[std::size_t(b >> 1) * s_stride + row];
    const std::uint8_t sf = static_cast<std::uint8_t>((b & 1) ? (sf_pair >> 8) : (sf_pair & 0xFFu));
    const float eff = linear::nvfp4::decode_ue8m0(sf);
    const std::uint8_t* src = row_codes + std::size_t(b) * linear::nvfp4::k_mxfp8_block;
    float* dst = row_out + std::size_t(b) * linear::nvfp4::k_mxfp8_block;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const uint4 raw = *reinterpret_cast<const uint4*>(src + half * 16);
      const auto* bytes = reinterpret_cast<const std::uint8_t*>(&raw);
      float v[16];
#pragma unroll
      for (int j = 0; j < 16; ++j) v[j] = linear::nvfp4::decode_e4m3(bytes[j]) * eff;
      if constexpr (kHadamard16) linear::nvfp4::hadamard16(v);
      auto* dst4 = reinterpret_cast<float4*>(dst + half * 16);
#pragma unroll
      for (int i = 0; i < 4; ++i) dst4[i] = make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
    }
  }
}

__global__ void __launch_bounds__(k_block_threads)
dual_swiglu_f32_to_bf16_kernel(const float* __restrict__ gate_up, __nv_bfloat16* __restrict__ out, int rows,
                               int half_cols) {
  const int vecs_per_row = half_cols / 4;
  const std::size_t total = std::size_t(rows) * vecs_per_row;
  const std::size_t i = std::size_t(blockIdx.x) * k_block_threads + threadIdx.x;
  if (i >= total) return;
  const int r = static_cast<int>(i / vecs_per_row);
  const int v = static_cast<int>(i % vecs_per_row);
  const float* row_base = gate_up + std::size_t(r) * (2 * half_cols);
  const float4 g = reinterpret_cast<const float4*>(row_base)[v];
  const float4 u = reinterpret_cast<const float4*>(row_base + half_cols)[v];
  uint2 packed;
  auto* op = reinterpret_cast<__nv_bfloat162*>(&packed);
  op[0] = __floats2bfloat162_rn(linear::swiglu(g.x, u.x), linear::swiglu(g.y, u.y));
  op[1] = __floats2bfloat162_rn(linear::swiglu(g.z, u.z), linear::swiglu(g.w, u.w));
  reinterpret_cast<uint2*>(out + std::size_t(r) * half_cols)[v] = packed;
}

__global__ void add_residual_bf16_kernel(float* h, const __nv_bfloat16* delta, std::size_t vecs) {
  const std::size_t i = std::size_t(blockIdx.x) * k_block_threads + threadIdx.x;
  if (i >= vecs) return;
  auto* hp = reinterpret_cast<float4*>(h);
  const auto* dp = reinterpret_cast<const uint2*>(delta);
  float4 a = hp[i];
  const uint2 du = dp[i];
  const auto* b = reinterpret_cast<const __nv_bfloat162*>(&du);
  const float2 d0 = __bfloat1622float2(b[0]), d1 = __bfloat1622float2(b[1]);
  a.x += d0.x;
  a.y += d0.y;
  a.z += d1.x;
  a.w += d1.y;
  hp[i] = a;
}

__global__ void to_bf16_kernel(const float* h, __nv_bfloat16* out, std::size_t vecs) {
  const std::size_t i = std::size_t(blockIdx.x) * k_block_threads + threadIdx.x;
  if (i >= vecs) return;
  const float4 a = reinterpret_cast<const float4*>(h)[i];
  uint2 packed;
  auto* op = reinterpret_cast<__nv_bfloat162*>(&packed);
  op[0] = __floats2bfloat162_rn(a.x, a.y);
  op[1] = __floats2bfloat162_rn(a.z, a.w);
  reinterpret_cast<uint2*>(out)[i] = packed;
}

__device__ __forceinline__ std::uint32_t unpack_w4x4_to_i8x4(std::uint32_t nib4, float step, float lo) {
  auto deq = [&](int shift) -> std::uint32_t {
    const float q = __uint_as_float(0x4B000000u | ((nib4 >> shift) & 0xFu)) - 8388608.0f;
    const int v = max(-127, min(127, __float2int_rn(fmaf(q, step, lo))));
    return static_cast<std::uint32_t>(v);
  };
  const std::uint32_t b01 = __byte_perm(deq(0), deq(4), 0x0040u);
  const std::uint32_t b23 = __byte_perm(deq(8), deq(12), 0x0040u);
  return __byte_perm(b01, b23, 0x5410u);
}

__global__ void __launch_bounds__(k_block_threads)
unpack_w4g32_kernel(const std::uint32_t* __restrict__ codes, const std::uint16_t* __restrict__ params,
                    std::size_t chunks, uint2* __restrict__ out) {
  const std::size_t tid = std::size_t(blockIdx.x) * k_block_threads + threadIdx.x;
  if (tid >= chunks) return;
  const std::uint32_t packed = codes[tid];
  const std::uint16_t prm = params[tid >> 2];
  const float lo = float(static_cast<std::int8_t>(prm & 0xFFu));
  const float step = float(prm >> 8) * (1.0f / 15.0f);
  out[tid] = make_uint2(unpack_w4x4_to_i8x4(packed, step, lo), unpack_w4x4_to_i8x4(packed >> 16, step, lo));
}

__global__ void __launch_bounds__(k_block_threads)
unpack_w4g32_vec4_kernel(const uint2* __restrict__ codes, const std::uint16_t* __restrict__ params,
                         std::size_t halves, uint4* __restrict__ out) {
  const std::size_t t = std::size_t(blockIdx.x) * k_block_threads + threadIdx.x;
  if (t >= halves) return;
  const uint2 pk = __ldg(codes + t);
  const std::uint16_t prm = __ldg(params + (t >> 1));
  const float lo = float(static_cast<std::int8_t>(prm & 0xFFu));
  const float step = float(prm >> 8) * (1.0f / 15.0f);
  out[t] = make_uint4(unpack_w4x4_to_i8x4(pk.x, step, lo), unpack_w4x4_to_i8x4(pk.x >> 16, step, lo),
                      unpack_w4x4_to_i8x4(pk.y, step, lo), unpack_w4x4_to_i8x4(pk.y >> 16, step, lo));
}

__global__ void __launch_bounds__(k_head_dim)
reduce_prompt_attn_kernel(const __nv_bfloat16* __restrict__ clip_qkv, const __nv_bfloat16* __restrict__ prefix_k,
                          int cached_rows, int prompt_begin, int q_stride, int q_samples, int q_heads, int kv_heads,
                          float* __restrict__ out_attn) {
  const int q_idx = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;
  const int q_row = prompt_begin + q_idx * q_stride;
  const int kv_h = h / (q_heads / kv_heads);
  const int max_k = cached_rows + q_row;
  const int qkv_rows = (q_heads + 2 * kv_heads) * k_head_dim;

  const float scale = rsqrtf(float(k_head_dim));
  const float qv = __bfloat162float(clip_qkv[std::size_t(q_row) * qkv_rows + h * k_head_dim + d]) * scale;
  const __nv_bfloat16* pk_head = prefix_k + std::size_t(kv_h) * cached_rows * k_head_dim;
  const __nv_bfloat16* ck_base = clip_qkv + (q_heads + kv_h) * k_head_dim;

  __shared__ float warp_sum[4];
  auto dot_key = [&](int k) -> float {
    const float kv = (k < cached_rows)
                         ? __bfloat162float(pk_head[std::size_t(k) * k_head_dim + d])
                         : __bfloat162float(ck_base[std::size_t(k - cached_rows) * qkv_rows + d]);
    float s = qv * kv;
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if ((d & 31) == 0) warp_sum[d >> 5] = s;
    __syncthreads();
    float tot = 0.0f;
    if (d < 4) tot = warp_sum[d];
    if (d < 32) {
      tot += __shfl_xor_sync(0xffffffffu, tot, 2);
      tot += __shfl_xor_sync(0xffffffffu, tot, 1);
      if (d == 0) warp_sum[0] = tot;
    }
    __syncthreads();
    return warp_sum[0];
  };

  float m = -1e30f, l = 0.0f;
  for (int k = 0; k <= max_k; ++k) {
    const float s = dot_key(k);
    const float m_new = fmaxf(m, s);
    l = l * expf(m - m_new) + expf(s - m_new);
    m = m_new;
  }
  const float inv_norm = (l > 0.0f) ? (1.0f / (l * float(q_samples * q_heads))) : 0.0f;
  for (int k = 0; k <= max_k; ++k) {
    const float s = dot_key(k);
    if (d == 0) atomicAdd(&out_attn[k], expf(s - m) * inv_norm);
  }
}

}

template <class FastFn, class GenericFn>
void dispatch_hidden(int hidden, FastFn&& fast, GenericFn&& generic) {
  switch (hidden) {
    case 2048: fast.template operator()<2048>(); break;
    case 2560: fast.template operator()<2560>(); break;
    case 3584: fast.template operator()<3584>(); break;
    case 4096: fast.template operator()<4096>(); break;
    case 5120: fast.template operator()<5120>(); break;
    default: generic(); break;
  }
}

linear::Coded rms_norm_quantize_int8(const float* h, const __nv_bfloat16* weight, int rows, int hidden, float eps,
                                     void* memory, cudaStream_t stream) {
  if (hidden <= 0 || (hidden % 256) != 0)
    throw std::invalid_argument("rms_norm_quantize_int8: hidden must be a positive multiple of 256, got " +
                                std::to_string(hidden));
  const linear::int8::CodedBuf out = linear::int8::coded_at(memory, rows, hidden);
  if (rows > 0) {
    dispatch_hidden(
        hidden,
        [&]<int H>() { rms_norm_quantize_int8_kernel<H><<<rows, H / 16, 0, stream>>>(h, weight, eps, out.codes, out.scale); },
        [&] { rms_norm_quantize_int8_generic_kernel<<<rows, k_block_threads, 0, stream>>>(h, weight, hidden, eps, out.codes, out.scale); });
    CUDA_CHECK(cudaGetLastError());
  }
  return out.view();
}

void rms_norm_f32_to_bf16(const float* h, const __nv_bfloat16* weight, int rows, int hidden, float eps,
                          __nv_bfloat16* out, cudaStream_t stream) {
  if (rows <= 0) return;
  if (!h || !weight || !out) throw std::invalid_argument("rms_norm_f32_to_bf16: null pointer");
  if (hidden <= 0 || (hidden % 16) != 0)
    throw std::invalid_argument("rms_norm_f32_to_bf16: hidden must be a positive multiple of 16, got " +
                                std::to_string(hidden));
  dispatch_hidden(
      hidden,
      [&]<int H>() { rms_norm_f32_to_bf16_kernel<H><<<rows, H / 16, 0, stream>>>(h, weight, eps, out); },
      [&] { rms_norm_f32_to_bf16_generic_kernel<<<rows, k_block_threads, 0, stream>>>(h, weight, hidden, eps, out); });
  CUDA_CHECK(cudaGetLastError());
}

namespace detail {

void accumulate_col_sq_bf16(const __nv_bfloat16* x, int rows, int cols, double* sum_sq, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  accumulate_col_sq_bf16_kernel<<<blocks_for(cols, k_block_threads), k_block_threads, 0, stream>>>(x, rows, cols, sum_sq);
  CUDA_CHECK(cudaGetLastError());
}

void dequantize_nvfp4_coded_f32(const linear::Coded& x, linear::Path path, float* out, cudaStream_t stream) {
  if (x.rows <= 0) return;
  if (!x.codes || !x.block_scale || !out || (path == linear::Path::base && !x.scale))
    throw std::invalid_argument("dequantize_nvfp4_coded_f32: null pointer");
  const auto* codes = static_cast<const std::uint8_t*>(x.codes);
  auto launch = [&]<bool H16>() {
    if (path == linear::Path::w4a8) {
      const int s_stride = x.scale_stride > 0 ? x.scale_stride : linear::nvfp4::mxfp8_scale_stride(x.rows);
      dequantize_coded_mxfp8_kernel<H16><<<x.rows, k_block_threads, 0, stream>>>(
          codes, reinterpret_cast<const std::uint16_t*>(x.block_scale), out, x.cols, s_stride);
    } else {
      const int s_stride = x.scale_stride > 0 ? x.scale_stride : linear::nvfp4::scale_row_stride(x.rows);
      dequantize_coded_nvfp4_kernel<H16><<<x.rows, k_block_threads, 0, stream>>>(
          codes, reinterpret_cast<const std::uint32_t*>(x.block_scale), x.scale, out, x.cols, s_stride);
    }
  };
  if (x.hadamard == linear::nvfp4::k_block_elems) launch.template operator()<true>();
  else launch.template operator()<false>();
  CUDA_CHECK(cudaGetLastError());
}

void dual_swiglu_f32_to_bf16(const float* gate_up, __nv_bfloat16* out, int rows, int half_cols, cudaStream_t stream) {
  if (rows <= 0 || half_cols <= 0) return;
  if (!gate_up || !out || (half_cols % 4) != 0)
    throw std::invalid_argument("dual_swiglu_f32_to_bf16: invalid pointer or half_cols");
  const std::size_t vecs = std::size_t(rows) * (half_cols / 4);
  dual_swiglu_f32_to_bf16_kernel<<<blocks_for(vecs, k_block_threads), k_block_threads, 0, stream>>>(gate_up, out, rows,
                                                                                                    half_cols);
  CUDA_CHECK(cudaGetLastError());
}

}

void add_residual(float* h, const __nv_bfloat16* delta, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  const std::size_t vecs = count / 4;
  add_residual_bf16_kernel<<<blocks_for(vecs, k_block_threads), k_block_threads, 0, stream>>>(h, delta, vecs);
  CUDA_CHECK(cudaGetLastError());
}

void to_bf16(const float* h, __nv_bfloat16* out, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  const std::size_t vecs = count / 4;
  to_bf16_kernel<<<blocks_for(vecs, k_block_threads), k_block_threads, 0, stream>>>(h, out, vecs);
  CUDA_CHECK(cudaGetLastError());
}

void unpack_w4_to_i8(const std::uint8_t* codes, const std::uint16_t* params, int rows, int cols, std::int8_t* out,
                     cudaStream_t stream) {
  const std::size_t chunks = std::size_t(rows) * cols / 8;
  if (chunks == 0) return;
  const bool aligned = ((reinterpret_cast<std::uintptr_t>(codes) | reinterpret_cast<std::uintptr_t>(out)) & 15u) == 0u;
  if ((chunks & 3u) == 0u && aligned) {
    const std::size_t halves = chunks >> 1;
    unpack_w4g32_vec4_kernel<<<blocks_for(halves, k_block_threads), k_block_threads, 0, stream>>>(
        reinterpret_cast<const uint2*>(codes), params, halves, reinterpret_cast<uint4*>(out));
  } else {
    unpack_w4g32_kernel<<<blocks_for(chunks, k_block_threads), k_block_threads, 0, stream>>>(
        reinterpret_cast<const std::uint32_t*>(codes), params, chunks, reinterpret_cast<uint2*>(out));
  }
  CUDA_CHECK(cudaGetLastError());
}

void reduce_prompt_attn(const __nv_bfloat16* clip_qkv, const __nv_bfloat16* prefix_k, int cached_rows, int clip_rows,
                        int prompt_begin, int q_heads, int kv_heads, float* out_attn, cudaStream_t stream) {
  const int prompt_len = clip_rows - prompt_begin;
  if (prompt_len <= 0 || !out_attn) return;
  const int q_stride = div_up(prompt_len, 64);
  const int q_samples = (prompt_len + q_stride - 1) / q_stride;
  dim3 grid(q_samples, q_heads);
  reduce_prompt_attn_kernel<<<grid, k_head_dim, 0, stream>>>(clip_qkv, prefix_k, cached_rows, prompt_begin, q_stride,
                                                             q_samples, q_heads, kv_heads, out_attn);
  CUDA_CHECK(cudaGetLastError());
}

}
