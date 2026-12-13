#include "core/check.h"
#include "core/math.h"
#include "kernels/conv/conv.h"

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace tela::conv {
namespace {

template <Format format>
__global__ void prepare_weight_kernel(const __half* w, const __half* bias, int c, int t_all, int t_begin, Weight out) {
  using Element = std::conditional_t<format == Format::int8, std::int8_t, __half>;
  const int k = blockIdx.x, r = out.r, s = out.s, c_padded = out.c;
  const std::size_t taps = std::size_t(out.t) * r * s, per_channel = taps * c_padded;
  const std::size_t source_channel = std::size_t(k) * c;
  float scale = 1.f;
  if constexpr (format == Format::int8) {
    __shared__ float peak[32];
    float largest = 0.f;
    for (std::size_t i = threadIdx.x; i < taps * c; i += blockDim.x) {
      const std::size_t tap = i / c, channel = i % c;
      largest = fmaxf(largest, fabsf(__half2float(w[((source_channel + channel) * t_all + t_begin) * r * s + tap])));
    }
    for (int offset = 16; offset > 0; offset /= 2) largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
    if (threadIdx.x % 32 == 0) peak[threadIdx.x / 32] = largest;
    __syncthreads();
    largest = 0.f;
    for (int i = 0; i < blockDim.x / 32; ++i) largest = fmaxf(largest, peak[i]);
    scale = largest / 127.f;
    if (threadIdx.x == 0) out.scale[k] = scale;
  }
  if (threadIdx.x == 0) out.bias[k] = bias ? __half2float(bias[k]) : 0.f;
  for (std::size_t i = threadIdx.x; i < per_channel; i += blockDim.x) {
    const std::size_t tap = i / c_padded, channel = i % c_padded;
    float value = 0.f;
    if (channel < std::size_t(c)) value = __half2float(w[((source_channel + channel) * t_all + t_begin) * r * s + tap]);
    Element* code = static_cast<Element*>(out.codes) + std::size_t(k) * per_channel + i;
    if constexpr (format == Format::int8)
      *code = scale > 0.f ? std::int8_t(fminf(127.f, fmaxf(-127.f, rintf(value / scale)))) : std::int8_t(0);
    else
      *code = __float2half_rn(value);
  }
}

__global__ void prepare_weight_rot_kernel(const __half* w, const __half* bias, int c, int t_all, int t_begin, Weight out) {
  __shared__ float buf[256];
  __shared__ float peak[8];
  __shared__ float s_scale;
  const int k = blockIdx.x, r = out.r, s = out.s, tid = threadIdx.x;
  const int block_c = c < 256 ? c : 256;
  const std::size_t taps = std::size_t(out.t) * r * s, per_channel = taps * c;
  const std::size_t source_channel = std::size_t(k) * c;
  const float inv_sqrt = rsqrtf(float(block_c));

  auto fwht_block = [&](std::size_t tap, int c0) {
    if (tid < block_c) buf[tid] = __half2float(w[((source_channel + c0 + tid) * t_all + t_begin) * r * s + tap]);
    __syncthreads();
    for (int stride = 1; stride < block_c; stride <<= 1) {
      if (tid < block_c / 2) {
        const int i = (tid / stride) * (2 * stride) + (tid % stride);
        const float a = buf[i], b = buf[i + stride];
        buf[i] = a + b, buf[i + stride] = a - b;
      }
      __syncthreads();
    }
  };

  float largest = 0.f;
  for (std::size_t tap = 0; tap < taps; ++tap) {
    for (int c0 = 0; c0 < c; c0 += block_c) {
      fwht_block(tap, c0);
      if (tid < block_c) largest = fmaxf(largest, fabsf(buf[tid] * inv_sqrt));
      __syncthreads();
    }
  }
  for (int offset = 16; offset > 0; offset /= 2) largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
  if (tid % 32 == 0) peak[tid / 32] = largest;
  __syncthreads();
  if (tid == 0) {
    largest = 0.f;
    for (int i = 0; i < blockDim.x / 32; ++i) largest = fmaxf(largest, peak[i]);
    s_scale = largest / 127.f;
    out.scale[k] = s_scale;
    out.bias[k] = bias ? __half2float(bias[k]) : 0.f;
  }
  __syncthreads();

  const float scale = s_scale;
  std::int8_t* codes = static_cast<std::int8_t*>(out.codes) + std::size_t(k) * per_channel;
  for (std::size_t tap = 0; tap < taps; ++tap) {
    for (int c0 = 0; c0 < c; c0 += block_c) {
      fwht_block(tap, c0);
      if (tid < block_c) {
        const float value = buf[tid] * inv_sqrt;
        codes[tap * c + c0 + tid] =
            scale > 0.f ? std::int8_t(fminf(127.f, fmaxf(-127.f, rintf(value / scale)))) : std::int8_t(0);
      }
      __syncthreads();
    }
  }
}

}

std::size_t weight_bytes(Format format, int k, int t, int r, int s, int c) {
  const bool is_int8 = is_int8_format(format);
  const std::size_t codes = std::size_t(k) * t * r * s * c * (is_int8 ? 1 : 2);
  const std::size_t vector = round_up(std::size_t(k) * sizeof(float), 16);
  return round_up(codes, 16) + (is_int8 ? vector : 0) + vector;
}

Weight weight_at(Format format, void* memory, int k, int t, int r, int s, int c) {
  const bool is_int8 = is_int8_format(format);
  const std::size_t codes = round_up(std::size_t(k) * t * r * s * c * (is_int8 ? 1 : 2), 16);
  const std::size_t vector = round_up(std::size_t(k) * sizeof(float), 16);
  auto* base = static_cast<std::byte*>(memory);
  Weight w{.codes = base, .scale = nullptr, .bias = nullptr, .k = k, .t = t, .r = r, .s = s, .c = c};
  if (is_int8) {
    w.scale = reinterpret_cast<float*>(base + codes);
    w.bias = reinterpret_cast<float*>(base + codes + vector);
  } else {
    w.bias = reinterpret_cast<float*>(base + codes);
  }
  return w;
}

void prepare_weight(Format format, const __half* w, const __half* bias, int k, int c, int t, int r, int s, int t_begin,
                    const Weight& out, cudaStream_t stream) {
  TELA_CHECK(t_begin >= 0 && t_begin < t && out.k == k && out.r == r && out.s == s && out.t == t - t_begin && out.c >= c,
           "prepare_weight: the output weight's extents do not match the stored weight");
  const bool rot_ok = (c >= 16 && c <= 256 && (c & (c - 1)) == 0) || (c > 256 && c % 256 == 0);
  TELA_CHECK(format != Format::int8_rot || (out.c == c && rot_ok),
           "prepare_weight: int8_rot requires power-of-2 channels in [16, 256] or multiple of 256");
  if (k <= 0) return;
  if (format == Format::int8_rot) prepare_weight_rot_kernel<<<k, 256, 0, stream>>>(w, bias, c, t, t_begin, out);
  else if (format == Format::int8) prepare_weight_kernel<Format::int8><<<k, 256, 0, stream>>>(w, bias, c, t, t_begin, out);
  else prepare_weight_kernel<Format::fp16><<<k, 256, 0, stream>>>(w, bias, c, t, t_begin, out);
  CUDA_CHECK(cudaGetLastError());
}

}
