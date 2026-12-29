#include "kernels/linear/compat/w4.h"

#include "kernels/linear/compat/layout.h"
#include "kernels/linear/compat/exponent.cuh"
#include "kernels/common/reduce.cuh"
#include "kernels/linear/blas.h"

#include <cmath>

namespace tela::linear::compat::w4 {
namespace {

using BF = __nv_bfloat16;
constexpr int threads = 256;

struct W4 {
  const unsigned char* packed;
  const __half* scale;
  const BF *smooth, *down, *up;
};

struct Expanded {
  __half *w, *x;
  int *we, *xe;
  float *down, *up, *low;
  float* x_floor;
  int* de;
  void* ws;
};

Expanded carve(Bump& b, a16::Plan p) {
  validate(p.shape);
  const int m = std::min(p.shape.m, p.shape.chunk_rows), n = p.shape.n, k = p.shape.k;
  constexpr auto limit = std::numeric_limits<int>::max() - threads;
  if (k % group || n > limit / k || m > limit / k || m > limit / n || k > limit / rank || p.bf16_output)
    throw std::runtime_error("W4A16: incompatible shape or output type");
  return {b.alloc<__half>(std::size_t(n) * k), b.alloc<__half>(std::size_t(m) * k),
          b.alloc<int>(n), b.alloc<int>(m), b.alloc<float>(rank * k), b.alloc<float>(n * rank),
          b.alloc<float>(m * rank), b.alloc<float>(m), b.alloc<int>(rank), b.alloc(p.workspace_bytes)};
}

__device__ int exponent(float peak, int target) {
  int e = 0;
  if (isfinite(peak) && peak > 0) frexpf(peak, &e);
  return e - target;
}

__device__ __half checked_half(float v, unsigned& bad) {
  const __half h = __float2half_rn(v);
  const float back = __half2float(h);
  if (!isfinite(back)) bad |= a16::overflow;
  if (fabsf(v - back) > fabsf(v) * .001f) bad |= a16::range_loss;
  return h;
}

__global__ void scales(const __half* scale, int* we, int groups, unsigned* status) {
  const int c = blockIdx.x, lane = threadIdx.x;
  float peak = 0;
  for (int i = lane; i < groups; i += 32) {
    const float v = __half2float(scale[c * groups + i]);
    if (!isfinite(v) || v <= 0) atomicOr(status, unsigned(a16::invalid_scale));
    peak = fmaxf(peak, v);
  }
  peak = kernels::warp_reduce_max(peak);
  if (!lane) we[c] = exponent(peak, 12);
}

struct Precision {
  a16::NumericPolicy policy;
  unsigned* warnings;

  __device__ void report(unsigned bad, unsigned* status) const {
    if (bad & a16::range_loss) {
      if (policy == a16::NumericPolicy::diagnostic) atomicOr(warnings, unsigned(a16::range_loss));
      if (policy != a16::NumericPolicy::strict) bad &= ~unsigned(a16::range_loss);
    }
    if (bad) atomicOr(status, bad);
  }
};

__device__ float e4m3(unsigned bits) {
  const unsigned e = bits >> 3;
  return e ? __uint_as_float(((e + 120) << 23) | ((bits & 7) << 20)) : float(bits) * 0x1p-9f;
}

__global__ void unpack(W4 src, const std::uint8_t* local, Expanded dst, int count, int k,
                       Precision precision, unsigned* status) {
  const int i = (blockIdx.x * threads + threadIdx.x) * 8;
  if (i >= count) return;
  const auto v = reinterpret_cast<const unsigned*>(src.packed)[i / 8];
  unsigned bad = 0;
  float s;
  if (local) {
    const unsigned bits = local[i / i16e_group];
    if (bits > 126 || (!bits && v)) bad |= a16::invalid_scale;
    s = e4m3(bits);
  } else {
    s = power_scale(__half2float(src.scale[i / group]), -dst.we[i / k]);
  }
  struct alignas(16) Eight { __half h[8]; };
  Eight out;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int code = int(((v >> (4 * j)) & 15) ^ 8) - 8;
    out.h[j] = checked_half(float(code) * s, bad);
  }
  reinterpret_cast<Eight*>(dst.w)[i / 8] = out;
  if (bad) precision.report(bad, status);
}

__global__ void pack(const float* __restrict__ x, const BF* smooth, Expanded dst, int k, Precision precision, unsigned* status) {
  __shared__ float peaks[threads / 32];
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
  float peak = 0, input_peak = 0, smallest = INFINITY;
  unsigned bad = 0;
  for (int c = tid; c < k; c += threads) {
    const float s = __bfloat162float(smooth[c]), orig = x[row * k + c], v = orig / s;
    if (!(s > 0 && isfinite(s))) bad |= a16::invalid_scale;
    if (!isfinite(orig)) bad |= a16::nonfinite;
    if (!isfinite(v)) bad |= a16::overflow;
    if (orig != 0 && v == 0) atomicOr(status, unsigned(a16::range_loss));
    peak = fmaxf(peak, fabsf(v));
    input_peak = fmaxf(input_peak, fabsf(orig));
    if (orig != 0) smallest = fminf(smallest, fabsf(orig));
  }
  const int e = exponent(kernels::block_reduce_max<threads>(peak, peaks), 11);
  smallest = -kernels::block_reduce_max<threads>(-smallest, peaks);
  input_peak = kernels::block_reduce_max<threads>(input_peak, peaks);
  // Reused by rank GEMM.
  if (!tid) dst.low[row] = input_peak;
  if (!tid) dst.x_floor[row] = smallest;
  if (!tid) dst.xe[row] = e;
  for (int base = (tid / 32) * group; base < k; base += (threads / 32) * group) {
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = base + 32 * j + lane;
      const float z = x[row * k + col] / __bfloat162float(smooth[col]);
      v[j] = power_scale(z, -e);
      if (z != 0 && v[j] == 0) atomicOr(status, unsigned(a16::range_loss));
    }
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float peer = __shfl_xor_sync(0xffffffffu, v[j], d);
        v[j] = (lane & d) ? peer - v[j] : v[j] + peer;
      }
    }
#pragma unroll
    for (int d = 1; d < 8; d *= 2) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (!(j & d)) {
          const float left = v[j], right = v[j + d];
          v[j] = left + right;
          v[j + d] = left - right;
        }
      }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
      dst.x[row * k + base + 32 * j + lane] = checked_half(v[j] * .0625f, bad);
  }
  if (bad) precision.report(bad, status);
}

__global__ void normalize_down(W4 src, Expanded dst, int m, int k, unsigned* status) {
  __shared__ float shared[threads / 32];
  const int r = blockIdx.x, tid = threadIdx.x;
  float peak = 0, smallest = INFINITY;
  for (int j = tid; j < k; j += threads) {
    const int i = r * k + j;
    const float raw = __bfloat162float(src.down[i]);
    const float v = raw / __bfloat162float(src.smooth[j]);
    if (!isfinite(raw)) atomicOr(status, unsigned(a16::nonfinite));
    if (!isfinite(v)) atomicOr(status, unsigned(a16::overflow));
    if (raw != 0 && v == 0) atomicOr(status, unsigned(a16::range_loss));
    dst.down[i] = v;
    peak = fmaxf(peak, fabsf(v));
    if (v != 0) smallest = fminf(smallest, fabsf(v));
  }
  int e = exponent(kernels::block_reduce_max<threads>(peak, shared), 1);
  smallest = -kernels::block_reduce_max<threads>(-smallest, shared);
  float input_floor = INFINITY, input_peak = 0;
  for (int j = tid; j < m; j += threads) {
    input_floor = fminf(input_floor, dst.x_floor[j]);
    input_peak = fmaxf(input_peak, dst.low[j]);
  }
  input_floor = -kernels::block_reduce_max<threads>(-input_floor, shared);
  input_peak = kernels::block_reduce_max<threads>(input_peak, shared);
  const float normalized = power_scale(smallest, -e);
  if (normalized >= 0x1p-126f && normalized < 1.f && input_floor * normalized < 0x1p-126f) {
    // K * max|X| * max|D|
    const int shift = -126 - exponent(input_floor, 1) - exponent(normalized, 1);
    const int upper = exponent(input_peak, 0) + (32 - __clz(k - 1)) + 1;
    if (shift > 0 && shift <= 48 && upper + shift <= 127) e -= shift;
  }
  if (!tid) dst.de[r] = e;
  for (int j = tid; j < k; j += threads) {
    const int i = r * k + j;
    dst.down[i] = power_scale(dst.down[i], -e);
  }
  const float floor = power_scale(smallest, -e);
  if (floor < 0x1p-126f) atomicOr(status, unsigned(a16::range_loss));
  for (int j = tid; j < m; j += threads)
    if (dst.x_floor[j] * floor < 0x1p-126f) atomicOr(status, unsigned(a16::range_loss));
}

__global__ void normalize_up(W4 src, Expanded dst, int m, int n, unsigned* status) {
  __shared__ float shared[threads / 32];
  const int r = blockIdx.x, tid = threadIdx.x;
  float smallest = INFINITY;
  for (int j = tid; j < m; j += threads) {
    const float v = dst.low[j * rank + r];
    if (!isfinite(v)) atomicOr(status, unsigned(a16::overflow));
    if (v != 0) smallest = fminf(smallest, fabsf(v));
  }
  smallest = -kernels::block_reduce_max<threads>(-smallest, shared);
  for (int j = tid; j < n; j += threads) {
    const int i = j * rank + r;
    const float v = __bfloat162float(src.up[i]);
    if (!isfinite(v)) atomicOr(status, unsigned(a16::nonfinite));
    const float u = power_scale(v, dst.de[r]);
    if (!isfinite(u)) atomicOr(status, unsigned(a16::overflow));
    if (v != 0 && (fabsf(u) < 0x1p-126f || fabsf(u) * smallest < 0x1p-126f))
      atomicOr(status, unsigned(a16::range_loss));
    dst.up[i] = u;
  }
}

__global__ void restore(float* y, const int* xe, const int* we, const float* global,
                        int count, int n, unsigned* status) {
  const int i = blockIdx.x * threads + threadIdx.x;
  if (i >= count) return;
  const float v = y[i];
  float out;
  if (global) {
    const float g = *global;
    if (!isfinite(g) || g <= 0) atomicOr(status, unsigned(a16::invalid_scale));
    out = __double2float_rn(scalbn(double(v) * g, xe[i / n]));
  } else {
    out = power_scale(v, xe[i / n] + we[i % n]);
  }
  if (!isfinite(out)) atomicOr(status, unsigned(a16::overflow));
  if (v != 0 && out == 0) atomicOr(status, unsigned(a16::range_loss));
  y[i] = out;
}

__global__ void finish(float* y, const BF* bias, int count, int n, unsigned* status) {
  const int i = blockIdx.x * threads + threadIdx.x;
  if (i >= count) return;
  const float b = bias ? __bfloat162float(bias[i % n]) : 0.f;
  const float v = y[i] + b;
  if (!isfinite(b)) atomicOr(status, unsigned(a16::nonfinite));
  if (!isfinite(v)) atomicOr(status, unsigned(a16::overflow));
  y[i] = v;
}

int grid(int count) { return (count + threads - 1) / threads; }

}

Regions regions(const Weight& w) {
  const bool i16e = w.group_size == i16e_group;
  if (w.rows <= 0 || w.cols <= 0 || w.cols % group || w.rank != rank || w.hadamard != walsh ||
      (!i16e && w.group_size != group) || w.scale_stride != w.cols / w.group_size ||
      (i16e ? w.w_scale || !w.scale || !w.block_scale : !w.w_scale || w.block_scale || w.scale))
    throw std::runtime_error("W4A16: expected Walsh 256 rank 32 with FP16/256 or E4M3/16 and global scale");
  const std::size_t n = w.rows, k = w.cols;
  const auto local = i16e ? kernels::Region{w.block_scale, n * (k / i16e_group)}
                          : kernels::Region{w.w_scale, n * (k / group) * sizeof(__half)};
  const Regions regions{{{{w.codes, n * k / 2}, local, {w.smooth_scale, k * sizeof(BF)},
                          {w.lora_down, rank * k * sizeof(BF)}, {w.lora_up, n * rank * sizeof(BF)},
                          {w.scale, i16e ? sizeof(float) : 0}}}};
  const std::array alignment{4, i16e ? 1 : 2, 2, 2, 2, 4};
  for (auto it = regions.begin(); it != regions.end(); ++it) {
    kernels::end(*it);
    kernels::aligned(it->pointer, alignment[it - regions.begin()]);
    for (auto j = regions.begin(); j != it; ++j) kernels::disjoint(*it, *j);
    if (w.bias) kernels::disjoint(*it, {w.bias, n * sizeof(BF)});
  }
  return regions;
}

std::size_t scratch_bytes(a16::Plan p) {
  auto b = Bump::measure();
  carve(b, p);
  return b.bytes();
}

void multiply(a16::Plan p, const Weight& w, a16::Binding binding, const float* x, float* y,
              Status flags, void* scratch, std::size_t bytes, Trace trace) {
  auto* status = flags.operation;
  const auto need = w4::scratch_bytes(p);
  const auto s = p.shape;
  const int n = s.n, k = s.k;
  a16::validate_binding(binding, true);
  validate_trace(trace, s);
  if (w.rows != n || w.cols != k || bytes < need ||
      (p.policy != a16::NumericPolicy::normal && p.policy != a16::NumericPolicy::strict &&
       (p.policy != a16::NumericPolicy::diagnostic || !p.warnings)))
    throw std::runtime_error("W4A16: incompatible plan or scratch");
  const auto views = regions(w);
  const std::array<kernels::Region, 8> buffers{{
      {scratch, need}, {x, std::size_t(s.m) * k * sizeof(float)}, {y, std::size_t(s.m) * n * sizeof(float)},
      {status, sizeof(unsigned)}, {flags.fatal, sizeof(unsigned)}, {flags.warnings, sizeof(unsigned)},
      {p.warnings, p.warnings ? sizeof(unsigned) : 0}, {w.bias, w.bias ? n * sizeof(BF) : 0}}};
  for (auto r : views) gpu::require_device_pointer(r.pointer, binding.device);
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    const auto b = buffers[i];
    if (!b.bytes) continue;
    kernels::aligned(b.pointer, i == 0 ? 256 : (i + 1 == buffers.size() ? 2 : 4));
    gpu::require_device_pointer(b.pointer, binding.device);
    for (std::size_t j = 0; j < i; ++j) if (buffers[j].bytes) kernels::disjoint(b, buffers[j]);
    for (auto r : views) kernels::disjoint(b, r);
  }
  auto bump = Bump::over(scratch, bytes);
  const auto b = carve(bump, p);
  const W4 src{static_cast<const unsigned char*>(w.codes), w.w_scale, w.smooth_scale, w.lora_down, w.lora_up};
  const Precision precision{p.policy, p.warnings};
  auto stream = binding.stream;
  CUDA_CHECK(cudaMemsetAsync(status, 0, sizeof(unsigned), stream));
  if (p.warnings) CUDA_CHECK(cudaMemsetAsync(p.warnings, 0, sizeof(unsigned), stream));
  if (!w.block_scale) {
    scales<<<n, 32, 0, stream>>>(src.scale, b.we, k / group, status);
    CUDA_CHECK(cudaGetLastError());
  }
  unpack<<<grid(n * k / 8), threads, 0, stream>>>(src, w.block_scale, b, n * k, k, precision, status);
  CUDA_CHECK(cudaGetLastError());
  record(trace.weights, stream);
  for (int row = 0; row < s.m;) {
    const int m = std::min(s.chunk_rows, s.m - row);
    const auto events = trace.chunks.empty() ? ChunkEvents{} : trace.chunks[row / s.chunk_rows];
    const auto* input = x + std::size_t(row) * k;
    auto* product = y + std::size_t(row) * n;
    pack<<<m, threads, 0, stream>>>(input, src.smooth, b, k, precision, status);
    CUDA_CHECK(cudaGetLastError());
    record(events.input, stream);
    dense_gemm({.w = b.w, .x = b.x, .y = product, .m = m, .n = n, .k = k, .ab_type = CUDA_R_16F,
                .workspace = b.ws, .workspace_bytes = p.workspace_bytes}, stream);
    record(events.product, stream);
    restore<<<grid(m * n), threads, 0, stream>>>(product, b.xe, b.we, w.scale, m * n, n, status);
    CUDA_CHECK(cudaGetLastError());
    normalize_down<<<rank, threads, 0, stream>>>(src, b, m, k, status);
    CUDA_CHECK(cudaGetLastError());
    dense_gemm({.w = b.down, .x = input, .y = b.low, .m = m, .n = rank, .k = k,
                .workspace = b.ws, .workspace_bytes = p.workspace_bytes}, stream);
    normalize_up<<<rank, threads, 0, stream>>>(src, b, m, n, status);
    CUDA_CHECK(cudaGetLastError());
    dense_gemm({.w = b.up, .x = b.low, .y = product, .m = m, .n = n, .k = rank, .beta = 1.f,
                .workspace = b.ws, .workspace_bytes = p.workspace_bytes}, stream);
    finish<<<grid(m * n), threads, 0, stream>>>(product, w.bias, m * n, n, status);
    CUDA_CHECK(cudaGetLastError());
    record(events.output, stream);
    row += m;
  }
}

}
