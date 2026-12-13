#include "models/qwen3vl/kernels/qwen3vl_kernels.h"
#include "core/check.h"
#include "core/math.h"

namespace tela::text_encoder {
namespace {

constexpr int k_block_threads = 256;

template<Scatter Op, class T>
__global__ void scatter_rows(float* h, const T* features, const std::int32_t* rows, int hidden) {
  const int i = blockIdx.x;
  const int row = rows[i];
  if (row < 0) return;
  auto* dst = reinterpret_cast<float2*>(h + std::size_t(row) * hidden);
  using Pair = std::conditional_t<std::is_same_v<T, float>, float2, __nv_bfloat162>;
  const auto* src = reinterpret_cast<const Pair*>(features + std::size_t(i) * hidden);
  for (int c = threadIdx.x; c < hidden / 2; c += blockDim.x) {
    float2 b;
    if constexpr (std::is_same_v<T, float>) b = src[c];
    else b = __bfloat1622float2(src[c]);
    if constexpr (Op == Scatter::copy) {
      dst[c] = b;
    } else {
      const float2 a = dst[c];
      dst[c] = make_float2(a.x + b.x, a.y + b.y);
    }
  }
}

__device__ int find_span(const std::int32_t* segs, int span_count, int r) {
  int lo = 0, hi = span_count - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (segs[mid] <= r) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

__device__ void patch_yx(int local_r, int grid_w, int spatial_merge, int& py, int& px) {
  const int m2 = spatial_merge * spatial_merge;
  const int mw_blocks = grid_w / spatial_merge;
  const int b = local_r / m2;
  const int bh = b / mw_blocks;
  const int bw = b % mw_blocks;
  const int in_b = local_r % m2;
  py = bh * spatial_merge + (in_b / spatial_merge);
  px = bw * spatial_merge + (in_b % spatial_merge);
}

__device__ float sample_rgb(const std::uint8_t* rgb, int sh, int sw, int dh, int dw, int y, int x, int c) {
  if (sh == dh && sw == dw) return float(rgb[(std::size_t(y) * sw + x) * 3 + c]) * (1.0f / 255.0f);
  float sy = (float(y) + 0.5f) * float(sh) / float(dh) - 0.5f;
  float sx = (float(x) + 0.5f) * float(sw) / float(dw) - 0.5f;
  sy = fminf(fmaxf(sy, 0.0f), float(sh - 1));
  sx = fminf(fmaxf(sx, 0.0f), float(sw - 1));
  const int y0 = int(floorf(sy)), y1 = min(y0 + 1, sh - 1);
  const int x0 = int(floorf(sx)), x1 = min(x0 + 1, sw - 1);
  const float wy = sy - float(y0), wx = sx - float(x0);
  const float v00 = float(rgb[(std::size_t(y0) * sw + x0) * 3 + c]);
  const float v01 = float(rgb[(std::size_t(y0) * sw + x1) * 3 + c]);
  const float v10 = float(rgb[(std::size_t(y1) * sw + x0) * 3 + c]);
  const float v11 = float(rgb[(std::size_t(y1) * sw + x1) * 3 + c]);
  const float top = v00 + (v01 - v00) * wx;
  const float bot = v10 + (v11 - v10) * wx;
  return (top + (bot - top) * wy) * (1.0f / 255.0f);
}

__global__ void patchify_span_kernel(const std::uint8_t* rgb0, int h0, int w0, const std::uint8_t* rgb1, int h1, int w1,
                                     int grid_h, int grid_w, int patch_size, int temporal_patch, int spatial_merge,
                                     float* out) {
  const int r = blockIdx.x;
  int py = 0, px = 0;
  patch_yx(r, grid_w, spatial_merge, py, px);
  const int y0 = py * patch_size;
  const int x0 = px * patch_size;
  const int dh = grid_h * patch_size;
  const int dw = grid_w * patch_size;
  const int p2 = patch_size * patch_size;
  const int tp2 = temporal_patch * p2;
  const int patch_cols = 3 * tp2;
  float* row = out + std::size_t(r) * patch_cols;

  for (int k = threadIdx.x; k < patch_cols; k += k_block_threads) {
    const int c = k / tp2;
    const int rem = k % tp2;
    const int t = rem / p2;
    const int in_p = rem % p2;
    const int dy = in_p / patch_size;
    const int dx = in_p % patch_size;
    const float v = (t == 0) ? sample_rgb(rgb0, h0, w0, dh, dw, y0 + dy, x0 + dx, c)
                             : sample_rgb(rgb1, h1, w1, dh, dw, y0 + dy, x0 + dx, c);
    row[k] = (v - 0.5f) * 2.0f;
  }
}

__global__ void build_rope_kernel(const std::int32_t* segs, const int2* grids, int span_count, int vision_half_dim,
                                  int spatial_merge, float2* rope) {
  const int r = blockIdx.x;
  const int j = threadIdx.x;
  if (j >= vision_half_dim) return;
  const int s = find_span(segs, span_count, r);
  int py = 0, px = 0;
  patch_yx(r - segs[s], grids[s].y, spatial_merge, py, px);
  const int quarter = vision_half_dim / 2;
  const int k = (j < quarter) ? j : (j - quarter);
  const double inv = 1.0 / pow(double(k_vision_rope_theta), double(2 * k) / double(vision_half_dim));
  const double angle = double(j < quarter ? py : px) * inv;
  rope[std::size_t(r) * vision_half_dim + j] = make_float2(float(cos(angle)), float(sin(angle)));
}

__global__ void add_pos_embed_kernel(const float* patch_out, const __nv_bfloat16* pos_table, const std::int32_t* segs,
                                     const int2* grids, int span_count, int vision_hidden, int pos_grid,
                                     int spatial_merge, float* x) {
  const int r = blockIdx.x;
  const int s = find_span(segs, span_count, r);
  const int grid_h = grids[s].x, grid_w = grids[s].y;
  int py = 0, px = 0;
  patch_yx(r - segs[s], grid_w, spatial_merge, py, px);

  const double fy =
      (grid_h <= 1 || py == grid_h - 1) ? double(pos_grid - 1) : double(py) * double(pos_grid - 1) / double(grid_h - 1);
  const double fx =
      (grid_w <= 1 || px == grid_w - 1) ? double(pos_grid - 1) : double(px) * double(pos_grid - 1) / double(grid_w - 1);
  const int h0 = min(int(floor(fy)), pos_grid - 1), h1 = min(h0 + 1, pos_grid - 1);
  const int w0 = min(int(floor(fx)), pos_grid - 1), w1 = min(w0 + 1, pos_grid - 1);
  const double dh = fy - double(h0), dw = fx - double(w0);
  const float wt00 = float((1.0 - dh) * (1.0 - dw));
  const float wt01 = float((1.0 - dh) * dw);
  const float wt10 = float(dh * (1.0 - dw));
  const float wt11 = float(dh * dw);

  const auto* p00 = reinterpret_cast<const __nv_bfloat162*>(pos_table + std::size_t(h0 * pos_grid + w0) * vision_hidden);
  const auto* p01 = reinterpret_cast<const __nv_bfloat162*>(pos_table + std::size_t(h0 * pos_grid + w1) * vision_hidden);
  const auto* p10 = reinterpret_cast<const __nv_bfloat162*>(pos_table + std::size_t(h1 * pos_grid + w0) * vision_hidden);
  const auto* p11 = reinterpret_cast<const __nv_bfloat162*>(pos_table + std::size_t(h1 * pos_grid + w1) * vision_hidden);
  const auto* src = reinterpret_cast<const float2*>(patch_out + std::size_t(r) * vision_hidden);
  auto* dst = reinterpret_cast<float2*>(x + std::size_t(r) * vision_hidden);

  for (int c = threadIdx.x; c < vision_hidden / 2; c += k_block_threads) {
    const float2 a = src[c];
    const float2 c00 = __bfloat1622float2(p00[c]);
    const float2 c01 = __bfloat1622float2(p01[c]);
    const float2 c10 = __bfloat1622float2(p10[c]);
    const float2 c11 = __bfloat1622float2(p11[c]);
    const float px0 = wt00 * c00.x + wt01 * c01.x + wt10 * c10.x + wt11 * c11.x;
    const float px1 = wt00 * c00.y + wt01 * c01.y + wt10 * c10.y + wt11 * c11.y;
    dst[c] = make_float2(a.x + px0, a.y + px1);
  }
}

__global__ void add_residual_f32_kernel(float* x, const float* y, std::size_t vecs) {
  const std::size_t i = std::size_t(blockIdx.x) * k_block_threads + threadIdx.x;
  if (i >= vecs) return;
  auto* xp = reinterpret_cast<float4*>(x);
  const auto* yp = reinterpret_cast<const float4*>(y);
  const float4 a = xp[i], b = yp[i];
  xp[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__global__ void widen_kernel(const __nv_bfloat16* src, float* dst, std::size_t vecs) {
  const std::size_t i = std::size_t(blockIdx.x) * k_block_threads + threadIdx.x;
  if (i >= vecs) return;
  const uint2 u = reinterpret_cast<const uint2*>(src)[i];
  const auto* p = reinterpret_cast<const __nv_bfloat162*>(&u);
  const float2 a = __bfloat1622float2(p[0]), b = __bfloat1622float2(p[1]);
  reinterpret_cast<float4*>(dst)[i] = make_float4(a.x, a.y, b.x, b.y);
}

}

template<class T>
void scatter(Scatter op, float* h, const T* features, const std::int32_t* rows, int count, int hidden,
             cudaStream_t stream) {
  if (count == 0) return;
  if (count < 0 || !h || !features || !rows || hidden <= 0 || hidden % 2)
    throw std::invalid_argument("text encoder: invalid scatter");
  if (op == Scatter::copy)
    scatter_rows<Scatter::copy><<<count, k_block_threads, 0, stream>>>(h, features, rows, hidden);
  else
    scatter_rows<Scatter::add><<<count, k_block_threads, 0, stream>>>(h, features, rows, hidden);
  CUDA_CHECK(cudaGetLastError());
}

template void scatter(Scatter, float*, const float*, const std::int32_t*, int, int, cudaStream_t);
template void scatter(Scatter, float*, const __nv_bfloat16*, const std::int32_t*, int, int, cudaStream_t);

namespace vision_ops {

void patchify_span(const std::uint8_t* rgb0, int h0, int w0, const std::uint8_t* rgb1, int h1, int w1, int grid_h,
                   int grid_w, int patch_size, int temporal_patch, int spatial_merge, float* out, cudaStream_t stream) {
  const int patches = grid_h * grid_w;
  if (patches == 0) return;
  patchify_span_kernel<<<patches, k_block_threads, 0, stream>>>(rgb0, h0, w0, rgb1, h1, w1, grid_h, grid_w, patch_size,
                                                                temporal_patch, spatial_merge, out);
  CUDA_CHECK(cudaGetLastError());
}

void build_rope(const std::int32_t* segs, const int2* grids, int span_count, int patches, int vision_head_dim,
                int spatial_merge, float2* rope, cudaStream_t stream) {
  if (patches == 0) return;
  const int half_dim = vision_head_dim / 2;
  const int threads = int(round_up(std::size_t(half_dim), 32));
  build_rope_kernel<<<patches, threads, 0, stream>>>(segs, grids, span_count, half_dim, spatial_merge, rope);
  CUDA_CHECK(cudaGetLastError());
}

void add_pos_embed(const float* patch_out, const __nv_bfloat16* pos_table, const std::int32_t* segs, const int2* grids,
                   int span_count, int patches, int vision_hidden, int pos_grid, int spatial_merge, float* x,
                   cudaStream_t stream) {
  if (patches == 0) return;
  add_pos_embed_kernel<<<patches, k_block_threads, 0, stream>>>(patch_out, pos_table, segs, grids, span_count,
                                                                vision_hidden, pos_grid, spatial_merge, x);
  CUDA_CHECK(cudaGetLastError());
}

void add_residual(float* x, const float* y, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  const std::size_t vecs = n / 4;
  add_residual_f32_kernel<<<blocks_for(vecs, k_block_threads), k_block_threads, 0, stream>>>(x, y, vecs);
  CUDA_CHECK(cudaGetLastError());
}

void widen_bf16(const __nv_bfloat16* src, float* dst, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  const std::size_t vecs = n / 4;
  widen_kernel<<<blocks_for(vecs, k_block_threads), k_block_threads, 0, stream>>>(src, dst, vecs);
  CUDA_CHECK(cudaGetLastError());
}

}

}
