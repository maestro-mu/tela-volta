#pragma once

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// Single-image reference. No production layout, weight, padding or GEMM helpers.
namespace encoder_oracle {

enum class Residual { none, separate, in_place };

struct Case {
  std::string name;
  int batch, height, width, channels, filters, time, side, stride_t, stride_hw;
  Residual residual = Residual::none;
  bool bias = true;

  int before() const { return stride_hw == 2 ? 0 : side / 2; }
  int after() const { return side / 2; }
  int out_h() const { return (height + before() + after() - side) / stride_hw + 1; }
  int out_w() const { return (width + before() + after() - side) / stride_hw + 1; }
  int pixels() const { return out_h() * out_w(); }
  int taps() const { return channels * side * side; }
  std::size_t outputs() const { return std::size_t(batch) * pixels() * filters; }
};

struct Data {
  std::vector<__half> x, kctrs, bias, residual;
};

inline Data synthetic(const Case& c, std::uint32_t seed) {
  std::mt19937 rng(seed);
  auto samples = [&](std::size_t count, float scale) {
    std::vector<__half> v(count);
    for (auto& h : v) h = __float2half_rn((float(rng() >> 8) * 0x1p-23f - 1.f) * scale);
    return v;
  };
  return {samples(std::size_t(c.batch) * c.height * c.width * c.channels, 2.f),
          samples(std::size_t(c.filters) * c.time * c.taps(), 1.f / std::sqrt(float(c.taps()))),
          samples(c.bias ? c.filters : 0, 0.25f),
          samples(c.residual == Residual::none ? 0 : c.outputs(), 1.f)};
}

// As in kernels_conv_convolve, budget each layer for up to 300M active
// multiply-adds and 48 rows, with all output channels at each position.
inline std::vector<int> positions(const Case& c, bool exhaustive) {
  const int m = c.pixels();
  if (exhaustive) {
    std::vector<int> rows(std::size_t(c.batch) * m);
    std::iota(rows.begin(), rows.end(), 0);
    return rows;
  }
  const int limit = std::min({m, 48 / c.batch, 300'000'000 / c.filters / c.taps() / c.batch});
  std::vector<int> local{0, c.out_w() - 1, m - c.out_w(), m - 1, (c.out_h() / 2) * c.out_w() + c.out_w() / 2};
  if (m > 1024) local.insert(local.end(), {1023, 1024});
  const int intervals = limit - int(local.size()) + 1;
  if (intervals < 1) throw std::runtime_error(c.name + ": oracle budget too small for boundary rows");
  for (int i = 1; i < intervals; ++i) local.push_back(i * (m - 1) / intervals);
  std::sort(local.begin(), local.end());
  local.erase(std::unique(local.begin(), local.end()), local.end());
  std::vector<int> rows;
  for (int b = 0; b < c.batch; ++b)
    for (const int row : local) rows.push_back(b * m + row);
  return rows;
}

struct Reference {
  double exact, abs_products;
  float fma32;
};

inline Reference evaluate(const Case& c, const Data& d, int row, int k) {
  const int b = row / c.pixels(), y = row % c.pixels() / c.out_w(), x = row % c.out_w();
  const auto mirror = [](int p, int extent) {
    return p < 0 ? -p : p < extent ? p : 2 * (extent - 1) - p;
  };
  double sum = 0, magnitude = 0;
  float fused = 0;
  for (int ch = 0; ch < c.channels; ++ch) {
    for (int t = 0; t < c.time; ++t) {
      // The sole output is at time zero. Earlier samples are causal zeros.
      const int time = t - (c.time - 1);
      if (time < 0) continue;
      for (int r = 0; r < c.side; ++r) {
        const int iy = mirror(y * c.stride_hw - c.before() + r, c.height);
        for (int s = 0; s < c.side; ++s) {
          const int ix = mirror(x * c.stride_hw - c.before() + s, c.width);
          const auto pixel = (std::size_t(b) * c.height + iy) * c.width + ix;
          const auto plane = (std::size_t(k) * c.channels + ch) * c.time + t;
          const float a = __half2float(d.x[pixel * c.channels + ch]);
          const float w = __half2float(d.kctrs[(plane * c.side + r) * c.side + s]);
          const double product = double(a) * double(w);
          sum += product;
          magnitude += std::abs(product);
          fused = std::fma(a, w, fused);
        }
      }
    }
  }
  const float bias = d.bias.empty() ? 0.f : __half2float(d.bias[k]);
  const float skip = d.residual.empty() ? 0.f : __half2float(d.residual[std::size_t(row) * c.filters + k]);
  return {(sum + bias) + skip, magnitude, (fused + bias) + skip};
}

struct Error {
  double norm2 = 0, actual2 = 0, floor2 = 0, upstream_floor2 = 0;
  double fma2 = 0, fma_half2 = 0, vs_fma_half2 = 0, fma_half_norm2 = 0;
  double max_abs = 0, max_abs_products = 0;
  int worst_row = 0, worst_channel = 0;

  double relative(double squared) const { return std::sqrt(norm2 > 0 ? squared / norm2 : squared); }
  bool accepted() const {
    // Require both direct RN-even and upstream's FP64 -> FP32 -> FP16 floor.
    // With zero floor the absolute error must be zero, including cancellation.
    return std::isfinite(norm2) && std::isfinite(actual2) && std::isfinite(floor2) &&
           std::isfinite(upstream_floor2) && std::isfinite(fma_half2) &&
           actual2 <= std::min(floor2, upstream_floor2) * 1.05 * 1.05;
  }
};

inline Error compare(const Case& c, const Data& d, std::span<const int> rows, std::span<const __half> got) {
  if (rows.empty() || got.size() != c.outputs()) throw std::runtime_error(c.name + ": missing outputs");
  std::vector<Reference> refs(rows.size() * c.filters);
  const int workers = std::min(8, c.filters);
  {
    std::vector<std::jthread> threads;
    for (int i = 0; i < workers; ++i) {
      threads.emplace_back([&, i] {
        for (int k = i; k < c.filters; k += workers)
          for (std::size_t j = 0; j < rows.size(); ++j)
            refs[j * c.filters + k] = evaluate(c, d, rows[j], k);
      });
    }
  }
  Error e;
  const auto sq = [](double x) { return x * x; };
  for (std::size_t i = 0; i < refs.size(); ++i) {
    const auto [ref, magnitude, fused] = refs[i];
    const int row = rows[i / c.filters], k = int(i % c.filters);
    const double y = __half2float(got[std::size_t(row) * c.filters + k]);
    const double rounded = __half2float(__float2half_rn(fused));
    e.norm2 += sq(ref);
    e.actual2 += sq(y - ref);
    e.floor2 += sq(__half2float(__double2half(ref)) - ref);
    e.upstream_floor2 += sq(__half2float(__float2half_rn(float(ref))) - ref);
    e.fma2 += sq(fused - ref);
    e.fma_half2 += sq(rounded - ref);
    e.vs_fma_half2 += sq(y - rounded);
    e.fma_half_norm2 += sq(rounded);
    if (i == 0 || std::abs(y - ref) > e.max_abs) {
      e.max_abs = std::abs(y - ref);
      e.max_abs_products = magnitude;
      e.worst_row = row;
      e.worst_channel = k;
    }
  }
  return e;
}

}
