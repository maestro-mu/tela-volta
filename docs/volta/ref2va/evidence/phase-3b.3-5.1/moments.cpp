#include <algorithm>
#include <array>
#include <cmath>

namespace {

struct Moment {
  double n = 0, mean = 0, m2 = 0;

  void merge(Moment b) {
    if (!b.n) return;
    const double delta = b.mean - mean;
    mean += delta * b.n / (n + b.n);
    m2 += b.m2 + delta * delta * n * b.n / (n + b.n);
    n += b.n;
  }
};

struct Partial {
  float mean = 0, m2 = 0;
};

Partial channel(const float* x, int count, int step) {
  Partial out;
  for (int j = 0; j < step; ++j) {
    Partial lane;
    for (int r = j, n = 1; r < count; r += step, ++n) {
      const float delta = x[r] - lane.mean;
      lane.mean = std::fma(delta, 1.f / n, lane.mean);
      lane.m2 = std::fma(delta, x[r] - lane.mean, lane.m2);
    }
    const float delta = lane.mean - out.mean, fraction = 1.f / (j + 1);
    out.mean = std::fma(delta, fraction, out.mean);
    out.m2 += std::fma(delta * delta * float(j * (count / step)), fraction, lane.m2);
  }
  return out;
}

}

extern "C" int moments(const float* x, int channels, int rows, float* stats, double* variance) noexcept {
  if (channels != 128 && channels != 256 && channels != 512 && channels != 1024) return 1;
  const int width = channels / 32, step = 2048 / channels, chunk = step * 32;
  if (rows <= 0 || rows % step) return 2;
  for (int g = 0; g < 32; ++g) {
    std::array<Moment, 8> slices{};
    for (int base = 0; base < rows; base += chunk) {
      const int size = std::min(rows - base, chunk);
      Partial group;
      for (int c = 0; c < width; ++c) {
        const Partial p = channel(x + (g * width + c) * rows + base, size, step);
        const float delta = p.mean - group.mean;
        group.mean += delta / (c + 1);
        group.m2 += std::fma(delta * delta * size, float(c) / (c + 1), p.m2);
      }
      slices[(base / chunk) % 8].merge({double(size * width), group.mean, group.m2});
    }
    Moment all;
    for (auto p : slices) all.merge(p);
    variance[g] = all.m2 / all.n;
    stats[2 * g] = float(all.mean);
    stats[2 * g + 1] = float(1.0 / std::sqrt(variance[g] + double(1.e-6f)));
  }
  return 0;
}

extern "C" void activate(const float* x, int channels, int rows, const float* stats, const float* gamma,
                         const float* beta, float* affine, float* silu) noexcept {
  for (int c = 0; c < channels; ++c) {
    const int i = 2 * (c / (channels / 32));
    const float scale = stats[i + 1] * gamma[c];
    for (int n = c * rows; n < (c + 1) * rows; ++n) {
      const float u = std::fma(x[n] - stats[i], scale, beta[c]);
      affine[n] = u;
      silu[n] = u / (1.f + std::exp(-u));
    }
  }
}
