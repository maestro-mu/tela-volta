#include "kernels/attn/spark/reblock.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace tela::attn {
namespace {

std::pair<std::uint64_t, std::uint64_t> hilbert_distance(std::array<std::uint64_t, 3> v, int bits) {
  for (std::uint64_t q = std::uint64_t(1) << (bits - 1); q > 1; q >>= 1) {
    const std::uint64_t mask = q - 1;
    for (int axis = 0; axis < 3; ++axis) {
      if (v[axis] & q) {
        v[0] ^= mask;
      } else {
        const std::uint64_t exchange = (v[0] ^ v[axis]) & mask;
        v[0] ^= exchange;
        v[axis] ^= exchange;
      }
    }
  }
  v[1] ^= v[0];
  v[2] ^= v[1];
  std::uint64_t exchange = 0;
  for (std::uint64_t q = std::uint64_t(1) << (bits - 1); q > 1; q >>= 1)
    if (v[2] & q) exchange ^= q - 1;
  for (auto& x : v) x ^= exchange;
  std::uint64_t hi = 0, lo = 0;
  for (int bit = bits - 1; bit >= 0; --bit) {
    for (int axis = 0; axis < 3; ++axis) {
      hi = (hi << 1) | (lo >> 63);
      lo = (lo << 1) | ((v[axis] >> bit) & std::uint64_t(1));
    }
  }
  return {hi, lo};
}

}

std::vector<std::int32_t> hilbert_samples(std::array<int, 3> grid) {
  if (grid[0] <= 0 || grid[1] <= 0 || grid[2] <= 0)
    throw std::runtime_error("hilbert_samples: grid dimensions must be positive");
  const std::int64_t n01 = std::int64_t(grid[0]) * grid[1];
  if (n01 > std::numeric_limits<std::int32_t>::max() ||
      n01 > std::numeric_limits<std::int32_t>::max() / grid[2])
    throw std::runtime_error("hilbert_samples: grid volume exceeds int32 range");
  const std::int64_t n = n01 * grid[2];
  const int count = int(n / tile);
  int bits = 1;
  const int max_dim = *std::max_element(grid.begin(), grid.end());
  while ((std::int64_t(1) << bits) < max_dim) ++bits;
  std::vector<std::pair<std::uint64_t, std::uint64_t>> distance(static_cast<std::size_t>(n));
  const std::int64_t stride0 = std::int64_t(grid[1]) * grid[2];
  for (std::int64_t i = 0; i < n; ++i) {
    distance[std::size_t(i)] = hilbert_distance(
        {std::uint64_t(i / stride0), std::uint64_t((i / grid[2]) % grid[1]), std::uint64_t(i % grid[2])}, bits);
  }
  std::vector<std::int32_t> order(static_cast<std::size_t>(n));
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](std::int32_t a, std::int32_t b) { return distance[std::size_t(a)] < distance[std::size_t(b)]; });
  std::vector<std::int32_t> samples(static_cast<std::size_t>(count));
  for (int c = 0; c < count; ++c) {
    const std::int64_t idx =
        std::min<std::int64_t>(std::int64_t(std::floor((double(c) + 0.5) * double(n) / double(count))), n - 1);
    samples[std::size_t(c)] = order[std::size_t(idx)];
  }
  return samples;
}

}
