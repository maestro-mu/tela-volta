#pragma once

#include <cuda_runtime.h>

// All variants except the reference run a single binary per kernel. Coefficients
// are passed by value, uniform across the grid. x is the fastest linear index.
struct Mapping {
  dim3 grid;
  uint3 query;
  uint3 group;
  unsigned tiles;

  __host__ __device__ uint2 operator()(uint3 p) const {
    return {p.x * query.x + p.y * query.y + p.z * query.z,
            p.x * group.x + p.y * group.y + p.z * group.z};
  }
};

inline constexpr const char* layouts[] = {"current", "query", "head", "g4", "g16", "g64", "g128", "q64"};

inline Mapping mapping(int index, unsigned tiles, unsigned groups) {
  constexpr unsigned widths[] = {0, 0, 0, 4, 16, 64, 128, 64};
  if (index <= 1) return {{tiles, groups}, {1, 0, 0}, {0, 1, 0}, tiles};
  if (index == 2) return {{groups, tiles}, {0, 1, 0}, {1, 0, 0}, tiles};
  const unsigned w = widths[index] > tiles ? tiles : widths[index];
  const unsigned chunks = (tiles + w - 1) / w;
  if (index == 7) return {{w, chunks, groups}, {1, w, 0}, {0, 0, 1}, tiles};
  return {{w, groups, chunks}, {1, 0, w}, {0, 1, 0}, tiles};
}
