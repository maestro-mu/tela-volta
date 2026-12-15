#pragma once

#include "core/arena.h"
#include "kernels/attn/compat/component.h"

namespace packing {
namespace ac = tela::attn::compat;

// Single-threaded L0. One workspace covers the lifetime of a run, including
// graph replay. No buffer allocation or device query inside dispatch.
struct Workspace {
  tela::Arena arena;
  cudaEvent_t ready;
  unsigned mask = 0;

  explicit Workspace(std::size_t bytes, cudaEvent_t after_pack = nullptr);
  ~Workspace();
  void check(ac::Shape shape, ac::Buffers reference, unsigned* diff, cudaStream_t stream) const;
};

constexpr unsigned planes(int index) {
  // current, demand, head_k, head_v, head_kv (generated in that order)
  return index < 2 ? 0u : unsigned(index - 1);
}

constexpr std::size_t extra(int index, std::size_t elements) {
  const auto mask = planes(index);
  return ((mask & 1u) + (mask >> 1)) * elements * sizeof(__half);
}

ac::Execution convert(ac::Execution e, int index, cudaStream_t stream);
}
