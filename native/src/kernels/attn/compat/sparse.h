#pragma once

#include "kernels/attn/compat.h"

namespace tela::attn::compat {

inline constexpr int k_summary_columns = 496;
struct SparseShape {
  int rows, heads, sparse;
  NumericPolicy policy;
};

struct SparseTrace {
  cudaEvent_t loaded = nullptr;
  cudaEvent_t transformed = nullptr, reblocked = nullptr, prepared = nullptr, attended = nullptr;
  cudaEvent_t restored = nullptr;
};

std::size_t scratch_bytes(SparseShape shape);

class Sparse {
 public:
  Sparse(SparseShape shape, float topk, int device, cudaStream_t stream);
  ~Sparse();
  Sparse(const Sparse&) = delete;
  Sparse& operator=(const Sparse&) = delete;

  std::size_t state_bytes() const;
  void bind(std::span<const int> order, void* state, std::size_t bytes);
  int* permutation() const;
  void attend(const Component& component, float* qkv, void* scratch, std::size_t bytes,
              bool reuse, SparseTrace trace = {});

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}
