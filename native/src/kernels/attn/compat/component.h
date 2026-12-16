#pragma once

#include "core/bump.h"
#include "kernels/attn/compat.h"

#include <vector>

namespace tela::attn::compat {

inline constexpr int k_operand_exponent = 5;
inline constexpr float k_operand_peak = float(1 << k_operand_exponent);
inline constexpr int k_value_rows = 128;

inline int value_tiles(int keys) { return (keys + k_value_rows - 1) / k_value_rows; }

struct Region {
  const void* data;
  std::size_t bytes;
};

struct Binding {
  Shape shape;
  Request request;
  std::vector<Segment> segments;
  std::vector<Prefix> prefixes;
  std::vector<int> prefix_offsets;
  std::vector<Region> reads, writes;
  std::size_t bytes = 0;
  int device = -1, total_keys = 0;
  cudaStream_t stream = nullptr;
  bool fast = false;
};

struct Buffers {
  float* q;
  float* k;
  float* v;
  __half* half_q;
  __half* half_k;
  __half* half_v;
  float* out;
  float* bias;
  int* qe;
  int* ke;
  int* ve;
  unsigned* scaled;
  unsigned* active_q;
  unsigned* active_k;
  double2* q_error;
  double2* k_error;
  float* v_peak;
  float* v_partial = nullptr;
};

struct Execution {
  Shape shape;
  Buffers memory;
  float* lse;
  unsigned* admission;
  int keys;
  float scale;
  bool fast;
  NumericPolicy policy;
  unsigned* warnings;
  DenseKernel kernel = DenseKernel::legacy;
};

inline Buffers carve_buffers(Bump& bump, Shape s, int keys, bool reuse_q = true, bool diagnostics = true) {
  const auto q = std::size_t(s.batches) * s.queries * s.heads;
  const auto k = std::size_t(s.batches) * keys * s.kv_heads;
  auto* staged_q = bump.alloc<float>(q * 128);
  auto* staged_k = bump.alloc<float>(k * 128);
  auto* staged_v = bump.alloc<float>(k * 128);
  auto* half_q = bump.alloc<__half>(q * 128);
  auto* half_k = bump.alloc<__half>(k * 128);
  // Aliasing is safe only while value_scale finishes on the same stream before pack_v.
  auto peaks = bump.fork();
  auto* partial = peaks.alloc<float>(std::size_t(s.batches) * s.kv_heads * value_tiles(keys));
  auto* half_v = bump.alloc<__half>(k * 128);
  bump.take_max(peaks);
  return {staged_q, staged_k, staged_v, half_q, half_k, half_v,
      reuse_q ? staged_q : bump.alloc<float>(q * 128), bump.alloc<float>(std::size_t(s.batches) * keys),
      bump.alloc<int>(q), bump.alloc<int>(k), bump.alloc<int>(std::size_t(s.batches) * s.kv_heads),
      bump.alloc<unsigned>(std::size_t(s.batches) * (s.heads + s.kv_heads) + 2), bump.alloc<unsigned>(std::size_t(s.batches) * s.queries),
      bump.alloc<unsigned>(std::size_t(s.batches) * keys), diagnostics ? bump.alloc<double2>(q) : nullptr,
      diagnostics ? bump.alloc<double2>(k) : nullptr,
      diagnostics ? bump.alloc<float>(std::size_t(s.batches) * s.kv_heads) : nullptr, partial};
}

void transform_interleaved(const Raw<float>& input, Execution e, cudaStream_t stream);
void quantize_interleaved(Execution e, const int* map, cudaStream_t stream);
void initialize_component(const Binding& binding);
void execute_component(const Binding& binding, Buffers buffers, cudaStream_t stream, Trace trace);
void configure();
void dispatch(Execution execution, Segment segment, int prefix_begin, int prefix_rows,
                 bool causal, cudaStream_t stream);

}
