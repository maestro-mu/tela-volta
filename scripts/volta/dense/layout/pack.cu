#include "pack.h"
#include "core/check.h"

namespace packing {
namespace {
Workspace* active = nullptr;

// A contiguous 256 B head row = 16 vector transfers. The y coordinate
// selects a single (batch, head). Adjacent rows are adjacent on write.
__global__ void pack_rows(const uint4* __restrict__ src, uint4* __restrict__ dst, int rows, int heads) {
  const int r = blockIdx.x * 16 + threadIdx.x / 16;
  if (r >= rows) return;
  const int g = blockIdx.y, lane = threadIdx.x % 16;
  const auto from = (std::size_t(g / heads) * rows + r) * heads + g % heads;
  dst[(std::size_t(g) * rows + r) * 16 + lane] = src[from * 16 + lane];
}

// Separate inverse mapping, scalar bit patterns, linear traversal of the
// original operand. Compare every FP16 element, even on rejected requests.
__global__ void check_rows(const unsigned short* src, const unsigned short* dst, int rows, int heads,
                           std::size_t n, unsigned* diff) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const auto item = i / 128;
    const auto r = (item / heads) % rows;
    const auto h = item % heads;
    const auto b = item / heads / rows;
    if (src[i] != dst[((b * heads + h) * rows + r) * 128 + i % 128]) atomicAdd(diff, 1u);
  }
}
}

Workspace::Workspace(std::size_t bytes, cudaEvent_t after_pack) : ready(after_pack) {
  TELA_CHECK(!active, "nested pack workspace");
  arena.resize(bytes);
  active = this;
}

Workspace::~Workspace() { active = nullptr; }

ac::Execution convert(ac::Execution e, int index, cudaStream_t stream) {
  auto& w = *active;
  w.mask = e.fast ? planes(index) : 0;
  if (!w.mask) return e;
  const auto groups = e.shape.batches * e.shape.kv_heads;
  const auto elements = std::size_t(groups) * e.keys * 128;
  TELA_CHECK(groups <= 65535 && extra(index, elements) <= w.arena.capacity(), "invalid pack extent");
  const dim3 grid((e.keys + 15) / 16, groups);
  std::size_t offset = 0;
  auto copy = [&](__half*& data) {
    auto* dst = reinterpret_cast<uint4*>(w.arena.at(offset));
    pack_rows<<<grid, 256, 0, stream>>>(reinterpret_cast<const uint4*>(data), dst, e.keys, e.shape.kv_heads);
    CUDA_CHECK(cudaGetLastError());
    data = reinterpret_cast<__half*>(dst);
    offset += elements * sizeof(__half);
  };
  if (w.mask & 1) copy(e.memory.half_k);
  if (w.mask & 2) copy(e.memory.half_v);
  if (w.ready) CUDA_CHECK(cudaEventRecord(w.ready, stream));
  return e;
}

void Workspace::check(ac::Shape s, ac::Buffers reference, unsigned* diff, cudaStream_t stream) const {
  const auto n = std::size_t(s.batches) * s.keys * s.kv_heads * 128;
  TELA_CHECK(n < UINT32_MAX, "comparison too large");
  for (unsigned p = 0; p < 2; ++p) {
    if (!(mask & (1u << p))) continue;
    const auto* from = p ? reference.half_v : reference.half_k;
    const auto* to = arena.at(p && (mask & 1) ? n * sizeof(__half) : 0);
    check_rows<<<1024, 256, 0, stream>>>(reinterpret_cast<const unsigned short*>(from),
        reinterpret_cast<const unsigned short*>(to), s.keys, s.kv_heads, n, diff + p);
    CUDA_CHECK(cudaGetLastError());
  }
}
}
