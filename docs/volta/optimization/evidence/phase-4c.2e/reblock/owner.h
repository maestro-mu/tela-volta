#pragma once
#include "plan/cache.h"
#include <stdexcept>
#include <vector>

namespace rb {
struct Owner {
  int device, request, model, weights, attempt, layout, method, heads, sparse, blocks;
  std::vector<int> engine;
  bool operator==(const Owner&) const = default;
};

// Single planner thread, one CUDA device and default compute stream per attempt.
class SlotCache {
  Owner key_;
  tela::plan::ReblockCache cache_;
  bool active_ = false;

 public:
  SlotCache(Owner key, bool stage) : key_(std::move(key)) {
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess || device != key_.device)
      throw std::invalid_argument("cache device");
    const auto before = tela::Pinned::total_pinned_bytes();
    cache_.prepare(key_.blocks, key_.sparse, key_.heads, stage);
    active_ = cache_.host_bytes() && tela::Pinned::total_pinned_bytes() >= before + cache_.host_bytes();
    if (!active_) cache_.release();
  }
  std::size_t bytes() const { return cache_.host_bytes(); }
  bool matches(const Owner& key) const { return active_ && key == key_; }
  bool get(const Owner& key, int block, int step, int steps, int warmup, int* perm) {
    if (!matches(key)) {
      if (active_) cancel();
      return false;
    }
    cache_.wait_d2h(nullptr);
    if (steps < warmup+2 || step <= warmup || step >= steps ||
        !cache_.can_reuse(block, step, key.sparse, key.heads)) return false;
    cache_.load_async(block, step, perm, nullptr);
    return true;
  }
  void put(const Owner& key, int block, int step, int steps, int warmup, const int* perm) {
    if (!matches(key)) {
      if (active_) cancel();
      return;
    }
    if (step >= warmup && step+1 < steps && steps >= warmup+2)
      cache_.store_async(block, step, perm, nullptr);
  }
  void drain() {
    cache_.sync();
    if (cudaStreamSynchronize(nullptr) != cudaSuccess) throw std::runtime_error("cache drain");
  }
  void cancel() {
    cache_.invalidate(nullptr);
    drain();
    cache_.release();
    active_ = false;
  }
  ~SlotCache() {
    // Device ownership is unchanged for the lifetime of this attempt.
    cudaStreamSynchronize(nullptr);
    cache_.release();
  }
};
}  // namespace rb
