#pragma once

#include "models/qwen3vl/qwen3vl.h"
#include "core/math.h"

namespace tela::text_encoder::detail {

struct Job {
  std::byte* to;
  const std::byte* from;
  std::size_t bytes;
};

class Placer {
  static constexpr std::size_t k_align = LayerTable::k_align_bytes;

 public:
  Placer(std::vector<std::byte*> bases, const Safetensors* checkpoint = nullptr)
      : bases_(std::move(bases)), ends_(bases_.size(), 0), checkpoint_(checkpoint), copies_(bases_.size()) {}

  std::byte* operator()(int slot, const std::string& name, std::size_t bytes, Dtype dtype,
                        std::initializer_list<std::int64_t> shape) {
    return place_at(slot, round_up(ends_[slot], k_align), name, bytes, dtype, shape);
  }

  std::byte* append(int slot, const std::string& name, std::size_t bytes, Dtype dtype,
                    std::initializer_list<std::int64_t> shape) {
    return place_at(slot, ends_[slot], name, bytes, dtype, shape);
  }

  std::byte* reserve(int slot, std::size_t bytes) {
    const std::size_t at = round_up(ends_[slot], k_align);
    ends_[slot] = at + bytes;
    return bases_[slot] ? bases_[slot] + at : nullptr;
  }

  std::byte* reserve_cont(int slot, std::size_t bytes) {
    const std::size_t at = ends_[slot];
    ends_[slot] = at + bytes;
    return bases_[slot] ? bases_[slot] + at : nullptr;
  }

  const Safetensors* checkpoint() const { return checkpoint_; }
  std::size_t end(int slot) const { return ends_[slot]; }
  const std::vector<Job>& jobs() const { return jobs_; }
  std::vector<std::vector<Copy>> take_copies() { return std::move(copies_); }

 private:
  std::byte* place_at(int slot, std::size_t at, const std::string& name, std::size_t bytes, Dtype dtype,
                      std::initializer_list<std::int64_t> shape) {
    ends_[slot] = at + bytes;
    std::byte* to = bases_[slot] ? bases_[slot] + at : nullptr;
    if (checkpoint_) {
      const TensorView& tensor = expect_tensor(*checkpoint_, name, dtype, shape);
      if (to) {
        jobs_.push_back({to, tensor.data, bytes});
      } else {
        auto& list = copies_[slot];
        if (!list.empty() && list.back().host + list.back().bytes == tensor.data &&
            list.back().offset + list.back().bytes == at)
          list.back().bytes += bytes;
        else
          list.push_back({tensor.data, at, bytes});
      }
    }
    return to;
  }

  std::vector<std::byte*> bases_;
  std::vector<std::size_t> ends_;
  const Safetensors* checkpoint_;
  std::vector<Job> jobs_;
  std::vector<std::vector<Copy>> copies_;
};

inline const __nv_bfloat16* bf16s(Placer& at, int slot, const std::string& name, std::size_t count) {
  return reinterpret_cast<const __nv_bfloat16*>(
      at(slot, name, count * sizeof(__nv_bfloat16), Dtype::bf16, {std::int64_t(count)}));
}

Vision walk_vision(Placer& at, const Config& cfg, int v_pieces);
bool is_32b_vision_layout(const Config& cfg) noexcept;

}
