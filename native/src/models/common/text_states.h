#pragma once

#include "core/safetensors.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace tela {

class TextStates {
 public:
  TextStates() = default;
  TextStates(std::vector<__nv_bfloat16> values, int rows, int features)
      : values_(std::move(values)), features_(features) { validate(rows); }
  TextStates(std::vector<float> values, int rows, int features)
      : values_(std::move(values)), features_(features) { validate(rows); }
  TextStates(const TextStates&) = default;
  TextStates(TextStates&& other) noexcept
      : values_(std::move(other.values_)), features_(std::exchange(other.features_, 0)) {
    std::visit([](auto& v) { v.clear(); }, other.values_);
  }
  TextStates& operator=(TextStates other) noexcept {
    values_.swap(other.values_);
    std::swap(features_, other.features_);
    return *this;
  }

  Dtype dtype() const noexcept { return values_.index() == 0 ? Dtype::bf16 : Dtype::f32; }
  std::size_t size() const noexcept { return std::visit([](const auto& v) { return v.size(); }, values_); }
  bool empty() const noexcept { return size() == 0; }
  int rows() const noexcept { return features_ > 0 ? int(size() / std::size_t(features_)) : 0; }
  int features() const noexcept { return features_; }

  std::span<const __nv_bfloat16> bf16() const & {
    if (dtype() != Dtype::bf16) throw std::runtime_error("text states: expected BF16");
    return std::get<0>(values_);
  }
  std::span<const float> fp32() const & {
    if (dtype() != Dtype::f32) throw std::runtime_error("text states: expected FP32");
    return std::get<1>(values_);
  }
  std::span<const std::byte> bytes() const & {
    return std::visit([](const auto& v) { return std::as_bytes(std::span(v)); }, values_);
  }
  std::span<const __nv_bfloat16> bf16() const && = delete;
  std::span<const float> fp32() const && = delete;
  std::span<const std::byte> bytes() const && = delete;

  friend bool operator==(const TextStates& a, const TextStates& b) noexcept {
    return a.dtype() == b.dtype() && a.features() == b.features() && a.size() == b.size() &&
           (a.empty() || std::memcmp(a.bytes().data(), b.bytes().data(), a.bytes().size()) == 0);
  }

 private:
  void validate(int rows) const {
    const std::size_t element_bytes = dtype() == Dtype::f32 ? sizeof(float) : sizeof(__nv_bfloat16);
    if (rows < 0 || features_ <= 0 || std::size_t(rows) > std::numeric_limits<std::size_t>::max() / element_bytes / features_)
      throw std::runtime_error("text states: invalid shape or size overflow");
    if (size() != std::size_t(rows) * features_) throw std::runtime_error("text states: shape mismatch");
    std::visit([](const auto& values) {
      for (const auto value : values)
        if (!std::isfinite(float(value))) throw std::runtime_error("text states: nonfinite value");
    }, values_);
  }

  std::variant<std::vector<__nv_bfloat16>, std::vector<float>> values_;
  int features_ = 0;
};

}
