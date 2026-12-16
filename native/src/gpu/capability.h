#pragma once

#include "gpu/profile.h"

#include <span>

namespace tela::gpu {

struct Build {
  bool modern = false;
  bool volta = false;
  std::span<const int> cubins;
  int ptx = 0;
  std::span<const int> exact;
  std::span<const int> family;
  bool volta_dense = false;
  bool volta_dit = false;
  bool volta_pipeline = false;
};

struct Capability {
  bool bf16_fp32 = false;
  bool int8_split = false;
  bool model = false;
  bool dense_full_fp32 = false;
  bool dit_block = false;
};

struct BlockFeatures {
  linear::Format storage = linear::Format::int8;
  linear::Path path = linear::Path::base;
  int cfg = 1;
  bool spark = false, dwd = false, reuse = false, window = false, lora = false;
};

enum class BlockBackend { a16_fp32 };
struct BlockPolicy {
  BlockBackend backend = BlockBackend::a16_fp32;
  linear::Format storage = linear::Format::int8;
  linear::Path path = linear::Path::base;
  bool operator==(const BlockPolicy&) const = default;
};
BlockPolicy pick_block(const Facts& facts, Build build, BlockFeatures features);

Build compiled_backends() noexcept;
Capability capability(const Facts& facts, Build build) noexcept;
void require_model(const Facts& facts, Build build);
Profile pick(const Facts& facts, const Overrides& overrides, Build build);

}
