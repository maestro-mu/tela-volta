#include "gpu/capability.h"

#include <stdexcept>

namespace tela::gpu {

Build compiled_backends() noexcept {
#ifdef TELA_VOLTA_DENSE
  return {.modern = false, .volta = true, .volta_dense = true, .volta_dit = true, .volta_pipeline = true};
#else
  static constexpr int cubins[] = {TELA_CUBIN_ARCHS};
  static constexpr int exact[] = {TELA_EXACT_ARCHS}, family[] = {TELA_FAMILY_ARCHS};
  return {.modern = true, .cubins = cubins, .ptx = TELA_PTX_ARCH, .exact = exact, .family = family};
#endif
}

Capability capability(const Facts& facts, Build build) noexcept {
  const bool leaves = facts.cc == 70 && build.volta;
  bool executable = build.ptx > 0 && facts.cc >= build.ptx;
  for (int cc : build.cubins)
    executable |= cc > 0 && facts.cc / 10 == cc / 10 && facts.cc >= cc;
  for (int cc : build.exact) executable |= cc > 0 && facts.cc == cc;
  for (int cc : build.family) executable |= cc > 0 && facts.cc / 10 == cc / 10 && facts.cc >= cc;
  return {.bf16_fp32 = leaves, .int8_split = leaves,
          .model = (facts.cc >= 80 && build.modern && executable) || (leaves && build.volta_dense && build.volta_dit && build.volta_pipeline),
          .dense_full_fp32 = leaves && build.volta_dense,
          .dit_block = leaves && build.volta_dense && build.volta_dit};
}

BlockPolicy pick_block(const Facts& facts, Build build, BlockFeatures f) {
  if (!capability(facts, build).dit_block)
    throw std::runtime_error("FP32 DiT block requires the sm70 integration build and Dense backend");
  const bool packed = f.storage == linear::Format::int4 && f.path == linear::Path::w4a16 && build.volta_pipeline;
  if (!packed && (f.path != linear::Path::base ||
                  (f.storage != linear::Format::int8 && f.storage != linear::Format::bf16)))
    throw std::runtime_error("FP32 DiT block requires W4A16, ConvRot INT8 or BF16");
  if (f.cfg != 1 || (f.spark && !build.volta_pipeline) || f.dwd || f.reuse || f.window || f.lora)
    throw std::runtime_error("FP32 DiT block requires CFG1 and the integrated build for Spark; DWD/reuse/window/LoRA/CFG2 unavailable");
  return {.storage = f.storage, .path = f.path};
}

void require_model(const Facts& facts, Build build) {
  if (capability(facts, build).model) return;
  throw std::runtime_error("model backend unavailable for sm_" + std::to_string(facts.cc) +
                           "; sm70 foundation requires a dedicated integrated build");
}

}
