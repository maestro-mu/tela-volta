#pragma once

#include "core/safetensors.h"
#include "models/h3/dit.h"

namespace tela::model::detail {
inline constexpr std::string_view root = "model.diffusion_model.";
std::string strip_diffusion_prefix(std::string_view key);
std::string_view detect_root(const Safetensors& file);
}

namespace tela::model::checkpoint {
inline constexpr std::string_view i16e_format = "tela_w4_i16e_v1";

struct PackedProjection {
  const TensorView &codes, &scales, &smooth, &down, &up;
  const TensorView* global_scale = nullptr;
};
PackedProjection packed_projection(const Safetensors& file, const lora::Linear& lin);
ProjectionFormats stored_formats(const Safetensors& file, const H3Linears& linears);
std::vector<float> adaln_bias(const Safetensors& file, const std::string& key, std::int64_t count);
}
