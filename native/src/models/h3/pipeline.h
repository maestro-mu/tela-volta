#pragma once

#include "engine/pipeline.h"
#include "models/h3/config.h"

namespace tela::models::h3 {

enum class ModelVariant { image_only, image_and_video, video_only };

constexpr engine::ModelSpec model_spec(ModelVariant variant) noexcept {
  const bool video = variant != ModelVariant::image_only;
  return {.family = "h3",
          .total_blocks = model::block_count,
          .spatial_multiple = 32,
          .latent_channels = model::latent_channels,
          .default_fps = video ? 24.f : 0.f,
          .supports_video = video,
          .supports_audio = video,
          .supports_image = variant != ModelVariant::video_only,
          .supports_controlnet = variant == ModelVariant::image_and_video};
}

const engine::Family& family();

}
