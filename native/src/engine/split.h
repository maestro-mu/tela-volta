#pragma once

#include "core/safetensors.h"
#include "engine/pipeline.h"

namespace tela::engine::split {

struct Geometry {
  int t, h, w, frames, audio_t;
  int fps, rate, samples;
  bool operator==(const Geometry&) const = default;
};

struct Latents {
  Geometry shape;
  std::vector<float> video, audio;
};

Safetensors open_artifact(const std::filesystem::path& path);
Geometry geometry(const Safetensors& tensors);
Latents read_av(const std::filesystem::path& path);
RenderResult decode(const Latents& av, const std::filesystem::path& video_vae,
                    const std::filesystem::path& audio_vae, int device);

}
