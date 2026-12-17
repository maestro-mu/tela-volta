#pragma once

#include "core/safetensors.h"
#include "engine/pipeline.h"

namespace tela::engine::split {

inline constexpr std::size_t k_max_bytes = std::size_t(1) << 30;
inline constexpr std::size_t k_max_rgb_bytes = std::size_t(3) << 30;

struct Geometry {
  int t, h, w, frames, audio_t;
  int fps, rate, samples;
  bool operator==(const Geometry&) const = default;
};

struct RequestInfo {
  Geometry shape;
  Dtype text;
  std::string sampler, sigma_sha256;
  int nfe;
};

RequestInfo inspect_request(const std::filesystem::path& path);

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
