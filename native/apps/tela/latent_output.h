#pragma once

#include "core/parse.h"
#include "core/safetensors.h"
#include "tela/engine.h"

namespace tela::cli {

inline void write_latent_output(const tela_engine* eng, const tela_outputs& out, tela_output_spec spec,
                                const std::filesystem::path& dst, const Safetensors* request = nullptr) {
  if (request && (spec.latent_c <= 0 || spec.latent_t <= 0 || spec.latent_h <= 0 || spec.latent_w <= 0)) {
    const auto& shape = request->at("video").shape;
    if (shape.size() != 4) throw std::runtime_error("invalid request video shape");
    if (spec.latent_c <= 0) spec.latent_c = int(shape[0]);
    if (spec.latent_t <= 0) spec.latent_t = int(shape[1]);
    if (spec.latent_h <= 0) spec.latent_h = int(shape[2]);
    if (spec.latent_w <= 0) spec.latent_w = int(shape[3]);
  }
  if (!out.latent || out.latent_floats == 0 || spec.latent_c <= 0 || spec.latent_t <= 0 || spec.latent_h <= 0 ||
      spec.latent_w <= 0)
    throw std::runtime_error("render produced no latent tensor for " + parse::utf8_from_path(dst));
  std::vector<std::pair<std::string, TensorView>> tensors;
  tensors.emplace_back(
      "video", TensorView{Dtype::f32, {spec.latent_c, spec.latent_t, spec.latent_h, spec.latent_w},
                          reinterpret_cast<const std::byte*>(out.latent), out.latent_floats * sizeof(float)});
  const float* audio_data = nullptr;
  std::size_t audio_floats = 0;
  int audio_shape[4]{};
  int audio_ndim = 0;
  if (tela_get_audio_latent(eng, &audio_data, &audio_floats, audio_shape, &audio_ndim))
    throw std::runtime_error(tela_error(nullptr));
  if (audio_data) {
    if (!audio_floats || audio_ndim < 1 || audio_ndim > 4) throw std::runtime_error("invalid audio latent");
    std::vector<std::int64_t> ashape(audio_shape, audio_shape + audio_ndim);
    tensors.emplace_back("audio", TensorView{Dtype::f32, std::move(ashape),
                                             reinterpret_cast<const std::byte*>(audio_data),
                                             audio_floats * sizeof(float)});
  }
  std::vector<std::pair<std::string, std::string>> meta = {{"format", "tela_av_latent_v1"}};
  if (spec.family && *spec.family) meta.emplace_back("family", spec.family);
  write_safetensors(dst, tensors, meta);
}

}
