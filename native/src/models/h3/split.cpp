#include "engine/split.h"

#include "core/parse.h"
#include "core/sha256.h"
#include "models/h3/request.h"
#include "models/h3/audio_vae.h"
#include "models/h3/pipeline.h"
#include "models/h3/stages.h"
#include "models/h3/video_vae_plan.h"

#include <cmath>
#include <fstream>

namespace tela::engine::request {

void adapt_modern_text(TextStates& text) {
  if (text.dtype() == Dtype::bf16) return;
  std::vector<__nv_bfloat16> values;
  values.reserve(text.size());
  for (float v : text.fp32()) values.push_back(text_encoder::detail::f32_to_bf16(v));
  text = TextStates(std::move(values), text.rows(), text.features());
}

}

namespace tela::engine::split {
namespace fs = std::filesystem;

Safetensors open_artifact(const fs::path& path) {
  constexpr std::size_t k_max_bytes = std::size_t(1) << 30;
  constexpr std::size_t k_max_header_bytes = 64 << 10;
  if (path.extension() != ".safetensors" || !fs::is_regular_file(path) || fs::file_size(path) > k_max_bytes)
    throw std::runtime_error("expected a single .safetensors artifact up to 1 GiB");
  std::ifstream file(path, std::ios::binary);
  std::uint64_t header = 0;
  if (!file.read(reinterpret_cast<char*>(&header), sizeof(header)) || header > k_max_header_bytes)
    throw std::runtime_error("invalid artifact header");
  Safetensors st(path);
  if (st.shard_count() != 1 || !st.string_metadata() || st.names().size() > 32)
    throw std::runtime_error("invalid artifact container");
  std::vector<std::pair<std::size_t, std::size_t>> spans;
  for (const auto& name : st.names()) {
    const auto& v = st.at(name);
    if (v.bytes) spans.emplace_back(std::size_t(v.data - st.mapped().data()), v.bytes);
  }
  std::sort(spans.begin(), spans.end());
  std::size_t offset = sizeof(header) + header;
  for (auto [start, bytes] : spans) {
    if (start != offset) throw std::runtime_error("overlap or gap in artifact");
    offset += bytes;
  }
  if (offset != st.mapped().size()) throw std::runtime_error("incomplete artifact or trailing data");
  return st;
}

Geometry geometry(const Safetensors& st) {
  const auto& video = st.at("video");
  const auto& dims = video.shape;
  if (video.dtype != Dtype::f32 || dims.size() != 4 || dims[0] != model::latent_channels ||
      std::any_of(dims.begin(), dims.end(), [](auto d) { return d <= 0 || d > 8192; }))
    throw std::runtime_error("expected H3 F32 video [24,T,H,W]");
  const int t = int(dims[1]), h = int(dims[2]), w = int(dims[3]);
  vae::check_fp16_decode_shape(t, h, w);
  const int frames = vae::decode_frame_count(t);
  constexpr std::size_t k_max_rgb_bytes = std::size_t(3) << 30;
  if (t < 2 || latent_frames(frames) != t || h % model::patch || w % model::patch ||
      std::size_t(frames) * h * w * 16 * 16 * 3 > k_max_rgb_bytes)
    throw std::runtime_error("invalid or oversized H3 video geometry");
  const int ticks = st.has("audio") ? audio_ticks(frames) : 0;
  if (ticks) expect_tensor(st, "audio", Dtype::f32, {model::audio_in, model::audio_streams, ticks});
  constexpr auto spec = models::h3::model_spec(models::h3::ModelVariant::video_only);
  return {t, h, w, frames, ticks, int(spec.default_fps), ticks ? audio_vae::k_sample_rate : 0,
          ticks * audio_vae::k_step_samples};
}

RequestInfo inspect_request(const fs::path& path) {
  const auto r = request::read_split(path);
  const auto g = geometry(open_artifact(path));
  const auto bytes = std::as_bytes(std::span(r.sigmas));
  return {g, r.text.dtype(), std::string(parse::name_of(model::sampler_names, r.sampler)),
          Sha256{}.update(bytes.data(), bytes.size()).hex(), model::nfe_count(r.sampler, r.sigmas)};
}

Latents read_av(const fs::path& path) {
  const auto st = open_artifact(path);
  const auto& meta = st.metadata();
  if (!meta.contains("format") || meta.at("format") != "tela_av_latent_v1" ||
      st.names().size() != (st.has("audio") ? 2u : 1u))
    throw std::runtime_error("expected final tela_av_latent_v1");
  const auto g = geometry(st);
  for (const auto& [key, value] : meta) {
    if ((key == "format") || (key == "family" && value == "h3") ||
        (key == "fps" && value == std::to_string(g.fps)) ||
        (key == "frame_count" && value == std::to_string(g.frames))) continue;
    throw std::runtime_error("unsupported or inconsistent AV metadata: " + key);
  }
  auto read = [&](const char* name) {
    auto data = read_as<float>(st, name);
    for (float v : data)
      if (!std::isfinite(v)) throw std::runtime_error("nonfinite AV latent");
    return data;
  };
  return {g, read("video"), g.audio_t ? read("audio") : std::vector<float>{}};
}

}
