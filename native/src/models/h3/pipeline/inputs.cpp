#include "models/h3/pipeline/internal.h"

#include <cmath>
#include <stdexcept>

namespace tela::models::h3 {
namespace {

void check_audio_fields(const float* audio, int samples, int rate, int channels) {
  if (audio && (samples <= 0 || rate <= 0 || channels <= 0))
    throw std::runtime_error("inputs: the audio has no samples, rate or channels");
}

}

void check_inputs(const tela_inputs& in) {
  if (in.request) return;
  const std::vector<tela_video> guides = engine::input_guides(in);
  for (std::size_t i = 0; i < guides.size(); ++i) {
    const tela_video& g = guides[i];
    if (!g.rgb || g.frames <= 0 || g.width <= 0 || g.height <= 0)
      throw std::runtime_error(guides.size() == 1 ? "inputs: the guide is missing or empty"
                                                  : "inputs: guide " + std::to_string(i + 1) + " is missing or empty");
    check_audio_fields(g.audio, g.audio_samples, g.audio_rate, g.audio_channels);
  }
  if (in.sheet_count < 0) throw std::runtime_error("inputs: sheet_count must be non-negative");
  if (in.sheet_count > 0 || in.sheet || in.sheet_width > 0 || in.sheet_height > 0) {
    if (in.sheet_count > 0 && !in.sheets) throw std::runtime_error("inputs: sheets pointer is null");
    const std::vector<tela_picture> sheets = engine::input_sheets(in);
    for (std::size_t i = 0; i < sheets.size(); ++i)
      if (!sheets[i].rgb || sheets[i].width <= 0 || sheets[i].height <= 0)
        throw std::runtime_error(sheets.size() == 1 ? "inputs: the sheet is missing or empty"
                                                    : "inputs: sheet " + std::to_string(i + 1) + " is missing or empty");
  }
  if (!in.prompt) throw std::runtime_error("inputs: the prompt is missing");
  const std::vector<tela_audio_ref> audios = engine::input_audios(in);
  for (std::size_t i = 0; i < audios.size(); ++i) {
    const tela_audio_ref& a = audios[i];
    if (!a.pcm || a.samples <= 0 || a.rate <= 0 || a.channels <= 0)
      throw std::runtime_error(audios.size() == 1
                                   ? "inputs: the audio has no samples, rate or channels"
                                   : "inputs: audio ref " + std::to_string(i + 1) + " has no samples, rate or channels");
  }
  if (!std::isfinite(in.cfg_scale) || in.cfg_scale < 0.f)
    throw std::runtime_error("inputs: cfg_scale must be finite and >= 0");
}

}
