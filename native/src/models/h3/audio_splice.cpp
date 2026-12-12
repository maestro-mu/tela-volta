#include "models/h3/stages.h"
#include "models/h3/audio_vae.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace tela::engine {

void splice_audio_window(std::vector<float>& decoded_stereo, int decoded_rate, const tela_audio_ref& src,
                         int src_cut_samples, AudioWindow window) {
  if (!window.active()) return;
  if (!src.pcm || src.samples <= 0 || src_cut_samples <= 0 || src_cut_samples > src.samples)
    throw std::runtime_error("decode: partial audio lock needs forced audio input");
  if (decoded_rate != audio_vae::k_sample_rate)
    throw std::runtime_error("decode: partial audio lock expected " + std::to_string(audio_vae::k_sample_rate) +
                             " Hz decoded audio, got " + std::to_string(decoded_rate));
  if (src.rate <= 0 || src.channels < 1 || src.channels > 2)
    throw std::runtime_error("decode: unsupported audio channel count " + std::to_string(src.channels));
  const std::size_t out_frames = decoded_stereo.size() / 2;
  const std::size_t first =
      std::size_t(std::max(0.0, std::nearbyint(double(window.start_ms) / 1000.0 * decoded_rate)));
  if (first >= out_frames)
    throw std::runtime_error("decode: --audio window start (" + std::to_string(window.start_ms) +
                             " ms) is at or past output duration");
  const std::size_t wanted_last = std::min<std::size_t>(
      out_frames, std::size_t(std::max(0.0, std::nearbyint(double(window.end_ms) / 1000.0 * decoded_rate))));
  if (src.rate == decoded_rate) {
    const std::size_t src_frames = std::size_t(src_cut_samples);
    if (first >= src_frames)
      throw std::runtime_error("decode: --audio window start (" + std::to_string(window.start_ms) +
                               " ms) is at or past input audio duration");
    const std::size_t last = std::min(wanted_last, src_frames);
    for (std::size_t i = first; i < last; ++i) {
      if (src.channels == 2) {
        decoded_stereo[2 * i] = src.pcm[2 * i];
        decoded_stereo[2 * i + 1] = src.pcm[2 * i + 1];
      } else {
        decoded_stereo[2 * i] = decoded_stereo[2 * i + 1] = src.pcm[i];
      }
    }
    return;
  }
  const audio_vae::Wave resampled = audio_vae::resample(src.pcm, src_cut_samples, src.channels, src.rate);
  const std::size_t src_frames = std::size_t(resampled.count);
  if (first >= src_frames)
    throw std::runtime_error("decode: --audio window start (" + std::to_string(window.start_ms) +
                             " ms) is at or past input audio duration");
  const std::size_t last = std::min(wanted_last, src_frames);
  for (std::size_t i = first; i < last; ++i) {
    decoded_stereo[2 * i] = resampled.samples[i];
    decoded_stereo[2 * i + 1] = resampled.samples[src_frames + i];
  }
}

}
