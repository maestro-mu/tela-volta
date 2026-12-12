#include "models/h3/dit.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tela::model {
namespace {

constexpr float k_visual_pin = 0.999f;
constexpr float k_audio_pin = 1.f;
constexpr int k_mask_levels = 32;
constexpr std::size_t k_row_mod_threshold = 16;

int tag_of(layout::Kind kind) {
  switch (kind) {
    case layout::Kind::text: return 1;
    case layout::Kind::audio:
    case layout::Kind::cond_audio:
    case layout::Kind::ref_audio: return 2;
    case layout::Kind::video:
    case layout::Kind::cond:
    case layout::Kind::ref_img: return 0;
  }
  throw std::runtime_error("modulation: unknown segment kind");
}

std::vector<float> video_row_timesteps(std::span<const float> mask, int frames, int h, int w, float stream_t,
                                       float sigma, float pin, float diff_threshold) {
  if (frames <= 0 || h <= 0 || w <= 0 || (h % patch) != 0 || (w % patch) != 0 || mask.empty()) return {};
  if (std::all_of(mask.begin(), mask.end(), [](float m) { return m >= 1.f - 1e-3f; })) return {};
  const std::size_t expected = std::size_t(latent_channels) * std::size_t(frames) * std::size_t(h) * std::size_t(w);
  if (mask.size() != expected) throw std::runtime_error("request: video mask shape does not match latent dimensions");

  const int ph = h / patch, pw = w / patch;
  const std::size_t hw = std::size_t(h) * std::size_t(w);
  const std::size_t t_hw = std::size_t(frames) * hw;
  std::vector<float> out(std::size_t(frames) * ph * pw, stream_t);
  for (int t = 0; t < frames; ++t) {
    for (int py = 0; py < ph; ++py) {
      for (int px = 0; px < pw; ++px) {
        float m = 0.f;
        const std::size_t cell = std::size_t(t) * hw + std::size_t(2 * py) * w + std::size_t(2 * px);
        for (int c = 0; c < latent_channels; ++c) {
          const float* p = mask.data() + std::size_t(c) * t_hw + cell;
          m = std::max({m, p[0], p[1], p[w], p[w + 1]});
        }
        m = std::clamp(m, 0.f, 1.f);
        float t_row = stream_t;
        if (diff_threshold >= 0.f) {
          t_row = (m > 1e-6f && m > diff_threshold) ? stream_t : pin;
        } else if (m >= 1.f - 1e-3f) {
          t_row = stream_t;
        } else if (m <= 1e-6f) {
          t_row = pin;
        } else {
          const double q = std::ceil(double(m) * double(k_mask_levels)) / double(k_mask_levels);
          t_row = (q >= 1.0 - 1e-6) ? stream_t : float(std::min(1.0 - q * double(sigma), double(pin)));
        }
        out[(std::size_t(t) * ph + py) * pw + px] = t_row;
      }
    }
  }
  return out;
}

std::vector<float> frame_timesteps(std::span<const float> mask, int frames, std::size_t channels, float stream_t,
                                   float sigma, float pin) {
  if (frames <= 0 || mask.empty()) return {};
  if (std::all_of(mask.begin(), mask.end(), [](float m) { return m >= 1.f - 1e-3f; })) return {};
  const std::size_t denom = channels * std::size_t(frames);
  if (denom == 0 || mask.size() % denom != 0)
    throw std::runtime_error("request: per-row denoise mask levels are not supported");
  const std::size_t spatial = mask.size() / denom;
  const auto label = [&](float m) { return m >= 1.f - 1e-3f ? stream_t : std::min(1.f - m * sigma, pin); };
  std::vector<float> out(std::size_t(frames), stream_t);
  for (int t = 0; t < frames; ++t) {
    const float first = label(mask[std::size_t(t) * spatial]);
    for (std::size_t c = 0; c < channels; ++c) {
      const std::size_t base = (c * std::size_t(frames) + std::size_t(t)) * spatial;
      for (std::size_t s = 0; s < spatial; ++s)
        if (label(mask[base + s]) != first)
          throw std::runtime_error("request: per-row denoise mask levels are not supported");
    }
    out[std::size_t(t)] = first;
  }
  return out;
}

float active_time(std::span<const float> per_frame, float stream_t) {
  if (per_frame.empty()) return stream_t;
  for (float t : per_frame)
    if (t == stream_t) return stream_t;
  return per_frame.front();
}

}

float diff_threshold_for_step(const Request& request, int step, bool for_output) noexcept {
  if (!request.diff_diffusion || request.sigmas.size() < 2 || !(request.sigmas.front() > 0.f)) return -1.f;
  const int steps = int(request.sigmas.size()) - 1;
  if (step < 0 || step >= steps) return -1.f;
  const float sigma_next = request.sigmas[std::size_t(step + 1)];
  if (for_output && (step + 1 >= steps || sigma_next <= 0.f)) return -1.f;
  return std::clamp(sigma_next / request.sigmas.front(), 0.f, 1.f);
}

Modulation assign_modulation(const Request& request, float sigma, float diff_threshold) {
  layout::validate(request.active_layout(sigma));
  if (!std::isfinite(sigma) || sigma < 0.f || sigma > 1.f || !std::isfinite(request.visual_aug) ||
      !std::isfinite(request.audio_aug) || !std::isfinite(request.shift_video) || !std::isfinite(request.shift_audio) ||
      request.shift_video <= 0.f || request.shift_audio <= 0.f || !std::isfinite(diff_threshold) || request.visual_aug < 0.f || request.visual_aug > 1.f ||
      request.audio_aug < 0.f || request.audio_aug > 1.f)
    throw std::runtime_error("modulation: invalid timestep or augmentation");
  for (const auto* mask : {&request.mask_video, &request.mask_audio})
    for (float value : *mask)
      if (!std::isfinite(value)) throw std::runtime_error("modulation: nonfinite mask");
  const auto video_segment = layout::output_segment(request.active_layout(sigma), layout::Kind::video);
  if (video_segment.t != request.video_t || std::int64_t(video_segment.h) * patch != request.video_h ||
      std::int64_t(video_segment.w) * patch != request.video_w)
    throw std::runtime_error("modulation: video shape differs from layout");
  if (!request.mask_video.empty() && request.mask_video.size() != std::size_t(video_segment.end - video_segment.begin) * video_in)
    throw std::runtime_error("modulation: video mask shape differs from layout");
  const auto audio_segment = layout::output_segment(request.active_layout(sigma), layout::Kind::audio);
  if (std::int64_t(request.audio_t) * audio_streams != audio_segment.end - audio_segment.begin ||
      (!request.mask_audio.empty() && request.mask_audio.size() != std::size_t(request.audio_t) * audio_streams * audio_in))
    throw std::runtime_error("modulation: audio shape differs from layout");
  const float sigma_v = std::max(sigma, 1e-6f);
  const float t_v = 1.f - sigma_v;
  const float t_a = 1.f - shift_sigma(sigma_v, request.shift_video, request.shift_audio);
  if (!std::isfinite(t_a) || t_a < 0.f || t_a > 1.f) throw std::runtime_error("modulation: invalid shifted timestep");
  const std::vector<float> video_rows_t =
      video_row_timesteps(request.mask_video, request.video_t, request.video_h, request.video_w, t_v, sigma_v,
                          std::max(t_v, k_visual_pin), diff_threshold);
  const std::vector<float> audio_frames_t =
      frame_timesteps(request.mask_audio, request.audio_t, std::size_t(audio_in) * audio_streams, t_a, 1.f - t_a,
                      std::max(t_a, k_audio_pin));
  const float video = active_time(video_rows_t, t_v);
  const float audio = active_time(audio_frames_t, t_a);

  const auto timestep_of = [&](layout::Kind kind) {
    switch (kind) {
      case layout::Kind::text: return t_v;
      case layout::Kind::video: return video;
      case layout::Kind::audio: return audio;
      case layout::Kind::cond:
      case layout::Kind::ref_img: return std::max(t_v, request.visual_aug);
      case layout::Kind::cond_audio:
      case layout::Kind::ref_audio: return std::max(t_a, request.audio_aug);
    }
    throw std::runtime_error("modulation: unknown segment kind");
  };

  const layout::Layout& layout = request.active_layout(sigma);
  Modulation mod;
  mod.timesteps = {t_v, t_a};
  for (const layout::Segment& segment : layout.segments) mod.timesteps.push_back(timestep_of(segment.kind));
  mod.timesteps.insert(mod.timesteps.end(), video_rows_t.begin(), video_rows_t.end());
  mod.timesteps.insert(mod.timesteps.end(), audio_frames_t.begin(), audio_frames_t.end());
  std::sort(mod.timesteps.begin(), mod.timesteps.end());
  mod.timesteps.erase(std::unique(mod.timesteps.begin(), mod.timesteps.end()), mod.timesteps.end());
  const auto row_of = [&](float timestep) {
    return int(std::lower_bound(mod.timesteps.begin(), mod.timesteps.end(), timestep) - mod.timesteps.begin());
  };
  mod.video_t = row_of(video);
  mod.audio_t = row_of(audio);

  auto emit_frame_runs = [&](int first, int total_rows, std::span<const float> per_frame, int tag) {
    const int frames = int(per_frame.size()), rows_per_frame = total_rows / frames;
    for (int f = 0, run = 0; f < frames; ++f) {
      if (f + 1 == frames || per_frame[f + 1] != per_frame[run]) {
        mod.ranges.push_back({first + run * rows_per_frame, first + (f + 1) * rows_per_frame,
                              row_of(per_frame[run]) * modalities + tag});
        run = f + 1;
      }
    }
  };
  auto emit_row_runs = [&](int first, std::span<const float> per_row, int tag) {
    const int n = int(per_row.size());
    for (int r = 0, run = 0; r < n; ++r) {
      if (r + 1 == n || per_row[r + 1] != per_row[run]) {
        mod.ranges.push_back({first + run, first + r + 1, row_of(per_row[run]) * modalities + tag});
        run = r + 1;
      }
    }
  };
  for (const layout::Segment& segment : layout.segments) {
    const int first = layout.engine_row[segment.begin], count = segment.end - segment.begin;
    if (segment.kind == layout::Kind::video && !video_rows_t.empty()) {
      emit_row_runs(first, video_rows_t, tag_of(segment.kind));
      const bool uniform = std::all_of(video_rows_t.begin(), video_rows_t.end(),
                                       [&](float v) { return v == video_rows_t.front(); });
      if (!uniform) {
        mod.video_head_t.resize(video_rows_t.size());
        for (std::size_t i = 0; i < video_rows_t.size(); ++i) mod.video_head_t[i] = row_of(video_rows_t[i]);
      }
      continue;
    }
    if (segment.kind == layout::Kind::audio && !audio_frames_t.empty()) {
      const bool uniform = std::all_of(audio_frames_t.begin(), audio_frames_t.end(),
                                       [&](float v) { return v == audio_frames_t.front(); });
      if (uniform) {
        mod.ranges.push_back({first, first + count, row_of(audio_frames_t.front()) * modalities + tag_of(segment.kind)});
        continue;
      }
      const int frames = int(audio_frames_t.size());
      const int streams = (frames > 0 && count % frames == 0) ? (count / frames) : 1;
      for (int s = 0; s < streams; ++s) emit_frame_runs(first + s * frames, frames, audio_frames_t, tag_of(segment.kind));
      continue;
    }
    const int base = row_of(timestep_of(segment.kind)) * modalities;
    if (segment.kind != layout::Kind::text) {
      mod.ranges.push_back({first, first + count, base + tag_of(segment.kind)});
      continue;
    }
    for (int row = 0, run = 0; row < count; ++row)
      if (row + 1 == count || layout.tags[row + 1] != layout.tags[run]) {
        mod.ranges.push_back({first + run, first + row + 1, base + layout.tags[run]});
        run = row + 1;
      }
  }
  std::sort(mod.ranges.begin(), mod.ranges.end(), [](const norm::Range& a, const norm::Range& b) { return a.begin < b.begin; });
  mod.row_mod.assign(std::size_t(layout.rows), 0);
  for (const norm::Range& rng : mod.ranges) {
    const int lo = std::max(0, rng.begin), hi = std::min(layout.rows, rng.end);
    for (int r = lo; r < hi; ++r) mod.row_mod[std::size_t(r)] = rng.mod;
  }
  mod.use_row_mod = mod.ranges.size() > k_row_mod_threshold;
  return mod;
}

}
