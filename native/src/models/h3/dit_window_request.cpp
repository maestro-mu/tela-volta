#include "models/h3/dit_sampler_internal.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace tela::model {
namespace detail {

void copy_video(const float* src, int src_t, int src_off, float* dst, int dst_t, int dst_off, int count, int hw) {
  if (count <= 0) return;
  const std::size_t f = std::size_t(hw), bytes = std::size_t(count) * f * sizeof(float);
  for (int c = 0; c < latent_channels; ++c)
    std::memcpy(dst + (std::size_t(c) * dst_t + dst_off) * f, src + (std::size_t(c) * src_t + src_off) * f, bytes);
}

void copy_audio(const float* src, int src_t, int src_off, float* dst, int dst_t, int dst_off, int count) {
  if (count <= 0) return;
  for (int lane = 0; lane < audio_in * audio_streams; ++lane)
    std::memcpy(dst + std::size_t(lane) * dst_t + dst_off, src + std::size_t(lane) * src_t + src_off,
                std::size_t(count) * sizeof(float));
}

bool same_layout_plan(const layout::Layout& a, const layout::Layout& b) {
  if (a.rows != b.rows || a.reusable_begin != b.reusable_begin || a.segments.size() != b.segments.size()) return false;
  for (std::size_t i = 0; i < a.segments.size(); ++i) {
    const auto &sa = a.segments[i], &sb = b.segments[i];
    if (sa.begin != sb.begin || sa.end != sb.end || sa.kind != sb.kind ||
        sa.t != sb.t || sa.h != sb.h || sa.w != sb.w || sa.is_sparse != sb.is_sparse) return false;
  }
  return true;
}

namespace {

void fill_window_masks(const Request& base, const ContextWindow& win, bool with_pins, int hw, Request& r) {
  const std::size_t vf = std::size_t(latent_channels) * r.video_t * hw;
  const std::size_t af = std::size_t(audio_in) * audio_streams * r.audio_t;
  const std::size_t base_vf = std::size_t(latent_channels) * base.video_t * hw;
  const std::size_t base_af = std::size_t(audio_in) * audio_streams * base.audio_t;
  const bool audio_forced = detail::is_audio_forced(base);
  const PinSpan pa = with_pins ? win.pin_audio : PinSpan{};
  const bool has_a_pin = !pa.empty() && pa.begin >= 0 && pa.end < r.audio_t;
  if (audio_forced) {
    r.mask_audio.assign(af, 0.f);
  } else if (!base.mask_audio.empty() && base.mask_audio.size() >= base_af && base_af > 0 && af > 0) {
    r.mask_audio.assign(af, 1.f);
    copy_audio(base.mask_audio.data(), base.audio_t, win.audio_begin, r.mask_audio.data(), r.audio_t, 0, r.audio_t);
    if (has_a_pin) {
      for (int lane = 0; lane < audio_in * audio_streams; ++lane)
        std::fill_n(r.mask_audio.data() + std::size_t(lane) * r.audio_t + pa.begin, pa.len(), 0.f);
    }
  } else if (has_a_pin) {
    r.mask_audio.assign(af, 1.f);
    for (int lane = 0; lane < audio_in * audio_streams; ++lane)
      std::fill_n(r.mask_audio.data() + std::size_t(lane) * r.audio_t + pa.begin, pa.len(), 0.f);
  } else if (!base.mask_audio.empty()) {
    r.mask_audio.assign(af, 1.f);
  }

  const PinSpan pv = with_pins ? win.pin_video : PinSpan{};
  const bool has_v_pin = !pv.empty() && pv.begin >= 0 && pv.end < r.video_t;
  if (!base.mask_video.empty() && base.mask_video.size() >= base_vf && base_vf > 0) {
    r.mask_video.assign(vf, 1.f);
    copy_video(base.mask_video.data(), base.video_t, win.video_begin, r.mask_video.data(), r.video_t, 0, r.video_t, hw);
    if (has_v_pin) {
      for (int c = 0; c < latent_channels; ++c)
        std::fill_n(r.mask_video.data() + (std::size_t(c) * r.video_t + pv.begin) * hw, std::size_t(pv.len()) * hw, 0.f);
    }
  } else if (has_v_pin) {
    r.mask_video.assign(vf, 1.f);
    for (int c = 0; c < latent_channels; ++c)
      std::fill_n(r.mask_video.data() + (std::size_t(c) * r.video_t + pv.begin) * hw, std::size_t(pv.len()) * hw, 0.f);
  } else if (!base.mask_video.empty()) {
    r.mask_video.assign(vf, 1.f);
  }
}

}

Request build_window_request(const Request& base, const ContextWindow& win, bool with_pins, bool full_buffers) {
  Request r;
  r.layout = win.layout;
  r.text = win.text.empty() ? base.text : win.text;
  r.cond_video = win.cond_video;
  r.cond_audio = win.cond_audio;
  r.visual_aug = base.visual_aug;
  r.audio_aug = base.audio_aug;
  r.video_t = win.video_len;
  r.video_h = base.video_h;
  r.video_w = base.video_w;
  r.audio_t = win.audio_len;
  r.audio_scale = base.audio_scale;
  const int hw = r.video_h * r.video_w;
  const std::size_t vf = std::size_t(latent_channels) * r.video_t * hw;
  const std::size_t af = std::size_t(audio_in) * audio_streams * r.audio_t;
  const std::size_t base_vf = std::size_t(latent_channels) * base.video_t * hw;
  const std::size_t base_af = std::size_t(audio_in) * audio_streams * base.audio_t;
  if (full_buffers) {
    r.video.assign(vf, 0.f);
    r.audio.assign(af, 0.f);
    r.noise_video.assign(vf, 0.f);
    r.noise_audio.assign(af, 0.f);
    r.clean_video.assign(vf, 0.f);
    r.clean_audio.assign(af, 0.f);
  }
  const bool need_clean_v = full_buffers || !base.mask_video.empty();
  if (need_clean_v && base.clean_video.size() >= base_vf && base_vf > 0) {
    if (r.clean_video.size() != vf) r.clean_video.assign(vf, 0.f);
    copy_video(base.clean_video.data(), base.video_t, win.video_begin, r.clean_video.data(), r.video_t, 0, r.video_t, hw);
  }
  const bool need_clean_a = full_buffers || !base.mask_audio.empty();
  if (need_clean_a && base.clean_audio.size() >= base_af && base_af > 0 && af > 0) {
    if (r.clean_audio.size() != af) r.clean_audio.assign(af, 0.f);
    copy_audio(base.clean_audio.data(), base.audio_t, win.audio_begin, r.clean_audio.data(), r.audio_t, 0, r.audio_t);
  }
  fill_window_masks(base, win, with_pins, hw, r);
  r.sigmas = base.sigmas;
  r.sampler = base.sampler;
  r.shift_video = base.shift_video;
  r.shift_audio = base.shift_audio;
  r.diff_diffusion = base.diff_diffusion;
  return r;
}

}

using detail::build_window_request;
using detail::same_layout_plan;

Request make_window_request(const Request& base, const ContextWindow& win) {
  return build_window_request(base, win, true, true);
}

Request make_window_request(const Request& base, std::span<const ContextWindow> windows, int seq_steps) {
  if (windows.empty()) throw std::runtime_error("sampler: make_window_request requires at least one window");
  std::size_t best = 0, max_cond_v = 0, max_cond_a = 0, max_text = 0;
  bool any_pin_v = false, any_pin_a = false;
  for (std::size_t i = 0; i < windows.size(); ++i) {
    if (windows[i].layout.rows > windows[best].layout.rows) best = i;
    max_cond_v = std::max(max_cond_v, windows[i].cond_video.size());
    max_cond_a = std::max(max_cond_a, windows[i].cond_audio.size());
    max_text = std::max(max_text, windows[i].text.empty() ? base.text.size() : windows[i].text.size());
    any_pin_v = any_pin_v || !windows[i].pin_video.empty();
    any_pin_a = any_pin_a || !windows[i].pin_audio.empty();
  }
  ContextWindow tmpl = windows[best];
  if (tmpl.cond_video.size() < max_cond_v) tmpl.cond_video.resize(max_cond_v, 0.f);
  if (tmpl.cond_audio.size() < max_cond_a) tmpl.cond_audio.resize(max_cond_a, 0.f);
  if (seq_steps <= 0) {
    tmpl.pin_video = {};
    tmpl.pin_audio = {};
  } else {
    if (any_pin_v && tmpl.pin_video.empty() && tmpl.video_len > 1) tmpl.pin_video = {0, 1};
    if (any_pin_a && tmpl.pin_audio.empty() && tmpl.audio_len > 1) tmpl.pin_audio = {0, 1};
  }
  Request out = build_window_request(base, tmpl, seq_steps > 0, true);
  if (out.text.size() < max_text) {
    if (out.text.dtype() == Dtype::bf16) {
      const auto states = out.text.bf16();
      std::vector<__nv_bfloat16> padded(states.begin(), states.end());
      padded.resize(max_text);
      out.text = TextStates(std::move(padded), int(max_text / text_dim), text_dim);
    } else {
      const auto states = out.text.fp32();
      std::vector<float> padded(states.begin(), states.end());
      padded.resize(max_text);
      out.text = TextStates(std::move(padded), int(max_text / text_dim), text_dim);
    }
  }
  for (std::size_t i = 0; i < windows.size(); ++i) {
    if (i == best || same_layout_plan(windows[i].layout, out.layout)) continue;
    if (std::none_of(out.extra_layouts.begin(), out.extra_layouts.end(),
                     [&](const layout::Layout& l) { return same_layout_plan(l, windows[i].layout); }))
      out.extra_layouts.push_back(windows[i].layout);
  }
  if (base.sigmas.size() >= 2) {
    const int steps = int(base.sigmas.size()) - 1;
    const int k = std::clamp(seq_steps, 0, steps);
    const std::vector<EvalPoint> evals = eval_schedule(base.sampler, base.sigmas);
    auto scan = [&](const ContextWindow& w, bool with_pins, int s_beg, int s_end) {
      const Request cand = build_window_request(base, w, with_pins, false);
      for (const EvalPoint& ev : evals) {
        if (ev.step < s_beg || ev.step >= s_end) continue;
        const Modulation m = assign_modulation(cand, ev.sigma, diff_threshold_for_step(cand, ev.step));
        out.min_timesteps = std::max(out.min_timesteps, int(m.timesteps.size()));
        out.min_ranges = std::max(out.min_ranges, int(m.ranges.size()));
        out.force_row_mod = out.force_row_mod || m.use_row_mod;
        out.force_video_head_t = out.force_video_head_t || !m.video_head_t.empty();
      }
    };
    for (const ContextWindow& w : windows) {
      if (k > 0) scan(w, true, 0, k);
      if (k < steps) scan(w, false, k, steps);
    }
  }
  return out;
}

}
