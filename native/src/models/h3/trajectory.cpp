#include "models/h3/trajectory.h"
#include "core/safetensors.h"

#include <algorithm>
#include <cmath>

namespace tela::model::dense {

void check_schedule(Sampler sampler, std::span<const float> sigmas) {
  if (sampler != Sampler::lcm && sampler != Sampler::res_multistep)
    throw std::runtime_error("Volta native: supported samplers are lcm and res_multistep");
  if (sigmas.size() < 2 || sigmas.size() > k_max_steps + 1 || sigmas.front() != 1.f || sigmas.back() != 0.f)
    throw std::runtime_error("trajectory: explicit full sigma schedule required");
  for (std::size_t i = 1; i < sigmas.size(); ++i)
    if (!std::isfinite(sigmas[i]) || sigmas[i] >= sigmas[i - 1]) throw std::runtime_error("trajectory: invalid sigma order");
}

void check_request(const Request& r) {
  check_schedule(r.sampler, r.sigmas);
  layout::validate(r.layout);
  if (!r.control_latent.empty() || !r.cond_audio.empty() || !r.mask_video.empty() || !r.mask_audio.empty() ||
      !std::isfinite(r.cfg_scale) || r.cfg_scale > 1.f || r.cfg_scale < 0.f ||
      (r.sampler == Sampler::res_multistep && r.cfg_scale != 0.f && r.cfg_scale != 1.f) ||
      r.shift_video != model::shift_video || r.shift_audio != model::shift_audio ||
      r.audio_scale != model::shift_video / model::shift_audio || !r.text_uncond.empty() ||
      r.layout_uncond.rows || !r.extra_layouts.empty() || r.layout_no_kf.rows || r.layout_uncond_no_kf.rows ||
      !r.dwd_adapter.empty() || r.diff_diffusion || r.keyframe_until != 0.f || r.stop_after_step != 0 ||
      r.cond_video_no_kf_rows != 0 || r.min_timesteps != 0 || r.min_ranges != 0 || r.force_row_mod || r.force_video_head_t)
    throw std::runtime_error("Volta native: unsupported packed request features");
  if (r.video_t <= 0 || r.video_t > 8192 || r.video_h <= 0 || r.video_h > 8192 || r.video_w <= 0 ||
      r.video_w > 8192 || r.video_h % patch || r.video_w % patch || r.audio_t <= 0 || r.audio_t > 1000000 ||
      r.text.empty() || r.text.dtype() != Dtype::f32 || r.text.features() != text_dim || r.text.rows() > 32768 ||
      r.layout.rows > 1000000 ||
      !std::isfinite(r.visual_aug) || r.visual_aug < 0.f || r.visual_aug > 1.f ||
      !std::isfinite(r.audio_aug) || r.audio_aug < 0.f || r.audio_aug > 1.f)
    throw std::runtime_error("Volta native: invalid request geometry, precision or augmentation");
  int references = 0, reference_rows = 0;
  for (const auto& segment : r.layout.segments) {
    if (segment.is_sparse) throw std::runtime_error("Volta native: sparse reference is unsupported");
    switch (segment.kind) {
      case layout::Kind::text:
        if (segment.end - segment.begin != r.text.rows()) throw std::runtime_error("Volta native: text shape mismatch");
        break;
      case layout::Kind::ref_img:
        if (++references > 1 || segment.t != 1) throw std::runtime_error("Volta native: requires at most one reference image");
        reference_rows += segment.end - segment.begin;
        break;
      case layout::Kind::audio:
      case layout::Kind::video: break;
      default: throw std::runtime_error("Volta native: unsupported conditioning segment");
    }
  }
  const auto video = layout::output_segment(r.layout, layout::Kind::video);
  const auto audio = layout::output_segment(r.layout, layout::Kind::audio);
  const std::size_t nv = std::size_t(r.video_t) * r.video_h * r.video_w * latent_channels;
  const std::size_t na = std::size_t(r.audio_t) * audio_streams * audio_in;
  if (video.t != r.video_t || video.h * patch != r.video_h || video.w * patch != r.video_w ||
      std::size_t(audio.end - audio.begin) * audio_in != na || r.video.size() != nv || r.audio.size() != na ||
      r.cond_video.size() != std::size_t(reference_rows) * video_in)
    throw std::runtime_error("Volta native: latent or conditioning shape mismatch");
  if (r.noise_video.size() != nv || r.noise_audio.size() != na)
    throw std::runtime_error("Volta native: initial noise modality shape mismatch");
  const auto count = std::size_t(noise_count(r.sampler, r.sigmas));
  if (r.step_noise_video.size() != count || r.step_noise_audio.size() != count)
    throw std::runtime_error("Volta native: step noise count mismatch");
  for (std::size_t step = 0; step < count; ++step)
    if (r.step_noise_video[step].size() != nv || r.step_noise_audio[step].size() != na)
      throw std::runtime_error("Volta native: step noise modality shape mismatch");
  const auto finite = [](const auto& values) {
    if (std::any_of(values.begin(), values.end(), [](float value) { return !std::isfinite(value); }))
      throw std::runtime_error("Volta native: nonfinite latent, conditioning or noise");
  };
  finite(r.noise_video); finite(r.noise_audio);
  finite(r.cond_video); finite(r.video); finite(r.audio);
  for (const auto& values : r.step_noise_video) finite(values);
  for (const auto& values : r.step_noise_audio) finite(values);
}

TrajectoryStats denoise(const std::filesystem::path& checkpoint, const std::filesystem::path& fixture,
                         const std::filesystem::path& output, TrajectoryOptions options) {
  if (output.empty()) throw std::runtime_error("trajectory: diagnostic output directory required");
  const Safetensors inputs(fixture/"inputs.safetensors");
  const auto& v = inputs.at("initial_video").shape;
  const auto& a = inputs.at("initial_audio").shape;
  if (v.size()!=5 || a.size()!=4 || v[0]!=1 || v[1]!=latent_channels || a[0]!=1 || a[1]!=audio_in || a[2]!=audio_streams)
    throw std::runtime_error("trajectory: unsupported fixture shapes");
  for (const auto dim:v) if (dim<=0 || dim>8192) throw std::runtime_error("trajectory: video dimensions out of bounds");
  for (const auto dim:a) if (dim<=0 || dim>1000000) throw std::runtime_error("trajectory: audio dimensions out of bounds");
  const auto& text_shape=inputs.at("text_states").shape;
  if (text_shape.size()!=2 || text_shape[1]!=text_dim || text_shape[0]<=0 || text_shape[0]>32768)
    throw std::runtime_error("trajectory: unsupported text shape");
  const auto rows=text_shape[0]+a[3]*audio_streams+v[2]*(v[3]/patch)*(v[4]/patch);
  if (rows>1000000) throw std::runtime_error("trajectory: sequence exceeds bounded plan");
  const auto& sigmas_shape=inputs.at("sigmas").shape;
  if (sigmas_shape.size()!=1 || sigmas_shape[0]<2 || sigmas_shape[0]>k_max_steps+1)
    throw std::runtime_error("trajectory: sigma schedule shape");
  const auto count=sigmas_shape[0]-1;
  expect_tensor(inputs,"row_mod",Dtype::i32,{count,rows});
  expect_float(inputs,"times",{count,2});
  const auto floats=latent_channels*v[2]*v[3]*v[4]+audio_in*audio_streams*a[3];
  expect_tensor(inputs,"step_noise",Dtype::f32,{count-1,floats});
  Request request;
  request.video_t = int(v[2]);
  request.video_h = int(v[3]);
  request.video_w = int(v[4]);
  request.audio_t = int(a[3]);
  request.shift_video = shift_video;
  request.shift_audio = shift_audio;
  request.audio_scale = shift_video / shift_audio;
  request.video = read_as<float>(inputs, "initial_video");
  request.audio = read_as<float>(inputs, "initial_audio");
  request.noise_video = request.video;
  request.noise_audio = request.audio;
  request.text = TextStates(read_as<float>(inputs, "text_states"), int(text_shape[0]), text_dim);
  request.sigmas = read_as<float>(inputs, "sigmas");
  const int text = request.text.rows(), audio_end = text + audio_streams * request.audio_t;
  const std::vector<layout::Segment> segments{{0, text, layout::Kind::text}, {text, audio_end, layout::Kind::audio},
      {audio_end, int(rows), layout::Kind::video, request.video_t, request.video_h / patch, request.video_w / patch}};
  const auto& pos = expect_tensor(inputs, "positions", Dtype::f64, {rows, 3});
  request.layout = layout::regroup(segments, {reinterpret_cast<const double*>(pos.data), pos.bytes / sizeof(double)},
                                   std::vector<std::uint8_t>(text, 1));
  const auto noise = read_as<float>(inputs, "step_noise");
  for (int step = 0; step < count - 1; ++step) {
    const auto first = noise.begin() + step * floats;
    request.step_noise_video.emplace_back(first, first + request.video.size());
    request.step_noise_audio.emplace_back(first + request.video.size(), first + floats);
  }
  const auto times = read_as<float>(inputs, "times");
  const auto& mod = inputs.at("row_mod");
  options.fixture_times = times;
  options.fixture_rows = {reinterpret_cast<const std::int32_t*>(mod.data), mod.bytes / sizeof(std::int32_t)};
  gpu::DeviceGuard device(0);
  gpu::Stream stream = gpu::Stream::create(true, true);
  TrajectoryStats stats;
  denoise(checkpoint, request, 0, stream, stats, std::move(options), output);
  return stats;
}

}
