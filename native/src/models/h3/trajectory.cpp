#include "models/h3/trajectory.h"
#include "core/safetensors.h"

#include <algorithm>
#include <cmath>

namespace tela::model::dense {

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
