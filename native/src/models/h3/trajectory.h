#pragma once

#include "models/h3/dense.h"

#include <filesystem>

namespace tela::model { struct Request; }

namespace tela::model::dense {

enum class WeightSource { pageable, pinned, staged };

struct TrajectoryOptions {
  int resident = block_count, steps = 0, chunk_rows = mlp_rows, slots = 2;
  std::size_t margin_bytes = std::size_t(1) << 30, cap_bytes = 0;
  bool graph = false, trace = false, stage_refiner = false;
  WeightSource source = WeightSource::staged;
  std::function<void(int, int)> on_block;
  std::function<void(int, int)> on_block_done;
  std::function<void(int, const float*, double)> on_step_x0;
  kernels::numeric::Policy policy = kernels::numeric::Policy::normal;
};

struct StepTime {
  double embed_ms = 0, blocks_ms = 0, head_ms = 0, sampler_ms = 0, wall_ms = 0;
  double h2d_ms = 0, lease_wall_ms = 0, video_head_ms = 0, audio_head_ms = 0;
  Status status;
  std::array<double, block_count> block_ms{};
  double attention_ms = 0, linear_ms = 0, mlp_ms = 0;
};

struct TrajectoryResult {
  std::vector<float> video, audio;
  int rows = 0, text_rows = 0, video_rows = 0, audio_rows = 0, reference_rows = 0, max_timesteps = 0;
  int forwards = 0, total_steps = 0;
  Status refiner_status;
  std::size_t arena_bytes = 0, scratch_bytes = 0, weight_bytes = 0, ring_bytes = 0;
  std::size_t weight_transfer_bytes = 0;
  std::size_t free_before = 0, free_peak = 0, total_bytes = 0, pinned_bytes = 0;
  double checkpoint_ms = 0, prepare_ms = 0;
  double load_ms = 0, weight_upload_ms = 0, refiner_ms = 0, refiner_event_ms = 0, plan_ms = 0, wall_ms = 0, output_ms = 0;
  std::vector<StepTime> steps;
};

struct TrajectoryInput {
  int video_t = 0, video_h = 0, video_w = 0, audio_t = 0;
  std::span<const float> video, audio, text, sigmas, times, step_noise;
  std::span<const double> positions;
  std::span<const std::int32_t> row_mod;
};

inline constexpr int k_max_steps = 1000;
void check_schedule(Sampler sampler, std::span<const float> sigmas);
void check_request(const Request& request);
TrajectoryResult denoise(const std::filesystem::path& checkpoint, const Request& request,
                         int device, cudaStream_t stream, TrajectoryOptions options = {},
                         const std::filesystem::path& diagnostic_output = {});

TrajectoryResult denoise(const std::filesystem::path& checkpoint, const TrajectoryInput& input,
                         int device, cudaStream_t stream, TrajectoryOptions options = {},
                         const std::filesystem::path& diagnostic_output = {});

TrajectoryResult denoise(const std::filesystem::path& checkpoint, const std::filesystem::path& fixture,
                         const std::filesystem::path& output, TrajectoryOptions options = {});

}
