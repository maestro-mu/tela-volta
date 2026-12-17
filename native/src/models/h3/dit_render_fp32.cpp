#include "models/h3/trajectory.h"
#include "models/h3/dit_sampler_internal.h"
#include "models/h3/dit_execution.h"
#include "models/h3/dit_fp32.h"

#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "models/h3/kernels/dit_embed.h"
#include "models/common/sampler.h"
#include "nn/f32/norm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>

namespace tela::model::dense {
namespace {

using Clock = std::chrono::steady_clock;

double milliseconds(Clock::time_point begin) {
  return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
}

struct Events {
  std::vector<gpu::Event> values;
  std::vector<cudaEvent_t> handles;
  explicit Events(int count) {
    for (int i = 0; i < count; ++i) values.push_back(gpu::Event::create(cudaEventDefault));
    for (const auto& value : values) handles.push_back(value.get());
  }
  void record(int i, cudaStream_t s) { values[i].record(s); }
  double between(int a, int b) const {
    float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, values[a], values[b])); return ms;
  }
};

void sample_rows(float* dst, const float* src, int rows, int width, int stride, cudaStream_t stream) {
  for (int r = 0; r < 17; ++r) {
    auto* row = dst + std::size_t(r) * stride;
    if (stride > width) CUDA_CHECK(cudaMemsetAsync(row, 0, std::size_t(stride) * sizeof(float), stream));
    CUDA_CHECK(cudaMemcpyAsync(row, src + std::size_t(r * (rows - 1) / 16) * width,
                               std::size_t(width) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  }
}

struct HeadTrace {
  Events& events;
  cudaStream_t stream;
  const float* rows;
  float* samples;
  int video_rows, audio_rows;

  void video_done() const { events.record(1, stream); }

  void projected(layout::Kind kind) const {
    if (!samples) return;
    if (kind == layout::Kind::video) sample_rows(samples, rows, video_rows, video_in, video_in, stream);
    else sample_rows(samples + 17 * video_in, rows, audio_rows, audio_in, video_in, stream);
  }
};

void save_tensor(const std::filesystem::path& path, const std::string& name, const float* data,
                  std::vector<std::int64_t> shape, cudaStream_t stream) {
  const std::uint64_t bytes = std::accumulate(shape.begin(), shape.end(), std::uint64_t(sizeof(float)), std::multiplies<>());
  const TensorSpec spec{name, "F32", std::move(shape), bytes};
  SafetensorsStreamWriter writer(path, {&spec, 1});
  writer.write_dev(data, bytes, stream);
  writer.finish();
}

}

Result denoise(const std::filesystem::path& checkpoint, const Request& request, int device_id, cudaStream_t stream,
               TrajectoryStats& stats, TrajectoryOptions options, const std::filesystem::path& output) {
  check_request(request);
  if (options.graph && request.sampler == Sampler::res_multistep)
    throw std::runtime_error("Volta native: res_multistep requires --cuda-graph off");
  if (options.graph && !request.cond_video.empty())
    throw std::runtime_error("Volta native: reference CUDA Graph is not qualified");
  if (options.resident < 0 || options.resident > block_count || options.slots < 1 || options.slots > 2 ||
      options.chunk_rows <= 0 || (options.graph && (options.resident != block_count || options.trace)))
    throw std::runtime_error("trajectory: invalid residency/chunk/graph policy");
  if (options.policy != kernels::numeric::Policy::normal && options.policy != kernels::numeric::Policy::strict &&
      options.policy != kernels::numeric::Policy::diagnostic) throw std::runtime_error("trajectory: invalid numeric policy");
  if (options.source != WeightSource::pageable && options.source != WeightSource::pinned && options.source != WeightSource::staged)
    throw std::runtime_error("trajectory: invalid weight source");
  if (!output.empty() && std::filesystem::exists(output) && !std::filesystem::is_empty(output))
    throw std::runtime_error("trajectory: output directory must be empty");
  const auto load_begin = Clock::now();
  gpu::DeviceGuard device(device_id);
  if (stream) {
    int owner = -1;
    CUDA_CHECK(cudaStreamGetDevice(stream,&owner));
    if (owner != device_id) throw std::runtime_error("trajectory: stream device mismatch");
  }
  if (options.trace && output.empty()) throw std::runtime_error("trajectory: trace requires diagnostic output");
  const int rows = request.layout.rows, text = request.text.rows();
  const int count = int(request.sigmas.size()) - 1, steps = options.steps ? options.steps : count;
  if (steps <= 0 || steps > count) throw std::runtime_error("trajectory: invalid step limit");
  if (options.attention.variant == plan::Variant::spark && (options.graph || options.trace))
    throw std::invalid_argument("SM70 Spark requires eager execution without trajectory capture");
  const int sparse = spark_plan(options.attention, request.layout, count).sparse_rows;
  (void)gpu::pick_block(gpu::read(device_id), gpu::compiled_backends(),
                        {.storage = options.expected_storage.value_or(options.path == linear::Path::w4a16 ?
                             linear::Format::int4 : linear::Format::int8),
                         .path = options.path, .spark = sparse != 0});
  if ((!options.fixture_times.empty() || !options.fixture_rows.empty()) &&
      (options.fixture_times.size() != std::size_t(count) * 2 || options.fixture_rows.size() != std::size_t(count) * rows))
    throw std::runtime_error("trajectory: incomplete fixture modulation");
  const auto nv = request.video.size(), na = request.audio.size(), floats = nv + na;
  const auto& sigmas = request.sigmas;
  const auto evals = eval_schedule(request.sampler, sigmas);
  if (int(evals.size()) != count || nfe_count(request.sampler, sigmas) != count)
    throw std::logic_error("Volta native: expected one evaluation per step");
  std::vector<Modulation> step_mods;
  step_mods.reserve(count);
  int max_timesteps=1;
  for (int step=0;step<count;++step) {
    auto mod = detail::modulation_at(request, evals[step]);
    if (!options.fixture_times.empty()) {
      const float first=options.fixture_times[2*step], last=options.fixture_times[2*step+1];
      if (mod.timesteps.size()>2 || !std::isfinite(first) || !std::isfinite(last) || first<0.f || last>1.f || first>last ||
          std::abs(first-mod.timesteps.front())>1e-6f || std::abs(last-mod.timesteps.back())>1e-6f)
        throw std::runtime_error("trajectory: timestep disagrees with shared modulation");
      for (int row=0;row<rows;++row)
        if (options.fixture_rows[std::size_t(step)*rows+row]!=mod.row_mod[row])
          throw std::runtime_error("trajectory: row mapping disagrees with shared modulation");
      mod.timesteps.front()=first;
      if (mod.timesteps.size()>1) mod.timesteps.back()=last;
    }
    max_timesteps=std::max(max_timesteps,int(mod.timesteps.size()));
    step_mods.push_back(std::move(mod));
  }
  const auto video_segment=layout::output_segment(request.layout,layout::Kind::video);
  const auto audio_segment=layout::output_segment(request.layout,layout::Kind::audio);
  const int vr = video_segment.end - video_segment.begin, ar = audio_segment.end - audio_segment.begin;
  const auto sample_outputs = [&](float* dst, const float* h) {
    sample_rows(dst, h + std::size_t(video_segment.begin) * hidden, vr, hidden, hidden, stream);
    sample_rows(dst + 17 * hidden, h + std::size_t(audio_segment.begin) * hidden, ar, hidden, hidden, stream);
  };
  std::vector<float> identity(6 * hidden);
  std::fill(identity.begin() + 2 * hidden, identity.begin() + 3 * hidden, 1.f);
  std::fill(identity.begin() + 5 * hidden, identity.end(), 1.f);
  Arena ring_arena;
  float* ref_table = nullptr;
  int* scales = nullptr;
  float *samples = nullptr, *head_samples = nullptr, *head_values = nullptr, *embed_samples = nullptr;
  Slots slots;
  slots.add(head_samples, options.trace ? std::size_t(steps * 2 * 17 * hidden) : 0, 0, 8);
  slots.add(head_values, options.trace ? std::size_t(steps * 2 * 17 * video_in) : 0, 0, 8);
  slots.add(embed_samples, options.trace ? std::size_t(2 * 17 * hidden) : 0, 0, 8);
  slots.add(samples, options.trace ? std::size_t(steps * 3 * 17 * hidden) : 0, 0, 8);
  slots.add(scales, options.trace ? std::size_t(steps * block_count * 9 * heads) : 0, 0, 8);
  slots.add(ref_table, std::size_t(6 * hidden), detail::setup, detail::refiner);
  const Shape shape{.rows = rows, .chunk_rows = options.chunk_rows, .sparse_rows = sparse, .path = options.path};
  std::unique_ptr<Spark> pending;
  std::byte* spark_state = nullptr;
  if (sparse) {
    pending = std::make_unique<Spark>(options.attention, request.layout.plan, count, block_count,
                                      heads, options.policy, device_id, stream);
    slots.add(spark_state, pending->state_bytes(), detail::setup, detail::head);
  }
  const detail::DitShape dims{.rows = rows, .text = text, .max_sparse_rows = sparse, .steps = steps, .timesteps = max_timesteps,
      .hist = steps > 1 ? history_count(request.sampler) : 0, .floats = floats,
      .video_floats = nv, .audio_floats = na, .cond_video = request.cond_video.size(),
      .has_step_noise = noise_count(request.sampler, sigmas) != 0};
  TrajectoryStats metrics;
  metrics.total_steps = count;
  metrics.spark_state_bytes = pending ? pending->state_bytes() : 0;
  metrics.reference_rows = int(request.cond_video.size()/video_in); metrics.max_timesteps = max_timesteps;
  metrics.rows = rows; metrics.text_rows = text; metrics.video_rows = vr; metrics.audio_rows = ar;
  auto model = dense::load(checkpoint, options, std::move(slots), steps, metrics, stream, dims);
  // Stream drain before arena release
  auto spark = std::move(pending);
  if (spark) spark->bind(spark_state, spark->state_bytes());
  const auto& b = model->buffers;
  auto* const h = b.h;
  auto* const refined = b.text;
  auto* const x = b.x;
  auto* const prediction = b.denoised;
  auto* const head_rows = b.head_rows;
  auto* const cond_video = b.cond_video;
  const auto& w = model->weights;
  if (metrics.ring_bytes) ring_arena.resize(metrics.ring_bytes);
  auto workspace = std::make_shared<Workspace>(shape, options.policy, device_id, stream, metrics.scratch_bytes);
  if (workspace->allocated_bytes() != metrics.scratch_bytes) throw std::logic_error("H3 workspace plan mismatch");
  gpu::StreamSyncGuard drain(stream);
  detail::upload(cond_video, request.cond_video, stream);
  Events refiner_events(2);
  detail::upload(x, request.video, stream);
  detail::upload(x + nv, request.audio, stream);
  detail::upload(b.positions, request.layout.positions, stream);
  embed::build_rope(b.positions, rows, w.inv_freq, b.rope, stream);
  CUDA_CHECK(cudaMemcpyAsync(ref_table, identity.data(), identity.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);
  metrics.load_ms = milliseconds(load_begin);
  std::vector<std::unique_ptr<Block>> refiner_bound;
  const auto ref_begin = Clock::now();
  refiner_events.record(0, stream);
  {
    auto c = workspace->context();
    detail::upload(b.text_states, request.text.fp32(), stream);
    const auto status = workspace->status();
    nn::f32::Execution exec{{1, 1, device_id, stream}, options.policy, status, status + 3, status + 4, status + 5};
    auto project = [&](const linear::Weight& condition, linear::Format format) {
      nn::f32::Linear{condition, format, options.chunk_rows}.forward(c,
          nn::Tensor<const float>{b.text_states, text, text_dim}, {h, text, hidden}, exec);
    };
    auto refine = [&](const RefinerBlock& block, linear::Format format) {
      Input in{h, ref_table, {nullptr, nullptr, 0, 1, 6 * hidden}, nullptr, 1, 1, 1};
      refiner_bound.push_back(std::make_unique<Block>(Shape{text, hidden, heads, ffn, options.chunk_rows}, block,
          gpu::pick_block(gpu::read(device_id), gpu::compiled_backends(), {.storage = format}), options.policy, in, device_id, stream, workspace));
      refiner_bound.back()->run(1, 1, 1);
    };
    detail::run_refiner(w, project, refine, [&](const __nv_bfloat16* weight) {
      linear::compat::a16::rms_norm(h, weight, refined, text, hidden, eps, stream);
    });
  }
  refiner_events.record(1, stream);
  metrics.refiner_status=workspace->finish();
  if (!metrics.refiner_status.ok())
    throw std::runtime_error("trajectory: fatal refiner status linear="+std::to_string(metrics.refiner_status.linear)+
        " attention="+std::to_string(metrics.refiner_status.attention)+" epilogue="+std::to_string(metrics.refiner_status.epilogue));
  metrics.refiner_event_ms = refiner_events.between(0, 1);
  metrics.refiner_ms = milliseconds(ref_begin);
  if (!output.empty()) std::filesystem::create_directories(output);
  const auto refiner_output_begin = Clock::now();
  if (!output.empty()) save_tensor(output / "refined.safetensors", "hidden", refined, {text, hidden}, stream);
  const auto refiner_output_ms = milliseconds(refiner_output_begin);
  const auto plan_begin = Clock::now();
  std::vector<std::unique_ptr<Block>> bound;
  for (int i = 0; i < options.resident; ++i) {
    Input in{h, b.adaln, {nullptr, b.row_mod, 0, max_timesteps * modalities, 6 * hidden}, b.rope, std::uint64_t(i + 1), 1, 1};
    bound.push_back(std::make_unique<Block>(shape, w.blocks[i],
        gpu::pick_block(gpu::read(device_id), gpu::compiled_backends(), {.storage = w.formats.blocks, .path = options.path}), options.policy, in, device_id, stream, workspace));
  }
  const int tail_blocks = block_count - options.resident;
  const auto& pieces = model->stream_pieces;
  std::unique_ptr<PinnedUploader> uploader;
  if (tail_blocks && options.source == WeightSource::staged) uploader = std::make_unique<PinnedUploader>();
  std::vector<std::unique_ptr<Block>> streamed;
  for (int i = options.resident; i < block_count; ++i) for (int slot = 0; slot < options.slots; ++slot) {
    auto* base = ring_arena.at(std::size_t(slot) * pieces.slot_bytes);
    auto weights = rebase_block(w.blocks[i], model->heap.base_address() + w.block_offset[i],
                                reinterpret_cast<std::uintptr_t>(base));
    weights.adaln = w.blocks[i].adaln;
    weights.adaln_bias = w.blocks[i].adaln_bias;
    Input in{h, b.adaln, {nullptr, b.row_mod, 0, max_timesteps * modalities, 6 * hidden}, b.rope, std::uint64_t(i + 1), 1, 1};
    streamed.push_back(std::make_unique<Block>(shape, weights,
        gpu::pick_block(gpu::read(device_id), gpu::compiled_backends(), {.storage = w.formats.blocks, .path = options.path}), options.policy, in, device_id, stream, workspace));
  }
  metrics.pinned_bytes = std::max(metrics.pinned_bytes, Pinned::total_pinned_bytes());
  metrics.arena_bytes = model->arena.capacity();
  std::size_t free = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free, &total)); metrics.free_peak = free;
  Events events(5), head_events(3), block_events(block_count + 1), copy_begin(steps * tail_blocks), copy_end(steps * tail_blocks);
  Events layer_events(options.trace ? 5*block_count : 0);
  std::unique_ptr<Ring> ring;
  if (tail_blocks) ring = std::make_unique<Ring>(pieces, options.slots, ring_arena.at(0), stream, uploader.get(),
      Ring::Trace{copy_begin.handles, copy_end.handles});
  metrics.plan_ms = milliseconds(plan_begin);
  metrics.steps.reserve(steps);
  const auto begin = Clock::now();
  gpu::PaceWindow pace_window;
  Clock::time_point step_begin;
  double lease_wall_ms = 0;
  const auto eval_model = [&](int step, const EvalPoint& eval, const float* x_in, bool) {
    const auto& mod = step_mods[step];
    Clock::time_point lease_begin;
    Trace trace;
    const auto begin_block = [&](int i) {
      if (options.on_block) options.on_block(step, i);
      block_events.record(i, stream);
      norm::project_adaln(b.curve, int(mod.timesteps.size()), w.blocks[i].adaln, w.blocks[i].adaln_bias, modalities * 6 * hidden, b.adaln, stream);
      if (options.trace) {
        trace.scales = {scales + std::size_t(step * block_count + i) * 9 * heads, std::size_t(9 * heads)};
        trace.normalized=layer_events.handles[5*i]; trace.qkv=layer_events.handles[5*i+1];
        trace.attention=layer_events.handles[5*i+2]; trace.out=layer_events.handles[5*i+3];
        trace.mlp=layer_events.handles[5*i+4];
      }
      if (i >= options.resident) lease_begin = Clock::now();
    };
    const auto run = [&](const plan::Position& at, const std::byte* base, int piece) {
      const int i = at.block;
      if (base) {
        if (piece == 0 && uploader && !uploader->ready()) throw std::runtime_error("trajectory: requested pinned staging is unavailable");
        lease_wall_ms += milliseconds(lease_begin);
        streamed[(i - options.resident) * options.slots + piece % options.slots]->run(i + 1, 1, 1, false, trace, spark.get(), at);
      } else {
        bound[i]->run(i + 1, 1, 1, options.graph && step > 0, trace, spark.get(), at);
      }
    };
    const auto finish = [&](const plan::Position& at) {
      if (options.on_block_done) options.on_block_done(step, at.block);
    };
    const auto sample = [&](int i) {
      if (options.trace && (i == 0 || i == 24 || i == 49)) {
        const int selected = i == 0 ? 0 : i == 24 ? 1 : 2;
        sample_rows(samples + std::size_t(step * 3 + selected) * 17 * hidden, h, rows, hidden, hidden, stream);
      }
    };
    const HeadTrace capture{head_events, stream, head_rows,
                            options.trace ? head_values + std::size_t(step) * 2 * 17 * video_in : nullptr, vr, ar};
    detail::evaluate(*model, request, step, count, eval, mod, x_in, prediction, &capture, stream, [&] {
      if (options.trace && step == 0) sample_outputs(embed_samples, h);
      events.record(1, stream);
      detail::run_dit_blocks_eager(*model, request.layout, step, count, ring.get(), step * tail_blocks,
                                   RingMode::block, stream, begin_block, run, finish, sample);
      block_events.record(block_count, stream);
      events.record(2, stream);
      const auto status = workspace->finish();
      if (!status.ok())
        throw std::runtime_error("trajectory: fatal block status at step " + std::to_string(step) +
                                 " linear=" + std::to_string(status.linear) + " attention=" + std::to_string(status.attention) +
                                 " epilogue=" + std::to_string(status.epilogue));
      if (spark) {
        metrics.spark_hits = spark->hits();
        metrics.spark_misses = spark->misses();
      }
      head_events.record(0, stream);
      if (options.trace) sample_outputs(head_samples + std::size_t(step) * 2 * 17 * hidden, h);
    });
    head_events.record(2, stream);
    norm::f32::check_finite(prediction, floats, workspace->status() + 2, stream);
    if (!workspace->finish().ok()) throw std::runtime_error("trajectory: fatal head status at step " + std::to_string(step));
    events.record(3, stream);
    if (options.on_step_x0) options.on_step_x0(step,prediction,milliseconds(step_begin));
  };
  const auto with_step = [&](int step, int, const detail::StepHistory& history, const auto& advance) {
    step_begin = Clock::now();
    lease_wall_ms = 0;
    events.record(0, stream);
    advance();
    norm::f32::check_finite(x, floats, workspace->status() + 2, stream);
    events.record(4, stream); events.values.back().sync();
    if (!workspace->finish().ok()) throw std::runtime_error("trajectory: fatal scheduler status at step " + std::to_string(step));
    metrics.steps.push_back({events.between(0, 1), events.between(1, 2), events.between(2, 3), events.between(3, 4),
                             milliseconds(step_begin), 0, 0, head_events.between(0, 1), head_events.between(1, 2), workspace->finish()});
    metrics.steps.back().lease_wall_ms = lease_wall_ms;
    for (int i = 0; i < tail_blocks; ++i) {
      float transfer = 0;
      CUDA_CHECK(cudaEventElapsedTime(&transfer, copy_begin.values[step * tail_blocks + i], copy_end.values[step * tail_blocks + i]));
      metrics.steps.back().h2d_ms += transfer;
    }
    for (int i = 0; i < block_count; ++i) {
      auto& timing=metrics.steps.back();
      timing.block_ms[i] = block_events.between(i, i + 1);
      if (options.trace) {
        timing.attention_ms+=layer_events.between(5*i+1,5*i+2);
        timing.linear_ms+=layer_events.between(5*i,5*i+1)+layer_events.between(5*i+2,5*i+3);
        timing.mlp_ms+=layer_events.between(5*i+3,5*i+4);
      }
    }
    metrics.pinned_bytes = std::max(metrics.pinned_bytes, Pinned::total_pinned_bytes());
    ++metrics.forwards;
    CUDA_CHECK(cudaMemGetInfo(&free, &total)); metrics.free_peak = std::min(metrics.free_peak, free);
    const auto archive_begin = Clock::now();
    if (!output.empty()) save_tensor(output / ("prediction-" + std::to_string(step) + ".safetensors"), "packed", prediction, {std::int64_t(floats)}, stream);
    if (!output.empty()) save_tensor(output / ("latent-" + std::to_string(step) + ".safetensors"), "packed", x, {std::int64_t(floats)}, stream);
    if (options.trace && history.prev) {
      save_tensor(output / ("history-" + std::to_string(step) + ".safetensors"), "packed", history.prev, {std::int64_t(floats)}, stream);
      if (cond_video)
        save_tensor(output / ("reference-" + std::to_string(step) + ".safetensors"), "rows", cond_video,
                    {std::int64_t(request.cond_video.size()/video_in),video_in}, stream);
    }
    metrics.output_ms += milliseconds(archive_begin);
  };
  detail::run_denoise_loop(request, b, evals, steps, nullptr, stream, eval_model, [] {}, with_step);
  metrics.wall_ms = milliseconds(begin) - metrics.output_ms;
  const auto output_begin = Clock::now();
  if (!output.empty())
    save_tensor(output / "video.safetensors", "latent", x,
                {1, latent_channels, request.video_t, request.video_h, request.video_w}, stream);
  Result result;
  result.refiner_ms = metrics.refiner_event_ms;
  result.step_ms.reserve(metrics.steps.size());
  for (const auto& step : metrics.steps) result.step_ms.push_back(step.wall_ms);
  detail::download_result(result, b, request, stream, [] {});
  if (!output.empty()) {
    const std::vector<std::int64_t> ashape{1, audio_in, audio_streams, request.audio_t};
    const auto audio = unscale_audio_latent(result.audio, request.audio_scale);
    const std::pair<std::string, TensorView> tensor{"latent", {Dtype::f32, ashape,
        reinterpret_cast<const std::byte*>(audio.data()), audio.size() * sizeof(float)}};
    write_safetensors(output / "audio.safetensors", {&tensor, 1});
  }
  if (options.trace) {
    if (!request.cond_video.empty())
      save_tensor(output / "reference.safetensors", "rows", cond_video,
                  {std::int64_t(request.cond_video.size()/video_in),video_in}, stream);
    save_tensor(output / "head-inputs.safetensors", "hidden", head_samples, {steps, 2, 17, hidden}, stream);
    save_tensor(output / "head-values.safetensors", "values", head_values, {steps, 2, 17, video_in}, stream);
    save_tensor(output / "embed-values.safetensors", "hidden", embed_samples, {2, 17, hidden}, stream);
    save_tensor(output / "block-samples.safetensors", "hidden", samples, {steps, 3, 17, hidden}, stream);
    const TensorSpec spec{"scales", "I32", {steps, block_count, 9, heads}, std::uint64_t(steps * block_count * 9 * heads) * sizeof(int)};
    SafetensorsStreamWriter writer(output / "attention-scales.safetensors", {&spec, 1});
    writer.write_dev(scales, spec.bytes, stream); writer.finish();
  }
  metrics.output_ms += milliseconds(output_begin) + refiner_output_ms;
  stats = std::move(metrics);
  return result;
}

}
