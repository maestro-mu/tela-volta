#include "symbols.h"
#include "core/os.h"
#include "core/check.h"
#include "core/sha256.h"
#include "engine/media.h"
#include "models/h3/audio_vae.h"
#include "models/h3/cache.h"
#include "models/h3/request.h"
#include "models/h3/sheets.h"
#include "models/h3/trajectory.h"
#include "models/h3/video_vae_fp16.h"
#include "models/qwen3vl/f32.h"

#include <chrono>
#include <fstream>
#include <iostream>

using namespace tela;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Cancel = const std::atomic<bool>*;
using Bytes = std::vector<std::uint8_t>;
using Floats = std::vector<float>;
using Sheets = std::vector<engine::Sheet>;
using namespace std::string_view_literals;

const auto start = Clock::now();
const auto mode = os::env_var("OBSERVE");
const auto output = fs::path(os::env_var("TRACE_DIR"));
const auto target = os::env_var("CANCEL_AT");
thread_local tela_engine* active;
thread_local std::string_view stage;
thread_local int launches;
bool fired = false;

double ms(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

void mark(std::string_view name) {
  std::size_t avail = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&avail, &total));
  std::cerr << "boundary " << name << " ms=" << std::fixed << ms(start) << " device_bytes=" << total - avail
            << " pinned_bytes=" << os::currently_pinned_bytes() << '\n';
}

void enter(std::string_view name) {
  mark(name);
  stage = name;
  launches = 0;
}

void interrupt(std::string_view name) {
  if (!fired && active && name == target) {
    fired = true;
    tela_cancel(active);
    std::cerr << "cancel_at=" << name << " launches=" << launches << '\n';
  }
}

template<class T>
std::string hash(const T& v) { return Sha256().update(v.data(), v.size() * sizeof(*v.data())).hex(); }

#define INTERCEPT(type, name, args) \
  type real_##name args asm("__real_" SYMBOL_##name); \
  type wrap_##name args asm("__wrap_" SYMBOL_##name); \
  type wrap_##name args

INTERCEPT(void, render, (tela_engine& e, const tela_inputs& in, tela_outputs& out)) {
  active = &e;
  enter("render");
  ScopeGuard clear([&] { active = nullptr; mark("return"); });
  if (in.sheet_count)
    std::cerr << "input bytes=" << std::strlen(in.prompt) << " rgb="
              << hash(std::span(in.sheets->rgb, std::size_t(in.sheets->width) * in.sheets->height * 3)) << '\n';
  real_render(e, in, out);
  if (mode == "short" || mode == "switch") {
    std::cerr << "raw rgb=" << hash(std::span(out.frames, std::size_t(out.frame_count) * out.width * out.height * 3))
              << " pcm=" << hash(std::span(out.audio, std::size_t(out.audio_samples) * 2)) << '\n';
  }
  std::cerr << "step_ms";
  for (int i = 0; i < out.steps; ++i) std::cerr << ' ' << out.step_ms[i];
  std::cerr << '\n';
}

INTERCEPT(engine::Cache::Result, refresh, (engine::Cache* cache, const tela_inputs& in, const engine::Geometry& g,
          bool bypass, const engine::KeyframeInputs* keyframes, engine::PromptCacheKey pk, const engine::Encoders* enc)) {
  const auto result = real_refresh(cache, in, g, bypass, keyframes, pk, enc);
  mark("conditioned");
  const auto& p = result.encoded.prompt;
  std::cerr << "prompt rows=" << p.states.rows() << " features=" << p.states.features() << " fp32="
            << (p.states.dtype() == Dtype::f32) << " vision=" << p.vision_rows.size() << " tags="
            << std::count(p.tags.begin(), p.tags.end(), 0) << " kept=" << std::count(p.keep.begin(), p.keep.end(), 1)
            << " sha256=" << hash(p.states.bytes()) << '\n';
  for (const auto& s : result.encoded.sheets)
    std::cerr << "sheet h=" << s.h << " w=" << s.w << " sha256=" << hash(s.latent) << '\n';
  return result;
}

INTERCEPT(text_encoder::Prompt, encode, (text_encoder::Fp32Encoder* e, const text_encoder::Tokens& head,
          const text_encoder::Picture& pic, const text_encoder::Tokens& tail, cudaStream_t stream, Cancel cancel,
          const text_encoder::Fp32Trace& original)) {
  auto trace = original;
  trace.observe = [](std::string_view name, int layer, nn::Tensor<float>, cudaStream_t) {
    if (name == "vision") enter("vision");
    if (name == "vision_done") mark(name);
    if (name == "switch") enter("switch");
    if (name == "upload") enter("upload");
    if (name == "initial") enter("lm");
    if (name == "lm" && layer == 2) interrupt("lm");
    if (name == "readback") mark(name);
  };
  auto result = real_encode(e, head, pic, tail, stream, cancel, trace);
  enter("text_return");
  return result;
}

INTERCEPT(Sheets, sheets, (std::span<const tela_picture> pics, std::span<const engine::SheetGeometry> g,
          vae::Encoder& enc, Arena& arena, cudaStream_t stream, Cancel cancel, std::size_t budget)) {
  enter("vae");
  auto result = real_sheets(pics, g, enc, arena, stream, cancel, budget);
  enter("vae_return");
  return result;
}

INTERCEPT(model::dense::TrajectoryResult, denoise, (const fs::path& checkpoint, const model::Request& request,
          int device, cudaStream_t stream, model::dense::TrajectoryOptions options, const fs::path& directory)) {
  enter("dit");
  const auto before = hash(request.cond_video);
  const bool save = mode == "short" || (mode == "switch" && request.video_t == 42);
  if (save) {
    fs::create_directories(output);
    engine::request::write(request, output / "request.safetensors");
    if (mode == "short") options.trace = true;
    std::cerr << "layout rows=" << request.layout.rows << " ref_begin=" << request.layout.ref_video_begin
              << " ref_end=" << request.layout.ref_video_end << " engine_180=" << request.layout.engine_row.at(180)
              << " timesteps=";
    for (int i = 0; i < 8; ++i)
      std::cerr << model::assign_modulation(request, request.sigmas.at(i)).timesteps.size();
    std::cerr << '\n';
  }
  auto result = real_denoise(checkpoint, request, device, stream, std::move(options),
                             mode == "short" ? output / "result" : directory);
  mark("dit_return");
  if (before != hash(request.cond_video)) throw std::runtime_error("conditioning changed");
  std::cerr << "trajectory ref_unchanged=1 pinned_bytes=" << result.pinned_bytes << " vram_bytes="
            << result.total_bytes - result.free_peak << " rows=" << result.rows << " video=" << hash(result.video)
            << " audio=" << hash(result.audio) << '\n';
  if (save && mode == "switch") {
    const auto write = [](const char* name, const Floats& data) {
      std::ofstream file(output / name, std::ios::binary);
      file.exceptions(std::ios::failbit | std::ios::badbit);
      file.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
    };
    write("video.f32", result.video);
    write("audio.f32", result.audio);
  }
  return result;
}

INTERCEPT(Bytes, video, (vae::Fp16Decoder* d, const float* latent, int t, int h, int w, cudaStream_t stream,
          Floats* frames, Cancel cancel)) {
  enter("video");
  auto result = real_video(d, latent, t, h, w, stream, frames, cancel);
  enter("video_return");
  return result;
}

INTERCEPT(Floats, audio, (const audio_vae::DecoderHostModel& model, const float* latent, int steps, void* scratch,
          cudaStream_t stream)) {
  enter("audio");
  auto result = real_audio(model, latent, steps, scratch, stream);
  enter("audio_return");
  return result;
}

#ifdef INTERRUPTS
INTERCEPT(cudaError_t, launch, (const void* func, dim3 grid, dim3 block, void** args, std::size_t bytes, cudaStream_t stream)) {
  const auto code = real_launch(func, grid, block, args, bytes, stream);
  if (code == cudaSuccess && ++launches == 5) interrupt(stage);
  return code;
}
INTERCEPT(cudaError_t, copy, (void* dst, const void* src, std::size_t bytes, cudaMemcpyKind kind, cudaStream_t stream)) {
  const auto code = real_copy(dst, src, bytes, kind, stream);
  if (code == cudaSuccess && stage == "upload" && kind == cudaMemcpyHostToDevice && ++launches == 3) interrupt(stage);
  return code;
}
#endif

#ifdef CLI
INTERCEPT(tela_engine*, open, (const char* const* opts, int count, tela_progress_fn fn, void* ctx)) {
  const auto begin = Clock::now();
  auto* engine = real_open(opts, count, fn, ctx);
  std::cerr << "open_ms=" << ms(begin) << '\n';
  return engine;
}

INTERCEPT(void, media, (const tela_outputs& out, const fs::path& path, const engine::VideoEncodeOptions& options, double fps)) {
  const auto begin = Clock::now();
  real_media(out, path, options, fps);
  std::cerr << "mp4_ms=" << ms(begin) << '\n';
}
#endif
