#include "models/h3/pipeline.h"
#include "models/h3/pipeline/internal.h"
#include "core/cuda_raii.h"
#include "models/h3/pipeline/volta.h"
#if !defined(TELA_VOLTA_DENSE)
#include "models/h3/pipeline/modern.h"
#endif

#include "core/check.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "engine/banner.h"
#include "engine/media.h"
#include "engine/options.h"
#include "lora/lora.h"
#include "models/common/sampler.h"
#include "models/common/vram.h"
#include "models/h3/checkpoint.h"
#include "models/h3/controlnet.h"
#include "models/h3/dit_graph.h"
#include "models/h3/dwd_head.h"
#include "models/h3/hessian_h3.h"
#include "models/h3/latent_upscaler.h"
#include "models/h3/lora_policy.h"
#include "models/h3/ref_lora.h"
#include "models/h3/refmod.h"
#include "models/h3/request.h"
#include "models/h3/video_vae.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <format>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::models::h3 {

void RenderState::take_latents(model::Result& result, engine::RenderResult& out) const {
  out.latent = std::move(result.video), out.latent_c = model::latent_channels;
  out.latent_t = request.video_t, out.latent_h = request.video_h, out.latent_w = request.video_w;
  if (!result.audio.empty() && request.audio_t > 0 && eff_pack.audio_mode != engine::AudioMode::none) {
    out.audio_latent = model::unscale_audio_latent(std::move(result.audio), request.audio_scale);
    out.audio_latent_shape = {model::audio_in, model::audio_streams, request.audio_t, 0};
    out.audio_latent_ndim = 3;
  }
}

namespace {

namespace fs = std::filesystem;

struct ConfigureStage {
  model::Options next_options;
  gpu::Profile next_profile;
  std::string next_gpu_name;
  std::unique_ptr<engine::Codecs> next_codecs;
  std::optional<engine::Cache> next_cache;
#if !defined(TELA_VOLTA_DENSE)
  std::optional<plan::Resources> next_plan;
  std::optional<lora::Stack> lora_stack;
  std::optional<std::unique_ptr<model::RefLora>> next_ref_lora;
  std::optional<std::unique_ptr<model::ControlNet>> next_controlnet;
#endif
};

#if defined(TELA_VOLTA_DENSE)
constexpr bool k_volta = true;

void validate_options(const engine::Options& common) { (void)volta::resolve_options(common); }

void quantize_model(const engine::Options&, const fs::path&, cudaStream_t, tela_progress_fn, void*) {
  throw std::runtime_error("Volta native: quantization export unavailable in this build");
}

std::optional<engine::ModelSpec> probe(const Safetensors& st) {
  const auto& meta = st.metadata();
  const bool packed = meta.contains("format") &&
                      (meta.at("format") == "tela_w4a4_v1" || meta.at("format") == model::checkpoint::i16e_format) &&
                      st.has("blocks.0.attn.qkv_proj.q_weight");
  if ((!packed && !st.has("blocks.0.attn.qkv_proj.weight")) || !st.has("audio_patch_proj.weight")) return std::nullopt;
  return model_spec(ModelVariant::video_only);
}
#else
constexpr bool k_volta = false;

std::string meta_quant_name(const gpu::Precision& p) {
  return p.weights == linear::Format::int8 ? "int8" : parse::ascii_lower(model::quant_label(p));
}

void clear_model_state(model::Model& model, bool release_va) noexcept {
  model.graph_cache.reset();
  if (release_va) plan::close(model.plan);
  else plan::release_caches(model.plan);
  model.arena.release();
  if (release_va) model.branch_heap.release_va(), model.heap.release_va();
  else model.branch_heap.reset_nothrow(), model.heap.reset_nothrow();
  model.ref_lora.reset(), model.refiner_pinned.reset(), model.controlnet.reset();
  model.stream_pieces = {}, model.weights = {}, model.buffers = {}, model.resident_blocks = 0;
}

std::size_t mapped_vram_bytes(const model::Model& model) noexcept {
  return model.heap.mapped() + model.branch_heap.mapped() + model::controlnet::mapped_bytes(model) + model.arena.capacity();
}

void unpin_dit_hosts(model::Model& model) noexcept {
  model.heap.unpin_host(), model.branch_heap.unpin_host();
  if (model.controlnet) model.controlnet->heap.unpin_host();
}

void park_heaps(model::Model& model, cudaStream_t stream, const char* reason = nullptr) {
  if (stream) gpu::sync_setup(stream);
  plan::release_caches(model.plan);
  model.arena.release();
  bool parked = false;
  if (model.heap.used() > 0 && !model.heap.is_parked()) model.heap.park(stream, HostPin::unpinned), parked = true;
  if (model.branch_heap.used() > 0 && !model.branch_heap.is_parked())
    model.branch_heap.park(stream, HostPin::unpinned), parked = true;
  if (model.controlnet && model.controlnet->heap.used() > 0 && !model.controlnet->heap.is_parked())
    model.controlnet->heap.park(stream, HostPin::unpinned), parked = true;
  unpin_dit_hosts(model);
  if (parked && reason) {
    model.heap_parks.fetch_add(1, std::memory_order_relaxed);
    perf::state().record_heap_park(reason);
  }
}

std::size_t streamed_bytes(const model::Model& m) {
  if (m.resident_blocks >= model::block_count) return 0;
  std::size_t total = 0;
  for (const auto& copies : m.stream_pieces.copies)
    for (const Copy& c : copies) total += c.bytes;
  return total;
}

bool has_any_key(const Safetensors& st, std::initializer_list<std::string_view> keys) {
  return std::any_of(keys.begin(), keys.end(), [&](std::string_view k) { return st.has(k); });
}

std::optional<engine::ModelSpec> probe(const Safetensors& st) {
  if (!has_any_key(st, {"model.diffusion_model.blocks.0.attn.qkv_proj.weight",
                        "model.diffusion_model.blocks.0.attn.qkv_proj.q_weight",
                        "diffusion_model.blocks.0.attn.qkv_proj.weight",
                        "diffusion_model.blocks.0.attn.qkv_proj.q_weight", "blocks.0.attn.qkv_proj.weight",
                        "blocks.0.attn.qkv_proj.q_weight", "transformer_blocks.0.attn.to_qkv.weight",
                        "transformer.transformer_blocks.0.attn.to_qkv.weight"}))
    return std::nullopt;
  const bool has_audio =
      has_any_key(st, {"model.diffusion_model.audio_patch_proj.weight", "diffusion_model.audio_patch_proj.weight",
                       "audio_patch_proj.weight", "transformer.audio_proj_in.weight", "audio_proj_in.weight",
                       "model.diffusion_model.audio_proj_in.weight"});
  return model_spec(has_audio ? ModelVariant::image_and_video : ModelVariant::image_only);
}

void attach_dit_progress(model::Model& model, RenderState& s, model::Progress& dit_progress, int packed_rows, int steps) {
  if (!s.relay.fn && !s.relay.cancel) return;
  auto& b = s.relay.base;
  b.steps = steps, b.frames = vae::Decoder::output_frames(s.request.video_t);
  b.width = s.request.video_w * 16, b.height = s.request.video_h * 16;
  b.video_t = s.request.video_t, b.video_h = s.request.video_h, b.video_w = s.request.video_w;
  b.packed_rows = packed_rows, b.resident_blocks = model.resident_blocks, b.stream_bytes = streamed_bytes(model);
  s.relay.emit(TELA_STAGE_SAMPLE_START);
  dit_progress.ctx = &s.relay;
  dit_progress.on_block = [](void* ctx, int step, int steps_, int block, int blocks, cudaStream_t st) {
    auto* r = static_cast<ProgressRelay*>(ctx);
    if (r->cancel && r->cancel->load(std::memory_order_acquire)) throw std::runtime_error("render cancelled");
    if (!r->fn) return;
    tela_progress_event ev = r->base;
    ev.stage = TELA_STAGE_BLOCK, ev.step = step, ev.steps = steps_, ev.block = block, ev.blocks = blocks, ev.cuda_stream = st;
    r->fn(r->ctx, &ev);
  };
  dit_progress.on_step_x0 = [](void* ctx, int step, int steps_, const float* denoised, bool is_device,
                               int vt, int vh, int vw, double step_ms, cudaStream_t st) {
    auto* r = static_cast<ProgressRelay*>(ctx);
    if (r->cancel && r->cancel->load(std::memory_order_acquire)) throw std::runtime_error("render cancelled");
    if (!r->fn) return;
    r->base.dit_ms = (r->base.dit_ms < 0.0 ? 0.0 : r->base.dit_ms) + step_ms;
    tela_progress_event ev = r->base;
    ev.stage = TELA_STAGE_STEP_X0, ev.step = step, ev.steps = steps_, ev.video_t = vt, ev.video_h = vh, ev.video_w = vw;
    ev.stage_ms = step_ms, ev.denoised = denoised, ev.is_device = is_device ? 1 : 0, ev.cuda_stream = st;
    r->fn(r->ctx, &ev);
  };
  model.progress = &dit_progress;
}

void emit_summary(const model::Model& model, const tela_inputs& in, RenderState& s, const engine::Decoded& decoded,
                  const engine::RenderResult& out, double dit_ms, double total_ms) {
  if (!in.request && !s.relay.fn) {
    const std::string up_str = s.upscale_ms > 0.0 ? std::format(" upscale_ms={:.1f}", s.upscale_ms) : std::string{};
    log("stages", std::format("prompt_ms={:.1f} sheet_ms={:.1f} keyframe_ms={:.1f} guide_ms={:.1f} sound_ms={:.1f} pack_ms={:.1f} "
                              "restore_ms={:.1f}{} sample_ms={:.1f} decode_ms={:.1f}",
                              s.prompt_ms, s.sheet_ms, s.keyframe_ms, s.guide_ms, s.sound_ms, out.pack_ms,
                              out.restore_ms, up_str, out.sample_ms, out.decode_ms));
  }
  const int frames = vae::Decoder::output_frames(s.request.video_t);
  engine::RenderLine line{.name = s.name, .output_s = frames <= 1 ? 0.0 : frames / 24.0,
                          .megapixels = double(s.request.video_h) * 16 * s.request.video_w * 16 / (1024.0 * 1024.0),
                          .total_s = total_ms / 1000.0, .dit_s = dit_ms / 1000.0, .frames = frames};
  if (!in.request) line.encode_s = out.encode_ms / 1000.0, line.decode_s = out.decode_ms / 1000.0, line.vae = decoded.vae_label;
  write_text(engine::render_line(line));
  perf::state().emit(model::block_count - model.resident_blocks, model::block_count,
                     in.request ? 0.0 : out.encode_ms, dit_ms, in.request ? 0.0 : out.decode_ms, total_ms);
}
#endif

class H3Pipeline final : public engine::Pipeline {
 public:
  H3Pipeline() = default;
  ~H3Pipeline() override {
    if (configured_) {
      if (cudaSetDevice(options_.device) != cudaSuccess) (void)cudaGetLastError();
    }
    release_resources(nullptr);
  }

  void configure(const engine::Options& common, const gpu::Profile& profile, cudaStream_t stream,
                 tela_progress_fn fn, void* ctx) override {
    [[maybe_unused]] const auto start = Clock::now();
    ConfigureStage stage;
    const ConfigurePlan plan = stage_configure(common, profile, stream, fn, ctx, stage);
    commit_configure(plan, stage);
#if !defined(TELA_VOLTA_DENSE)
    if (options_.stage.role != engine::RenderRole::denoise && plan.first_configure && options_.preview != engine::PreviewMode::on && !fn)
      write_banner(since_ms(start) / 1000.0);
#endif
  }

  engine::RenderResult render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn, void* ctx) override {
    if (!is_ready_)
      throw std::runtime_error("the engine has no weights loaded: the last tela_set failed, set valid options again");
    RenderState s;
    s.eff = in;
    if constexpr (k_volta) {
      if (s.eff.request && !*s.eff.request) s.eff.request = nullptr;
      volta::check_inputs(s.eff, options_);
    }
    check_inputs(s.eff);
    gpu::DeviceGuard guard(k_volta ? options_.device : -1);
    const auto start = Clock::now();
    engine::RenderResult out;
    throw_if_cancelled(cancel_flag_);
    s.eff_pack = options_.pack;
    s.relay = {.fn = fn, .ctx = ctx, .cancel = cancel_flag_};
    auto& b = s.relay.base;
    b.steps = options_.pack.knots.size() > 1 ? model::nfe_count(options_.pack.sampler, options_.pack.knots) : 6;
    b.blocks = b.total_blocks = model::block_count;
    b.gpu_name = gpu_name_.c_str(), b.vram_budget = options_.vram_budget_bytes;
    b.encode_ms = b.dit_ms = b.decode_ms = -1.0, b.cuda_stream = stream;
    prepare_render(s, out);

    {
      perf::Range nvtx_encode("encode");
      if (s.eff.request) {
        const auto path = parse::path_from_utf8(s.eff.request);
        const bool worker = options_.stage.role == engine::RenderRole::denoise;
        s.request = worker ? engine::request::read_split(path) : engine::request::read(path, k_volta);
        if (worker) {
          log("schedule", std::format("source=request sampler={} nfe={} shift={:g}/{:g}",
              parse::name_of(model::sampler_names, s.request.sampler),
              model::nfe_count(s.request.sampler, s.request.sigmas), s.request.shift_video, s.request.shift_audio));
          if constexpr (!k_volta) engine::request::adapt_modern_text(s.request.text);
        }
        if constexpr (k_volta) {
          volta::prepare_request(s, options_);
          b.encode_ms = out.encode_ms = since_ms(start);
        } else {
          s.name = parse::utf8_from_path(parse::path_from_utf8(s.eff.request).parent_path().filename());
        }
      } else {
        if (options_.stage.role == engine::RenderRole::denoise)
          throw std::runtime_error("denoise requires a saved request");
        condition(s, out, stream, start);
        if (!options_.stage.output_request.empty()) {
          engine::request::check_split(s.request);
          engine::request::write(s.request, options_.stage.output_request);
          if (options_.stage.role == engine::RenderRole::prepare) return out;
        }
      }
    }

    const bool decode = !s.eff.request && options_.is_decode && options_.stop_after_step == 0;
    auto dit_result = sample(s, stream, out, decode);
    engine::Decoded decoded;
    if (decode) {
      decoded = decode_outputs(s, dit_result, stream, out);
      b.decode_ms = out.decode_ms;
      s.relay.emit(TELA_STAGE_DECODE_DONE, out.decode_ms);
    }

    out.frames = std::move(decoded.frames), out.frame_count = decoded.frame_count;
    out.width = decoded.width, out.height = decoded.height;
    out.audio = std::move(decoded.audio), out.audio_rate = decoded.audio_rate;
    s.take_latents(dit_result, out);
    finish_render(s, stream, dit_result, out);
    if constexpr (k_volta) {
      throw_if_cancelled(cancel_flag_);
      if (s.staged_cache && options_.is_cache) cache_ = std::move(*s.staged_cache);
    }
    const double total_ms = since_ms(start);
    s.relay.emit(TELA_STAGE_DONE, total_ms);
#if !defined(TELA_VOLTA_DENSE)
    emit_summary(model_, in, s, decoded, out, b.dit_ms, total_ms);
#endif
    return out;
  }

  void set_cancel_flag(const std::atomic<bool>* flag) noexcept override { cancel_flag_ = flag; }

  void release_vram(cudaStream_t stream) noexcept override { release_resources(stream); }

 private:
  void commit_configure(const ConfigurePlan& plan, ConfigureStage& stage) noexcept {
    options_ = std::move(stage.next_options);
    gpu_name_ = std::move(stage.next_gpu_name);
    commit_model(stage);
    if (stage.next_codecs) codecs_ = std::move(stage.next_codecs);
    else if (plan.codecs == CodecAction::reset) codecs_.reset();
    if (stage.next_cache) cache_ = std::move(*stage.next_cache);
    configured_ = true, is_ready_ = true;
  }

  void release_resources(cudaStream_t stream) noexcept {
#if !defined(TELA_VOLTA_DENSE)
    stop_text_prefault();
#endif
    if (stream) gpu::drain_teardown(stream);
    cache_ = engine::Cache{};
    codecs_.reset();
#if !defined(TELA_VOLTA_DENSE)
    clear_model_state(model_, true);
#endif
    is_ready_ = false;
  }

#if defined(TELA_VOLTA_DENSE)
  engine::ModelSpec spec() const override { return model_spec(ModelVariant::video_only); }
  engine::RenderMeta meta() const override { return {"h3", options_.checkpoint.filename().string(), quant()}; }

  const char* quant() const noexcept {
    if (options_.overrides.linear == linear::Path::w4a16) return "W4A16";
    return options_.overrides.weights.value_or(linear::Format::int8) == linear::Format::int8 ? "W8A16" : "W16A16";
  }

  ConfigurePlan stage_configure(const engine::Options& common, const gpu::Profile& profile, cudaStream_t,
                                 tela_progress_fn, void*, ConfigureStage& stage) const {
    stage.next_options = volta::resolve_options(common);
    stage.next_profile = profile;
    stage.next_gpu_name = gpu::device_name(stage.next_options.device);
    if (common.stage.role != engine::RenderRole::denoise) {
      stage.next_cache.emplace(model::conditioning_identity(stage.next_options));
      stage.next_codecs = std::make_unique<engine::Codecs>(model::make_codec_paths(stage.next_options));
    }
    return {.first_configure = !configured_, .codecs = CodecAction::reset, .reset_cache = true};
  }

  void commit_model(const ConfigureStage& stage) noexcept {
    cc_ = stage.next_profile.facts.cc;
    ++weight_generation_;
  }

  void free_vram(cudaStream_t) override {
    if (codecs_) codecs_->finish_encode();
  }

  void prepare_render(RenderState& s, engine::RenderResult& out) const {
    auto& b = s.relay.base;
    b.cc = cc_, b.quant = quant(), b.resident_blocks = model::block_count;
    b.latent_channels = model::latent_channels;
    out.encode_ms = out.sample_ms = out.decode_ms = -1;
  }

  void condition(RenderState& s, engine::RenderResult& out, cudaStream_t stream, Clock::time_point start) {
    volta::run_conditioning_and_pack(options_, weight_generation_, *codecs_, cache_, stream, s, out, start);
  }

  model::Result sample(RenderState& s, cudaStream_t stream, engine::RenderResult& out, bool) {
    auto result = volta::run_dit(options_, s, stream, out);
    out.step_ms = std::move(result.step_ms);
    return result;
  }

  engine::Decoded decode_outputs(RenderState& s, const model::Result& result,
                                 cudaStream_t stream, engine::RenderResult& out) {
    s.relay.emit(TELA_STAGE_DECODE_START);
    throw_if_cancelled(cancel_flag_);
    const auto start = Clock::now();
    auto decoded = codecs_->decode(result, s.request, {stream, cancel_flag_, out.peak_bytes});
    throw_if_cancelled(cancel_flag_);
    out.decode_ms = since_ms(start);
    log("[tela:perf]", std::format("pack_ms={:.3f} dit_load_ms={:.3f} dit_upload_ms={:.3f} "
                                   "denoise_ms={:.3f} video_decode_ms={:.3f} audio_decode_ms={:.3f}",
                                   out.pack_ms, s.dit_load_ms, s.dit_upload_ms, s.denoise_ms,
                                   decoded.video_ms, out.decode_ms - decoded.video_ms));
    return decoded;
  }

  void finish_render(RenderState&, cudaStream_t, const model::Result&, engine::RenderResult& out) const {
    if (out.frame_count) out.fps = spec().default_fps;
    if (options_.stage.role == engine::RenderRole::denoise) {
      log("[tela:perf]", std::string("backend=volta_native dit=") + quant() + " state=fp32 codecs=off");
      return;
    }
    log("[tela:perf]", std::string("backend=volta_native dit=") + quant() + " text=" +
        (options_.text_precision == text_encoder::WeightPrecision::int8 ? "W8A16" : "W16A16") +
        " state=fp32 video_vae=fp16 audio_vae=fp32");
  }

  int cc_ = 0;
  std::uint64_t weight_generation_ = 0;
#else
  engine::ModelSpec spec() const override {
    return models::h3::model_spec(model_.weights.has_audio ? ModelVariant::image_and_video : ModelVariant::image_only);
  }

  engine::RenderMeta meta() const override {
    return {.family = "h3",
            .model = options_.checkpoint.empty() ? std::string{} : options_.checkpoint.stem().string(),
            .quant = meta_quant_name(model_.profile.precision)};
  }

  ConfigurePlan stage_configure(const engine::Options& common, const gpu::Profile&, cudaStream_t stream,
                                 tela_progress_fn fn, void* ctx, ConfigureStage& stage) {
    model::Options next = resolve_options(model::parse(common, false));
    const gpu::Profile profile = model::pick_profile(gpu::read(next.device), next);
    if (common.stage.role == engine::RenderRole::denoise) {
      constexpr auto k_worker_bytes = std::size_t(32) << 30;
      if (profile.facts.cc != 120 || profile.precision.weights != linear::Format::int8 ||
          next.vram_budget_bytes > k_worker_bytes)
        throw std::runtime_error("denoise: expected SM120 and INT8 with at most 32 GiB");
      if (!next.vram_budget_bytes) next.vram_budget_bytes = std::min(profile.facts.vram, k_worker_bytes);
    }
    if (!next.controlnet.path.empty() && profile.precision.weights != linear::Format::int8 &&
        profile.precision.weights != linear::Format::bf16)
      throw engine::ValidationError("controlnet: --controlnet needs --quant dit=int8 or dit=bf16", "controlnet");
    const std::vector<lora::File> next_eff = effective_loras(next, model::has_dit_adapter_tensors(next.dwd_adapter));
    const std::vector<lora::File> cur_eff =
        configured_ ? effective_loras(options_, model::has_dit_adapter_tensors(options_.dwd_adapter))
                    : std::vector<lora::File>{};
    const fs::path next_overlay = model::resolve_adapter_overlay(next);
    check_files(next);
    std::size_t cn_bytes = 0;
    if (!next.controlnet.empty()) {
      cn_bytes = model::controlnet::estimate_bytes(next.controlnet.path, profile.precision.weights);
      const std::size_t avail = vram::usable_bytes(next.device, mapped_vram_bytes(model_), next.vram_budget_bytes);
      if (cn_bytes > avail)
        throw engine::ValidationError(
            std::format("controlnet: {} requires {:.2f} GiB VRAM ({}) which exceeds the {:.2f} GiB usable VRAM budget; "
                        "raise --vram-budget or drop --controlnet",
                        parse::utf8_from_path(next.controlnet.path.filename()),
                        double(cn_bytes) / double(std::size_t(1) << 30),
                        profile.precision.weights == linear::Format::int8 ? "int8" : "bf16",
                        double(avail) / double(std::size_t(1) << 30)),
            "vram-budget");
    }
    const Safetensors ckpt_probe(next.checkpoint);
    model::validate_head_compat(ckpt_probe, next.checkpoint, next_eff, next.dwd_adapter, next_overlay);

    ConfigurePlan plan = plan_configure(next, profile.precision, cur_eff, next_eff);
    next.image_vae = plan.effective_image_vae;

    stage.next_gpu_name = gpu::device_name(next.device);
    stage.next_options = std::move(next);
    stage.next_profile = profile;
    if (plan.reopen_plan) stage.next_plan.emplace(plan::open(effective_attention(stage.next_options)));
    if (plan.weights != WeightAction::keep)
      stage.lora_stack.emplace(lora::open(next_eff, model::linears_for(ckpt_probe).all, model::lora_policy()));
    if (plan.reload_ref_lora) stage.next_ref_lora.emplace(open_ref_lora(stage.next_options));

    const gpu::Profile prev_profile = model_.profile;
    const std::size_t prev_vram_budget = model_.vram_budget;
    bool weights_released = false, rebranch_started = false, controlnet_released = false;
    ScopeGuard on_abort{[&] {
      if (controlnet_released) is_ready_ = false;
      if (weights_released) {
        release_resources(stream);
        model_.profile = prev_profile, model_.vram_budget = prev_vram_budget;
      } else if (rebranch_started) {
        model::clear_branches(model_, true);
        if (plan.had_prev_branches) is_ready_ = false;
      }
    }};

    stage_weights(plan, next_overlay, next_eff, stage, stream, fn, ctx, weights_released, rebranch_started);
    stage_controlnet(stage, cn_bytes, stream, controlnet_released);
    if (common.stage.role != engine::RenderRole::denoise) {
      const char* head_src = model::apply_head_defaults(stage.next_options, model_.weights.head, model_.weights.has_audio);
      build_default_knots(stage.next_options, head_src);
      log_head_config(plan, stage.next_options, model_.weights);
      warn_multistage_sampler_compat(stage.next_options, model_.weights);
      if (plan.reset_cache) stage.next_cache.emplace(model::conditioning_identity(stage.next_options));
      stage_codecs(plan, stage, stream);
    }

    on_abort.dismiss();
    return plan;
  }

  void commit_model(ConfigureStage& stage) noexcept {
    model_.profile = stage.next_profile;
    model_.vram_budget = options_.vram_budget_bytes;
    if (stage.next_plan) model_.plan = std::move(*stage.next_plan);
    if (stage.next_ref_lora) model_.ref_lora = std::move(*stage.next_ref_lora);
    if (stage.next_controlnet) model_.controlnet = std::move(*stage.next_controlnet);
  }

  void prepare_render(RenderState& s, engine::RenderResult&) const {
    s.eff_attn = effective_attention(options_);
    if (s.eff.frames == 0 && !model_.weights.has_audio) s.eff.frames = 1;
    if (!model_.weights.has_audio && s.eff.frames > 1)
      throw std::runtime_error("inputs: image-only checkpoint only supports single-frame rendering (--frames 1)");
    if (s.eff.cfg_scale <= 0.f && options_.cfg_scale > 0.f) s.eff.cfg_scale = options_.cfg_scale;
    if (!s.eff.prompt_neg && !options_.prompt_neg.empty()) s.eff.prompt_neg = options_.prompt_neg.c_str();
    auto& b = s.relay.base;
    b.resident_blocks = model_.resident_blocks;
    b.is_spark = s.eff_attn.variant == plan::Variant::spark ? 1 : 0, b.spark_topk = s.eff_attn.topk;
    b.cc = model_.profile.facts.cc, b.quant = model::quant_label(model_.profile.precision);
  }

  void condition(RenderState& s, engine::RenderResult& out, cudaStream_t stream, Clock::time_point) {
    models::h3::resolve_inputs(options_, model_, s);
    engine::Codecs& codecs = ensure_codecs(stream);
    stop_text_prefault();
    models::h3::run_conditioning_and_pack(options_, model_, codecs, cache_, stream, s, out);
  }

  model::Result sample(RenderState& s, cudaStream_t stream, engine::RenderResult& out, bool decode) {
    const auto& in = s.eff;
    auto start_decode_prefetch = [&]() -> engine::Codecs::PrefetchGuard {
      if (!decode) return {};
      std::vector<engine::Stage> stages;
      if (s.request.dwd_adapter.empty() && options_.dwd_adapter.empty())
        stages.push_back((s.request.video_t == 1 && !options_.image_vae.empty()) ? engine::Stage::image_dec
                                                                                : engine::Stage::video_dec);
      if (s.eff_pack.needs_audio_decode() && s.request.audio_t > 0) stages.push_back(engine::Stage::audio_dec);
      return stages.empty() ? engine::Codecs::PrefetchGuard{}
                            : ensure_codecs().prefetch(stages, model_.resident_blocks < model::block_count ? 2 : 4);
    };

    auto& prep_guard = s.decode_prep;
    if (!s.two_stage.active) prep_guard = start_decode_prefetch();

    model::Result dit_result = run_dit(s, in, stream, out);
    if (s.two_stage.active) {
      const bool run_stage2 =
          models::h3::run_latent_upscale_handoff(options_, model_, ensure_codecs(), dit_result, stream, s, out);
      s.two_stage.active = false;
      prep_guard = start_decode_prefetch();
      if (run_stage2) {
        const double s1_refiner = dit_result.refiner_ms, s1_sample = out.sample_ms, s1_restore = out.restore_ms;
        std::vector<double> s1_steps = std::move(dit_result.step_ms);
        dit_result = run_dit(s, in, stream, out);
        out.sample_ms += s1_sample, out.restore_ms += s1_restore, dit_result.refiner_ms += s1_refiner;
        s1_steps.insert(s1_steps.end(), dit_result.step_ms.begin(), dit_result.step_ms.end());
        dit_result.step_ms = std::move(s1_steps);
      }
    }
    return dit_result;
  }

  void finish_render(RenderState& s, cudaStream_t stream, model::Result& dit_result, engine::RenderResult& out) {
    out.peak_bytes = std::max(s.dit_peak_bytes, mapped_vram_bytes(model_));
    if (!options_.is_oneshot && model_.profile.residency == gpu::Residency::park) park_heaps(model_, stream);
    out.fps = (out.frame_count > 1 || model_.weights.has_audio) ? 24.f : 0.f;
    out.step_ms = std::move(dit_result.step_ms);

    s.relay.base.dit_ms = dit_result.refiner_ms + std::accumulate(out.step_ms.begin(), out.step_ms.end(), 0.0);
  }

  void free_vram(cudaStream_t stream) override {
    if (stream) gpu::sync_setup(stream);
    model_.graph_cache.reset();
    park_heaps(model_, stream);
    codecs_.reset();
    if (stream) gpu::sync_setup(stream);
  }

  std::size_t vram_mapped_bytes() const noexcept override {
    return mapped_vram_bytes(model_);
  }

  engine::ResidencyStatus residency_status() const noexcept override {
    engine::ResidencyStatus st{};
    if (codecs_) {
      st = codecs_->residency_status();
    } else {
      st.has_aux_stages = true;
      st.preload_requested = options_.is_preload_codecs;
      st.aux_tier = os::HostTier::disk;
      st.degraded_reason = options_.is_preload_codecs ? "" : "preload_disabled";
    }
    st.host_resident_bytes += model_.heap.host_shadow_bytes() + model_.branch_heap.host_shadow_bytes() +
                              (model_.controlnet ? model_.controlnet->heap.host_shadow_bytes() : 0);
    st.spill_bytes += model_.heap.spill_bytes() + model_.branch_heap.spill_bytes() +
                      (model_.controlnet ? model_.controlnet->heap.spill_bytes() : 0);
    st.heap_parks = model_.heap_parks.load(std::memory_order_relaxed);
    return st;
  }

  ConfigurePlan plan_configure(const model::Options& next, const gpu::Precision& next_precision,
                               const std::vector<lora::File>& cur_eff, const std::vector<lora::File>& next_eff) const {
    return models::h3::plan_configure(
        {.configured = configured_,
         .is_ready = is_ready_,
         .has_audio = model_.weights.has_audio,
         .head_kind = model_.weights.head.kind,
         .precision = model_.profile.precision,
         .options = &options_},
        next, next_precision, cur_eff, next_eff);
  }

  void stop_text_prefault() noexcept { text_prefaulter_.stop(), prefault_text_.reset(); }

  void start_text_prefault(const fs::path& text_encoder, int device) {
    stop_text_prefault();
    if (text_encoder.empty()) return;
    std::error_code ec;
    if (!fs::is_regular_file(text_encoder, ec) || ec) return;
    try {
      Safetensors st(text_encoder);
      const std::size_t total = st.total_bytes();
      if (total == 0 || os::plan_host_tier(total, 0, vram::probe_host_budget(device)) == os::HostTier::disk) return;
      std::vector<os::PrefaultRange> ranges;
      ranges.reserve(st.shard_count());
      for (std::size_t i = 0; i < st.shard_count(); ++i) {
        const os::MappedFile& shard = st.shard(i);
        if (!shard.empty() && !shard.is_cached(0, shard.size())) ranges.push_back({shard.data(), shard.size()});
      }
      if (ranges.empty()) return;
      prefault_text_.emplace(std::move(st));
      text_prefaulter_.start(std::move(ranges));
    } catch (...) {
      stop_text_prefault();
    }
  }

  std::size_t dit_peer_host_need(const model::Options& opts) const noexcept {
    if (model_.heap.used() > 0) return 0;
    std::error_code ec;
    std::size_t dit_est =
        (!opts.checkpoint.empty() && fs::is_regular_file(opts.checkpoint, ec) && !ec)
            ? static_cast<std::size_t>(fs::file_size(opts.checkpoint, ec))
            : 0;
    if (!opts.controlnet.empty() && fs::is_regular_file(opts.controlnet.path, ec) && !ec)
      dit_est = vram::sat_add(dit_est, static_cast<std::size_t>(fs::file_size(opts.controlnet.path, ec)));
    const std::size_t vram_avail = vram::usable_bytes_or_fallback(opts.device, 0, opts.vram_budget_bytes);
    return vram::sat_sub(dit_est, vram_avail);
  }

  engine::CodecPaths codec_paths_for(const model::Options& opts, bool preload) const {
    engine::CodecPaths paths = model::make_codec_paths(opts);
    paths.is_preload_codecs = preload;
    paths.peer_host_need_bytes = dit_peer_host_need(opts);
    return paths;
  }

  engine::Codecs& ensure_codecs(cudaStream_t stream = nullptr) {
    if (!codecs_) {
      const engine::CodecPaths paths = codec_paths_for(options_, options_.is_preload_codecs);
      if (options_.is_preload_codecs && stream && engine::Codecs::host_fits_codecs(paths))
        models::h3::ensure_vram(model_, options_.device, options_.vram_budget_bytes, stream,
                                engine::k_codec_preload_vram_bytes, std::size_t(512) << 20, "preload_codecs");
      codecs_ = std::make_unique<engine::Codecs>(paths);
    }
    return *codecs_;
  }

  void stage_weights(const ConfigurePlan& plan, const fs::path& overlay, std::span<const lora::File> next_eff,
                     ConfigureStage& stage, cudaStream_t stream, tela_progress_fn fn, void* ctx,
                     bool& weights_released, bool& rebranch_started) {
    if (plan.weights == WeightAction::keep) return;
    if (plan.weights == WeightAction::rebranch) {
      rebranch_started = true;
      model::attach_branches(model_, *stage.lora_stack, stream);
      return;
    }
    const model::Options& next = stage.next_options;
    const bool dwd_has_dit = model::has_dit_adapter_tensors(next.dwd_adapter);
    model::W4A4LoadOptions w4a4_opts = make_w4a4_opts(next, overlay);
    if (dwd_has_dit)
      log("dwd_adapter", std::format("folding DiT adapter overlay + LoRA from {}", next.dwd_adapter.filename().string()));
    else if (!overlay.empty())
      log("adapter_overlay", std::format("folding DiT adapter overlay + LoRA from {}{}", overlay.filename().string(),
                                         next.dwd_adapter.empty() ? " (Video VAE mode)" : ""));
    if (fn) {
      w4a4_opts.on_calibrate = make_calibrate_cb(fn, ctx, stage.next_profile.facts.cc, stage.next_gpu_name,
                                                 model::quant_label(stage.next_profile.precision),
                                                 next.vram_budget_bytes, stream, {});
      w4a4_opts.on_calibrate(0, model::block_count, 0.0, "load:" + next.checkpoint.filename().string());
    }
    weights_released = true;
    if (plan.weights == WeightAction::reload_new_device) {
      release_resources(stream);
    } else {
      stop_text_prefault();
      if (stream) gpu::sync_setup(stream);
      if (plan.codecs == CodecAction::reset) codecs_.reset();
      clear_model_state(model_, false);
      is_ready_ = false;
    }
    model_.profile = stage.next_profile, model_.vram_budget = next.vram_budget_bytes;
    model_.heap.set_spill_dir(next.spill_dir), model_.branch_heap.set_spill_dir(next.spill_dir);
    if (!codecs_ && next.stage.role != engine::RenderRole::denoise) start_text_prefault(next.text_encoder, next.device);
    model::load(model_, next.checkpoint, *stage.lora_stack, stream, w4a4_opts);
    if (!loras_with(next_eff, lora::Apply::branch).empty()) model::attach_branches(model_, *stage.lora_stack, stream);
    else model_.branch_heap.reset();
  }

  void stage_controlnet(ConfigureStage& stage, std::size_t cn_bytes, cudaStream_t stream, bool& controlnet_released) {
    const std::filesystem::path& path = stage.next_options.controlnet.path;
    const linear::Format format = stage.next_profile.precision.weights;
    if (path.empty()) {
      if (model_.controlnet) stage.next_controlnet.emplace(nullptr);
      return;
    }
    if (model_.controlnet && model_.controlnet->path == path && model_.controlnet->format == format) return;
    if (model_.controlnet) {
      if (stream) gpu::sync_setup(stream);
      controlnet_released = true;
      model_.controlnet.reset();
    }
    const std::size_t headroom_bytes =
        model::controlnet::needs_conversion(path, format) ? (std::size_t(1024) << 20) : (std::size_t(512) << 20);
    models::h3::ensure_vram(model_, stage.next_options.device, stage.next_options.vram_budget_bytes, stream,
                            cn_bytes, headroom_bytes, nullptr);
    stage.next_controlnet.emplace(model::controlnet::load(path, format, stream, stage.next_options.spill_dir));
  }

  void stage_codecs(const ConfigurePlan& plan, ConfigureStage& stage, cudaStream_t stream) {
    const model::Options& next = stage.next_options;
    if (plan.codecs == CodecAction::reset) codecs_.reset();
    const bool preload = next.is_preload_codecs;
    const engine::CodecPaths paths = codec_paths_for(next, preload);
    const bool want_new = preload && (plan.codecs == CodecAction::reset ||
                                      (plan.codecs == CodecAction::reconfigure_preload && !codecs_) ||
                                      (plan.codecs == CodecAction::keep && (plan.first_configure || (plan.reloads_weights() && !codecs_))));
    if (preload && stream && (want_new || plan.codecs == CodecAction::reconfigure_preload) &&
        engine::Codecs::host_fits_codecs(paths))
      models::h3::ensure_vram(model_, next.device, next.vram_budget_bytes, stream,
                              engine::k_codec_preload_vram_bytes, std::size_t(512) << 20, "preload_codecs");
    if (plan.codecs == CodecAction::reconfigure_preload && codecs_)
      codecs_->configure(next.vram_budget_bytes, preload, paths.peer_host_need_bytes);
    else if (want_new)
      stage.next_codecs = std::make_unique<engine::Codecs>(paths);
    else if (codecs_)
      codecs_->set_peer_host_need(paths.peer_host_need_bytes);
  }

  void write_banner(double ready_s) const {
    const engine::PackSettings& pack = options_.pack;
    write_text(engine::banner({.model = options_.checkpoint.stem().string(), .preset = engine::preset_label(options_),
                               .ready_s = ready_s, .gpu = gpu_name_,
                               .profile = model_.profile, .power_limit_w = {}, .loras = options_.loras,
                               .attention = options_.attention,
                               .dense_steps = pack.knots.size() > 1
                                                  ? plan::warmup_steps(options_.attention, model::nfe_count(pack.sampler, pack.knots))
                                                  : 0,
                               .weights_bytes = model_.heap.used(), .arena_bytes = model_.arena.capacity(),
                               .peak_bytes = mapped_vram_bytes(model_),
                               .vram_bytes = model_.profile.facts.vram, .is_colour = engine::has_colour(2),
                               .resident_blocks = model_.resident_blocks, .total_blocks = model::block_count}));
  }

  model::Result run_dit(RenderState& s, const tela_inputs& in, cudaStream_t stream, engine::RenderResult& out) {
    auto mark = Clock::now();
    model::Progress dit_progress{};
    ScopeGuard detach_progress{[&] { model_.progress = nullptr; }};
    std::unique_ptr<model::hessian::Capture> hessian_cap;
    if (!options_.capture_hessians.empty()) {
      model::hessian::CaptureConfig hcfg{.out_dir = options_.capture_hessians,
                                         .layers = model::default_dit_layers(model::block_count),
                                         .group_names = model::hessian::av_group_names(),
                                         .max_dim = model::ffn, .scales_filename = "h3-act-scales.safetensors"};
      hessian_cap = std::make_unique<model::hessian::Capture>(hcfg);
      model_.hessian_capture = hessian_cap.get();
      log("hessian", std::format("capturing 200 DiT layers -> {} (vram={:.0f} MiB)", options_.capture_hessians.string(),
                                 double(hessian_cap->vram_bytes()) / (1024.0 * 1024.0)));
    }
    ScopeGuard detach_hessian{[&] { model_.hessian_capture = nullptr; }};

    const plan::Settings win_attn = s.wplan.is_windowed() ? model::windowed_attention(s.eff_attn) : s.eff_attn;
    if (s.wplan.is_windowed() && !(win_attn == s.eff_attn))
      log("[tela:perf]", "event=windowed_cache_disable reason=windowed impact=reuse_ref_and_step_cache_off");
    const std::size_t stage_bytes =
        (s.wplan.is_windowed() || in.request || !s.request.dwd_adapter.empty() || !options_.is_decode ||
         options_.stop_after_step > 0 || s.two_stage.active)
            ? 0
            : ensure_codecs().decode_scratch_bytes(s.request.video_t, s.request.video_h, s.request.video_w,
                                                   s.request.audio_t, s.eff_pack.audio_mode, s.eff_pack.audio_window);
    if (!s.wplan.is_windowed())
      model::prepare(model_, s.request, s.eff_attn, stage_bytes, stream,
                     options_.stage.role == engine::RenderRole::denoise);
    else
      model::prepare(model_, model::make_window_request(s.wpacked.base_request, s.ctx_windows, s.window_schedule.seq_steps),
                     win_attn, 0, stream);
    gpu::sync_setup(stream);
    out.restore_ms = since_ms(mark);
    const auto& base_req = s.wplan.is_windowed() ? s.wpacked.base_request : s.request;
    std::span<const float> prog_sigmas(base_req.sigmas);
    if (!s.wplan.is_windowed() && base_req.stop_after_step > 0 &&
        base_req.stop_after_step + 1 < int(prog_sigmas.size()))
      prog_sigmas = prog_sigmas.first(std::size_t(base_req.stop_after_step + 1));
    const int base_nfes = prog_sigmas.size() >= 2 ? model::nfe_count(base_req.sampler, prog_sigmas) : 1;
    attach_dit_progress(model_, s, dit_progress, s.wplan.is_windowed() ? s.ctx_windows[0].layout.rows : s.request.layout.rows,
                        s.wplan.is_windowed() ? int(s.ctx_windows.size()) * base_nfes : base_nfes);
    mark = Clock::now();
    model::Result dit_res =
        s.wplan.is_windowed()
            ? model::render_windowed(model_, s.wpacked.base_request, s.ctx_windows, win_attn, stream,
                                     s.window_schedule.seq_steps)
            : model::render(model_, s.request, s.eff_attn, stream);
    out.sample_ms = since_ms(mark);
    if (hessian_cap) {
      gpu::sync_download(stream);
      hessian_cap->finalize();
      log("hessian", std::format("finalized Hessians in {}", options_.capture_hessians.string()));
    }
    s.dit_peak_bytes = std::max(s.dit_peak_bytes, mapped_vram_bytes(model_));
    return dit_res;
  }

  engine::Decoded decode_outputs(RenderState& s, const model::Result& dit_res, cudaStream_t stream,
                                 engine::RenderResult& out) {
    engine::Codecs& codecs = ensure_codecs();
    ScopeGuard finish_decode{[&] { codecs.finish_decode(); }};
    const std::size_t decode_scratch =
        dit_res.dwd_frames.empty()
            ? codecs.decode_scratch_bytes(s.request.video_t, s.request.video_h, s.request.video_w, s.request.audio_t,
                                          s.eff_pack.audio_mode, s.eff_pack.audio_window)
            : ((s.eff_pack.needs_audio_decode() && s.request.audio_t > 0) ? (std::size_t(512) << 20) : 0);
    if (decode_scratch > model_.arena.capacity()) {
      const std::size_t budget = models::h3::effective_budget_bytes(model_, options_.device, options_.vram_budget_bytes);
      const std::size_t mapped = model_.heap.mapped() + model_.branch_heap.mapped();
      if (options_.is_oneshot && mapped + decode_scratch + (std::size_t(256) << 20) > budget) {
        if (stream) gpu::sync_setup(stream);
        model_.graph_cache.reset();
        plan::release_caches(model_.plan);
        model_.arena.release(), model_.branch_heap.release(), model_.heap.release();
        model_.controlnet.reset();
        is_ready_ = false;
      } else {
        models::h3::ensure_vram(model_, options_.device, options_.vram_budget_bytes, stream, decode_scratch,
                                std::size_t(256) << 20, "decode_vram");
      }
    }
    models::h3::release_dit_host_pins(model_, stream);
    if (s.relay.fn) {
      s.relay.base.dit_ms = dit_res.refiner_ms + std::accumulate(dit_res.step_ms.begin(), dit_res.step_ms.end(), 0.0);
      s.relay.emit(TELA_STAGE_DECODE_START);
    }
    const auto mark = Clock::now();
    engine::Decoded decoded;
    {
      perf::Range nvtx_vae("vae_decode");
      decoded = codecs.decode(dit_res, s.request, s.eff, s.geometry, model_.arena, stream, s.eff_pack.audio_mode,
                              s.eff_pack.audio_window);
    }
    models::h3::composite_canvas(s.canvas, options_.mask, decoded);
    out.decode_ms = since_ms(mark);
    if (s.relay.fn) {
      if (!decoded.frames.empty() && decoded.frame_count > 0 && decoded.width > 0 && decoded.height > 0) {
        const int idx = decoded.frame_count / 2;
        const std::size_t fbytes = std::size_t(decoded.width) * std::size_t(decoded.height) * 3;
        if (std::size_t(idx + 1) * fbytes <= decoded.frames.size()) {
          s.relay.base.decoded_rgb = decoded.frames.data() + std::size_t(idx) * fbytes;
          s.relay.base.decoded_w = decoded.width, s.relay.base.decoded_h = decoded.height;
        }
      }
    }
    return decoded;
  }

  model::Model model_;
  std::optional<Safetensors> prefault_text_;
  os::AsyncPrefaulter text_prefaulter_;
#endif

  model::Options options_;
  std::unique_ptr<engine::Codecs> codecs_;
  engine::Cache cache_;
  std::string gpu_name_;
  bool configured_ = false;
  bool is_ready_ = false;
  const std::atomic<bool>* cancel_flag_ = nullptr;
};

}

#if !defined(TELA_VOLTA_DENSE)
std::size_t effective_budget_bytes(const model::Model& model, int device, std::size_t vram_budget_bytes) {
  return vram::usable_bytes(device, mapped_vram_bytes(model), vram_budget_bytes, model::controlnet::mapped_bytes(model));
}

void release_dit_host_pins(model::Model& model, cudaStream_t stream) {
  if (stream) gpu::sync_setup(stream);
  plan::release_caches(model.plan);
  unpin_dit_hosts(model);
}

void ensure_vram(model::Model& model, int device, std::size_t vram_budget_bytes, cudaStream_t stream,
                 std::size_t need_bytes, std::size_t headroom_bytes, const char* reason) {
  const std::size_t budget = effective_budget_bytes(model, device, vram_budget_bytes);
  const std::size_t mapped = model.heap.mapped() + model.branch_heap.mapped();
  if (mapped + need_bytes + headroom_bytes <= budget) {
    if (model.arena.capacity() > need_bytes) model.arena.release();
    return;
  }
  model.arena.release();
  const std::size_t keep_budget_bytes = budget > need_bytes + headroom_bytes ? budget - need_bytes - headroom_bytes : 0;
  bool evicted = false;
  if (model.branch_heap.mapped() > 0 && mapped > keep_budget_bytes && !model.branch_heap.is_parked())
    model.branch_heap.park(stream, HostPin::unpinned), evicted = true;
  const std::size_t branch_mapped = model.branch_heap.mapped();
  const std::size_t heap_budget_bytes = keep_budget_bytes > branch_mapped ? keep_budget_bytes - branch_mapped : 0;
  if (model.heap.mapped() > heap_budget_bytes) {
    const auto& w = model.weights;
    std::size_t keep_bytes = 0;
    if (heap_budget_bytes > 0 && model.heap.used() > 0) {
      for (int r = model::block_count - 1; r >= 1; --r)
        if (w.block_offset[r] > 0 && w.block_offset[r] <= heap_budget_bytes) { keep_bytes = w.block_offset[r]; break; }
      if (keep_bytes == 0 && w.non_block_bytes > 0 && w.non_block_bytes <= heap_budget_bytes)
        keep_bytes = w.non_block_bytes;
    }
    model.heap.set_resident(keep_bytes, stream, HostPin::unpinned);
    evicted = true;
  }
  if (need_bytes + headroom_bytes > budget && model.controlnet && model.controlnet->heap.mapped() > 0 &&
      !model.controlnet->heap.is_parked()) {
    model.controlnet->heap.park(stream, HostPin::unpinned);
    evicted = true;
  }
  if (evicted && reason) {
    model.heap_parks.fetch_add(1, std::memory_order_relaxed);
    perf::state().record_heap_park(reason);
  }
}
#endif

const engine::Family& family() {
  static const engine::Family k_h3_family{
      .name = "h3",
      .probe = &probe,
      .options = &model::option_defs,
      .validate = &validate_options,
      .find_default_ckpt = &model::find_default_checkpoint,
      .create = []() -> std::unique_ptr<engine::Pipeline> { return std::make_unique<H3Pipeline>(); },
      .quantize = &quantize_model,
  };
  return k_h3_family;
}

}
