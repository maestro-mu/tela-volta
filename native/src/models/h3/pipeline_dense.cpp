#include "models/h3/pipeline.h"
#include "models/h3/pipeline/internal.h"
#include "models/h3/pipeline/volta.h"
#include "models/h3/options.h"
#include "models/h3/pack.h"
#include "models/h3/request.h"
#include "models/h3/cache.h"
#include "models/h3/sheets.h"
#include "models/h3/trajectory.h"
#include "models/h3/prompt_format.h"
#include "models/h3/video_vae_fp16.h"
#include "models/h3/video_vae_plan.h"
#include "models/h3/audio_vae.h"
#include "models/qwen3vl/f32.h"
#include "core/check.h"
#include "models/common/vram.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "models/common/tokenizer.h"

#include <chrono>
#include <format>

namespace tela::models::h3 {
namespace {

struct DenseCodecs {
  text_encoder::Fp32Encoder encoder;
  text_encoder::Tokenizer tokenizer;

  explicit DenseCodecs(const model::Options& o)
      : encoder(o.text_encoder, o.device, o.vram_budget_bytes),
        tokenizer(o.tokenizer, model::prompt_format::added_tokens()) {}

  engine::Prompt encode_prompt(const tela_inputs& in, const engine::Geometry& g, cudaStream_t stream,
                               const std::atomic<bool>* cancel, const text_encoder::Fp32Trace& trace) {
    const auto& cfg = encoder.config();
    const text_encoder::Clip clip{.prompt = in.prompt};
    if (g.sheets.empty()) {
      auto tokens = model::prompt_format::format_clip(tokenizer, clip, cfg, 0, 0);
      auto states = encoder.encode(tokens, stream, cancel, trace);
      encoder.release_gpu();
      return {std::move(states), std::move(tokens.tags), std::vector<std::uint8_t>(tokens.ids.size(), 1)};
    }
    const auto fitted = engine::fit_vision_sheet(engine::input_sheets(in).front(), g.sheets.front(), 1);
    const text_encoder::Picture sheet{fitted.rgb.data(), fitted.height, fitted.width, {}, fitted.label_index};
    const auto head = model::prompt_format::format_sheets(tokenizer, sheet, cfg);
    const auto tail = model::prompt_format::format_clip(tokenizer, clip, cfg, int(head.ids.size()), head.next);
    auto prompt = encoder.encode(head, sheet, tail, stream, cancel, trace);
    return {.states = std::move(prompt.states), .tags = std::move(prompt.tags), .keep = std::move(prompt.keep),
            .vision_rows = std::move(prompt.vision_rows), .sheet_vision_count = prompt.sheet_vision_count};
  }

  engine::Cache::Result condition(engine::Cache& staged, const tela_inputs& in, const engine::Geometry& g,
                                  const model::Options& o, std::uint64_t generation, cudaStream_t stream,
                                  const std::atomic<bool>* cancel, const std::function<void()>& capture_peak) {
    engine::Encoders enc;
    enc.prompt = [&](const tela_inputs& input, const engine::Geometry& shape) {
      return encode_prompt(input, shape, stream, cancel, {.on_stage_done = capture_peak});
    };
    enc.sheets = [&](const tela_inputs& input, const engine::Geometry& shape) {
      throw_if_cancelled(cancel);
      auto video = vae::Encoder::load(o.video_vae, vae::EncodePrecision::fp16);
      const auto budget = vram::usable_bytes(o.device, 0, o.vram_budget_bytes);
      video->set_vram_budget(budget);
      Arena arena;
      auto sheets = engine::encode_sheets(engine::input_sheets(input), shape.sheets, *video, arena, stream, cancel, budget);
      capture_peak();
      return sheets;
    };
    const engine::PromptEncoding encoding{Dtype::f32, model::text_dim, "volta-a16/vae-fp16/lanczos", generation};
    return staged.refresh(in, g, !o.is_cache, nullptr, {.encoding = encoding}, &enc);
  }
};

class DensePipeline final : public engine::Pipeline {
 public:
  engine::ModelSpec spec() const override { return model_spec(ModelVariant::video_only); }
  engine::RenderMeta meta() const override { return {"h3",options_.checkpoint.filename().string(),quant()}; }
  void set_cancel_flag(const std::atomic<bool>* flag) noexcept override { cancel_=flag; }
  void configure(const engine::Options& common,const gpu::Profile&,cudaStream_t,
                  tela_progress_fn,void*) override {
    auto next=volta::resolve_options(common);
    auto codecs = std::make_unique<DenseCodecs>(next);
    engine::Cache cache(model::conditioning_identity(next));
    auto gpu_name=gpu::device_name(next.device);
    gpu_name_=std::move(gpu_name);
    options_=std::move(next);
    codecs_ = std::move(codecs);
    cache_ = std::move(cache);
    ++weight_generation_;
  }
  void free_vram(cudaStream_t) override { if (codecs_) codecs_->encoder.release_gpu(); }
  engine::RenderResult render(const tela_inputs& in,cudaStream_t stream,tela_progress_fn fn,void* ctx) override {
    volta::check_inputs(in, options_);
    auto raw = in;
    if (raw.request && !*raw.request) raw.request = nullptr;
    check_inputs(raw);
    gpu::DeviceGuard guard(options_.device);
    engine::RenderResult out;
    out.encode_ms=out.sample_ms=out.decode_ms=-1;
    const auto render_start=Clock::now();
    auto start=render_start;
    engine::Geometry geometry;
    model::Request request;
    const bool captured=in.request && *in.request;
    int progress_steps=int(options_.pack.knots.size())-1, packed_rows=0;
    if (captured) {
      request=engine::request::read(in.request, true);
      volta::prepare_request(request, options_, in.cfg_scale);
      geometry.width=request.video_w*16; geometry.height=request.video_h*16;
      geometry.video_t=request.video_t; geometry.audio_t=request.audio_t;
      geometry.frames=vae::decode_frame_count(request.video_t);
      progress_steps=int(request.sigmas.size())-1;
      packed_rows=request.layout.rows;
    } else {
      geometry=engine::geometry(in,options_.pack);
      if (geometry.video_t > 8192 || geometry.width / 16 > 8192 || geometry.height / 16 > 8192)
        throw std::runtime_error("Volta native: requested geometry exceeds bounded plan");
      const auto rows = std::int64_t(geometry.video_t) * (geometry.width / 32) * (geometry.height / 32) +
                        std::int64_t(geometry.audio_t) * model::audio_streams +
                        (geometry.sheet_width / 32) * (geometry.sheet_height / 32);
      if (rows > 1000000 - 32768)
        throw std::runtime_error("Volta native: requested geometry exceeds bounded plan");
      vae::check_fp16_decode_shape(geometry.video_t,geometry.height/16,geometry.width/16);
    }
    auto capture_peak=[&] {
      std::size_t free=0,total=0;
      CUDA_CHECK(cudaMemGetInfo(&free,&total));
      out.peak_bytes=std::max(out.peak_bytes,total-free);
    };
    auto emit=[&](tela_stage stage,double ms=0,int step=0,int block=0,const float* denoised=nullptr) {
      if (!fn) return;
      const tela_progress_event event{.stage=stage,.step=step,.steps=progress_steps,
          .block=block,.blocks=model::block_count,.frames=geometry.frames,.width=geometry.width,.height=geometry.height,
          .video_t=geometry.video_t,.video_h=geometry.height/16,.video_w=geometry.width/16,
          .packed_rows=packed_rows,.resident_blocks=model::block_count,.total_blocks=model::block_count,.cc=70,
          .gpu_name=gpu_name_.c_str(),.quant=quant(),.vram_budget=options_.vram_budget_bytes,.stage_ms=ms,
          .encode_ms=out.encode_ms,.dit_ms=out.sample_ms,.decode_ms=out.decode_ms,
          .denoised=denoised,.is_device=denoised ? 1 : 0,.cuda_stream=stream,.latent_channels=model::latent_channels};
      fn(ctx,&event);
    };
    engine::Cache staged;
    if (captured) {
      out.encode_ms = since_ms(start);
      start = Clock::now();
    } else {
      emit(TELA_STAGE_ENCODE_START);
      throw_if_cancelled(cancel_);
      if (options_.is_cache) staged = cache_;
      const auto encoded = codecs_->condition(staged, in, geometry, options_, weight_generation_, stream, cancel_,
                                              capture_peak);
      out.is_cache_hit = encoded.is_hit;
      out.encode_ms = since_ms(start);
      log("[tela:perf]", std::format("prompt_ms={:.3f} sheet_ms={:.3f}", encoded.prompt_ms, encoded.sheet_ms));
      emit(TELA_STAGE_ENCODE_DONE, out.encode_ms);
      throw_if_cancelled(cancel_);
      start = Clock::now();
      request = engine::pack(encoded.encoded, in, options_.pack);
      model::dense::check_request(request);
    }
    const int rows=request.layout.rows;
    packed_rows=rows;
    out.pack_ms=since_ms(start);
    model::dense::TrajectoryOptions run;
    run.cap_bytes=options_.vram_budget_bytes;
    run.graph=options_.attention.cuda_graph==plan::CudaGraph::on;
    run.on_block=[&](int,int) {
      if (cancel_ && cancel_->load(std::memory_order_acquire)) throw std::runtime_error("render cancelled");
    };
    run.on_block_done=[&](int step,int block) { emit(TELA_STAGE_BLOCK,0,step,block+1); };
    run.on_step_x0=[&](int step,const float* values,double ms) { emit(TELA_STAGE_STEP_X0,ms,step,0,values); };
    emit(TELA_STAGE_SAMPLE_START);
    throw_if_cancelled(cancel_);
    start=Clock::now();
    auto latent=model::dense::denoise(options_.checkpoint,request,options_.device,stream,run);
    out.sample_ms=since_ms(start);
    out.peak_bytes=std::max(out.peak_bytes,latent.total_bytes-latent.free_peak);
    for (const auto& step:latent.steps) out.step_ms.push_back(step.wall_ms);
    if (!captured) {
      emit(TELA_STAGE_DECODE_START);
      throw_if_cancelled(cancel_);
      start=Clock::now();
      {
        vae::Fp16Decoder decoder(options_.video_vae,options_.device,options_.vram_budget_bytes);
        out.frames=decoder.decode(latent.video.data(),request.video_t,request.video_h,request.video_w,stream,nullptr,cancel_);
        capture_peak();
      }
      const auto video_ms = since_ms(start);
      throw_if_cancelled(cancel_);
      {
        const auto decoder=audio_vae::DecoderHostModel::load(options_.audio_vae,audio_vae::Math::fp32,0,cancel_);
        if (!decoder) throw std::runtime_error("audio load cancelled");
        Arena arena;
        const auto scratch=audio_vae::decode_scratch_bytes(*decoder,request.audio_t);
        if (scratch>vram::usable_bytes(options_.device,0,options_.vram_budget_bytes))
          throw std::runtime_error("Volta native: audio decoder exceeds VRAM budget");
        arena.resize(scratch);
        out.audio=audio_vae::decode(*decoder,latent.audio.data(),request.audio_t,arena.at(0),stream);
        for (const float value:out.audio)
          if (!std::isfinite(value)) throw std::runtime_error("Volta native: nonfinite decoded PCM");
        capture_peak();
      }
      if (cancel_ && cancel_->load(std::memory_order_acquire)) throw std::runtime_error("render cancelled");
      out.decode_ms=since_ms(start);
      log("[tela:perf]", std::format("pack_ms={:.3f} dit_load_ms={:.3f} dit_upload_ms={:.3f} "
                                     "denoise_ms={:.3f} video_decode_ms={:.3f} audio_decode_ms={:.3f}",
                                     out.pack_ms, latent.load_ms, latent.weight_upload_ms, latent.wall_ms,
                                     video_ms, out.decode_ms - video_ms));
      emit(TELA_STAGE_DECODE_DONE,out.decode_ms);
      out.frame_count=geometry.frames; out.width=geometry.width; out.height=geometry.height; out.fps=24.f;
      out.audio_rate=audio_vae::k_sample_rate;
    }
    out.latent=std::move(latent.video);
    out.latent_c=model::latent_channels; out.latent_t=request.video_t; out.latent_h=request.video_h; out.latent_w=request.video_w;
    log("[tela:perf]",std::string("backend=volta_native dit=")+quant()+" text="+
        (options_.text_precision==text_encoder::WeightPrecision::int8 ? "W8A16" : "W16A16")+
        " state=fp32 video_vae=fp16 audio_vae=fp32");
    if (cancel_ && cancel_->load(std::memory_order_acquire)) throw std::runtime_error("render cancelled");
    if (!captured && options_.is_cache) cache_ = std::move(staged);
    emit(TELA_STAGE_DONE,since_ms(render_start));
    return out;
  }
 private:
  model::Options options_;
  std::unique_ptr<DenseCodecs> codecs_;
  const char* quant() const noexcept {
    return options_.overrides.weights.value_or(linear::Format::int8)==linear::Format::int8 ? "W8A16" : "W16A16";
  }
  std::string gpu_name_;
  engine::Cache cache_;
  std::uint64_t weight_generation_=0;
  const std::atomic<bool>* cancel_=nullptr;
};

}

const engine::Family& family() {
  static const engine::Family family{
      .name="h3",
      .probe=[](const Safetensors& st)->std::optional<engine::ModelSpec> {
        if (!st.has("blocks.0.attn.qkv_proj.weight") || !st.has("audio_patch_proj.weight")) return std::nullopt;
        return model_spec(ModelVariant::video_only);
      },
      .options=&model::option_defs,
      .validate=[](const engine::Options& o) { (void)volta::resolve_options(o); },
      .find_default_ckpt=&model::find_default_checkpoint,
      .create=[]()->std::unique_ptr<engine::Pipeline> { return std::make_unique<DensePipeline>(); },
      .quantize=[](const engine::Options&,const std::filesystem::path&,cudaStream_t,tela_progress_fn,void*) {
        throw std::runtime_error("Volta native: quantization export unavailable in this build");
      }};
  return family;
}

}
