#include "models/h3/pipeline.h"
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
#include "models/common/checkpoint.h"
#include "models/common/vram.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "models/common/tokenizer.h"

#include <chrono>
#include <format>

namespace tela::models::h3 {
namespace {

using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) { return std::chrono::duration<double,std::milli>(Clock::now()-start).count(); }

void check_sampler(const model::Options& o, model::Sampler sampler, float cfg_scale) {
  if (o.has_explicit_sampler && sampler != o.pack.sampler)
    throw std::runtime_error("Volta native: --sampler conflicts with saved request");
  if (sampler == model::Sampler::res_multistep &&
      (o.attention.cuda_graph != plan::CudaGraph::off || o.overrides.weights != linear::Format::int8 ||
       o.text_precision != text_encoder::WeightPrecision::int8 || (o.has_explicit_cfg && o.cfg_scale != 1.f) ||
       (cfg_scale != 0.f && cfg_scale != 1.f)))
    throw std::runtime_error("Volta native: res_multistep requires INT8 DiT and text, CFG1 and --cuda-graph off");
}

model::Options checked(const engine::Options& common) {
  auto o = model::parse(common);
  if (o.latent_upscaler.active() || o.stop_after_step || o.pack.resume_step || !o.is_decode)
    throw std::runtime_error("Volta native: latent upscaler, stop-after-step, resume-step and decode=off are not supported");
  if (o.has_explicit_vae_encode_precision && o.is_vae_encode_int8)
    throw std::runtime_error("Volta native: video encoder requires --quant vae-video-enc=fp16");
  o.is_vae_encode_int8 = false;
  if (o.has_explicit_vae_decode_precision && o.vae_decode_precision!=vae::DecodePrecision::fp16)
    throw std::runtime_error("Volta native: video decoder requires --quant vae-video-dec=fp16");
  if (o.has_explicit_image_vae && !o.image_vae.empty() && o.image_vae!="auto")
    throw std::runtime_error("Volta native: image VAE is not supported");
  o.vae_decode_precision=vae::DecodePrecision::fp16;
  if (!o.codec_opsd.ref_mask.empty() || !o.codec_opsd.lora.empty() || o.codec_opsd.video_drop ||
      !o.codec_opsd.is_vlm_drop || o.codec_opsd.mode != engine::RefTokensMode::full ||
      o.pack.keyframe_until != 0 || o.pack.has_audio_window() || o.pack.has_explicit_guide_megapixels ||
      o.window_overlap || o.is_window_rope_global || o.window_blend != engine::WindowBlend{} ||
      !o.prompt_neg.empty() || o.pack.diff_diffusion != engine::DiffDiffusion::auto_)
    throw std::runtime_error("Volta native: reference edits, negative prompts and windowing are unavailable");
  if (o.attention.variant!=plan::Variant::dense || o.attention.step_cache!=plan::StepCache::off ||
      o.attention.reuse_blocks || o.attention.qkv_chunk>0 || !o.attention.swiglu_quant || o.attention.ref_cache!=plan::RefCache::off || !o.loras.empty() ||
      !o.refmods.empty() || !o.dwd_adapter.empty() || !o.plato_key.empty() || !o.first_frame.empty() ||
      !o.last_frame.empty() || !o.canvas.empty() || o.window_frames || !o.pack.pins.empty() ||
      o.pack.is_remake || o.pack.is_facefix || o.codec_opsd.is_enabled || o.cfg_scale>1.f ||
      o.pack.shift_video!=model::shift_video ||
      o.pack.shift_audio!=model::shift_audio || o.pack.denoise!=1.f ||
      (o.has_explicit_audio_mode && o.pack.audio_mode!=engine::AudioMode::generate) ||
      !o.mask.empty() || !o.capture_hessians.empty() || o.is_preload_codecs ||
      (o.has_explicit_text_precision && o.text_precision!=text_encoder::WeightPrecision::int8 &&
       o.text_precision!=text_encoder::WeightPrecision::bf16))
    throw std::runtime_error("Volta native: use Dense CFG1 with generated audio, no Spark/reuse/LoRA/windows/pins/inpaint/DWD");
  o.pack.audio_mode=engine::AudioMode::generate;
  if (o.steps > model::dense::k_max_steps)
    throw std::runtime_error("Volta native: at most 1000 steps");
  model::build_default_knots(o);
  model::dense::check_schedule(o.pack.sampler, o.pack.knots);
  const auto roots=parse::model_search_roots(o.has_explicit_models ? o.models : std::filesystem::path{});
  o.text_encoder=parse::resolve_model(o.text_encoder,"text_encoders",roots,"text_encoder");
  o.video_vae=parse::resolve_model(o.video_vae,"vae",roots,"video_vae");
  o.audio_vae=parse::resolve_model(o.audio_vae,"vae",roots,"audio_vae");
  if (o.has_explicit_video_vae_decode) {
    o.video_vae_decode=parse::resolve_model(o.video_vae_decode,"vae",roots,"video_vae_decode");
    if (!std::filesystem::equivalent(o.video_vae,o.video_vae_decode))
      throw std::runtime_error("Volta native: use the fixed FP16 video VAE for decode");
  }
  vae::Fp16Decoder::validate_checkpoint(o.video_vae);
  audio_vae::validate_decoder_checkpoint(o.audio_vae);
  const Safetensors checkpoint(o.checkpoint);
  const auto stored=checkpoint::linear_format(checkpoint,"blocks.0.attn.qkv_proj",3*model::heads*model::head_dim,model::hidden);
  if (o.overrides.weights && *o.overrides.weights!=stored)
    throw std::runtime_error("Volta native: requested DiT storage does not match checkpoint");
  o.overrides.weights=stored;
  for (int block=0;block<model::block_count;++block) {
    const auto prefix="blocks."+std::to_string(block)+".";
    const std::array<const char*,4> names{"attn.qkv_proj","attn.out_proj","mlp.fc1","mlp.fc2"};
    const std::array<int,4> rows{3*model::heads*model::head_dim,model::hidden,2*model::ffn,model::hidden};
    const std::array<int,4> cols{model::hidden,model::heads*model::head_dim,model::hidden,model::ffn};
    for (int n=0;n<4;++n)
      if (checkpoint::linear_format(checkpoint,prefix+names[n],rows[n],cols[n])!=stored)
        throw std::runtime_error("Volta native: mixed DiT block formats are not supported");
  }
  const Safetensors text(o.text_encoder);
  const auto config=text_encoder::Config::load(text);
  if (config.hidden!=model::text_dim) throw std::runtime_error("Volta native: text encoder hidden dimension mismatch");
  const auto text_stored=checkpoint::linear_format(text,std::string(config.lm_root())+"layers.0.self_attn.q_proj",config.q_dim(),config.hidden);
  if (o.has_explicit_text_precision && ((o.text_precision==text_encoder::WeightPrecision::bf16)!=(text_stored==linear::Format::bf16)))
    throw std::runtime_error("Volta native: requested text storage does not match checkpoint");
  o.text_precision=text_stored==linear::Format::bf16 ? text_encoder::WeightPrecision::bf16 : text_encoder::WeightPrecision::int8;
  check_sampler(o, o.pack.sampler, 0.f);
  if (!o.tokenizer.empty()) o.tokenizer=parse::resolve_model(o.tokenizer,"text_encoders",roots,"tokenizer");
  o.tokenizer=engine::find_tokenizer({.tokenizer=o.tokenizer,.models=o.models,.has_explicit_models=o.has_explicit_models});
  return o;
}

void check_input(const tela_inputs& in, const model::Options& options) {
  const bool captured = in.request && *in.request;
  if (!captured && (!in.prompt || !*in.prompt)) throw std::runtime_error("Volta native: prompt is required");
  if (in.guide || in.guides || in.guide_count || in.guide_frames || in.guide_width || in.guide_height ||
      in.guide_fps != 0 || in.audio_refs || in.audio_ref_count || in.audio || in.audio_samples ||
      in.audio_rate || in.audio_channels)
    throw std::runtime_error("Volta native: reference video and audio are unsupported");
  if (in.frames == 1 || !std::isfinite(in.cfg_scale) || in.cfg_scale < 0 || in.cfg_scale > 1 ||
      (in.prompt_neg && *in.prompt_neg))
    throw std::runtime_error("Volta native: video with CFG disabled and no negative prompt is required");
  if (!captured) check_sampler(options, options.pack.sampler, in.cfg_scale);
  if (in.sheet_count < 0 || in.sheet_count > 1 || (in.sheets != nullptr) != (in.sheet_count == 1))
    throw std::runtime_error("Volta native: expected at most one sheet with matching pointer and count");
  const bool legacy = in.sheet || in.sheet_width || in.sheet_height;
  if (!legacy && !in.sheets) return;
  if (captured) throw std::runtime_error("Volta native: request conflicts with raw references");
  const auto pic = engine::input_sheets(in).front();
  if (legacy && (in.sheet != pic.rgb || in.sheet_width != pic.width || in.sheet_height != pic.height))
    throw std::runtime_error("Volta native: conflicting sheet inputs");
  if (!pic.rgb || pic.width <= 0 || pic.height <= 0 || pic.width > 32768 || pic.height > 32768 || pic.window_mask)
    throw std::runtime_error("Volta native: expected one unscoped RGB24 image with each dimension in [1,32768]");
  if (options.pack.sampler == model::Sampler::lcm && options.pack.knots.size() != 9)
    throw std::runtime_error("Volta Ref2VA with LCM requires 8 steps");
  if (options.attention.cuda_graph != plan::CudaGraph::off ||
      options.overrides.weights != linear::Format::int8 || options.text_precision != text_encoder::WeightPrecision::int8)
    throw std::runtime_error("Volta Ref2VA requires INT8 DiT and text and --cuda-graph off");
}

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
  engine::ModelSpec spec() const override { return {.family="h3",.total_blocks=model::block_count,.spatial_multiple=32,.latent_channels=model::latent_channels,.default_fps=24.f,.supports_video=true,.supports_audio=true,.supports_image=false}; }
  engine::RenderMeta meta() const override { return {"h3",options_.checkpoint.filename().string(),quant()}; }
  void set_cancel_flag(const std::atomic<bool>* flag) noexcept override { cancel_=flag; }
  void configure(const engine::Options& common,const gpu::Profile&,cudaStream_t,
                  tela_progress_fn,void*) override {
    auto next=checked(common);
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
    check_input(in, options_);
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
      request=engine::request::read(in.request);
      check_sampler(options_, request.sampler, in.cfg_scale);
      if (request.text.dtype() == Dtype::bf16) {
        std::vector<float> values;
        values.reserve(request.text.size());
        for (auto value : request.text.bf16()) values.push_back(text_encoder::detail::bf16_to_f32(value));
        request.text = TextStates(std::move(values), request.text.rows(), model::text_dim);
      }
      model::dense::check_request(request);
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
      out.encode_ms = elapsed(start);
      start = Clock::now();
    } else {
      emit(TELA_STAGE_ENCODE_START);
      throw_if_cancelled(cancel_);
      if (options_.is_cache) staged = cache_;
      const auto encoded = codecs_->condition(staged, in, geometry, options_, weight_generation_, stream, cancel_,
                                              capture_peak);
      out.is_cache_hit = encoded.is_hit;
      out.encode_ms = elapsed(start);
      log("[tela:perf]", std::format("prompt_ms={:.3f} sheet_ms={:.3f}", encoded.prompt_ms, encoded.sheet_ms));
      emit(TELA_STAGE_ENCODE_DONE, out.encode_ms);
      throw_if_cancelled(cancel_);
      start = Clock::now();
      request = engine::pack(encoded.encoded, in, options_.pack);
      model::dense::check_request(request);
    }
    const int rows=request.layout.rows;
    packed_rows=rows;
    out.pack_ms=elapsed(start);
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
    out.sample_ms=elapsed(start);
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
      const auto video_ms = elapsed(start);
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
      out.decode_ms=elapsed(start);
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
    emit(TELA_STAGE_DONE,elapsed(render_start));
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
        return engine::ModelSpec{.family="h3",.total_blocks=model::block_count,.spatial_multiple=32,.latent_channels=model::latent_channels,.default_fps=24.f,.supports_video=true,.supports_audio=true,.supports_image=false};
      },
      .options=&model::option_defs,
      .validate=[](const engine::Options& o) { (void)checked(o); },
      .find_default_ckpt=&model::find_default_checkpoint,
      .create=[]()->std::unique_ptr<engine::Pipeline> { return std::make_unique<DensePipeline>(); },
      .quantize=[](const engine::Options&,const std::filesystem::path&,cudaStream_t,tela_progress_fn,void*) {
        throw std::runtime_error("Volta native: quantization export unavailable in this build");
      }};
  return family;
}

}
