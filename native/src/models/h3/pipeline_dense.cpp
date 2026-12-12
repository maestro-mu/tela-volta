#include "models/h3/pipeline.h"
#include "models/h3/options.h"
#include "models/h3/pack.h"
#include "models/h3/request.h"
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
#include <numeric>

namespace tela::models::h3 {
namespace {

using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) { return std::chrono::duration<double,std::milli>(Clock::now()-start).count(); }

model::Options checked(const engine::Options& common) {
  auto o = model::parse(common);
  if (o.latent_upscaler.active() || o.stop_after_step || o.pack.resume_step || !o.is_decode)
    throw std::runtime_error("Volta native: latent upscaler, stop-after-step, resume-step and decode=off are not supported");
  if (o.has_explicit_vae_decode_precision && o.vae_decode_precision!=vae::DecodePrecision::fp16)
    throw std::runtime_error("Volta native: video decoder requires --quant vae-video-dec=fp16");
  if (o.has_explicit_image_vae && !o.image_vae.empty() && o.image_vae!="auto")
    throw std::runtime_error("Volta native: image VAE is not supported");
  o.vae_decode_precision=vae::DecodePrecision::fp16;
  if (o.attention.variant!=plan::Variant::dense || o.attention.step_cache!=plan::StepCache::off ||
      o.attention.reuse_blocks || o.attention.qkv_chunk>0 || !o.attention.swiglu_quant || o.attention.ref_cache!=plan::RefCache::off || !o.loras.empty() ||
      !o.refmods.empty() || !o.dwd_adapter.empty() || !o.plato_key.empty() || !o.first_frame.empty() ||
      !o.last_frame.empty() || !o.canvas.empty() || o.window_frames || !o.pack.pins.empty() ||
      o.pack.is_remake || o.pack.is_facefix || o.codec_opsd.is_enabled || o.cfg_scale>1.f ||
      o.pack.sampler!=model::Sampler::lcm || o.pack.shift_video!=model::shift_video ||
      o.pack.shift_audio!=model::shift_audio || o.pack.denoise!=1.f ||
      (o.has_explicit_audio_mode && o.pack.audio_mode!=engine::AudioMode::generate) ||
      !o.mask.empty() || !o.capture_hessians.empty() || o.is_preload_codecs ||
      (o.has_explicit_text_precision && o.text_precision!=text_encoder::WeightPrecision::int8 &&
       o.text_precision!=text_encoder::WeightPrecision::bf16))
    throw std::runtime_error("Volta native currently supports Dense CFG1 LCM text-to-video/audio only; disable Spark/reuse and use generated audio; refs/LoRA/vision/window/inpaint/DWD/INT4 unavailable");
  o.pack.audio_mode=engine::AudioMode::generate;
  model::build_default_knots(o);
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
  if (!o.tokenizer.empty()) o.tokenizer=parse::resolve_model(o.tokenizer,"text_encoders",roots,"tokenizer");
  o.tokenizer=engine::find_tokenizer({.tokenizer=o.tokenizer,.models=o.models,.has_explicit_models=o.has_explicit_models});
  return o;
}

void check_input(const tela_inputs& in) {
  if (!in.prompt && !(in.request && *in.request)) throw std::runtime_error("Volta native: prompt is required");
  if (in.sheet || in.sheet_count || in.sheet_width || in.sheet_height || in.guide || in.guide_count ||
      in.guide_frames || in.guide_width || in.guide_height || in.audio_ref_count || in.audio || in.audio_samples || in.frames==1 || !std::isfinite(in.cfg_scale) || in.cfg_scale>1.f)
    throw std::runtime_error("Volta native: refs/vision/audio inputs/CFG2/H3-Image are not implemented");
}

void check_request(const model::Request& request) {
  if (!request.control_latent.empty() || !request.cond_video.empty() || !request.cond_audio.empty() || !request.mask_video.empty() ||
    !request.mask_audio.empty() || !std::isfinite(request.cfg_scale) || request.cfg_scale>1.f || request.sampler!=model::Sampler::lcm ||
    request.shift_video!=model::shift_video || request.shift_audio!=model::shift_audio ||
    request.audio_scale!=model::shift_video/model::shift_audio || !request.text_uncond.empty() ||
    request.layout_uncond.rows || !request.extra_layouts.empty() || request.layout_no_kf.rows ||
    request.layout_uncond_no_kf.rows || !request.dwd_adapter.empty() || request.diff_diffusion ||
    request.keyframe_until!=0.f)
    throw std::runtime_error("Volta native: unsupported packed request features");
  const auto& lay=request.layout;
  const auto bad=[] { throw std::runtime_error("Volta native: packed request requires contiguous text/audio/video with identity row order and bounded geometry"); };
  if (request.video_t<=0 || request.video_t>8192 || request.video_h<=0 || request.video_h>8192 ||
      request.video_w<=0 || request.video_w>8192 || request.video_h%2 || request.video_w%2 ||
      request.audio_t<=0 || request.audio_t>1000000 || request.text.empty() ||
      request.text.size()%model::text_dim || request.sigmas.size()<2 || request.sigmas.size()>1001)
    bad();
  const auto nt=request.text.size()/model::text_dim;
  const auto na=std::int64_t(request.audio_t)*model::audio_streams;
  const auto nv=std::int64_t(request.video_t)*(request.video_h/2)*(request.video_w/2);
  const auto rows=nt+na+nv;
  if (rows>1000000 || lay.rows!=int(rows) || lay.segments.size()!=3 ||
      lay.engine_row.size()!=rows || lay.positions.size()!=rows*3) bad();
  const std::array<layout::Kind,3> kinds{layout::Kind::text,layout::Kind::audio,layout::Kind::video};
  const std::array<int,4> ends{0,int(nt),int(nt+na),int(rows)};
  for (int i=0;i<3;++i) {
    const auto& seg=lay.segments[i];
    if (seg.kind!=kinds[i] || seg.begin!=ends[i] || seg.end!=ends[i+1] || seg.is_sparse) bad();
  }
  for (int i=0;i<lay.rows;++i) if (lay.engine_row[i]!=i) bad();
}

struct PromptCache {
  std::string prompt;
  std::vector<float> states;
};

class DensePipeline final : public engine::Pipeline {
 public:
  engine::ModelSpec spec() const override { return {.family="h3",.total_blocks=model::block_count,.spatial_multiple=32,.latent_channels=model::latent_channels,.default_fps=24.f,.supports_video=true,.supports_audio=true,.supports_image=false}; }
  engine::RenderMeta meta() const override { return {"h3",options_.checkpoint.filename().string(),quant()}; }
  void set_cancel_flag(const std::atomic<bool>* flag) noexcept override { cancel_=flag; }
  void configure(const engine::Options& common,const gpu::Profile&,cudaStream_t,
                  tela_progress_fn,void*) override {
    auto next=checked(common);
    auto encoder=std::make_unique<text_encoder::Fp32Encoder>(next.text_encoder,next.device,next.vram_budget_bytes);
    auto tokenizer=std::make_unique<text_encoder::Tokenizer>(next.tokenizer,model::prompt_format::added_tokens());
    auto gpu_name=gpu::device_name(next.device);
    gpu_name_=std::move(gpu_name);
    options_=std::move(next);
    encoder_=std::move(encoder);
    tokenizer_=std::move(tokenizer);
    cache_={};
  }
  void free_vram(cudaStream_t) override { if (encoder_) encoder_->release_gpu(); }
  engine::RenderResult render(const tela_inputs& in,cudaStream_t stream,tela_progress_fn fn,void* ctx) override {
    check_input(in);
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
      check_request(request);
      geometry.width=request.video_w*16; geometry.height=request.video_h*16;
      geometry.video_t=request.video_t; geometry.audio_t=request.audio_t;
      geometry.frames=vae::decode_frame_count(request.video_t);
      progress_steps=int(request.sigmas.size())-1;
      packed_rows=request.layout.rows;
    } else {
      geometry=engine::geometry(in,options_.pack);
      const auto rows=std::int64_t(geometry.video_t)*(geometry.width/32)*(geometry.height/32)+std::int64_t(geometry.audio_t)*model::audio_streams;
      if (geometry.video_t>8192 || geometry.width/16>8192 || geometry.height/16>8192 || rows>1000000-32768)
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
    if (!captured) emit(TELA_STAGE_ENCODE_START);
    text_encoder::Tokens tokens;
    if (!captured) tokens=model::prompt_format::format_clip(*tokenizer_,{.prompt=in.prompt},encoder_->config(),0,0);
    std::vector<float> states;
    if (captured) {
      states.reserve(request.text.size());
      for (const auto value:request.text.bf16()) states.push_back(text_encoder::detail::bf16_to_f32(value));
      out.encode_ms=elapsed(start);
      start=Clock::now();
    } else {
      const std::string prompt=in.prompt;
      if (options_.is_cache && prompt==cache_.prompt && !cache_.states.empty()) {
        states=cache_.states; out.is_cache_hit=1;
      } else {
        const auto fresh=encoder_->encode(tokens,stream,cancel_);
        states.assign(fresh.fp32().begin(),fresh.fp32().end());
        if (options_.is_cache) { PromptCache staged{prompt,states}; cache_=std::move(staged); }
      }
      capture_peak();
      out.encode_ms=elapsed(start);
      emit(TELA_STAGE_ENCODE_DONE,out.encode_ms);
      encoder_->release_gpu();
      start=Clock::now();
      engine::Encoded encoded;
      encoded.prompt.tags=tokens.tags;
      std::vector<__nv_bfloat16> packed_states;
      for (const auto value:states) packed_states.push_back(text_encoder::detail::f32_to_bf16(value));
      encoded.prompt.states=TextStates(std::move(packed_states),int(tokens.tags.size()),model::text_dim);
      encoded.prompt.keep.assign(tokens.ids.size(),1);
      request=engine::pack(encoded,in,options_.pack);
    }
    check_request(request);
    const int steps=int(request.sigmas.size())-1, rows=request.layout.rows;
    packed_rows=rows;
    std::vector<float> times,noise;
    std::vector<std::int32_t> mods;
    const int text=int(states.size()/model::text_dim), audio=request.audio_t*model::audio_streams;
    for (int step=0;step<steps;++step) {
      const float tv=1.f-request.sigmas[step];
      const float ta=1.f-model::shift_sigma(request.sigmas[step],request.shift_video,request.shift_audio);
      times.push_back(std::min(tv,ta)); times.push_back(std::max(tv,ta));
      const int iv=tv<=ta ? 0 : 1, ia=ta<=tv ? 0 : 1;
      for (int row=0;row<rows;++row)
        mods.push_back(row<text ? iv*model::modalities+1 : row<text+audio ? ia*model::modalities+2 : iv*model::modalities);
      if (step<steps-1) {
        noise.insert(noise.end(),request.step_noise_video.at(step).begin(),request.step_noise_video.at(step).end());
        noise.insert(noise.end(),request.step_noise_audio.at(step).begin(),request.step_noise_audio.at(step).end());
      }
    }
    const model::dense::TrajectoryInput input{request.video_t,request.video_h,request.video_w,request.audio_t,
        request.video,request.audio,states,request.sigmas,times,noise,request.layout.positions,mods};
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
    start=Clock::now();
    auto latent=model::dense::denoise(options_.checkpoint,input,options_.device,stream,run);
    out.sample_ms=elapsed(start);
    out.peak_bytes=std::max(out.peak_bytes,latent.total_bytes-latent.free_peak);
    for (const auto& step:latent.steps) out.step_ms.push_back(step.wall_ms);
    if (!captured) {
      emit(TELA_STAGE_DECODE_START);
      start=Clock::now();
      {
        vae::Fp16Decoder decoder(options_.video_vae,options_.device,options_.vram_budget_bytes);
        out.frames=decoder.decode(latent.video.data(),request.video_t,request.video_h,request.video_w,stream,nullptr,cancel_);
        capture_peak();
      }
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
    emit(TELA_STAGE_DONE,elapsed(render_start));
    return out;
  }
 private:
  model::Options options_;
  std::unique_ptr<text_encoder::Fp32Encoder> encoder_;
  std::unique_ptr<text_encoder::Tokenizer> tokenizer_;
  const char* quant() const noexcept {
    return options_.overrides.weights.value_or(linear::Format::int8)==linear::Format::int8 ? "W8A16" : "W16A16";
  }
  std::string gpu_name_;
  PromptCache cache_;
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
