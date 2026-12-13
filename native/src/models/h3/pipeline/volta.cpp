#include "models/h3/pipeline/volta.h"

#include "models/common/checkpoint.h"
#include "models/h3/audio_vae.h"
#include "models/h3/trajectory.h"
#include "models/h3/video_vae_fp16.h"
#include "models/qwen3vl/f32.h"

#include <cmath>

namespace tela::models::h3::volta {
namespace {

void check_sampler(const model::Options& o, model::Sampler sampler, float cfg_scale) {
  if (o.has_explicit_sampler && sampler != o.pack.sampler)
    throw std::runtime_error("Volta native: --sampler conflicts with saved request");
  if (sampler == model::Sampler::res_multistep &&
      (o.attention.cuda_graph != plan::CudaGraph::off || o.overrides.weights != linear::Format::int8 ||
       o.text_precision != text_encoder::WeightPrecision::int8 || (o.has_explicit_cfg && o.cfg_scale != 1.f) ||
       (cfg_scale != 0.f && cfg_scale != 1.f)))
    throw std::runtime_error("Volta native: res_multistep requires INT8 DiT and text, CFG1 and --cuda-graph off");
}

void check_options(model::Options& o) {
  if (o.latent_upscaler.active() || o.stop_after_step || o.pack.resume_step || !o.is_decode)
    throw std::runtime_error("Volta native: latent upscaler, stop-after-step, resume-step and decode=off are not supported");
  if (o.has_explicit_vae_encode_precision && o.is_vae_encode_int8)
    throw std::runtime_error("Volta native: video encoder requires --quant vae-video-enc=fp16");
  o.is_vae_encode_int8 = false;
  if (o.has_explicit_vae_decode_precision && o.vae_decode_precision != vae::DecodePrecision::fp16)
    throw std::runtime_error("Volta native: video decoder requires --quant vae-video-dec=fp16");
  if (o.has_explicit_image_vae && !o.image_vae.empty() && o.image_vae != "auto")
    throw std::runtime_error("Volta native: image VAE is not supported");
  o.vae_decode_precision = vae::DecodePrecision::fp16;
  if (!o.codec_opsd.ref_mask.empty() || !o.codec_opsd.lora.empty() || o.codec_opsd.video_drop ||
      !o.codec_opsd.is_vlm_drop || o.codec_opsd.mode != engine::RefTokensMode::full ||
      o.pack.keyframe_until != 0 || o.pack.has_audio_window() || o.pack.has_explicit_guide_megapixels ||
      o.window_overlap || o.is_window_rope_global || o.window_blend != engine::WindowBlend{} ||
      !o.prompt_neg.empty() || o.pack.diff_diffusion != engine::DiffDiffusion::auto_)
    throw std::runtime_error("Volta native: reference edits, negative prompts and windowing are unavailable");
  if (o.attention.variant != plan::Variant::dense || o.attention.step_cache != plan::StepCache::off ||
      o.attention.reuse_blocks || o.attention.qkv_chunk > 0 || !o.attention.swiglu_quant || o.attention.ref_cache != plan::RefCache::off || !o.loras.empty() ||
      !o.refmods.empty() || !o.dwd_adapter.empty() || !o.plato_key.empty() || !o.first_frame.empty() ||
      !o.last_frame.empty() || !o.canvas.empty() || o.window_frames || !o.pack.pins.empty() ||
      o.pack.is_remake || o.pack.is_facefix || o.codec_opsd.is_enabled || o.cfg_scale > 1.f ||
      o.pack.shift_video != model::shift_video ||
      o.pack.shift_audio != model::shift_audio || o.pack.denoise != 1.f ||
      (o.has_explicit_audio_mode && o.pack.audio_mode != engine::AudioMode::generate) ||
      !o.mask.empty() || !o.capture_hessians.empty() || o.is_preload_codecs ||
      (o.has_explicit_text_precision && o.text_precision != text_encoder::WeightPrecision::int8 &&
       o.text_precision != text_encoder::WeightPrecision::bf16))
    throw std::runtime_error("Volta native: use Dense CFG1 with generated audio, no Spark/reuse/LoRA/windows/pins/inpaint/DWD");
  o.pack.audio_mode = engine::AudioMode::generate;
  if (o.steps > model::dense::k_max_steps)
    throw std::runtime_error("Volta native: at most 1000 steps");
  model::build_default_knots(o);
  model::dense::check_schedule(o.pack.sampler, o.pack.knots);
}

void check_weights(model::Options& o) {
  const Safetensors checkpoint(o.checkpoint);
  const auto stored = checkpoint::linear_format(checkpoint, "blocks.0.attn.qkv_proj", 3 * model::heads * model::head_dim, model::hidden);
  if (o.overrides.weights && *o.overrides.weights != stored)
    throw std::runtime_error("Volta native: requested DiT storage does not match checkpoint");
  o.overrides.weights = stored;
  for (int block = 0; block < model::block_count; ++block) {
    const auto prefix = "blocks."+std::to_string(block)+".";
    const std::array<const char*, 4> names{"attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"};
    const std::array<int, 4> rows{3 * model::heads * model::head_dim, model::hidden, 2 * model::ffn, model::hidden};
    const std::array<int, 4> cols{model::hidden, model::heads * model::head_dim, model::hidden, model::ffn};
    for (int n = 0; n < 4; ++n)
      if (checkpoint::linear_format(checkpoint, prefix+names[n], rows[n], cols[n]) != stored)
        throw std::runtime_error("Volta native: mixed DiT block formats are not supported");
  }
  const Safetensors text(o.text_encoder);
  const auto config = text_encoder::Config::load(text);
  if (config.hidden != model::text_dim) throw std::runtime_error("Volta native: text encoder hidden dimension mismatch");
  const auto text_stored = checkpoint::linear_format(text, std::string(config.lm_root())+"layers.0.self_attn.q_proj", config.q_dim(), config.hidden);
  if (o.has_explicit_text_precision && ((o.text_precision == text_encoder::WeightPrecision::bf16) != (text_stored == linear::Format::bf16)))
    throw std::runtime_error("Volta native: requested text storage does not match checkpoint");
  o.text_precision = text_stored == linear::Format::bf16 ? text_encoder::WeightPrecision::bf16 : text_encoder::WeightPrecision::int8;
}

}

model::Options resolve_options(const engine::Options& common) {
  auto o = model::parse(common);
  check_options(o);
  const auto roots = parse::model_search_roots(o.has_explicit_models ? o.models : std::filesystem::path{});
  o.text_encoder = parse::resolve_model(o.text_encoder, "text_encoders", roots, "text_encoder");
  o.video_vae = parse::resolve_model(o.video_vae, "vae", roots, "video_vae");
  o.audio_vae = parse::resolve_model(o.audio_vae, "vae", roots, "audio_vae");
  if (o.has_explicit_video_vae_decode) {
    o.video_vae_decode = parse::resolve_model(o.video_vae_decode, "vae", roots, "video_vae_decode");
    if (!std::filesystem::equivalent(o.video_vae, o.video_vae_decode))
      throw std::runtime_error("Volta native: use the fixed FP16 video VAE for decode");
  }
  vae::Fp16Decoder::validate_checkpoint(o.video_vae);
  audio_vae::validate_decoder_checkpoint(o.audio_vae);
  check_weights(o);
  check_sampler(o, o.pack.sampler, 0.f);
  if (!o.tokenizer.empty()) o.tokenizer = parse::resolve_model(o.tokenizer, "text_encoders", roots, "tokenizer");
  o.tokenizer = engine::find_tokenizer({.tokenizer = o.tokenizer, .models = o.models, .has_explicit_models = o.has_explicit_models});
  return o;
}

void check_inputs(const tela_inputs& in, const model::Options& options) {
  const bool captured = in.request && *in.request;
  if (!captured && in.prompt && !*in.prompt) throw std::runtime_error("Volta native: prompt is required");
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
  const auto pic = in.sheets ? *in.sheets : tela_picture{in.sheet, in.sheet_width, in.sheet_height};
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

void prepare_request(model::Request& request, const model::Options& options, float cfg_scale) {
  check_sampler(options, request.sampler, cfg_scale);
  if (request.text.dtype() == Dtype::bf16) {
    std::vector<float> values;
    values.reserve(request.text.size());
    for (auto value : request.text.bf16()) values.push_back(text_encoder::detail::bf16_to_f32(value));
    request.text = TextStates(std::move(values), request.text.rows(), model::text_dim);
  }
  model::dense::check_request(request);
}

}
