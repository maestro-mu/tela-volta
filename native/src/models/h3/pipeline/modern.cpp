#include "models/h3/pipeline.h"
#include "models/h3/pipeline/modern.h"

#include "core/check.h"
#include "core/log.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "lora/lora.h"
#include "models/common/sampler.h"
#include "models/h3/controlnet.h"
#include "models/h3/dwd_head.h"
#include "models/h3/latent_upscaler.h"
#include "models/h3/lora_policy.h"
#include "models/h3/ref_lora.h"
#include "models/h3/refmod.h"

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

namespace fs = std::filesystem;

void write_text(const std::string& text) {
  const std::string line = text + "\n";
  std::fwrite(line.data(), 1, line.size(), stderr);
}

std::vector<lora::File> effective_loras(const model::Options& options, bool dwd_has_dit) {
  std::vector<lora::File> files = options.loras;
  if (dwd_has_dit && std::none_of(files.begin(), files.end(), [&](const lora::File& f) {
        return models::h3::same_file_path(f.path, options.dwd_adapter);
      }))
    files.push_back({.path = options.dwd_adapter, .strength = 1.f, .apply = lora::Apply::fold});
  return files;
}

std::vector<lora::File> loras_with(std::span<const lora::File> all, lora::Apply apply) {
  std::vector<lora::File> files;
  for (const lora::File& f : all)
    if (f.apply == apply) files.push_back(f);
  return files;
}

static bool same_loras(const std::vector<lora::File>& a, const std::vector<lora::File>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (a[i].path != b[i].path || a[i].strength != b[i].strength) return false;
  return true;
}

static bool same_codecs(const model::Options& a, const model::Options& b) {
  return a.text_encoder == b.text_encoder && a.plato_key == b.plato_key && a.video_vae == b.video_vae &&
         a.video_vae_decode == b.video_vae_decode && a.image_vae == b.image_vae && a.audio_vae == b.audio_vae &&
         a.tokenizer == b.tokenizer && a.is_vae_encode_int8 == b.is_vae_encode_int8 &&
         a.vae_decode_precision == b.vae_decode_precision && a.text_precision == b.text_precision &&
         a.vram_budget_bytes == b.vram_budget_bytes && a.ram_budget_bytes == b.ram_budget_bytes &&
         a.spill_dir == b.spill_dir;
}

plan::Settings effective_attention(const model::Options& options) {
  plan::Settings s = options.attention;
  if (options.codec_opsd.mode == engine::RefTokensMode::pcrg && s.reuse_blocks == 0 && !s.reuse_explicit) {
    s.step_cache = plan::StepCache::reuse, s.reuse_blocks = model::block_count, s.reuse_anchor = 0, s.reuse_adaptive = false;
  }
  return s;
}

static void check_control_compat(const model::Options& opts) {
  if (opts.controlnet.empty()) return;
  const plan::Settings& a = opts.attention;
  if (a.step_cache != plan::StepCache::off || a.reuse_blocks > 0 || a.ref_cache != plan::RefCache::off)
    throw engine::ValidationError("controlnet: --step-cache, --reuse and --ref-cache are not supported with --controlnet yet",
                                  "controlnet");
  if (opts.window_frames > 0)
    throw engine::ValidationError("controlnet: --window-frames is not supported with --controlnet yet", "window-frames");
  if (opts.codec_opsd.mode == engine::RefTokensMode::pcrg)
    throw engine::ValidationError("controlnet: --ref-tokens pcrg (block reuse) is not supported with --controlnet yet",
                                  "ref-tokens");
  if (!opts.canvas.empty())
    throw engine::ValidationError("controlnet: --canvas, --mask and --facefix are not supported with --controlnet yet",
                                  "canvas");
  if (!opts.codec_opsd.lora.empty())
    throw engine::ValidationError("controlnet: the CodecOPSD :ref LoRA is not supported with --controlnet yet", "lora");
  if (!opts.capture_hessians.empty())
    throw engine::ValidationError("controlnet: --capture-hessians is not supported with --controlnet", "controlnet");
}

static void check_control_options(const model::Options& opts, bool check_render_inputs) {
  const engine::ModelSpec h3_spec{.family = "h3", .supports_controlnet = true};
  engine::validate_control(opts, h3_spec, check_render_inputs);
  if (opts.controlnet.empty()) return;
  engine::check_file(opts.controlnet.path, "ControlNet");
  (void)model::controlnet::probe(Safetensors(opts.controlnet.path), opts.controlnet.path);
  check_control_compat(opts);
  if (check_render_inputs) engine::check_file(opts.control, "control");
}

void check_files(const model::Options& opts, bool check_render_inputs) {
  engine::check_file(opts.checkpoint, "checkpoint");
  for (const lora::File& f : opts.loras) engine::check_file(f.path, "LoRA");
  if (!opts.dwd_adapter.empty()) {
    engine::check_file(opts.dwd_adapter, "DWD adapter");
    model::SolH3DWDHead::validate(opts.dwd_adapter);
  }
  if (opts.latent_upscaler.active()) {
    engine::check_file(opts.latent_upscaler.checkpoint, "latent_upscaler");
    model::LatentUpscaler::probe(opts.latent_upscaler.checkpoint);
  }
  if (!opts.plato_key.empty()) engine::check_file(opts.plato_key, "PlatoKey");
  check_control_options(opts, check_render_inputs);
  if (!check_render_inputs) return;
  if (!opts.codec_opsd.lora.empty()) engine::check_file(opts.codec_opsd.lora, "Ref LoRA");
  if (!opts.codec_opsd.ref_mask.empty()) engine::check_file(opts.codec_opsd.ref_mask, "ref_mask");
  if (!opts.first_frame.empty()) engine::check_file(opts.first_frame, "first_frame");
  if (!opts.last_frame.empty()) engine::check_file(opts.last_frame, "last_frame");
  for (const refmod::Spec& rm : opts.refmods) engine::check_file(rm.path, "RefMod");
  models::h3::check_canvas_options(opts);
}

model::W4A4LoadOptions make_w4a4_opts(const model::Options& o, const fs::path& overlay,
                                      model::CalibrateProgress on_cal) {
  return {.act_scales = o.act_scales, .hessians_dir = o.hessians, .adapter_overlay = overlay,
          .explicit_models_dir = o.has_explicit_models ? o.models : fs::path{}, .spill_dir = o.spill_dir,
          .vram_budget = o.vram_budget_bytes, .nvfp4_hadamard = o.is_nvfp4_hadamard, .on_calibrate = std::move(on_cal)};
}

model::Options resolve_options(model::Options options, bool query_gpu, bool emit_log) {
  engine::apply_env_defaults(options);
  const auto roots = parse::model_search_roots(options.has_explicit_models ? options.models : fs::path{});
  const bool has_fp4 = query_gpu ? gpu::has_fp4_device(options.device) : false;
  if (options.checkpoint.empty() && !options.pack.is_remake)
    options.checkpoint = model::find_default_checkpoint(roots, has_fp4);
  if (options.checkpoint.empty())
    throw std::runtime_error(options.pack.is_remake
                                 ? "remake mode requires an explicit --checkpoint (e.g. viggle_remake_swap_*)"
                                 : "the checkpoint is not set (--checkpoint, or a preset that names it)");
  options.checkpoint = parse::resolve_model(options.checkpoint, "diffusion_models", roots, "checkpoint", true, emit_log);
  if (options.stage.role == engine::RenderRole::denoise) {
    options.is_preload_codecs = false;
    options.is_decode = false;
    options.pack.audio_mode = engine::AudioMode::generate;
    return options;
  }
  if (!options.has_explicit_text_encoder) {
    if (!options.has_explicit_text_precision) {
      options.text_encoder = model::find_default_text_encoder(roots, has_fp4);
    } else if (text_encoder::is_nvfp4_precision(options.text_precision)) {
      std::error_code ec;
      if (!fs::is_regular_file(parse::resolve_model(options.text_encoder, "text_encoders", roots, "text_encoder", false, false), ec)) {
        const fs::path awq = parse::resolve_model(model::k_text_nvfp4_awq_file, "text_encoders", roots, "text_encoder", false, false);
        if (fs::is_regular_file(awq, ec)) options.text_encoder = awq;
      }
    }
  }
  options.text_encoder = parse::resolve_model(options.text_encoder, "text_encoders", roots, "text_encoder", false, emit_log);
  options.text_precision = model::resolve_text_precision(options, has_fp4);
  if (!options.plato_key.empty())
    options.plato_key = parse::resolve_model(options.plato_key, "plato_keys", roots, "plato_key", true, emit_log);
  model::resolve_vae_paths(options, roots, true, emit_log);
  if (!options.tokenizer.empty())
    options.tokenizer = parse::resolve_model(options.tokenizer, "text_encoders", roots, "tokenizer", true, emit_log);
  if (!options.dwd_adapter.empty()) {
    const fs::path dm = parse::resolve_model(options.dwd_adapter, "diffusion_models", roots, "dwd_adapter",
                                             !parse::is_bare_filename(options.dwd_adapter), emit_log);
    std::error_code ec;
    options.dwd_adapter = (!parse::is_bare_filename(options.dwd_adapter) || (fs::exists(dm, ec) && !ec))
                              ? dm
                              : parse::resolve_model(options.dwd_adapter, "loras", roots, "dwd_adapter", true, emit_log);
  }
  if (options.latent_upscaler.active()) {
    options.latent_upscaler.checkpoint = parse::resolve_model(
        options.latent_upscaler.checkpoint, "latent_upscale_models", roots, "latent_upscaler", true, emit_log);
  }
  engine::resolve_loras(options, roots, query_gpu, emit_log);
  if (options.auto_preset_lora_count > 0 && options.auto_preset_lora_count <= options.loras.size()) {
    bool user_has_basis = false;
    for (std::size_t i = options.auto_preset_lora_count; i < options.loras.size(); ++i)
      if (options.loras[i].strength != 0.f && model::has_h3_basis_head(options.loras[i].path)) { user_has_basis = true; break; }
    if (user_has_basis) {
      options.loras.erase(options.loras.begin(),
                          options.loras.begin() + static_cast<std::ptrdiff_t>(options.auto_preset_lora_count));
      if (!options.has_explicit_knots) options.pack.knots.clear();
      options.auto_preset_lora_count = 0;
      if (emit_log) log("anyflow2", "replaced implicit default preset LoRA with AnyFlow 2.0 adapter");
    }
  }
  for (refmod::Spec& rm : options.refmods) rm.path = refmod::resolve_path(rm.path.string(), roots, emit_log);
  if (!options.controlnet.path.empty())
    options.controlnet.path =
        parse::resolve_model(options.controlnet.path, "model_patches", roots, "controlnet", true, emit_log);
  if (options.codec_opsd.mode == engine::RefTokensMode::codec &&
      (options.codec_opsd.lora.empty() || options.codec_opsd.lora_strength <= 0.f))
    throw std::runtime_error(
        "--ref-tokens codec needs the CodecOPSD :ref LoRA. Download it once: huggingface-cli download "
        "HikariDawn/CodecOPSD-H3-Ref2VA codecopsd_minimax_h3_ref2va.safetensors --local-dir \"$TELA_MODELS/loras\" "
        "then add --lora codecopsd_minimax_h3_ref2va.safetensors:1.0:ref");
  if (!options.codec_opsd.lora.empty())
    options.codec_opsd.lora = parse::resolve_model(options.codec_opsd.lora, "loras", roots, "ref_lora", true, emit_log);
  return options;
}

model::CalibrateProgress make_calibrate_cb(tela_progress_fn fn, void* ctx, int cc, std::string gpu_name,
                                           const char* quant, std::size_t vram_budget, cudaStream_t stream,
                                           std::string fallback_label) {
  if (!fn) return {};
  return [fn, ctx, cc, gpu_name = std::move(gpu_name), quant, vram_budget, stream,
          fallback_label = std::move(fallback_label)](int done, int total, double elapsed_ms, std::string_view label) {
    const std::string lbl = label.empty() ? fallback_label : std::string(label);
    tela_progress_event ev{};
    ev.stage = TELA_STAGE_CALIBRATE, ev.block = done, ev.blocks = ev.total_blocks = total, ev.cc = cc;
    ev.gpu_name = gpu_name.c_str(), ev.quant = quant, ev.vram_budget = vram_budget, ev.stage_ms = elapsed_ms;
    ev.encode_ms = ev.dit_ms = ev.decode_ms = -1.0, ev.cuda_stream = stream;
    ev.label = lbl.empty() ? nullptr : lbl.c_str();
    fn(ctx, &ev);
  };
}

std::unique_ptr<model::RefLora> open_ref_lora(const model::Options& options) {
  if (options.codec_opsd.lora.empty()) return nullptr;
  engine::check_file(options.codec_opsd.lora, "Ref LoRA");
  auto ref = model::RefLora::open(options.codec_opsd.lora,
                                  {model::block_count, model::hidden, model::ffn, model::heads, model::head_dim},
                                  options.codec_opsd.lora_strength);
  log("codec_opsd", std::format("ref_lora={} pinned_mib={:.1f}", options.codec_opsd.lora.filename().string(),
                                double(ref->host_bytes()) / (1024.0 * 1024.0)));
  return ref;
}

void warn_multistage_sampler_compat(const model::Options& opts, const model::Weights& weights) {
  if (model::stage_count(opts.pack.sampler) <= 1) return;
  const std::string_view name = parse::name_of(model::sampler_names, opts.pack.sampler);
  if (weights.head.kind != model::HeadKind::plain) {
    const char* head_label = weights.head.kind == model::HeadKind::pdd ? "PDD" : "AnyFlow 2.0 / horizon-basis";
    write_text(std::format(
        "tela: warning: --sampler {} is a 2-stage RK solver (2 NFEs/step) paired with a single-stage {} head; "
        "prefer --sampler euler or --sampler lcm unless explicitly testing.",
        name, head_label));
    return;
  }
  static constexpr std::string_view k_single_stage_tags[] = {"turbo", "distill", "piflow", "pi_flow", "pi-flow",
                                                             "anyflow", "lcm"};
  for (const lora::File& lf : opts.loras) {
    if (lf.strength == 0.f) continue;
    const std::string fname = parse::ascii_lower(lf.path.filename().string());
    for (const std::string_view tag : k_single_stage_tags) {
      if (fname.find(tag) != std::string::npos) {
        write_text(std::format(
            "tela: warning: --sampler {} is a 2-stage RK solver (2 NFEs/step) paired with single-stage distilled/turbo "
            "LoRA {}; prefer --sampler euler or --sampler lcm unless explicitly testing.",
            name, lf.path.filename().string()));
        return;
      }
    }
  }
}

void log_head_config(const ConfigurePlan& plan, const model::Options& opts, const model::Weights& weights) {
  const int steps = opts.pack.knots.size() > 1 ? int(opts.pack.knots.size()) - 1 : 0;
  if (weights.head.kind == model::HeadKind::pdd && plan.reloads_weights()) {
    log("pdd", std::format("active config: steps={} sampler={} cfg={:.1f} mp={:.2f} audio={} image_vae={}",
                           steps, opts.sampler_name, opts.cfg_scale, opts.pack.megapixels,
                           opts.pack.audio_mode == engine::AudioMode::none ? "none" : "on",
                           opts.image_vae.empty() ? "off" : opts.image_vae.filename().string()));
    if (!weights.has_audio && opts.image_vae.empty() && !opts.has_explicit_image_vae)
      write_text("tela: hint: no 2D Image VAE found in models/vae/ (falling back to 3D video VAE); "
                 "download minimax_h3_image_vae_fp16.safetensors from Comfy-Org/MiniMax-H3-Image "
                 "(vae/minimax_h3_image_vae_fp16.safetensors)");
  } else if (weights.head.kind == model::HeadKind::horizon_basis &&
             (plan.reloads_weights() || plan.weights == WeightAction::rebranch)) {
    log("anyflow2", std::format("active config: steps={} sampler={} cfg={:.1f} shift={:g}/{:g} final_step={:g}",
                                steps, opts.sampler_name, opts.cfg_scale, opts.pack.shift_video, opts.pack.shift_audio,
                                weights.head.default_final_step_scale));
  }
}

void validate_options(const engine::Options& common) {
  const model::Options parsed = model::parse(common, false);
  if (parsed.vae_decode_precision == vae::DecodePrecision::fp16)
    throw std::runtime_error("FP16 video decode currently requires the Volta native build");
  models::h3::check_latent_upscaler_guards(parsed, common);
  if (parsed.checkpoint.empty()) {
    models::h3::check_canvas_options(parsed);
    check_control_compat(parsed);
    return;
  }
  const model::Options opts = resolve_options(parsed, false, false);
  check_files(opts, true);
  std::error_code ec;
  if (fs::file_size(opts.checkpoint, ec) >= 8 && !ec) {
    const std::vector<lora::File> eff_loras = effective_loras(opts, model::has_dit_adapter_tensors(opts.dwd_adapter));
    model::validate_head_compat(opts.checkpoint, eff_loras, opts.dwd_adapter, model::resolve_adapter_overlay(opts));
  }
}

void quantize_model(const engine::Options& common, const fs::path& out_path, cudaStream_t stream, tela_progress_fn fn,
                    void* ctx) {
  const model::Options opts = resolve_options(model::parse(common, false));
  check_files(opts);
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, opts.device));
  const fs::path overlay = model::resolve_adapter_overlay(opts);
  const std::vector<lora::File> eff_loras = effective_loras(opts, model::has_dit_adapter_tensors(opts.dwd_adapter));
  const Safetensors ckpt_probe(opts.checkpoint);
  model::validate_head_compat(ckpt_probe, opts.checkpoint, eff_loras, opts.dwd_adapter, overlay);
  for (const lora::File& lf : eff_loras)
    if (lf.apply == lora::Apply::branch)
      throw std::runtime_error("tela quantize folds LoRAs into exported weights; drop :branch from --lora " +
                               lf.path.filename().string());
  if (opts.quantize_format != linear::Format::int4 && opts.quantize_format != linear::Format::nvfp4)
    throw std::runtime_error("tela quantize: H3 checkpoints support --format int4 or --format nvfp4");
  const lora::Stack stack = lora::open(eff_loras, model::linears_for(ckpt_probe).all, model::lora_policy());
  const model::W4A4LoadOptions w4a4_opts = make_w4a4_opts(
      opts, overlay,
      make_calibrate_cb(fn, ctx, prop.major * 10 + prop.minor, parse::clean_gpu_name(prop.name),
                        opts.quantize_format == linear::Format::nvfp4 ? "NVFP4" : "W4A4",
                        opts.vram_budget_bytes, stream, out_path.filename().string()));
  if (opts.quantize_format == linear::Format::nvfp4)
    model::export_self_contained_nvfp4(opts.checkpoint, stack, out_path, stream, w4a4_opts);
  else
    model::export_self_contained_w4a4(opts.checkpoint, stack, out_path, stream, w4a4_opts);
}

bool same_file_path(const fs::path& a, const fs::path& b) {
  if (a == b) return true;
  std::error_code ec;
  return fs::equivalent(a, b, ec) && !ec;
}

}

namespace tela {
namespace model {

using models::h3::loras_with;
using models::h3::same_loras;

const char* quant_label(const gpu::Precision& p) noexcept {
  switch (p.weights) {
    case linear::Format::int4: return p.linear == linear::Path::w4a8 ? "W4A8" : "W4A4";
    case linear::Format::int8: return "W8A8";
    case linear::Format::bf16: return "BF16";
    case linear::Format::nvfp4: return p.linear == linear::Path::w4a8 ? "NVFP4A8" : "NVFP4";
  }
  return "INT8";
}

std::filesystem::path resolve_adapter_overlay(const Options& options) {
  std::filesystem::path overlay;
  if (has_dit_overlay_tensors(options.dwd_adapter)) overlay = options.dwd_adapter;
  for (const lora::File& f : options.loras) {
    if (!has_dit_overlay_tensors(f.path)) continue;
    if (!overlay.empty() && models::h3::same_file_path(overlay, f.path)) continue;
    if (f.apply != lora::Apply::fold)
      throw std::runtime_error(f.path.filename().string() +
                               ": contains DiT adapter weight overrides (such as pi-H3) and requires :fold on an INT8/BF16 base checkpoint");
    if (!overlay.empty())
      throw std::runtime_error("conflicting DiT adapter overlays: " + overlay.filename().string() + " and " +
                               f.path.filename().string());
    overlay = f.path;
  }
  return overlay;
}

bool needs_weight_reload(bool is_ready, const Options& cur, const Options& next, const gpu::Precision& cur_precision,
                         const gpu::Precision& next_precision, const std::vector<lora::File>& cur_eff,
                         const std::vector<lora::File>& next_eff) {
  return !is_ready || next.checkpoint != cur.checkpoint || next.device != cur.device ||
         next.dwd_adapter != cur.dwd_adapter || resolve_adapter_overlay(next) != resolve_adapter_overlay(cur) ||
         next.vram_budget_bytes != cur.vram_budget_bytes || next.ram_budget_bytes != cur.ram_budget_bytes ||
         next.spill_dir != cur.spill_dir || next.act_scales != cur.act_scales ||
         next.hessians != cur.hessians || next.is_nvfp4_hadamard != cur.is_nvfp4_hadamard ||
         next_precision.weights != cur_precision.weights ||
         !same_loras(loras_with(next_eff, lora::Apply::fold), loras_with(cur_eff, lora::Apply::fold));
}

}

namespace models::h3 {

ConfigurePlan plan_configure(const ConfigureSnapshot& cur, const model::Options& next,
                             const gpu::Precision& next_precision, const std::vector<lora::File>& cur_eff,
                             const std::vector<lora::File>& next_eff) {
  const model::Options& cur_opts = *cur.options;
  ConfigurePlan plan;
  plan.first_configure = !cur.configured;
  const std::vector<lora::File> cur_branches =
      cur.configured ? loras_with(cur_eff, lora::Apply::branch) : std::vector<lora::File>{};
  plan.had_prev_branches = !cur_branches.empty();
  if (cur.configured && next.device != cur_opts.device) plan.weights = WeightAction::reload_new_device;
  else if (!cur.configured || model::needs_weight_reload(cur.is_ready, cur_opts, next, cur.precision, next_precision,
                                                         cur_eff, next_eff))
    plan.weights = WeightAction::reload_same_device;
  else if (!same_loras(loras_with(next_eff, lora::Apply::branch), cur_branches))
    plan.weights = WeightAction::rebranch;

  model::Options normalized = next;
  if (!plan.reloads_weights() && !cur.has_audio && cur.head_kind == model::HeadKind::pdd &&
      !normalized.has_explicit_image_vae && normalized.image_vae == "auto")
    normalized.image_vae = cur_opts.image_vae;
  plan.effective_image_vae = normalized.image_vae;

  plan.reopen_plan = !cur.configured || !cur.is_ready || plan.weights == WeightAction::reload_new_device ||
                     !(effective_attention(normalized) == effective_attention(cur_opts));
  if (cur.configured && (plan.weights == WeightAction::reload_new_device || !same_codecs(normalized, cur_opts)))
    plan.codecs = CodecAction::reset;
  else if (cur.configured && normalized.is_preload_codecs != cur_opts.is_preload_codecs)
    plan.codecs = CodecAction::reconfigure_preload;
  const bool ref_lora_changed =
      cur.configured && (normalized.codec_opsd.is_enabled != cur_opts.codec_opsd.is_enabled ||
                         normalized.codec_opsd.lora != cur_opts.codec_opsd.lora ||
                         normalized.codec_opsd.lora_strength != cur_opts.codec_opsd.lora_strength);
  plan.reload_ref_lora = plan.reloads_weights() || ref_lora_changed;
  plan.reset_cache = !cur.configured || plan.reloads_weights() || plan.codecs == CodecAction::reset ||
                     model::conditioning_identity(normalized) != model::conditioning_identity(cur_opts);
  return plan;
}

}

}
