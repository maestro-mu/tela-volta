#include "models/h3/stages.h"

#include "core/check.h"
#include "models/common/tokenizer.h"
#include "models/common/vram.h"
#include "models/h3/audio_vae.h"
#include "models/h3/cache.h"
#include "models/h3/prompt_format.h"
#include "models/h3/sheets.h"
#include "models/h3/trajectory.h"
#include "models/h3/video_vae_fp16.h"
#include "models/h3/video_vae_plan.h"
#include "models/qwen3vl/f32.h"

#include <cmath>

namespace tela::engine {

void CodecContext::capture_peak() const {
  std::size_t free = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free, &total));
  peak_bytes = std::max(peak_bytes, total - free);
}

struct Codecs::Impl {
  CodecPaths paths;
  text_encoder::Fp32Encoder text;
  text_encoder::Tokenizer tokenizer;

  explicit Impl(const CodecPaths& p)
      : paths(p), text(p.text_encoder, p.device, p.vram_budget.value_or(0)),
        tokenizer(p.tokenizer, model::prompt_format::added_tokens()) {}

  Prompt encode_prompt(const tela_inputs& in, const Geometry& g, CodecContext ctx) {
    const auto& cfg = text.config();
    const text_encoder::Clip clip{.prompt = in.prompt};
    const text_encoder::Fp32Trace trace{.on_stage_done = [ctx] { ctx.capture_peak(); }};
    if (g.sheets.empty()) {
      auto tokens = model::prompt_format::format_clip(tokenizer, clip, cfg, 0, 0);
      auto states = text.encode(tokens, ctx.stream, ctx.cancel, trace);
      text.release_gpu();
      return {std::move(states), std::move(tokens.tags), std::vector<std::uint8_t>(tokens.ids.size(), 1)};
    }
    const auto fitted = fit_vision_sheet(input_sheets(in).front(), g.sheets.front(), 1);
    const text_encoder::Picture sheet{fitted.rgb.data(), fitted.height, fitted.width, {}, fitted.label_index};
    const auto head = model::prompt_format::format_sheets(tokenizer, sheet, cfg);
    const auto tail = model::prompt_format::format_clip(tokenizer, clip, cfg, int(head.ids.size()), head.next);
    auto prompt = text.encode(head, sheet, tail, ctx.stream, ctx.cancel, trace);
    return {.states = std::move(prompt.states), .tags = std::move(prompt.tags), .keep = std::move(prompt.keep),
            .vision_rows = std::move(prompt.vision_rows), .sheet_vision_count = prompt.sheet_vision_count};
  }
};

Codecs::Codecs(const CodecPaths& paths) : impl_(std::make_unique<Impl>(paths)) {}
Codecs::~Codecs() = default;

void Codecs::finish_encode() { impl_->text.release_gpu(); }

Encoders Codecs::encoders(CodecContext ctx) {
  return {
      .prompt = [this, ctx](const tela_inputs& in, const Geometry& g) { return impl_->encode_prompt(in, g, ctx); },
      .sheets = [this, ctx](const tela_inputs& in, const Geometry& g) {
        throw_if_cancelled(ctx.cancel);
        const auto& paths = impl_->paths;
        auto video = vae::Encoder::load(paths.video_vae, vae::EncodePrecision::fp16);
        const auto budget = vram::usable_bytes(paths.device, 0, paths.vram_budget.value_or(0));
        video->set_vram_budget(budget);
        Arena arena;
        auto sheets = engine::encode_sheets(input_sheets(in), g.sheets, *video, arena, ctx.stream, ctx.cancel, budget);
        ctx.capture_peak();
        return sheets;
      },
  };
}

Decoded Codecs::decode(const model::dense::TrajectoryResult& scaled, const model::Request& request,
                       CodecContext ctx) const {
  const auto& paths = impl_->paths;
  const auto budget = paths.vram_budget.value_or(0);
  Decoded out;
  const auto start = std::chrono::steady_clock::now();
  {
    vae::Fp16Decoder decoder(paths.video_vae, paths.device, budget);
    out.frames = decoder.decode(scaled.video.data(), request.video_t, request.video_h, request.video_w, ctx.stream,
                                nullptr, ctx.cancel);
    ctx.capture_peak();
  }
  out.video_ms = elapsed_ms(start);
  out.frame_count = vae::decode_frame_count(request.video_t);
  out.width = request.video_w * 16;
  out.height = request.video_h * 16;
  throw_if_cancelled(ctx.cancel);
  const auto decoder = audio_vae::DecoderHostModel::load(paths.audio_vae, audio_vae::Math::fp32, 0, ctx.cancel);
  if (!decoder) throw std::runtime_error("audio load cancelled");
  const auto scratch = audio_vae::decode_scratch_bytes(*decoder, request.audio_t);
  if (scratch > vram::usable_bytes(paths.device, 0, budget))
    throw std::runtime_error("Volta native: audio decoder exceeds VRAM budget");
  Arena arena;
  arena.resize(scratch);
  // TrajectoryResult already divides by request.audio_scale. Keep every native PCM sample.
  out.audio = audio_vae::decode(*decoder, scaled.audio.data(), request.audio_t, arena.at(0), ctx.stream);
  for (const float value : out.audio)
    if (!std::isfinite(value)) throw std::runtime_error("Volta native: nonfinite decoded PCM");
  out.audio_rate = audio_vae::k_sample_rate;
  ctx.capture_peak();
  return out;
}

}
