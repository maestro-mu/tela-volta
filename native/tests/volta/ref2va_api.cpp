#include "audio_latent.h"
#include "check.h"
#include "core/check.h"
#include "core/sha256.h"
#include "engine/media.h"
#include "tela/engine.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/h3/stages.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <span>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>

namespace {

using check::require;
namespace fs = std::filesystem;

struct Monitor {
  tela_engine* engine;
  int rows;
  int cancel_block = 0;
  bool cancel_final = false;
  bool valid = true;
  int blocks = 0, previews = 0, events = 0;
  int expected_steps = 8;
  bool decode = true;
};

void progress(void* opaque, const tela_progress_event* event) {
  auto& m = *static_cast<Monitor*>(opaque);
  constexpr std::array decoded{TELA_STAGE_ENCODE_START, TELA_STAGE_ENCODE_DONE, TELA_STAGE_SAMPLE_START,
                             TELA_STAGE_DECODE_START, TELA_STAGE_DECODE_DONE, TELA_STAGE_DONE};
  constexpr std::array latent{TELA_STAGE_ENCODE_START, TELA_STAGE_ENCODE_DONE, TELA_STAGE_SAMPLE_START, TELA_STAGE_DONE};
  const std::span<const tela_stage> order = m.decode ? std::span<const tela_stage>(decoded) : std::span<const tela_stage>(latent);
  if (!m.decode) m.valid &= event->decode_ms < 0 && !event->decoded_rgb;
  m.valid &= event->steps == m.expected_steps && event->cc == 70 && event->cuda_stream && event->blocks == 50 &&
             event->gpu_name && event->quant && std::string_view(event->quant) == "W8A16" && !event->is_spark;
  m.valid &= event->resident_blocks == 50 && event->total_blocks == 50 && event->latent_channels == 24 &&
             event->frames == (m.rows == 30950 ? 141 : 22) && event->width == event->video_w * 16 &&
             event->height == event->video_h * 16 && event->video_t == (event->frames == 22 ? 7 : 42);
  if (event->stage != TELA_STAGE_STEP_X0) m.valid &= !event->denoised && !event->is_device;
  if (event->stage == TELA_STAGE_BLOCK) {
    m.valid &= m.events == 3 && event->block == m.blocks % 50 + 1 && event->step == m.blocks / 50;
    ++m.blocks;
    if (m.blocks == m.cancel_block) tela_cancel(m.engine);
  } else if (event->stage == TELA_STAGE_STEP_X0) {
    m.valid &= m.events == 3 && event->step == m.previews && event->denoised && event->is_device && event->stage_ms > 0;
    ++m.previews;
    if (m.cancel_final && m.previews == event->steps) tela_cancel(m.engine);
  } else {
    m.valid &= m.events < int(order.size()) && order[m.events] == event->stage;
    ++m.events;
  }
  if (m.events >= 3 && m.rows) m.valid &= event->packed_rows == m.rows;
}

void refuse(tela_engine* engine, const tela_inputs& input, std::string_view reason) {
  tela_outputs out{};
  out.frame_count = 1;
  const int code = tela_render(engine, &input, &out);
  const std::string error = tela_error(engine);
  require(code != 0 && error.find(reason) != std::string::npos && !out.frames && !out.latent && !out.audio && !out.frame_count,
          "expected rejection: " + std::string(reason) + " got " + error);
  audio_latent::require_empty(engine);
  std::cout << "refused " << error << '\n';
}

void invalid(tela_engine* engine, tela_inputs in) {
  auto pic = *in.sheets;
  in.sheets = &pic;
  for (int count : {-1, 0, 2, std::numeric_limits<int>::max()}) {
    auto bad = in;
    bad.sheet_count = count;
    refuse(engine, bad, "pointer and count");
  }
  auto bad = in;
  bad.sheets = nullptr;
  refuse(engine, bad, "pointer and count");
  bad = in;
  bad.sheet = pic.rgb;
  refuse(engine, bad, "conflicting");
  bad = in;
  bad.request = "missing";
  refuse(engine, bad, "conflicts");
  bad = in;
  bad.guide_count = 1;
  refuse(engine, bad, "video and audio");
  bad = in;
  bad.audio_samples = 1;
  refuse(engine, bad, "video and audio");
  bad = in;
  bad.prompt_neg = "negative";
  refuse(engine, bad, "negative");
  bad = in;
  bad.width = 31;
  refuse(engine, bad, "multiple of 32");
  for (int width : {-1, 0, 32769}) {
    auto broken = pic;
    broken.width = width;
    bad = in;
    bad.sheets = &broken;
    refuse(engine, bad, "RGB24");
  }
  pic.megapixels = std::numeric_limits<double>::quiet_NaN();
  refuse(engine, in, "megapixels");
  pic.window_mask = 1;
  refuse(engine, in, "unscoped");
  pic = {};
  refuse(engine, in, "RGB24");
}

void configure(tela_engine* engine, const std::string& option) {
  const char* value = option.c_str();
  const int code = tela_set(engine, &value, 1);
  require(!code, option + " failed: " + tela_error(engine));
}

struct Hashes {
  std::string rgb, pcm, video, audio;
  bool operator==(const Hashes&) const = default;
};

Hashes render(Monitor& m, const tela_inputs& in, bool hit, int rows = 0, const fs::path& mp4 = {},
                   int steps = 8, bool decode = true) {
  m = {m.engine, rows};
  m.expected_steps = steps;
  m.decode = decode;
  const auto start = std::chrono::steady_clock::now();
  tela_outputs out{};
  const int code = tela_render(m.engine, &in, &out);
  const auto wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  require(!code && !*tela_error(m.engine), std::string("render failed: ") + tela_error(m.engine));
  require(m.valid && m.blocks == 50 * steps && m.previews == steps && m.events == (decode ? 6 : 4),
          "progress order or dimensions");
  require(out.is_cache_hit == int(hit) && out.steps == steps && out.latent && out.step_ms, "latent/cache contract");
  if (decode)
    require(out.frames && out.audio && out.frame_count == in.frames && out.width == in.width && out.height == in.height &&
            out.audio_rate == 32000 && out.audio_samples == (in.frames == 22 ? 29600 : 188000) && out.decode_ms > 0,
            "decoded output contract");
  else
    require(!out.frames && !out.audio && !out.frame_count && !out.width && !out.height && !out.audio_samples &&
            !out.audio_rate && out.decode_ms == -1, "unexpected decode");
  for (int i = 0; i < steps; ++i)
    require(std::isfinite(out.step_ms[i]) && out.step_ms[i] > 0, "actual step time");
  const auto latent = audio_latent::read(m.engine, in.frames == 22 ? 37 : 235);
  tela_output_spec spec{};
  require(!tela_get_output_spec(m.engine, &spec) && spec.fps == 24 && spec.latent_c == 24 &&
          spec.latent_t == (in.frames == 22 ? 7 : 42) && spec.latent_h == in.height / 16 &&
          spec.latent_w == in.width / 16 && out.latent_floats == std::size_t(24) * spec.latent_t * spec.latent_h * spec.latent_w,
          "output spec");
  constexpr auto cfg = tela::text_encoder::Config::qwen3vl_32b();
  constexpr auto lm_bytes = std::size_t(cfg.layers) * cfg.hidden * (cfg.qkv_rows() + cfg.q_dim() + 3 * cfg.ffn);
  if (!hit)
    require(out.peak_bytes >= lm_bytes, "reported peak below resident INT8 LM projections: " +
            std::to_string(out.peak_bytes) + " < " + std::to_string(lm_bytes));
  const auto rgb = decode ? tela::Sha256().update(out.frames, std::size_t(in.frames) * in.width * in.height * 3).hex() : "-";
  const auto pcm = decode ? tela::Sha256().update(out.audio, std::size_t(out.audio_samples) * 2 * sizeof(float)).hex() : "-";
  const auto video = tela::Sha256().update(out.latent, out.latent_floats * sizeof(float)).hex();
  const auto audio = tela::Sha256().update(latent.data(), latent.size_bytes()).hex();
  std::cout << "render frames=" << in.frames << " size=" << in.width << "x" << in.height << " fps=" << spec.fps
            << " samples=" << out.audio_samples << " rate=" << out.audio_rate << " hit=" << hit
            << " blocks=" << m.blocks << " previews=" << m.previews << " stages=" << m.events
            << " peak_bytes=" << out.peak_bytes << " rgb=" << rgb << " pcm=" << pcm << " video=" << video
            << " audio=" << audio << " audio_floats=" << latent.size() << " wall_ms=" << wall_ms << " encode_ms=" << out.encode_ms
            << " pack_ms=" << out.pack_ms << " sample_ms=" << out.sample_ms << " decode_ms=" << out.decode_ms << std::endl;
  if (!mp4.empty()) tela::engine::write_clip(out, mp4);
  return {rgb, pcm, video, audio};
}

void samplers(Monitor& m, tela_inputs in, const std::string& knots, const fs::path& output) {
  const std::string schedule = "knots=" + knots;
  const auto select = [&](const char* sampler) {
    const char* pairs[] = {sampler, schedule.c_str()};
    const int code = tela_set(m.engine, pairs, 2);
    require(!code, std::string(sampler) + " failed: " + tela_error(m.engine));
  };
  const auto baseline = render(m, in, false, 734);
  select("sampler=res_multistep");
  for (const char* opt : {"sampler=euler", "sampler=res_2s", "cuda-graph=on", "cuda-graph=auto", "cfg=0.5",
                          "steps=1001", "shift=12/4", "knots=1,0.5,0.5,0", "knots=1,0.2"}) {
    require(tela_set(m.engine, &opt, 1) != 0, std::string("unsupported option accepted: ") + opt);
    std::cout << "refused " << opt << " " << tela_error(m.engine) << '\n';
  }
  m = {m.engine, 734, 0, true};
  refuse(m.engine, in, "cancel");
  require(m.valid && m.previews == 8 && m.blocks == 400 && m.events == 4, "cancel final X0 before decode and DONE");
  require(!tela_free_vram(m.engine), "free after final X0");
  const auto first = render(m, in, false, 734, output);
  require(first != baseline, "sampler switch has no effect");
  m = {m.engine, 734, 53};
  refuse(m.engine, in, "cancel");
  require(m.valid && m.blocks == 53 && m.previews == 1, "cancel after one history update");
  require(!tela_free_vram(m.engine), "free after history cancel");
  require(render(m, in, true, 734) == first, "res_multistep retry");
  auto text = in;
  text.sheets = nullptr;
  text.sheet_count = 0;
  const auto prompt = render(m, text, false);
  require(render(m, text, true) == prompt, "res_multistep text repeat");
  select("sampler=lcm");
  require(render(m, in, false, 734) == baseline, "LCM after res_multistep");
  std::cout << "LCM/res_multistep/LCM, block 53 cancel/retry, text repeat ok\n";
}

void lifecycle(Monitor& m, tela_inputs in, tela::engine::Picture& picture, const fs::path& alias,
               const fs::path& models) {
  auto* engine = m.engine;
  invalid(engine, in);
  require(!m.events, "invalid input reached GPU stages");
  for (const char* opt : {"quant=vae-video-enc=int8", "ref-mask=missing.png", "ref-tokens=codec", "cfg=2",
                          "first-frame=missing.png", "pins=0", "reuse=on", "quant=text=bf16"}) {
    require(tela_set(engine, &opt, 1) != 0, std::string("unsupported option accepted: ") + opt);
    std::cout << "refused " << opt << " " << tela_error(engine) << '\n';
  }
  configure(engine, "spark=on");
  configure(engine, "spark-reblock-reuse=off");
  for (const char* opt : {"cuda-graph=auto", "cuda-graph=on", "spark-tau=2"})
    require(tela_set(engine, &opt, 1) != 0, "unsupported Spark options");
  configure(engine, "spark=off");
  configure(engine, "cuda-graph=auto");
  refuse(engine, in, "cuda-graph off");
  configure(engine, "cuda-graph=off");
  for (int steps : {4, 12}) {
    configure(engine, "steps=" + std::to_string(steps));
    render(m, in, false, 734, {}, steps);
  }
  configure(engine, "knots=1,0");
  render(m, in, false, 734, {}, 1);
  configure(engine, "steps=8");
  configure(engine, "vram-budget=1gb");
  refuse(engine, in, "exceeds VRAM plan");
  configure(engine, "vram-budget=auto");
  const auto fresh = render(m, in, false, 734);
  const auto& pic = *in.sheets;
  auto legacy = in;
  legacy.request = "";
  legacy.sheet = pic.rgb;
  legacy.sheet_width = pic.width;
  legacy.sheet_height = pic.height;
  legacy.sheets = nullptr;
  legacy.sheet_count = 0;
  require(render(m, legacy, true, 734) == fresh, "legacy sheet alias");
  auto changed = in;
  const auto prompt = std::string(in.prompt) + "Soft light.";
  changed.prompt = prompt.c_str();
  require(render(m, changed, false) != fresh, "prompt change ignored");
  require(render(m, in, false, 734) == fresh, "return to original prompt");
  picture.rgb[0] ^= 255;
  m = {engine, 734, 3};
  refuse(engine, in, "cancel");
  require(m.blocks == 3 && m.events == 3, "DiT cancel");
  picture.rgb[0] ^= 255;
  require(!tela_free_vram(engine), "free after cancel");
  require(render(m, in, true, 734) == fresh, "cancel replaced previous cache");
  picture.rgb[0] ^= 255;
  const auto changed_pixels = render(m, in, false, 734);
  require(changed_pixels != fresh, "same buffer changed pixels");
  require(render(m, in, true, 734) == changed_pixels, "only a successful retry publishes changed pixels");
  picture.rgb[0] ^= 255;
  auto smaller = pic;
  smaller.megapixels = 160.0 * 96 / (1024 * 1024);
  changed = in;
  changed.sheets = &smaller;
  require(render(m, changed, false) != fresh, "resize ignored");
  require(render(m, in, false, 734) == fresh, "image switch");
  configure(engine, "checkpoint=" + alias.string());
  require(render(m, in, false, 734) == fresh, "checkpoint reload");
  const auto tokenizer = tela::engine::find_tokenizer({.models = models, .has_explicit_models = true});
  check::ScratchDir scratch("ref2va-tokenizer");
  const auto alternate = fs::absolute(scratch.dir / "tokenizer");
  fs::copy(tokenizer, alternate, fs::copy_options::recursive);
  configure(engine, "tokenizer=" + alternate.string());
  require(render(m, in, false, 734) == fresh, "explicit tokenizer reconfiguration");
  const char* missing = "tokenizer=missing-tokenizer";
  require(tela_set(engine, &missing, 1) != 0, "bad reload accepted");
  require(render(m, in, true, 734) == fresh, "failed reconfigure changed committed cache");
  auto text = in;
  text.sheets = nullptr;
  text.sheet_count = 0;
  const auto baseline = render(m, text, false);
  require(render(m, in, false) == fresh && render(m, text, false) == baseline, "text/image/text");
}

}

int main(int argc, char** argv) {
  if (argc != 8) return 2;
  return check::run("volta_ref2va_api", [&] {
    const std::string mode = argv[6];
    const bool bypass = mode == "short" || mode == "av";
    auto picture = tela::engine::read_picture(argv[3]);
    std::ifstream file(argv[4], std::ios::binary);
    const std::string prompt{std::istreambuf_iterator<char>(file), {}};
    require(picture.width == 320 && picture.height == 192 && prompt.size() == 525, "mug fixture");
    const std::vector<std::string> options{
        std::string("checkpoint=") + argv[1], std::string("models=") + argv[2], mode == "av" ? "steps=8" : std::string("knots=") + argv[5],
        "sampler=lcm", "cfg=1", "shift=12/3", "audio=generate", "spark=off", "reuse=off", "cuda-graph=off",
        "quant=dit=int8", "quant=text=int8", "quant=vae-video-enc=fp16", "quant=vae-video-dec=fp16",
        bypass ? "encode-cache=off" : "encode-cache=on"};
    std::vector<const char*> pairs;
    for (const auto& option : options) pairs.push_back(option.c_str());
    std::unique_ptr<tela_engine, decltype(&tela_close)> handle(tela_open(pairs.data(), int(pairs.size())), tela_close);
    require(handle && tela_abi_version() == 5 && tela_inputs_bytes() == sizeof(tela_inputs) &&
            tela_picture_bytes() == sizeof(tela_picture) && tela_outputs_bytes() == sizeof(tela_outputs),
            std::string("open or ABI: ") + tela_error(nullptr));
    Monitor monitor{handle.get(), 0};
    tela_set_progress(handle.get(), progress, &monitor);
    tela_picture pic{picture.rgb.data(), picture.width, picture.height, 0, 0};
    tela_inputs in{};
    in.prompt = prompt.c_str();
    in.width = 320;
    in.height = 192;
    in.frames = 22;
    in.seed = 703033;
    in.cfg_scale = 1;
    in.sheets = &pic;
    in.sheet_count = 1;
    if (mode == "av") {
      audio_latent::require_empty(handle.get());
      const auto on = render(monitor, in, false, 734, argv[7]);
      auto bad = in;
      bad.width = 31;
      refuse(handle.get(), bad, "multiple of 32");
      configure(handle.get(), "decode=off");
      const auto off = render(monitor, in, false, 734, {}, 8, false);
      require(on.video == off.video && on.audio == off.audio, "decode changed AV latents");
    } else if (bypass) {
      render(monitor, in, false, 734, argv[7]);
    } else if (mode == "samplers") {
      samplers(monitor, in, argv[5], argv[7]);
    } else if (mode == "lifecycle") {
      lifecycle(monitor, in, picture, argv[7], argv[2]);
    } else if (mode == "switch") {
      const auto baseline = render(monitor, in, false, 734);
      auto full = in;
      full.width = 640;
      full.height = 1152;
      full.frames = 141;
      render(monitor, full, false, 30950, argv[7]);
      require(render(monitor, in, false, 734) == baseline, "short/full/short");
    } else if (mode == "cancel" || mode == "transfer") {
      refuse(handle.get(), in, mode == "transfer" ? "invalid argument" : "cancel");
      require(!tela_free_vram(handle.get()), "cancel free");
      render(monitor, in, false, 734);
      render(monitor, in, true, 734);
    } else {
      throw std::runtime_error("unknown mode");
    }
    require(!tela_free_vram(handle.get()), "teardown");
    audio_latent::require_empty(handle.get());
  });
}
