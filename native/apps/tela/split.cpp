#include "split.h"

#include "cli.h"
#include "core/sha256.h"
#include "engine/split.h"

#include <algorithm>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>

namespace tela::cli::split {
namespace fs = std::filesystem;

Pending::Pending(const fs::path& output) : output_(output) {
  auto lock = output;
  lock += ".partial";
  temp_ = lock / output.filename();
  if (output.filename().empty() || fs::exists(output) || !fs::create_directory(lock))
    throw std::runtime_error("output exists or pending: " + output.string());
  if (fs::exists(output)) {
    fs::remove(lock);
    throw std::runtime_error("output already committed");
  }
}

Pending::~Pending() {
  std::error_code ec;
  fs::remove(temp_, ec);
  fs::remove(temp_.parent_path(), ec);
}

void Pending::commit() {
  if (!fs::file_size(temp_)) throw std::runtime_error("empty stage output");
  os::atomic_replace(temp_, output_);
}

namespace {

using Json = nlohmann::json;
using engine::split::Geometry;

constexpr auto k_model = "eros-max-orthfix-int8-v1";
constexpr auto k_checkpoint = "267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2";
constexpr auto k_video = "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522";
constexpr auto k_audio = "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48";

std::string digest(const fs::path& path) {
  if (!fs::is_regular_file(path)) throw std::runtime_error("expected a regular file");
  std::ifstream file(path, std::ios::binary);
  std::vector<char> block(1 << 20);
  Sha256 sha;
  while (file.read(block.data(), block.size()) || file.gcount())
    sha.update(block.data(), std::size_t(file.gcount()));
  if (!file.eof() || file.bad()) throw std::runtime_error("cannot hash file");
  return sha.hex();
}

Json identity(const fs::path& path) {
  return {{"bytes", fs::file_size(path)}, {"sha256", digest(path)}};
}

Json media(const Geometry& g) {
  return {{"width", g.w * 16}, {"height", g.h * 16}, {"latent_t", g.t}, {"frames", g.frames}, {"fps", g.fps},
          {"audio", g.audio_t ? "generate" : "none"}, {"audio_t", g.audio_t}, {"rate", g.rate},
          {"samples", g.samples}, {"pcm", "stereo-f32-interleaved-full"}};
}

Json load(const fs::path& file) {
  if (!fs::is_regular_file(file) || fs::file_size(file) > 16384)
    throw std::runtime_error("missing or oversized " + file.filename().string());
  std::ifstream stream(file, std::ios::binary);
  const std::string data(std::istreambuf_iterator<char>(stream), {});
  Json j = Json::parse(data);
  if (!j.is_object() || j.dump(2) + "\n" != data || j.at("protocol") != 1)
    throw std::runtime_error("invalid split receipt");
  return j;
}

Json describe(const fs::path& path, std::uint64_t seed, int requested) {
  const auto r = engine::split::inspect_request(path);
  Json j{{"protocol", 1}, {"family", "h3"}, {"format", "request_v1"}, {"source_commit", TELA_SOURCE_REVISION},
         {"model", k_model}, {"checkpoint_sha256", k_checkpoint}, {"video_vae_sha256", k_video},
         {"audio_vae_sha256", k_audio}, {"request", identity(path)}, {"media", media(r.shape)},
         {"requested_frames", requested}, {"seed", seed}, {"text", r.text == Dtype::f32 ? "F32" : "BF16"},
         {"sampler", r.sampler}, {"sigma_sha256", r.sigma_sha256}, {"nfe", r.nfe}, {"cfg", 1},
         {"profile", "dense-int8-eager"}};
  j["job_id"] = Sha256{}.update_str(j.dump()).hex();
  return j;
}

void policy(std::vector<std::string>& opts, bool prepare) {
  for (const auto& opt : opts) {
    const auto [k, v, eq] = parse::split_pair(opt, true);
    if (((k == "spark" || k == "reuse" || k == "cuda-graph") && v != "off") ||
        (k == "lora" && v != "none") ||
        (k == "quant" && v != "dit=int8" &&
         !(prepare && (v == "text=int8" || v == "vae-video-enc=fp16" || v == "vae-video-dec=fp16"))))
      throw std::runtime_error("v1 requires Dense, INT8, no graph, reuse or LoRA");
  }
  opts.insert(opts.end(), {"quant=dit=int8", "spark=off", "reuse=off", "cuda-graph=off",
                           "preview=off", "one-shot=on", "preload-codecs=off"});
  if (prepare) opts.push_back("quant=text=int8");
  constexpr std::string_view revision = TELA_SOURCE_REVISION;
  if (revision.size() != 40 || revision.find_first_not_of("0123456789abcdef") != std::string_view::npos)
    throw std::runtime_error("set TELA_SOURCE_REVISION to the source commit at configure time");
  const auto checkpoint = path_from_utf8(find_option_value(opts, "checkpoint"));
  if (checkpoint.empty() || checkpoint.extension() != ".safetensors" || digest(checkpoint) != k_checkpoint)
    throw std::runtime_error("v1 requires the registered Eros-Max INT8 checkpoint");
  for (auto& opt : opts)
    if (parse::split_pair(opt, true).key == "checkpoint")
      opt = "checkpoint=" + parse::utf8_from_path(fs::absolute(checkpoint));
}

void write_file(const fs::path& file, const void* data, std::size_t bytes) {
  const auto close = [](std::FILE* f) { std::fclose(f); };
  std::unique_ptr<std::FILE, decltype(close)> fp(os::open_file_write(file), close);
  if (!fp || std::fwrite(data, 1, bytes, fp.get()) != bytes)
    throw std::runtime_error("cannot write " + file.string());
  os::sync_file(fp.get(), file);
  if (std::fclose(fp.release())) throw std::runtime_error("cannot close " + file.string());
}

void publish(Pending& artifact, const fs::path& path, const Json& json) {
  Pending receipt(path);
  const auto bytes = json.dump(2) + "\n";
  write_file(receipt.path(), bytes.data(), bytes.size());
  if (load(receipt.path()) != json) throw std::runtime_error("receipt readback mismatch");
  artifact.commit();
  receipt.commit();
}

#if defined(TELA_VOLTA_DENSE)
void verify_decode(const fs::path& path, const Geometry& shape, const fs::path& video, const fs::path& audio) {
  const auto dir = path.parent_path();
  const auto job = load(dir / "job.json"), result = load(dir / "result.json");
  if (result.at("status") != "ok" || result.at("job_id") != job.at("job_id") ||
      result.at("job_sha256") != digest(dir / "job.json") || result.at("av") != identity(path) ||
      result.at("request") != job.at("request") || result.at("media") != media(shape) ||
      job.at("media") != media(shape) || job.at("model") != k_model || result.at("model") != k_model ||
      job.at("source_commit") != result.at("source_commit") || job.at("text") != result.at("source_text") ||
      job.at("sampler") != result.at("sampler") || job.at("nfe") != result.at("nfe") ||
      job.at("profile") != result.at("profile") || job.at("family") != "h3" || job.at("format") != "request_v1" ||
      job.at("checkpoint_sha256") != k_checkpoint || result.at("checkpoint_sha256") != k_checkpoint ||
      job.at("video_vae_sha256") != k_video || job.at("audio_vae_sha256") != k_audio ||
      result.at("format") != "tela_av_latent_v1" || digest(video) != k_video || digest(audio) != k_audio)
    throw std::runtime_error("AV result, job or VAE identity mismatch");
}
#endif

}

void check_option(engine::RenderRole role, std::string_view key) {
  constexpr std::string_view common[] = {"checkpoint", "device", "vram-budget", "quant", "spark", "reuse", "cuda-graph"};
  constexpr std::string_view prepare[] = {"models", "tokenizer", "text-encoder", "video-vae", "size", "width", "height",
                                         "frames", "seconds", "prompt", "seed", "cfg", "ref", "sheet", "input",
                                         "sampler", "knots", "steps", "audio", "shift", "encode-cache", "lora", "output-request"};
  if (std::ranges::find(common, key) != std::end(common)) return;
  if (role == engine::RenderRole::prepare && std::ranges::find(prepare, key) != std::end(prepare)) return;
  if (role == engine::RenderRole::denoise && (key == "request" || key == "output")) return;
  throw std::runtime_error("unsupported split option --" + std::string(key));
}

void prepare_options(std::vector<std::string>& options, const Pending& request) {
  const auto dir = request.output().parent_path();
  if (fs::exists(dir / "job.json") || fs::exists(dir / "result.json")) throw std::runtime_error("use a new job directory");
  policy(options, true);
}

void finish_prepare(Pending& request, const tela_inputs& in, const tela_outputs& out) {
  const auto job = describe(request.path(), in.seed, in.frames);
  publish(request, request.output().parent_path() / "job.json", job);
  std::printf("prepared job=%s encode_ms=%.3f pack_ms=%.3f peak_bytes=%zu\n",
              job.at("job_id").get_ref<const std::string&>().c_str(), out.encode_ms, out.pack_ms, out.peak_bytes);
}

std::string denoise_options(std::vector<std::string>& options, const fs::path& request, const fs::path& av) {
  if (av.empty()) throw std::runtime_error("denoise requires -o <file.safetensors>");
  const auto dir = fs::absolute(av).parent_path();
  if (request.empty() || av.extension() != ".safetensors" || !fs::equivalent(fs::absolute(request).parent_path(), dir) ||
      fs::exists(av) || fs::exists(dir / "result.json"))
    throw std::runtime_error("denoise requires --request and a fresh -o <file.safetensors> in its job directory");
  const auto job = load(dir / "job.json");
  if (job != describe(request, job.at("seed").get<std::uint64_t>(), job.at("requested_frames").get<int>()))
    throw std::runtime_error("Request mismatch or incompatible source revision");
  policy(options, false);
  return Sha256{}.update_str(job.dump(2) + "\n").hex();
}

void finish_denoise(Pending& av, const fs::path& request, std::string_view job_digest,
                    const tela_outputs& out, int cc) {
  const auto dir = av.output().parent_path();
  const auto job = load(dir / "job.json");
  if (digest(dir / "job.json") != job_digest || identity(request) != job.at("request") ||
      job.at("nfe") != out.steps || !std::isfinite(out.sample_ms) || out.sample_ms < 0)
    throw std::runtime_error("job changed or sampling incomplete");
  const auto shape = engine::split::read_av(av.path()).shape;
  if (job.at("media") != media(shape)) throw std::runtime_error("AV geometry does not match job");
#if defined(TELA_VOLTA_DENSE)
  constexpr auto backend = "sm70", weights = "W8A16", text = "F32";
#else
  constexpr auto backend = "modern", weights = "W8A8", text = "BF16";
#endif
  const Json result{{"protocol", 1}, {"status", "ok"}, {"job_id", job.at("job_id")}, {"job_sha256", job_digest},
                    {"request", job.at("request")}, {"av", identity(av.path())}, {"format", "tela_av_latent_v1"},
                    {"media", media(shape)}, {"model", k_model}, {"checkpoint_sha256", k_checkpoint},
                    {"profile", job.at("profile")}, {"source_commit", TELA_SOURCE_REVISION}, {"backend", backend},
                    {"cc", cc}, {"weights", weights}, {"source_text", job.at("text")}, {"effective_text", text},
                    {"conversion", job.at("text") == text ? "none" : (std::string_view(text) == "BF16" ? "RNE" : "expand")},
                    {"sampler", job.at("sampler")}, {"nfe", job.at("nfe")}, {"sample_ms", out.sample_ms},
                    {"peak_bytes", out.peak_bytes}};
  publish(av, dir / "result.json", result);
  std::printf("denoised backend=%s cc=%d weights=%s text=%s sample_ms=%.3f peak_bytes=%zu\n",
              backend, cc, weights, text, out.sample_ms, out.peak_bytes);
}

void save_raw(const fs::path& dir, const tela_outputs& out) {
  if (!fs::create_directory(dir)) throw std::runtime_error("raw output directory exists");
  write_file(dir / "frames.rgb", out.frames, std::size_t(out.frame_count) * out.width * out.height * 3);
  if (out.audio_samples) write_file(dir / "stereo.f32", out.audio, std::size_t(out.audio_samples) * 2 * sizeof(float));
}

int decode(const std::vector<std::string>& args) {
#if defined(TELA_VOLTA_DENSE)
  fs::path latent, video, audio, output, raw;
  bool legacy = false, has_crf = false;
  engine::VideoEncodeOptions encode;
  int device = 0;
  for (FlagCursor cur{args}; !cur.done();) {
    const auto [key, eq] = cur.next();
    if (key == "latent") latent = path_from_utf8(cur.need(key, eq));
    else if (key == "video-vae") video = path_from_utf8(cur.need(key, eq));
    else if (key == "audio-vae") audio = path_from_utf8(cur.need(key, eq));
    else if (key == "output") output = path_from_utf8(cur.need(key, eq));
    else if (key == "raw-dir") raw = path_from_utf8(cur.need(key, eq));
    else if (key == "legacy" && !eq) legacy = true;
    else if (key == "device") device = parse_flag_int<int>(key, cur.need(key, eq));
    else if (!parse_video_encode_flag(key, eq, cur, encode, has_crf)) usage("unsupported decode option: " + key);
  }
  if (latent.empty() || video.empty() || output.extension() != ".mp4" || device < 0)
    usage("decode requires --latent, --video-vae and -o <file.mp4>");
  if (!raw.empty() && fs::exists(raw)) throw std::runtime_error("raw output directory exists");
  resolve_video_encode(encode, has_crf);
  Pending pending(output);
  const auto av = engine::split::read_av(latent);
  if (legacy && (fs::exists(latent.parent_path() / "result.json") || fs::exists(latent.parent_path() / "job.json")))
    throw std::runtime_error("cannot bypass a result receipt");
  if (!legacy) verify_decode(latent, av.shape, video, audio);
  const auto result = engine::split::decode(av, video, audio, device);
  const tela_outputs out{.frames = result.frames.data(), .frame_count = result.frame_count,
                         .width = result.width, .height = result.height, .audio = result.audio.data(),
                         .audio_samples = int(result.audio.size() / 2), .audio_rate = result.audio_rate};
  if (!raw.empty()) save_raw(raw, out);
  write_output_media(out, pending.path(), encode, result.fps);
  pending.commit();
  std::printf("frames=%d size=%dx%d fps=%.2f rate=%d samples=%d decode_ms=%.3f peak_bytes=%zu\n",
              out.frame_count, out.width, out.height, result.fps, out.audio_rate, out.audio_samples,
              result.decode_ms, result.peak_bytes);
  return 0;
#else
  (void)args;
  throw std::runtime_error("decode requires the SM70 build");
#endif
}

}
