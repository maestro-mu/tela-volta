#include "split.h"

#include "cli.h"
#include "engine/split.h"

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

void write_file(const fs::path& file, const void* data, std::size_t bytes) {
  const auto close = [](std::FILE* f) { std::fclose(f); };
  std::unique_ptr<std::FILE, decltype(close)> fp(os::open_file_write(file), close);
  if (!fp || std::fwrite(data, 1, bytes, fp.get()) != bytes)
    throw std::runtime_error("cannot write " + file.string());
  os::sync_file(fp.get(), file);
  if (std::fclose(fp.release())) throw std::runtime_error("cannot close " + file.string());
}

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
  resolve_video_encode(encode, has_crf);
  Pending pending(output);
  const auto av = engine::split::read_av(latent);
  if (!legacy) throw std::runtime_error("missing result receipt");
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
