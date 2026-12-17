#include "models/h3/request.h"

#include "core/parse.h"
#include "engine/split.h"
#include "models/h3/dense_request.h"
#include "core/safetensors.h"

#include <algorithm>
#include <cstring>
#include <cmath>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace tela::engine {

namespace {

using layout::Kind;
using model::Request;
using Shape = std::vector<std::int64_t>;

constexpr std::int64_t k_any = -1;
using model::audio_in;
using model::audio_streams;
using model::latent_channels;

Shape video_shape(const Request& r) { return {latent_channels, r.video_t, r.video_h, r.video_w}; }
Shape audio_shape(const Request& r) { return {audio_in, audio_streams, r.audio_t}; }

std::size_t floats_of(const Shape& shape) {
  std::size_t n = 1;
  for (auto d : shape) {
    if (d < 0 || (d && n > std::numeric_limits<std::size_t>::max() / sizeof(float) / std::size_t(d)))
      throw std::runtime_error("request: latent shape overflow");
    n *= std::size_t(d);
  }
  return n;
}

std::string show(const Shape& shape) {
  std::string out = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) out += (i ? ", " : "") + (shape[i] == k_any ? std::string("n") : std::to_string(shape[i]));
  return out + "]";
}

int rows_of(const layout::Layout& lay, Kind a, Kind b) {
  int rows = 0;
  for (const auto& s : lay.segments)
    if (s.kind == a || s.kind == b) rows += s.end - s.begin;
  return rows;
}

void validate(const Request& r) {
  const auto fail = [](const std::string& what) { throw std::runtime_error("request: " + what); };
  const auto check_layout = [&](const layout::Layout& lay, const char* label) {
    layout::validate(lay);
    for (const auto& s : lay.segments) {
      if (s.kind == Kind::video && (s.t != r.video_t || std::int64_t(s.h) * 2 != r.video_h || std::int64_t(s.w) * 2 != r.video_w))
        fail(std::string(label) + ": video is " + std::to_string(r.video_t) + "x" + std::to_string(r.video_h) + "x" +
             std::to_string(r.video_w) + " but its segment grid is " + std::to_string(s.t) + "x" + std::to_string(s.h) +
             "x" + std::to_string(s.w) + " patches");
      if (s.kind == Kind::audio && s.end - s.begin != std::int64_t(audio_streams) * r.audio_t)
        fail(std::string(label) + ": audio_t " + std::to_string(r.audio_t) + " does not match its segment's " +
             std::to_string(s.end - s.begin) + " rows");
    }
  };
  check_layout(r.layout, "layout");
  if (r.layout.segments.empty() || r.text.rows() != r.layout.segments.front().end || r.text.features() != model::text_dim)
    fail("text shape does not match layout");
  if (r.text_uncond.empty() && (r.layout_uncond.rows != 0 || r.layout_uncond_no_kf.rows != 0 || r.cfg_scale > 1.f))
    fail("unconditional layout/cfg requires text_uncond");
  if (!r.text_uncond.empty()) {
    check_layout(r.layout_uncond, "layout_uncond");
    if (r.layout_uncond.segments.empty() || r.text_uncond.rows() != r.layout_uncond.segments.front().end ||
        r.text_uncond.features() != model::text_dim || !std::isfinite(r.cfg_scale)) fail("text_uncond shape/cfg mismatch");
  }
  if (r.cond_video_no_kf_rows < 0) fail("cond_video_no_kf_rows must be non-negative");
  if (r.layout_no_kf.rows > 0) {
    check_layout(r.layout_no_kf, "layout_no_kf");
    if (r.layout_no_kf.rows > r.layout.rows) fail("layout_no_kf has more rows than layout");
    if (!(r.keyframe_until >= 0.f && r.keyframe_until <= 1.f)) fail("keyframe_until must be in [0, 1]");
    const int total_cond = int(r.cond_video.size() / model::video_in);
    const int no_kf_cond = rows_of(r.layout_no_kf, Kind::cond, Kind::ref_img);
    if (r.cond_video_no_kf_rows > total_cond || r.cond_video_no_kf_rows + no_kf_cond != total_cond)
      fail("cond_video_no_kf_rows " + std::to_string(r.cond_video_no_kf_rows) + " out of bounds for cond_video (" +
           std::to_string(total_cond) + " rows, layout_no_kf needs " + std::to_string(no_kf_cond) + ")");
  }
  if (r.layout_uncond_no_kf.rows > 0) {
    check_layout(r.layout_uncond_no_kf, "layout_uncond_no_kf");
    if (r.layout_uncond.rows > 0 && r.layout_uncond_no_kf.rows > r.layout_uncond.rows)
      fail("layout_uncond_no_kf has more rows than layout_uncond");
  }
  if (r.sigmas.size() < 2) fail("sigmas has " + std::to_string(r.sigmas.size()) + " values, a render needs at least 2");
  const int steps = int(r.sigmas.size()) - 1;
  const int count = model::noise_count(r.sampler, r.sigmas);
  const auto check_noise = [&](const char* name, const std::vector<std::vector<float>>& noises, const Shape& latent) {
    if (noises.size() != std::size_t(count))
      fail(std::string(name) + " has " + std::to_string(noises.size()) + " noises, sampler " + std::string(parse::name_of(model::sampler_names, r.sampler)) + " with " + std::to_string(steps) +
           " steps needs " + std::to_string(count));
    for (const auto& noise : noises)
      if (noise.size() != floats_of(latent)) fail(std::string(name) + " has a noise of " + std::to_string(noise.size()) + " values, the latent has " + std::to_string(floats_of(latent)));
  };
  if (!r.control_latent.empty() && r.control_latent.size() != floats_of(video_shape(r)))
    fail("control_latent has " + std::to_string(r.control_latent.size()) + " values, the video latent has " +
         std::to_string(floats_of(video_shape(r))));
  check_noise("step_noise_video", r.step_noise_video, video_shape(r));
  check_noise("step_noise_audio", r.step_noise_audio, audio_shape(r));
}

class Reader {
 public:
  Reader(Safetensors file, bool reject_unknown) : file_(file.path()), tensors_(std::move(file)) {
    if (reject_unknown) {
      const auto& names = tensors_.names();
      remaining_.assign(names.begin(), names.end());
    }
  }

  void check_consumed() const {
    if (!remaining_.empty()) fail(remaining_.front().data(), "is an unknown or incomplete request field");
  }

  template <class T>
  std::vector<T> take(const char* name, Dtype dtype, const Shape& expected, bool is_empty_ok = false) {
    std::erase(remaining_, name);
    const TensorView& view = tensors_.at(name);
    if (view.dtype != dtype) fail(name, "has another dtype than the request format's");
    if (is_empty_ok && view.shape == Shape{0}) return {};
    const bool is_shape_ok = view.shape.size() == expected.size() &&
                             std::equal(view.shape.begin(), view.shape.end(), expected.begin(), [](std::int64_t got, std::int64_t want) { return want == k_any || got == want; });
    if (!is_shape_ok) fail(name, "has shape " + show(view.shape) + ", expected " + show(expected));
    std::vector<T> out(view.bytes / sizeof(T));
    if (view.bytes > 0) std::memcpy(out.data(), view.data, view.bytes);
    return out;
  }

  template <class T>
  T scalar(const char* name, Dtype dtype) { return take<T>(name, dtype, {})[0]; }

  TextStates text(const char* name, int rows) {
    const auto dtype = tensors_.at(name).dtype;
    if (dtype == Dtype::bf16) return TextStates(take<__nv_bfloat16>(name, dtype, {rows, model::text_dim}), rows, model::text_dim);
    if (dtype == Dtype::f32) return TextStates(take<float>(name, dtype, {rows, model::text_dim}), rows, model::text_dim);
    fail(name, "has unsupported text dtype (expected BF16 or F32)");
  }

  bool has(std::string_view name) const { return tensors_.has(name); }

  std::int64_t shape0(const char* name) const {
    const TensorView& view = tensors_.at(name);
    return view.shape.empty() ? 0 : view.shape[0];
  }

  [[noreturn]] void fail(const char* name, const std::string& what) const {
    throw std::runtime_error(file_.string() + ": " + name + " " + what);
  }

 private:
  std::filesystem::path file_;
  Safetensors tensors_;
  std::vector<std::string_view> remaining_;
};

std::vector<layout::Segment> read_segments(Reader& in, const char* name = "segments") {
  const auto table = in.take<std::int32_t>(name, Dtype::i32, {k_any, 6});
  if (table.empty()) in.fail(name, "is empty");
  std::vector<layout::Segment> segments;
  for (std::size_t i = 0; i < table.size(); i += 6) {
    if (table[i + 2] < 0 || table[i + 2] > int(Kind::video)) in.fail(name, "has the unknown kind " + std::to_string(table[i + 2]));
    segments.push_back({table[i], table[i + 1], Kind(table[i + 2]), table[i + 3], table[i + 4], table[i + 5]});
  }
  return segments;
}

std::vector<std::vector<float>> read_step_noise(Reader& in, const char* name, const Shape& latent, int count) {
  Shape expected = latent;
  expected.insert(expected.begin(), k_any);
  const auto stacked = in.take<float>(name, Dtype::f32, expected);
  const std::size_t each = floats_of(latent);
  if (each == 0) {
    if (in.shape0(name) != count) in.fail(name, "has inconsistent empty step noise count");
    return std::vector<std::vector<float>>(std::size_t(in.shape0(name)));
  }
  std::vector<std::vector<float>> noises;
  for (std::size_t at = 0; at < stacked.size(); at += each) noises.emplace_back(stacked.begin() + at, stacked.begin() + at + each);
  return noises;
}

template <class T>
TensorView view(Dtype dtype, Shape shape, std::span<const T> values) {
  return {dtype, std::move(shape), reinterpret_cast<const std::byte*>(values.data()), values.size() * sizeof(T)};
}

template <class T>
TensorView scalar_view(Dtype dtype, const T& value) { return view<T>(dtype, {}, std::span<const T>(&value, 1)); }

std::vector<float> stack(const std::vector<std::vector<float>>& noises) {
  std::vector<float> out;
  for (const auto& noise : noises) out.insert(out.end(), noise.begin(), noise.end());
  return out;
}

}

namespace request {

static model::Request unpack(Reader in) {
  Request r;

  const auto segments = read_segments(in);
  const auto positions = in.take<double>("positions", Dtype::f64, {k_any, 3});
  const auto tags = in.take<std::uint8_t>("tags", Dtype::u8, {k_any});
  r.layout = layout::regroup(segments, positions, tags);

  const bool enhanced = in.has("text_v2");
  if (in.has("request_version") && (!enhanced || in.scalar<std::int32_t>("request_version", Dtype::i32) != 2))
    in.fail("request_version", "has unsupported or incomplete format");
  if (enhanced && (!in.has("request_version") || in.has("text"))) in.fail("text_v2", "has ambiguous or missing version");
  for (const auto name : {"text_uncond", "segments_uncond", "positions_uncond", "tags_uncond", "cfg_scale"}) {
    if (enhanced && !in.has(name)) in.fail(name, "is required by request version 2");
    if (!enhanced && in.has(name)) in.fail(name, "requires request version 2");
  }
  r.text = in.text(enhanced ? "text_v2" : "text", segments.front().end);
  r.cond_video = in.take<float>("cond_video", Dtype::f32, {rows_of(r.layout, Kind::cond, Kind::ref_img), model::video_in});
  r.cond_audio = in.take<float>("cond_audio", Dtype::f32, {rows_of(r.layout, Kind::cond_audio, Kind::ref_audio), model::audio_in});
  r.visual_aug = in.scalar<float>("visual_aug", Dtype::f32);
  r.audio_aug = in.scalar<float>("audio_aug", Dtype::f32);

  r.video_t = in.scalar<std::int32_t>("video_t", Dtype::i32);
  r.video_h = in.scalar<std::int32_t>("video_h", Dtype::i32);
  r.video_w = in.scalar<std::int32_t>("video_w", Dtype::i32);
  r.audio_t = in.scalar<std::int32_t>("audio_t", Dtype::i32);
  if (std::min({r.video_t, r.video_h, r.video_w}) <= 0 || r.audio_t < 0) in.fail("video_t", "and video_h, video_w must be positive and audio_t non-negative");
  r.audio_scale = in.scalar<float>("audio_scale", Dtype::f32);
  const Shape video = video_shape(r), audio = audio_shape(r);
  r.video = in.take<float>("video", Dtype::f32, video);
  r.audio = in.take<float>("audio", Dtype::f32, audio);
  r.noise_video = in.take<float>("noise_video", Dtype::f32, video);
  r.noise_audio = in.take<float>("noise_audio", Dtype::f32, audio);
  r.clean_video = in.take<float>("clean_video", Dtype::f32, video);
  r.clean_audio = in.take<float>("clean_audio", Dtype::f32, audio);
  r.mask_video = in.take<float>("mask_video", Dtype::f32, video, true);
  r.mask_audio = in.take<float>("mask_audio", Dtype::f32, audio, true);
  r.sigmas = in.take<float>("sigmas", Dtype::f32, {k_any});
  const auto sampler = in.take<char>("sampler", Dtype::u8, {k_any});
  r.sampler = parse::named("sampler", std::string_view(sampler.data(), sampler.size()), model::sampler_names);
  const int count = model::noise_count(r.sampler, r.sigmas);
  r.step_noise_video = read_step_noise(in, "step_noise_video", video, count);
  r.step_noise_audio = read_step_noise(in, "step_noise_audio", audio, count);
  r.shift_video = in.scalar<float>("shift_video", Dtype::f32);
  r.shift_audio = in.scalar<float>("shift_audio", Dtype::f32);
  if (in.has("keyframe_until") && in.has("segments_no_kf") && in.has("positions_no_kf")) {
    r.keyframe_until = in.scalar<float>("keyframe_until", Dtype::f32);
    r.cond_video_no_kf_rows = in.scalar<std::int32_t>("cond_video_no_kf_rows", Dtype::i32);
    r.layout_no_kf = layout::regroup(read_segments(in, "segments_no_kf"),
                                     in.take<double>("positions_no_kf", Dtype::f64, {k_any, 3}), tags);
  }
  if (in.has("control_latent")) {
    r.control_latent = in.take<float>("control_latent", Dtype::f32, video);
    const auto schedule = in.take<float>("control_schedule", Dtype::f32, {3});
    r.control = {.strength = schedule[0], .start = schedule[1], .end = schedule[2]};
  }
  if (in.has("segments_uncond_no_kf") && in.has("positions_uncond_no_kf") && in.has("tags_uncond_no_kf")) {
    r.layout_uncond_no_kf = layout::regroup(read_segments(in, "segments_uncond_no_kf"),
                                            in.take<double>("positions_uncond_no_kf", Dtype::f64, {k_any, 3}),
                                            in.take<std::uint8_t>("tags_uncond_no_kf", Dtype::u8, {k_any}));
  }
  if (in.has("text_uncond")) {
    r.layout_uncond = layout::regroup(read_segments(in, "segments_uncond"),
                                     in.take<double>("positions_uncond", Dtype::f64, {k_any, 3}),
                                     in.take<std::uint8_t>("tags_uncond", Dtype::u8, {k_any}));
    r.text_uncond = in.text("text_uncond", r.layout_uncond.segments.front().end);
    r.cfg_scale = in.scalar<float>("cfg_scale", Dtype::f32);
  }
  in.check_consumed();
  validate(r);
  return r;
}

model::Request read(const std::filesystem::path& file, bool reject_unknown) {
  return unpack(Reader(Safetensors(file), reject_unknown));
}

void check_split(const model::Request& r) {
  model::dense::check_request(r, r.text.dtype());
  const auto zero = [](float x) { return x == 0.f; };
  if (r.cfg_scale != 0.f || r.clean_video.size() != r.video.size() || r.clean_audio.size() != r.audio.size() ||
      !std::all_of(r.clean_video.begin(), r.clean_video.end(), zero) ||
      !std::all_of(r.clean_audio.begin(), r.clean_audio.end(), zero))
    throw std::runtime_error("expected generated video and audio with CFG disabled");
}

model::Request read_split(const std::filesystem::path& path) {
  auto st = split::open_artifact(path);
  const auto g = split::geometry(st);
  if (!g.audio_t || !st.metadata().empty() || st.names().size() != 27 || !st.has("text"))
    throw std::runtime_error("expected generated-audio H3 Request v1");
  const auto limit = [&](const char* key, int rank, int max_rows) {
    const auto& shape = st.at(key).shape;
    if (int(shape.size()) != rank || shape.front() < 0 || shape.front() > max_rows)
      throw std::runtime_error(std::string("invalid split request shape: ") + key);
  };
  limit("segments", 2, 4);
  limit("positions", 2, 1000000);
  limit("tags", 1, 32768);
  limit("text", 2, 32768);
  limit("sigmas", 1, model::dense::k_max_steps + 1);
  limit("sampler", 1, 32);
  limit("step_noise_video", 5, model::dense::k_max_steps);
  limit("step_noise_audio", 4, model::dense::k_max_steps);
  auto r = unpack(Reader(std::move(st), true));
  check_split(r);
  return r;
}

void write(const model::Request& r, const std::filesystem::path& file) {
  validate(r);
  const std::string_view sampler = parse::name_of(model::sampler_names, r.sampler);
  struct PackedLayout {
    std::vector<std::int32_t> segs;
    std::vector<double> pos;
  } main_lay, no_kf_lay, uncond_no_kf_lay, uncond_lay;
  const auto step_video = stack(r.step_noise_video), step_audio = stack(r.step_noise_audio);
  const Shape video = video_shape(r), audio = audio_shape(r);
  const std::int64_t count = std::int64_t(r.step_noise_video.size());
  const auto stacked = [&](Shape latent) { latent.insert(latent.begin(), count); return latent; };
  const auto mask = [](const std::vector<float>& values, const Shape& latent) { return view<float>(Dtype::f32, values.empty() ? Shape{0} : latent, values); };

  std::vector<std::pair<std::string, TensorView>> tensors;
  auto emit_layout = [&](const layout::Layout& lay, const char* suffix, bool with_tags, PackedLayout& buf) {
    for (const auto& s : lay.segments) buf.segs.insert(buf.segs.end(), {s.begin, s.end, int(s.kind), s.t, s.h, s.w});
    buf.pos.resize(lay.positions.size());
    for (int row = 0; row < lay.rows; ++row)
      std::copy_n(lay.positions.begin() + std::size_t(lay.engine_row[row]) * 3, 3, buf.pos.begin() + std::size_t(row) * 3);
    tensors.emplace_back(std::string("segments") + suffix, view<std::int32_t>(Dtype::i32, {std::int64_t(lay.segments.size()), 6}, buf.segs));
    tensors.emplace_back(std::string("positions") + suffix, view<double>(Dtype::f64, {lay.rows, 3}, buf.pos));
    if (with_tags)
      tensors.emplace_back(std::string("tags") + suffix, view<std::uint8_t>(Dtype::u8, {std::int64_t(lay.tags.size())}, lay.tags));
  };
  emit_layout(r.layout, "", true, main_lay);
  tensors.insert(tensors.end(), {
      {r.text_uncond.empty() ? "text" : "text_v2", {r.text.dtype(), {r.text.rows(), r.text.features()}, r.text.bytes().data(), r.text.bytes().size()}},
      {"cond_video", view<float>(Dtype::f32, {rows_of(r.layout, Kind::cond, Kind::ref_img), model::video_in}, r.cond_video)},
      {"cond_audio", view<float>(Dtype::f32, {rows_of(r.layout, Kind::cond_audio, Kind::ref_audio), model::audio_in}, r.cond_audio)},
      {"visual_aug", scalar_view(Dtype::f32, r.visual_aug)},
      {"audio_aug", scalar_view(Dtype::f32, r.audio_aug)},
      {"video", view<float>(Dtype::f32, video, r.video)},
      {"video_t", scalar_view(Dtype::i32, r.video_t)},
      {"video_h", scalar_view(Dtype::i32, r.video_h)},
      {"video_w", scalar_view(Dtype::i32, r.video_w)},
      {"audio", view<float>(Dtype::f32, audio, r.audio)},
      {"audio_t", scalar_view(Dtype::i32, r.audio_t)},
      {"audio_scale", scalar_view(Dtype::f32, r.audio_scale)},
      {"noise_video", view<float>(Dtype::f32, video, r.noise_video)},
      {"noise_audio", view<float>(Dtype::f32, audio, r.noise_audio)},
      {"clean_video", view<float>(Dtype::f32, video, r.clean_video)},
      {"clean_audio", view<float>(Dtype::f32, audio, r.clean_audio)},
      {"mask_video", mask(r.mask_video, video)},
      {"mask_audio", mask(r.mask_audio, audio)},
      {"step_noise_video", view<float>(Dtype::f32, stacked(video), step_video)},
      {"step_noise_audio", view<float>(Dtype::f32, stacked(audio), step_audio)},
      {"sigmas", view<float>(Dtype::f32, {std::int64_t(r.sigmas.size())}, r.sigmas)},
      {"sampler", view<char>(Dtype::u8, {std::int64_t(sampler.size())}, sampler)},
      {"shift_video", scalar_view(Dtype::f32, r.shift_video)},
      {"shift_audio", scalar_view(Dtype::f32, r.shift_audio)},
  });
  if (r.layout_no_kf.rows > 0) {
    tensors.emplace_back("keyframe_until", scalar_view(Dtype::f32, r.keyframe_until));
    tensors.emplace_back("cond_video_no_kf_rows", scalar_view(Dtype::i32, r.cond_video_no_kf_rows));
    emit_layout(r.layout_no_kf, "_no_kf", false, no_kf_lay);
  }
  if (r.layout_uncond_no_kf.rows > 0) emit_layout(r.layout_uncond_no_kf, "_uncond_no_kf", true, uncond_no_kf_lay);
  const std::int32_t request_version = 2;
  if (!r.text_uncond.empty()) {
    tensors.emplace_back("request_version", scalar_view(Dtype::i32, request_version));
    emit_layout(r.layout_uncond, "_uncond", true, uncond_lay);
    tensors.emplace_back("text_uncond", TensorView{r.text_uncond.dtype(), {r.text_uncond.rows(), r.text_uncond.features()},
                                                  r.text_uncond.bytes().data(), r.text_uncond.bytes().size()});
    tensors.emplace_back("cfg_scale", scalar_view(Dtype::f32, r.cfg_scale));
  }
  const float schedule[3] = {r.control.strength, r.control.start, r.control.end};
  if (!r.control_latent.empty()) {
    tensors.emplace_back("control_latent", view<float>(Dtype::f32, video, r.control_latent));
    tensors.emplace_back("control_schedule", view<float>(Dtype::f32, {3}, std::span<const float>(schedule)));
  }
  write_safetensors(file, tensors);
}

}

}
