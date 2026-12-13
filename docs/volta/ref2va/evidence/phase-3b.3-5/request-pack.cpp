#include "check.h"
#include "core/sha256.h"
#include "models/h3/request.h"
#include "models/h3/stages.h"
#include "models/h3/trajectory.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <span>
#include <utility>
#include <vector>

using namespace tela;
using check::require;
namespace fs = std::filesystem;

namespace {

std::string digest(const Safetensors& file) {
  return Sha256::hex_of(file.mapped().data(), file.mapped().size());
}

void check_layout(const model::Request& r) {
  model::dense::check_request(r);
  const auto& l = r.layout;
  require(l.rows == 734 && l.segments.size() == 4 && r.text.rows() == 180 &&
              std::count(l.tags.begin(), l.tags.end(), 0) == 62, "text or Vision layout");
  const auto& ref = l.segments[1];
  require(ref.kind == layout::Kind::ref_img && ref.begin == 180 && ref.end == 240 &&
              ref.t == 1 && ref.h == 6 && ref.w == 10 && l.ref_video_begin == 674 && l.ref_video_end == 734 &&
              l.engine_row[180] == 674 && r.cond_video.size() == 60 * model::video_in, "sheet layout");
  const auto audio = layout::output_segment(l, layout::Kind::audio);
  const auto video = layout::output_segment(l, layout::Kind::video);
  require(audio.begin == 180 && audio.end == 254 && video.begin == 254 && video.end == 674, "head layout");
  require(r.sigmas.size() == 9, "LCM schedule");
  for (std::size_t i = 0; i < 8; ++i)
    require(model::assign_modulation(r, r.sigmas[i]).timesteps.size() == (i == 0 ? 2u : 3u), "timestep count");
}

void pack_sheet(const Safetensors& encoded, const Safetensors& frozen, std::vector<float> latent,
                const fs::path& output) {
  require(std::all_of(latent.begin(), latent.end(), [](float v) { return std::isfinite(v); }), "nonfinite sheet");
  engine::Encoded e;
  const auto tags = check::read<std::int64_t>(encoded, "tags");
  e.prompt.states = TextStates(check::read<float>(encoded, "text"), 180, model::text_dim);
  e.prompt.tags.assign(tags.begin(), tags.end());
  e.prompt.keep.assign(tags.size(), 1);
  e.sheet = {std::move(latent), 12, 20, {}};
  engine::PackSettings settings;
  settings.knots = check::read<float>(frozen, "sigmas");
  settings.audio_mode = engine::AudioMode::generate;
  tela_inputs inputs{};
  inputs.sheet_width = inputs.width = 320;
  inputs.sheet_height = inputs.height = 192;
  inputs.frames = 22;
  inputs.seed = 703033;
  inputs.cfg_scale = 1.f;
  const float first = e.sheet.latent.front();
  e.sheet.latent.front() = first > 0.f ? -1.f : 1.f;
  const auto probe = engine::pack(e, inputs, settings);
  e.sheet.latent.front() = first;
  const auto request = engine::pack(std::move(e), inputs, settings);
  check_layout(request);
  require(probe.cond_video.size() == request.cond_video.size() &&
              probe.cond_video.front() != request.cond_video.front() &&
              std::equal(probe.cond_video.begin() + 1, probe.cond_video.end(), request.cond_video.begin() + 1),
          "one changed sheet value must reach exactly the first reference column");
  engine::request::write(request, output);
  const auto round_trip = engine::request::read(output);
  check_layout(round_trip);
  const auto bytes = std::as_bytes(std::span(request.cond_video));
  require(std::memcmp(bytes.data(), round_trip.cond_video.data(), bytes.size()) == 0, "reference serialization");
  std::cout << output.filename() << " cond_video_sha256=" << Sha256::hex_of(bytes.data(), bytes.size()) << '\n';
}

}

int main(int argc, char** argv) {
  static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
  if (argc != 4) {
    std::cerr << "usage: request-pack FIXTURE_DIR NATIVE_LATENT_F32 NEW_OUTPUT_DIR\n";
    return 2;
  }
  return check::run("request-pack", [&] {
    const fs::path fixture = argv[1], out = argv[3];
    const Safetensors encoded(fixture / "conditioning.safetensors"), frozen(fixture / "short-request.safetensors");
    require(digest(encoded) == "a17cbc8a7e9e4672049374b328579e7ef92a2452c586bcfdb702e97f134fd5b6",
            "changed Phase 3B.3-3 conditioning");
    require(digest(frozen) == "e6034b4616184556fc9eb6635ae7bec93e0c08550e17ad7f6c09494a9587c6ea",
            "changed Phase 3B.3-3 Request");
    expect_tensor(encoded, "text", Dtype::f32, {180, model::text_dim});
    expect_tensor(encoded, "tags", Dtype::i64, {180});
    const auto& ref = expect_tensor(encoded, "reference_latent", Dtype::f32, {1, model::latent_channels, 1, 12, 20});
    const os::MappedFile raw(argv[2]);
    require(raw.size() == ref.bytes, "native input requires 5,760 little-endian FP32 CDHW values");
    std::vector<float> latent(raw.size() / sizeof(float));
    std::memcpy(latent.data(), raw.data(), raw.size());
    require(fs::create_directories(out) || fs::is_empty(out), "use a fresh output directory");
    const auto control = out / "fixed-request.safetensors", candidate = out / "native-request.safetensors";
    pack_sheet(encoded, frozen, check::read<float>(encoded, "reference_latent"), control);
    require(digest(Safetensors(control)) == digest(frozen), "repacked baseline differs from frozen Request");
    pack_sheet(encoded, frozen, std::move(latent), candidate);
    const Safetensors actual(candidate);
    require(frozen.names().size() == actual.names().size(), "Request field count");
    for (const auto& name : frozen.names()) {
      const auto& a = frozen.at(name);
      const auto& b = expect_tensor(actual, name, a.dtype, a.shape);
      if (name != "cond_video" && a.bytes)
        require(std::memcmp(a.data, b.data, a.bytes) == 0, "unexpected Request change in " + name);
    }
    std::cout << "fixed_request_bit_exact=1 non_reference_fields_bit_exact=1 first_element_probe=1 native_latent_sha256="
              << Sha256::hex_of(raw.data(), raw.size()) << " native_request_sha256=" << digest(actual)
              << "\ntext=180 vision=62 sheet=60 audio=74 video=420 engine_sheet=[674,734) unique_times=2,3,3,3,3,3,3,3\n";
  });
}
