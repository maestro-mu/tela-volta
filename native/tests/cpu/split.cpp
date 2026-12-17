#include "check.h"
#include "engine/split.h"
#include "models/h3/request.h"

#include <bit>

#include <cmath>
#include <fstream>
#include <limits>

using namespace tela;

int main() {
  return check::run("split", [] {
    TextStates text(std::vector<float>{0.f, -0.f, std::bit_cast<float>(0x3f808000u), std::bit_cast<float>(0x3f818000u),
                                       std::bit_cast<float>(0x3f808001u), std::bit_cast<float>(0x00008000u)}, 1, 6);
    engine::request::adapt_modern_text(text);
    const std::uint16_t expected[] = {0, 0x8000, 0x3f80, 0x3f82, 0x3f81, 0};
    check::require(std::memcmp(text.bytes().data(), expected, sizeof(expected)) == 0, "BF16 ties-to-even");
    const auto* ptr = text.bytes().data();
    engine::request::adapt_modern_text(text);
    check::require(ptr == text.bytes().data(), "BF16 input was replaced");
    TextStates large(std::vector<float>{std::numeric_limits<float>::max()}, 1, 1);
    check::require(!check::error_of([&] { engine::request::adapt_modern_text(large); }).empty() &&
                   large.dtype() == Dtype::f32, "rounded infinity must fail without mutation");
    check::require(!check::error_of([] { TextStates bad(std::vector<float>{NAN}, 1, 1); }).empty(), "nonfinite text");
    check::ScratchDir scratch("split");
    const auto file = scratch.dir / "av.safetensors";
    using Fields = std::vector<std::pair<std::string, TensorView>>;
    using Metadata = std::vector<std::pair<std::string, std::string>>;
    std::vector<float> video(24 * 7 * 12 * 20, 0.125f), audio(32 * 2 * 37, -2.f);
    Fields fields{{"video", {Dtype::f32, {24, 7, 12, 20}, std::as_bytes(std::span(video)).data(), video.size() * 4}}};
    Metadata meta{{"format", "tela_av_latent_v1"}, {"family", "h3"}, {"fps", "24"}, {"frame_count", "22"}};
    auto read = [&] { return engine::split::read_av(file); };
    auto reject = [&] {
      check::require(!check::error_of(read).empty(), "corrupt AV accepted");
    };
    auto bad = [&](const Fields& tensors, const Metadata& metadata) {
      write_safetensors(file, tensors, metadata);
      reject();
    };
    write_safetensors(file, fields, meta);
    const auto silent = read();
    check::require(silent.shape.frames == 22 && !silent.shape.audio_t && silent.audio.empty(), "video only");
    fields.emplace_back("audio", TensorView{Dtype::f32, {32, 2, 37}, std::as_bytes(std::span(audio)).data(), audio.size() * 4});
    write_safetensors(file, fields, meta);
    const auto av = read();
    check::require(av.video == video && av.audio == audio && av.shape.samples == 29600 && av.shape.rate == 32000,
                   "canonical latents or PCM geometry changed");
    std::filesystem::resize_file(file, std::filesystem::file_size(file) - 1);
    reject();
    write_safetensors(file, fields, meta);
    std::ofstream(file, std::ios::binary | std::ios::app).put('x');
    reject();
    bad(fields, {});
    bad(fields, {{"format", "tela_av_latent_v1"}, {"fps", "30"}});
    bad(fields, {{"format", "tela_av_latent_v1"}, {"frame_count", "25"}});
    bad(fields, {{"format", "tela_av_latent_v1"}, {"family", "unknown"}});
    bad(fields, {{"format", "tela_av_latent_v1"}, {"audio_scale", "4"}});
    auto broken = fields;
    broken[1].second.shape = {32, 74};
    bad(broken, meta);
    broken[1].second.shape = {32, 1, 74};
    bad(broken, meta);
    broken = fields;
    broken[0].second.shape = {12, 7, 12, 40};
    bad(broken, meta);
    broken = fields;
    broken[0].second.dtype = Dtype::i32;
    bad(broken, meta);
    broken = fields;
    broken.emplace_back("noise_video", fields.front().second);
    bad(broken, meta);
    audio.back() = std::numeric_limits<float>::quiet_NaN();
    bad(fields, meta);
    audio.back() = 0;
    video.front() = std::numeric_limits<float>::infinity();
    bad(fields, meta);
  });
}
