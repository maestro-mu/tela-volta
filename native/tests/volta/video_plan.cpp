#include "check.h"
#include "core/math.h"
#include "kernels/conv/conv.h"
#include "models/h3/video_vae_plan.h"
#include "models/h3/video_vae_fp16.h"
#include "models/h3/audio_vae.h"
#include "core/os.h"
#include "core/safetensors.h"

#include <limits>
#include <array>

namespace {

void check_encoder_workspace() {
  using namespace tela::conv;
  constexpr Shape tile{2, 1, 192, 256, 128};
  constexpr Pad same{0, 1, 1, 1, 1};
  constexpr std::size_t padded_rows = 2 * 194 * 258;
  check::require(prepared_bytes(Format::fp16, tile, same, 128) == padded_rows * 128 * sizeof(__half),
                 "encoder workspace covers both reflected tiles");
  constexpr auto rgb_bytes = tela::round_up(padded_rows * 8 * sizeof(__half), 256);
  check::require(prepared_bytes(Format::fp16, {2, 1, 192, 256, 3}, same, 8) == rgb_bytes,
                 "encoder RGB workspace includes channel padding and allocation alignment");
  check::require(stats_bytes(tile, 32) == 2 * 32 * (1 + 96) * 2 * sizeof(float),
                 "frame and group statistics include all partials");
  check::require(stats_bytes({1, 1, 1, 513, 128}, 32) == 3 * 32 * 2 * sizeof(float),
                 "the last partial owns a slot even for one trailing pixel");
  check::require(!check::error_of([] { stats_bytes({1, 1, 4, 4, 96}, 32); }).empty(),
                 "unsupported vector count rejected during planning");
}

}

int main() {
  using namespace tela::vae;
  return check::run("volta_video_plan",[] {
    check_encoder_workspace();
    const auto path=std::filesystem::temp_directory_path()/("tela-codec-schema-"+std::to_string(tela::os::process_id())+".safetensors");
    struct Cleanup { std::filesystem::path path; ~Cleanup() { std::error_code ec;std::filesystem::remove(path,ec); } } cleanup{path};
    const std::vector<std::int8_t> codes(k_latent_channels,1);
    const std::pair<std::string,tela::TensorView> tensor{"latents_mean",{tela::Dtype::i8,{k_latent_channels},reinterpret_cast<const std::byte*>(codes.data()),codes.size()}};
    tela::write_safetensors(path,{&tensor,1});
    check::require(!check::error_of([&]{Fp16Decoder::validate_checkpoint(path);}).empty(),"nonfloating video schema rejected without GPU load");
    check::require(!check::error_of([&]{tela::audio_vae::validate_decoder_checkpoint(path);}).empty(),"wrong audio schema rejected without GPU load");
    for (const auto& [latent,frames]:std::array<std::pair<int,int>,5>{{{1,1},{7,22},{22,73},{37,124},{42,141}}})
      check::require(decode_frame_count(latent)==frames,"stock temporal padding/frame count");
    const auto modern=make_decode_plan(42,72,40);
    const auto stock=make_decode_plan(42,72,40,false,4,4,true,64);
    check::require(modern.total_tiles==15 && stock.total_tiles==18,"modern and stock overlap policies remain distinct");
    check::require(stock.ty.start.front()==0 && stock.tx.start.front()==0 &&
        stock.ty.start.back()+stock.ty.length.back()==1152 && stock.tx.start.back()+stock.tx.length.back()==640,
        "stock tile grid covers first/last pixel");
    check::require(make_decode_plan(1,512,512).kept_max==1,"modern large still plan preserved");
    const auto tiny=make_decode_plan(1,1,1,false,4,4,true,64);
    check::require(tiny.total_tiles==1 && tiny.kept_max==1,"small still shape");
    for (const int value:{0,-1,std::numeric_limits<int>::max()}) {
      check::require(!check::error_of([&]{check_fp16_decode_shape(value,1,1);}).empty(),"invalid temporal bound refused");
      check::require(!check::error_of([&]{check_fp16_decode_shape(1,value,1);}).empty(),"invalid height bound refused");
      check::require(!check::error_of([&]{check_fp16_decode_shape(1,1,value);}).empty(),"invalid width bound refused");
    }
  });
}
