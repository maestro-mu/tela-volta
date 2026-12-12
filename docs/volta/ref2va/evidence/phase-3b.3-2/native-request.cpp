#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "core/sha256.h"
#include "models/h3/cache.h"
#include "models/h3/prompt_format.h"
#include "models/h3/request.h"
#include "models/h3/trajectory.h"
#include "models/qwen3vl/f32.h"

#include <fstream>
#include <iostream>
#include <iterator>

using namespace tela;
namespace fs=std::filesystem;

int main(int argc,char** argv) {
  try {
    gpu::DeviceGuard guard(0);
    auto stream=gpu::Stream::create(true,true);
    if (argc==5 && std::string_view(argv[1])=="run") {
      const auto request=engine::request::read(argv[3]);
      const auto result=model::dense::denoise(argv[2],request,0,stream,{},argv[4]);
      std::cout<<"canonical_request forwards="<<result.forwards<<" wall_ms="<<result.wall_ms<<'\n';
      return 0;
    }
    if (argc!=7 || std::string_view(argv[1])!="encode") return 2;
    const fs::path models=argv[3], output=argv[6];
    std::ifstream input(argv[4]);
    const std::string prompt{std::istreambuf_iterator<char>(input),{}};
    if (prompt.empty()) throw std::runtime_error("empty fixed prompt");
    const auto tokenizer_path=engine::find_tokenizer({.models=models,.has_explicit_models=true});
    text_encoder::Tokenizer tokenizer(tokenizer_path,model::prompt_format::added_tokens());
    text_encoder::Fp32Encoder encoder(models/"text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",0);
    const auto tokens=model::prompt_format::format_clip(tokenizer,{.prompt=prompt},encoder.config(),0,0);
    engine::Encoded encoded;
    encoded.prompt.states=encoder.encode(tokens,stream);
    encoded.prompt.tags=tokens.tags; encoded.prompt.keep.assign(tokens.ids.size(),1);
    encoder.release_gpu();
    engine::PackSettings settings;
    settings.knots=read_as<float>(Safetensors(argv[5]),"sigmas");
    settings.audio_mode=engine::AudioMode::generate;
    tela_inputs in{}; in.prompt=prompt.c_str(); in.width=640; in.height=1152; in.frames=141; in.seed=702026; in.cfg_scale=1;
    const auto request=engine::pack(std::move(encoded),in,settings);
    fs::create_directories(output);
    engine::request::write(request,output/"request.safetensors");
    std::vector<float> times,noise;
    std::vector<std::int32_t> mods;
    const int count=int(request.sigmas.size())-1;
    for (int step=0;step<count;++step) {
      const auto mod=model::assign_modulation(request,request.sigmas[step]);
      times.push_back(mod.timesteps.front()); times.push_back(mod.timesteps.back());
      mods.insert(mods.end(),mod.row_mod.begin(),mod.row_mod.end());
      if (step+1<count) {
        noise.insert(noise.end(),request.step_noise_video[step].begin(),request.step_noise_video[step].end());
        noise.insert(noise.end(),request.step_noise_audio[step].begin(),request.step_noise_audio[step].end());
      }
    }
    const auto view=[]<class T>(Dtype dtype,std::vector<std::int64_t> shape,std::span<const T> values) {
      const auto bytes=std::as_bytes(values);
      return TensorView{dtype,std::move(shape),bytes.data(),bytes.size()};
    };
    const std::int64_t rows=request.layout.rows, floats=request.video.size()+request.audio.size();
    write_safetensors(output/"inputs.safetensors",std::vector<std::pair<std::string,TensorView>>{
        {"text_states",view(Dtype::f32,{request.text.rows(),model::text_dim},request.text.fp32())},
        {"initial_video",view(Dtype::f32,{1,model::latent_channels,request.video_t,request.video_h,request.video_w},std::span<const float>(request.video))},
        {"initial_audio",view(Dtype::f32,{1,model::audio_in,model::audio_streams,request.audio_t},std::span<const float>(request.audio))},
        {"sigmas",view(Dtype::f32,{count+1},std::span<const float>(request.sigmas))},
        {"times",view(Dtype::f32,{count,2},std::span<const float>(times))},
        {"row_mod",view(Dtype::i32,{count,rows},std::span<const std::int32_t>(mods))},
        {"positions",view(Dtype::f64,{rows,3},std::span<const double>(request.layout.positions))},
        {"step_noise",view(Dtype::f32,{count-1,floats},std::span<const float>(noise))}});
    std::cout<<"fresh_fp32_text_sha256="<<Sha256::hex_of(request.text.bytes().data(),request.text.bytes().size())<<'\n';
    return 0;
  } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
