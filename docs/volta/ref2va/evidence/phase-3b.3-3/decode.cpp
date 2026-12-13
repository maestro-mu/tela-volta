#include "core/sha256.h"
#include "engine/media.h"
#include "models/h3/audio_vae.h"
#include "models/h3/video_vae_fp16.h"
#include "models/h3/video_vae_plan.h"
#include "core/safetensors.h"

#include <iostream>
#include <cmath>

using namespace tela;

int main(int argc,char** argv) {
  try {
    if (argc!=4) return 2;
    gpu::DeviceGuard device(0);
    gpu::Stream stream=gpu::Stream::create(true,true);
    const std::filesystem::path models=argv[1], result=argv[2];
    const Safetensors video_file(result/"video.safetensors"),audio_file(result/"audio.safetensors");
    const auto video=read_as<float>(video_file,"latent"), audio=read_as<float>(audio_file,"latent");
    const auto vs=video_file.at("latent").shape,as=audio_file.at("latent").shape;
    std::vector<std::uint8_t> frames;
    {
      vae::Fp16Decoder decoder(models/"vae/minimax_h3_video_vae_fp16.safetensors",0);
      frames=decoder.decode(video.data(),int(vs[2]),int(vs[3]),int(vs[4]),stream);
    }
    std::vector<float> pcm;
    {
      const auto decoder=audio_vae::DecoderHostModel::load(models/"vae/minimax_h3_audio_vae_fp32.safetensors",audio_vae::Math::fp32);
      Arena arena;
      arena.resize(audio_vae::decode_scratch_bytes(*decoder,int(as[3])));
      pcm=audio_vae::decode(*decoder,audio.data(),int(as[3]),arena.at(0),stream);
    }
    for (float value:pcm) if (!std::isfinite(value)) throw std::runtime_error("nonfinite PCM");
    tela_outputs out{};
    out.frames=frames.data();out.frame_count=vae::decode_frame_count(int(vs[2]));out.width=int(vs[4])*16;
    out.height=int(vs[3])*16;out.audio=pcm.data();out.audio_samples=int(pcm.size()/2);out.audio_rate=32000;
    engine::write_clip(out,argv[3]);
    std::cout<<"frames="<<out.frame_count<<" width="<<out.width<<" height="<<out.height
        <<" stereo_samples="<<out.audio_samples<<" rgb24_sha256="<<Sha256::hex_of(frames.data(),frames.size())
        <<" native_pcm_sha256="<<Sha256::hex_of(pcm.data(),pcm.size()*sizeof(float))<<'\n';
    return 0;
  } catch (const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
}
