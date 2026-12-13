#include "core/safetensors.h"
#include "models/h3/request.h"
#include "models/h3/stages.h"
#include "models/h3/trajectory.h"

#include <iostream>
#include <cstring>

using namespace tela;

int main(int argc,char** argv) {
  try {
    if (argc!=4) return 2;
    const Safetensors encoded(argv[1]), baseline(argv[2]);
    const auto& shape=encoded.at("reference_latent").shape;
    if (shape.size()!=5 || shape[0]!=1 || shape[1]!=model::latent_channels || shape[2]!=1) return 2;
    const auto& text_shape=encoded.at("text").shape;
    if (text_shape.size()!=2 || text_shape[1]!=model::text_dim) return 2;
    const auto& tag_view=expect_tensor(encoded,"tags",Dtype::i64,{text_shape[0]});
    std::vector<std::int64_t> tags(static_cast<std::size_t>(text_shape[0]));
    std::memcpy(tags.data(),tag_view.data,tag_view.bytes);
    for (bool short_clip:{true,false}) {
      engine::Encoded e;
      e.prompt.states=TextStates(read_as<float>(encoded,"text"),int(text_shape[0]),model::text_dim);
      e.prompt.tags.assign(tags.begin(),tags.end());
      e.prompt.keep.assign(tags.size(),1);
      e.sheet={read_as<float>(encoded,"reference_latent"),int(shape[3]),int(shape[4])};
      engine::PackSettings settings;
      settings.knots=read_as<float>(baseline,"sigmas");
      settings.audio_mode=engine::AudioMode::generate;
      tela_inputs in{};
      in.width=short_clip ? 320 : 640; in.height=short_clip ? 192 : 1152;
      in.frames=short_clip ? 22 : 141; in.seed=703033; in.cfg_scale=1;
      in.sheet_width=int(shape[4])*16; in.sheet_height=int(shape[3])*16;
      auto r=engine::pack(std::move(e),in,settings);
      model::dense::check_request(r);
      const auto path=std::filesystem::path(argv[3])/(short_clip ? "short-request.safetensors" : "full-request.safetensors");
      engine::request::write(r,path);
      std::cout<<path<<" rows="<<r.layout.rows<<" text="<<r.text.rows()<<" reference="<<r.cond_video.size()/model::video_in
          <<" video_t="<<r.video_t<<" video_h="<<r.video_h<<" video_w="<<r.video_w<<" audio_t="<<r.audio_t<<'\n';
      for (float sigma:r.sigmas) {
        const auto m=model::assign_modulation(r,sigma);
        std::cout<<"sigma="<<sigma<<" unique_times="<<m.timesteps.size()<<'\n';
      }
    }
    return 0;
  } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
