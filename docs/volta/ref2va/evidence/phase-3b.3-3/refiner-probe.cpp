#include "core/safetensors.h"
#include "models/h3/trajectory.h"
#include <iostream>

using namespace tela;
int main(int argc,char** argv) {
  try {
    if (argc!=4) return 2;
    const auto text=read_as<float>(Safetensors(argv[2]),"text");
    const int rows=int(text.size()/model::text_dim)+3;
    std::vector<float> video(model::video_in),audio(2*model::audio_in),sigmas{1.f,0.f},times{0.f,0.f};
    std::vector<double> positions(std::size_t(rows)*3);
    std::vector<std::int32_t> mods(rows,1);
    mods[rows-3]=mods[rows-2]=2;mods[rows-1]=0;
    gpu::DeviceGuard guard(0);
    gpu::Stream stream=gpu::Stream::create(true,true);
    model::dense::TrajectoryOptions options;
    options.policy=std::string_view(argv[3])=="strict" ? kernels::numeric::Policy::strict : kernels::numeric::Policy::diagnostic;
    const model::dense::TrajectoryInput input{1,2,2,1,video,audio,text,sigmas,times,{},positions,mods};
    const auto result=model::dense::denoise(argv[1],input,0,stream,options);
#ifndef PROBE_OLD
    std::cout<<"refiner linear="<<result.refiner_status.linear<<" attention="<<result.refiner_status.attention
        <<" epilogue="<<result.refiner_status.epilogue<<" warnings="<<result.refiner_status.warnings<<'\n';
#endif
    for (const auto& step:result.steps)
      std::cout<<"step linear="<<step.status.linear<<" attention="<<step.status.attention
          <<" epilogue="<<step.status.epilogue<<" warnings="<<step.status.warnings<<'\n';
    return 0;
  } catch (const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
}
