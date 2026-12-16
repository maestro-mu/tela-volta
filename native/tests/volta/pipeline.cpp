#include "check.h"
#include "core/check.h"
#include "engine/media.h"
#include "tela/engine.h"
#include "models/h3/request.h"
#include "models/h3/prompt_format.h"
#include "models/h3/stages.h"
#include "models/h3/options.h"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <sstream>

namespace {
struct Progress {
  tela_engine* engine=nullptr;
  bool cancel=false, valid=true;
  int blocks=0, done=0, previews=0;
  std::vector<tela_stage> stages;
};
void progress(void* ctx,const tela_progress_event* event) {
  auto& p=*static_cast<Progress*>(ctx);
  p.valid &= event->cuda_stream && event->gpu_name && event->quant && std::string_view(event->quant)=="W8A16" &&
      event->frames==141 && event->width==640 && event->height==1152 && event->video_t==42 &&
      event->video_h==72 && event->video_w==40 && event->is_spark==0;
  if (event->stage==TELA_STAGE_BLOCK) {
    p.valid &= event->block==(p.blocks%50)+1 && event->step==p.blocks/50;
    ++p.blocks;
    if (p.cancel && event->step==0 && event->block==3) tela_cancel(p.engine);
  } else if (event->stage==TELA_STAGE_STEP_X0) {
    p.valid &= event->denoised && event->is_device==1 && event->stage_ms>0;
    ++p.previews;
  } else {
    p.stages.push_back(event->stage);
    if (event->stage==TELA_STAGE_DONE) ++p.done;
  }
}
struct RequestProgress {
  tela_engine* engine;
  bool cancel=false, valid=true;
  int previews=0,done=0,blocks=0,codec_stages=0;
};
void request_progress(void* ctx,const tela_progress_event* event) {
  auto& p=*static_cast<RequestProgress*>(ctx);
  p.valid &= event->steps==2 && event->video_t==1 && event->video_h==2 && event->video_w==2 && event->cuda_stream;
  if (event->stage==TELA_STAGE_STEP_X0) {
    p.valid &= event->stage_ms>0;
    ++p.previews;
    if (p.cancel && event->step==1) tela_cancel(p.engine);
  }
  if (event->stage==TELA_STAGE_BLOCK) ++p.blocks;
  if (event->stage==TELA_STAGE_DONE) ++p.done;
  if (event->stage==TELA_STAGE_ENCODE_START || event->stage==TELA_STAGE_ENCODE_DONE ||
      event->stage==TELA_STAGE_DECODE_START || event->stage==TELA_STAGE_DECODE_DONE) ++p.codec_stages;
}
void no_audio_latent(tela_engine* engine) {
  float sentinel=0;
  const float* data=&sentinel;
  std::size_t count=1;
  int shape[4]={1,1,1,1},ndim=1;
  check::require(tela_get_audio_latent(engine,&data,&count,shape,&ndim)==0 && !data && !count && !ndim &&
      std::all_of(std::begin(shape),std::end(shape),[](int n) { return n==0; }),
      "SM70 does not publish an unsupported audio latent");
  check::require(tela_get_audio_latent(engine,&data,nullptr,nullptr,nullptr)==0 && !data,
      "audio latent optional output pointers may be null");
}
// Derived small safety fixture from the approved tensors; no rendered-quality/timing claim.
void diagnostic(tela_engine* engine,const tela::Safetensors& source,const std::filesystem::path& directory,bool fp32=false) {
  using namespace tela;
  model::Request r;
  r.video_t=1;r.video_h=2;r.video_w=2;r.audio_t=5;
  const auto crop_video=[&](const std::vector<float>& values) {
    const auto& shape=source.at("initial_video").shape;
    std::vector<float> out;
    for (int c=0;c<24;++c) for (int y=0;y<2;++y) for (int x=0;x<2;++x)
      out.push_back(values[std::size_t(c)*shape[2]*shape[3]*shape[4]+y*shape[4]+x]);
    return out;
  };
  const int old_audio=int(source.at("initial_audio").shape[3]);
  const auto crop_audio=[&](const std::vector<float>& values) {
    std::vector<float> out;
    for (int c=0;c<64;++c) for (int t=0;t<5;++t) out.push_back(values[c*old_audio+t]);
    return out;
  };
  r.video=crop_video(read_as<float>(source,"initial_video"));
  r.audio=crop_audio(read_as<float>(source,"initial_audio"));
  r.noise_video=r.video;r.noise_audio=r.audio;
  r.clean_video.assign(r.video.size(),0);r.clean_audio.assign(r.audio.size(),0);
  const int text_rows=int(source.at("text_states").shape[0]);
  r.text=fp32 ? TextStates(read_as<float>(source,"text_states"),text_rows,model::text_dim) :
                TextStates(read_as<__nv_bfloat16>(source,"text_states"),text_rows,model::text_dim);
  const int text=int(r.text.size()/model::text_dim);
  const auto positions=check::read<double>(source,"positions");
  std::vector<double> selected;
  for (int row=0;row<text+11;++row) {
    const int original=row<text+5 ? row : row<text+10 ? row+old_audio-5 : text+2*old_audio;
    selected.insert(selected.end(),positions.begin()+original*3,positions.begin()+(original+1)*3);
  }
  const std::array<layout::Segment,3> segments{{{0,text,layout::Kind::text},{text,text+10,layout::Kind::audio},
      {text+10,text+11,layout::Kind::video,1,1,1}}};
  r.layout=layout::regroup(segments,selected,std::vector<std::uint8_t>(text,1));
  const auto sigmas=read_as<float>(source,"sigmas");
  r.sigmas={sigmas[0],sigmas[1],0};r.shift_video=12;r.shift_audio=3;r.audio_scale=4;r.cfg_scale=1;
  const auto noise=read_as<float>(source,"step_noise");
  const auto& vs=source.at("initial_video").shape;
  const auto nv=std::size_t(24)*vs[2]*vs[3]*vs[4];
  r.step_noise_video.push_back(crop_video(noise));
  r.step_noise_audio.push_back(crop_audio(std::vector<float>(noise.begin()+nv,noise.begin()+nv+64*old_audio)));
  std::filesystem::create_directories(directory);
  const auto path=directory/"diagnostic-request.safetensors";
  const auto name=path.string();
  tela_inputs input{};input.request=name.c_str();input.frames=141;input.cfg_scale=1;
  RequestProgress monitor{engine};tela_set_progress(engine,request_progress,&monitor);
  tela_outputs out{};
  r.control_latent=r.video;
  tela::engine::request::write(r,path);
  check::require(tela_render(engine,&input,&out)!=0 && !out.latent && !out.frames &&
      monitor.blocks==0 && monitor.previews==0 && monitor.done==0 &&
      std::string_view(tela_error(engine)).find("unsupported packed request features")!=std::string_view::npos,
      "packed ControlNet is refused before sampling or publication");
  r.control_latent.clear();
  tela::engine::request::write(r,path);
  {
    const Safetensors original(path);
    const auto invalid = directory / "unsupported.safetensors";
    const auto file = invalid.string();
    auto bad = input;
    bad.request = file.c_str();
    std::vector<std::pair<std::string, TensorView>> tensors;
    for (const auto& key : original.names()) tensors.emplace_back(key, original.at(key));
    for (const char* extra : {"unknown_feature", "control_schedule", "keyframe_until", "segments_uncond_no_kf"}) {
      tensors.emplace_back(extra, original.at("shift_video"));
      write_safetensors(invalid, tensors);
      tensors.pop_back();
      check::require(tela_render(engine, &bad, &out) != 0 && !out.latent && !out.frames && !monitor.blocks &&
                     !monitor.previews && !monitor.done && std::string_view(tela_error(engine)).find(extra) != std::string_view::npos,
                     std::string("unconsumed request field must be refused before sampling: ") + extra);
    }
  }
  monitor=RequestProgress{engine,true};
  check::require(tela_render(engine,&input,&out)!=0 && !out.latent && !out.frames && monitor.previews==2 && monitor.done==0,
                 "final diagnostic X0 cancellation prevents latent publication");
  no_audio_latent(engine);
  monitor=RequestProgress{engine};
  check::require(tela_render(engine,&input,&out)==0 && monitor.valid && monitor.previews==2 && monitor.blocks==100 &&
      monitor.done==1 && monitor.codec_stages==0 && !out.frames && !out.audio && out.latent_floats==96,
      "captured request retry is latent-only with actual steps/geometry and no codec events");
  const std::vector<float> saved(out.latent,out.latent+out.latent_floats);
  const char* unsupported="controlnet=missing.safetensors";
  check::require(tela_set(engine,&unsupported,1)!=0 &&
      std::string_view(tela_error(engine)).find("does not support --controlnet / --control")!=std::string_view::npos &&
      std::equal(saved.begin(),saved.end(),out.latent),
      "failed control configuration preserves engine-owned output until render or close");
}
std::string prompt_file(const std::filesystem::path& path) {
  std::ifstream file(path,std::ios::binary);
  check::require(bool(file),"prompt file opens");
  return {std::istreambuf_iterator<char>(file),{}};
}
}

int main(int argc,char** argv) {
  using namespace tela;
  const bool packed = argc == 7 && std::string_view(argv[6]) == "--w4-request-only";
  if (argc!=6 && !(argc==7 && (packed || std::string_view(argv[6])=="--request-only"))) return 2;
  return check::run("volta_pipeline",[&] {
    const Safetensors fixture(argv[5]);
    const auto sigmas=read_as<float>(fixture,"sigmas");
    std::ostringstream knots;
    knots<<std::setprecision(9);
    for (std::size_t i=0;i<sigmas.size();++i) knots<<(i ? "," : "")<<sigmas[i];
    const std::vector<std::string> options{
        std::string("checkpoint=")+argv[1],std::string("models=")+argv[2],
        "spark=off","reuse=off","audio=generate",packed ? "quant=dit=w4a16" : "quant=dit=int8","quant=text=int8",
        "quant=vae-video-dec=fp16","cfg=1","shift=12/3","knots="+knots.str(),"cuda-graph=off"};
    std::vector<const char*> pointers;
    for (const auto& option:options) pointers.push_back(option.c_str());
    const auto start=std::chrono::steady_clock::now();
    std::unique_ptr<tela_engine,decltype(&tela_close)> engine(tela_open(pointers.data(),int(pointers.size())),tela_close);
    check::require(bool(engine),std::string("open: ")+tela_error(nullptr));
    check::require(tela_abi_version()==5 && tela_inputs_bytes()==sizeof(tela_inputs),"ABI v5 layout preserved");
    Progress monitor{engine.get()};
    no_audio_latent(engine.get());
    check::require(tela_get_audio_latent(nullptr,nullptr,nullptr,nullptr,nullptr)!=0 &&
        std::string_view(tela_error(nullptr)).find("must not be NULL")!=std::string_view::npos &&
        tela_get_audio_latent(engine.get(),nullptr,nullptr,nullptr,nullptr)!=0,
        "audio latent getter rejects invalid required pointers");
    tela_set_progress(engine.get(),progress,&monitor);
    const auto prompt=prompt_file(argv[3]);
    tela_inputs input{};
    input.prompt=prompt.c_str(); input.width=640; input.height=1152; input.frames=141; input.seed=702026; input.cfg_scale=1;
    tela_outputs out{};
    auto bad=input;
    bad.width=31;
    check::require(tela_render(engine.get(),&bad,&out)!=0 && !out.frames && monitor.stages.empty(),
                   "bad geometry fails before encode or partial publication");
    for (const int side : {8192,16384}) {
      bad=input; bad.frames=5; bad.width=side; bad.height=side;
      check::require(tela_render(engine.get(),&bad,&out)!=0 && !out.frames && monitor.stages.empty() &&
          std::string_view(tela_error(engine.get())).find("bounded indexing")!=std::string_view::npos,
          "decoder indexing bounds fail before text encoding and DiT allocation");
    }
    for (const char* option:{"controlnet=missing.safetensors","control=missing.png",
                            "latent-upscaler=missing.safetensors","latent-upscaler=missing.safetensors:2+1",
                            "latent-upscaler=missing.safetensors:denoise=0.5","stop-after-step=1","resume-step=1","decode=off",
                            "qkv-chunk=64","swiglu-quant=off","quant=dit=bf16","quant=text=bf16","quant=vae-video-dec=int4",
                            "quant=vae-video-dec=int8:bf16","window-frames=22","sampler=euler","cfg=2","preload-codecs=on","residency=park"})
      check::require(tela_set(engine.get(),&option,1)!=0,std::string("unsupported setting refused: ")+option);
    for (const char* option : {"spark=on","spark-reblock-reuse=off"})
      check::require(tela_set(engine.get(), &option, 1) == 0, "SM70 Spark options");
    for (const char* option : {"cuda-graph=on","cuda-graph=auto","spark-tau=2"})
      check::require(tela_set(engine.get(), &option, 1) != 0, "incompatible Spark settings");
    const char* dense = "spark=off";
    check::require(tela_set(engine.get(), &dense, 1) == 0, "restore Dense");
    const char* controls[]={"controlnet=missing.safetensors","control=missing.png"};
    check::require(tela_set(engine.get(),controls,2)!=0 &&
        std::string_view(tela_error(engine.get())).find("does not support --controlnet / --control")!=std::string_view::npos,
        "common ControlNet capability gate refuses combined options");
    for (const char* option:{"controlnet=off","control=none","latent-upscaler=off","stop-after-step=off","resume-step=0","decode=on"})
      check::require(tela_set(engine.get(),&option,1)==0,std::string("supported default retained: ")+option);
    for (const char* cap:{"vram-budget=1gb","vram-budget=24gb"}) {
      check::require(tela_set(engine.get(),&cap,1)==0,"bounded cap configuration");
      check::require(tela_render(engine.get(),&input,&out)!=0 && !out.frames &&
          std::string_view(tela_error(engine.get())).find("full resident TE exceeds VRAM plan")!=std::string_view::npos,
          "TE cap refused before large allocation");
    }
    const char* automatic="vram-budget=auto";
    check::require(tela_set(engine.get(),&automatic,1)==0,"failed cap can return to automatic plan");
    for (const char* part:{"video-vae","audio-vae"}) {
      const auto value=std::string(part)+"="+argv[1];const char* option=value.c_str();
      check::require(tela_set(engine.get(),&option,1)!=0,"wrong codec schema refused at configure before TE/DiT");
    }
    if (argc==7) {
      const auto tokenizer=engine::find_tokenizer({.models=argv[2],.has_explicit_models=true});
      const auto alternate=std::filesystem::absolute(std::filesystem::path(argv[4])/"tokenizer-root");
      const auto destination=alternate/"text_encoders/local-tokenizer";
      std::filesystem::create_directories(destination);
      std::filesystem::copy(tokenizer,destination,std::filesystem::copy_options::recursive|std::filesystem::copy_options::overwrite_existing);
      const auto models=std::filesystem::path(argv[2]);
      const std::array<std::string,5> changed{{"models="+alternate.string(),
          "text-encoder="+(models/"text_encoders"/model::k_text_int8_file).string(),
          "video-vae="+(models/"vae"/model::k_vae_fp16_file).string(),
          "audio-vae="+(models/"vae"/model::Options{}.audio_vae).string(),"tokenizer=local-tokenizer"}};
      std::array<const char*,5> data;
      for (int i=0;i<5;++i) data[i]=changed[i].c_str();
      check::require(tela_set(engine.get(),data.data(),int(data.size()))==0,"bare tokenizer name resolves under explicit model root");
      diagnostic(engine.get(),fixture,std::filesystem::path(argv[4])/"bf16");
      diagnostic(engine.get(),fixture,std::filesystem::path(argv[4])/"fp32",true);
      no_audio_latent(engine.get());
      check::require(tela_free_vram(engine.get())==0,"request result can release VRAM");
      no_audio_latent(engine.get());return;
    }
    std::vector<std::uint8_t> expected_frames;
    std::vector<float> expected_audio,expected_latent;
    std::size_t warm_free=0,total=0;
    for (int repeat=0;repeat<2;++repeat) {
      monitor=Progress{engine.get()};
      const auto render_start=std::chrono::steady_clock::now();
      check::require(tela_render(engine.get(),&input,&out)==0,std::string("render: ")+tela_error(engine.get()));
      no_audio_latent(engine.get());
      const auto render_end=std::chrono::steady_clock::now();
      check::require(monitor.valid && monitor.blocks==400 && monitor.previews==8 && monitor.done==1,
                     "full block/preview/metadata progress contract");
      check::require(monitor.stages==std::vector<tela_stage>{TELA_STAGE_ENCODE_START,TELA_STAGE_ENCODE_DONE,
          TELA_STAGE_SAMPLE_START,TELA_STAGE_DECODE_START,TELA_STAGE_DECODE_DONE,TELA_STAGE_DONE},"stage order");
      check::require(out.frame_count==141 && out.width==640 && out.height==1152 && out.audio_rate==32000 &&
          out.audio_samples==188000 && out.steps==8 && out.frames && out.audio && out.latent && out.latent_floats==std::size_t(24)*42*72*40,"C output layout");
      check::require(out.is_cache_hit==repeat,"same-engine warm conditioning cache");
      const std::size_t pixels=std::size_t(out.frame_count)*out.width*out.height*3;
      double pcm_square=0,pcm_peak=0;
      for (int i=0;i<out.audio_samples*2;++i) { check::require(std::isfinite(out.audio[i]),"finite PCM"); pcm_square+=double(out.audio[i])*out.audio[i];pcm_peak=std::max(pcm_peak,double(std::abs(out.audio[i]))); }
      check::require(pcm_square>0 && pcm_peak<1,"nonzero unclipped PCM");
      const auto frame_size=pixels/141;
      bool moving=false;
      for (int i=0;i<141;++i) {
        const auto begin=out.frames+i*frame_size;
        const auto [low,high]=std::minmax_element(begin,begin+frame_size);
        check::require(*high>*low,"each frame nonblank");
        if (i) moving |= !std::equal(begin,begin+frame_size,begin-frame_size);
      }
      check::require(moving,"video not frozen");
      for (std::size_t i=0;i<out.latent_floats;++i) check::require(std::isfinite(out.latent[i]),"finite latent");
      for (int i=0;i<out.steps;++i) check::require(std::isfinite(out.step_ms[i]) && out.step_ms[i]>0,"actual step time");
      tela_output_spec spec{};
      check::require(tela_get_output_spec(engine.get(),&spec)==0 && spec.fps==24.f && spec.latent_c==24 &&
          spec.latent_t==42 && spec.latent_h==72 && spec.latent_w==40 && std::string_view(spec.family)=="h3","output spec");
      std::filesystem::create_directories(argv[4]);
      const auto mux_start=std::chrono::steady_clock::now();
      tela::engine::write_clip(out,std::filesystem::path(argv[4])/("native-c-api-"+std::to_string(repeat)+".mp4"));
      std::cout<<"repeat="<<repeat<<" wall_ms="<<std::chrono::duration<double,std::milli>(render_end-render_start).count()
               <<" mux_ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-mux_start).count()<<" encode_ms="<<out.encode_ms<<" pack_ms="<<out.pack_ms<<" sample_ms="<<out.sample_ms
               <<" decode_ms="<<out.decode_ms<<" peak_bytes="<<out.peak_bytes<<std::endl;
      if (!repeat) {
        expected_frames.assign(out.frames,out.frames+pixels);
        expected_audio.assign(out.audio,out.audio+std::size_t(out.audio_samples)*2);
        expected_latent.assign(out.latent,out.latent+out.latent_floats);
        const auto missing="tokenizer="+(std::filesystem::path(argv[4])/"missing-tokenizer").string();
        const char* bad_set=missing.c_str();
        check::require(tela_set(engine.get(),&bad_set,1)!=0,"failed staged configure");
        check::require(std::equal(expected_frames.begin(),expected_frames.end(),out.frames),"failed set preserves prior output ownership");
        monitor=Progress{engine.get(),true};
        check::require(tela_render(engine.get(),&input,&out)!=0 && !out.frames && !out.audio && monitor.done==0,
                       "queued-work cancellation has no published result");
        no_audio_latent(engine.get());
      } else {
        check::require(std::equal(expected_frames.begin(),expected_frames.end(),out.frames) &&
            std::equal(expected_audio.begin(),expected_audio.end(),out.audio) &&
            std::equal(expected_latent.begin(),expected_latent.end(),out.latent),"same-engine warm retry bit exact");
      }
      check::require(tela_free_vram(engine.get())==0,"free_vram succeeds after render/cancel");
      no_audio_latent(engine.get());
      std::size_t free=0;
      CUDA_CHECK(cudaMemGetInfo(&free,&total));
      if (!repeat) warm_free=free;
      else check::require(free==warm_free,"warm full pipeline has zero VRAM leak");
    }
    std::cout<<"total_wall_ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()<<std::endl;
  });
}
