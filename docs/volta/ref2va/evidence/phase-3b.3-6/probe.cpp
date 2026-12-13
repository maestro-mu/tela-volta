#include "check.h"
#include "core/cuda_raii.h"
#include "core/sha256.h"
#include "models/h3/prompt_format.h"
#include "models/h3/request.h"
#include "models/h3/stages.h"
#include "models/qwen3vl/f32.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>

using namespace tela;
using check::require;
namespace fs = std::filesystem;
namespace te = text_encoder;
using Clock = std::chrono::steady_clock;

namespace {

double ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::size_t used() {
  std::size_t free, total;
  CUDA_CHECK(cudaMemGetInfo(&free, &total));
  return total - free;
}

void pack(const fs::path& fixture, const te::Prompt& prompt, std::vector<float> latent, const fs::path& out) {
  engine::Encoded encoded;
  encoded.prompt.states = prompt.states;
  encoded.prompt.tags = prompt.tags;
  encoded.prompt.keep = prompt.keep;
  encoded.sheet = {std::move(latent), 12, 20, {}};
  engine::PackSettings settings;
  settings.knots = check::read<float>(Safetensors(fixture / "short-request.safetensors"), "sigmas");
  settings.audio_mode = engine::AudioMode::generate;
  tela_inputs inputs{};
  inputs.sheet_width = inputs.width = 320;
  inputs.sheet_height = inputs.height = 192;
  inputs.frames = 22;
  inputs.seed = 703033;
  inputs.cfg_scale = 1.f;
  auto request = engine::pack(std::move(encoded), inputs, settings);
  const auto& l = request.layout;
  require(l.rows==734 && l.segments.size()==4 && l.ref_video_begin==674 && l.ref_video_end==734 &&
          l.engine_row[180]==674 && request.cond_video.size()==60*model::video_in, "layout");
  for (int i=0;i<8;++i)
    require(model::assign_modulation(request,request.sigmas.at(i)).timesteps.size()==(i==0?2u:3u),"modulation");
  engine::request::write(request,out);
  require(engine::request::read(out).text==prompt.states, "FP32 Request round trip");
}

struct Timer {
  std::array<cudaEvent_t,te::vision_pieces> begin{},end{};
  std::vector<gpu::Event> events;
  std::vector<std::string> names;
  int count=0;
  Timer() : events(256) {
    for (auto& e:events) e=gpu::Event::create(cudaEventDefault);
    for (auto& group:{&begin,&end}) for (auto& e:*group) e=events[count++].get();
  }
  void mark(std::string_view name,cudaStream_t s) {
    events.at(count++).record(s);
    names.emplace_back(name);
    if (name=="vision" || name=="switch" || name=="uploaded" || name=="initial" || name=="vision_done")
      std::cout<<name<<" device_used_bytes="<<used()<<" pinned_bytes="<<Pinned::total_pinned_bytes()<<'\n';
  }
  void report() const {
    auto elapsed=[](cudaEvent_t a,cudaEvent_t b) {
      float value;
      CUDA_CHECK(cudaEventElapsedTime(&value,a,b));
      return value;
    };
    float upload=0;
    for (int i=0;i<te::vision_pieces;++i) upload+=elapsed(begin[i],end[i]);
    std::cout<<"vision_h2d_ms="<<upload<<'\n';
    std::map<std::string,float> times;
    const auto first=count-names.size();
    for (std::size_t i=1;i<names.size();++i)
      times[names[i]]+=elapsed(events[first+i-1].get(),events[first+i].get());
    for (const auto& [k,v]:times) std::cout<<"until_"<<k<<"_ms="<<v<<'\n';
  }
};

void save(const fs::path& path,const void* data,std::size_t bytes) {
  std::ofstream file(path,std::ios::binary);
  file.write(static_cast<const char*>(data),std::streamsize(bytes));
  require(bool(file),"dump write failed");
}

}

int main(int argc,char** argv) {
  if (argc!=8) return 2;
  return check::run("multimodal",[&] {
    const fs::path fixture=argv[3], out=argv[6];
    const std::string_view mode=argv[7];
    const bool bench=mode=="bench", trace=mode=="trace", lifecycle=mode=="lifecycle";
    require(bench || trace || lifecycle || mode=="effects","mode");
    const os::MappedFile raw(argv[4]), text(fixture/"prompt.txt");
    require(raw.size()==192*320*3,"rgb");
    const te::Picture sheet{reinterpret_cast<const std::uint8_t*>(raw.data()),192,320};
    const te::Clip clip{.prompt=std::string(reinterpret_cast<const char*>(text.data()),text.size())};
    auto stream=gpu::Stream::create(true,true);
    const auto before=used(), pinned=Pinned::total_pinned_bytes();
    const auto start=Clock::now();
    te::Fp32Encoder encoder(argv[1],0);
    const double load=ms(start);
    const te::Tokenizer tokenizer(argv[2],model::prompt_format::added_tokens());
    const auto& cfg=encoder.config();
    const auto head=model::prompt_format::format_sheets(tokenizer,sheet,cfg);
    const auto tail=model::prompt_format::format_clip(tokenizer,clip,cfg,int(head.ids.size()),head.next);
    std::cout<<"model_ms="<<load<<" tokenizer_ms="<<ms(start)-load<<" before_bytes="<<before<<'\n';
    std::atomic<bool> cancel=false;
    if (lifecycle) {
      CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
      const auto capture=check::error_of([&]{encoder.encode(head,sheet,tail,stream);});
      std::cout<<"capture="<<capture<<std::endl;
      cudaGraph_t graph=nullptr;
      CUDA_CHECK(cudaStreamEndCapture(stream,&graph));
      if (graph) CUDA_CHECK(cudaGraphDestroy(graph));
      require(capture.find("eager stream")!=std::string::npos,"graph capture");
      auto bad=head;
      ++bad.vision[0];
      require(!check::error_of([&]{encoder.encode(bad,sheet,tail,stream);}).empty(),"duplicate row");
      auto sparse=sheet;
      sparse.vision_keep.assign(60,1);
      require(!check::error_of([&]{encoder.encode(head,sparse,tail,stream);}).empty(),"sparse input");
      te::Fp32Encoder small(argv[1],0,1<<20);
      require(!check::error_of([&]{small.encode(head,sheet,tail,stream);}).empty(),"budget");
      for (std::string_view stop:{"block","switch","upload","lm"}) {
        const te::Fp32Trace interrupt{[&](std::string_view name,int,auto,auto){if (name==stop) cancel=true;}};
        const auto msg=check::error_of([&]{encoder.encode(head,sheet,tail,stream,&cancel,interrupt);});
        require(cancel && msg=="text encode cancelled","cancel at "+std::string(stop)+": "+msg);
        cancel=false;
        require(Pinned::total_pinned_bytes()==pinned,"pins on cancel");
        std::cout<<"cancel="<<stop<<" after_bytes="<<used()<<'\n';
      }
    }
    Timer timer;
    int qkv=0;
    te::Fp32Trace taps{[&](std::string_view name,int i,nn::Tensor<float> x,cudaStream_t s) {
      if (bench) timer.mark(name,s);
      if (!trace || x.empty()) return;
      std::string key(name);
      if (name=="qkv" && qkv++!=0) return;
      if (name=="attended" && qkv!=1) return;
      if (name=="lm" && i>3 && i!=24 && i!=49) return;
      if (name=="merger") key=i==3?"merged":"ds";
      if (i>=0 && key!="merged") key+=std::to_string(i);
      std::vector<float> host(x.numel());
      CUDA_CHECK(cudaMemcpyAsync(host.data(),x.data,x.bytes(),cudaMemcpyDeviceToHost,s));
      gpu::sync_download(s);
      save(out/(key+".f32"),host.data(),x.bytes());
    },{timer.begin,timer.end}};
    const auto run=Clock::now();
    const auto result=encoder.encode(head,sheet,tail,stream,&cancel,bench||trace?taps:te::Fp32Trace{});
    const auto duration=ms(run);
    require(Pinned::total_pinned_bytes()==pinned,"pins after run");
    const auto bytes=result.states.bytes();
    std::cout<<"encode_ms="<<duration<<" after_bytes="<<used()<<" pinned="<<pinned
             <<" text="<<Sha256::hex_of(bytes.data(),bytes.size())<<'\n';
    if (bench) timer.report();
    require(result.states.dtype()==Dtype::f32 && result.states.rows()==180 && result.vision_rows==head.vision &&
            result.keep.size()==180 && result.tags.size()==180,"prompt");
    if (trace) {
      save(out/"final.f32",bytes.data(),bytes.size());
      const Safetensors saved(fixture/"conditioning.safetensors");
      const auto tags=check::read<std::int64_t>(saved,"tags");
      require(std::ranges::equal(result.tags,tags),"tag mismatch");
      pack(fixture,result,check::read<float>(saved,"reference_latent"),out/"B.safetensors");
      const os::MappedFile latent(argv[5]);
      std::vector<float> native(5760);
      require(latent.size()==native.size()*sizeof(float),"latent");
      std::memcpy(native.data(),latent.data(),latent.size());
      pack(fixture,result,std::move(native),out/"D.safetensors");
    }
    if (lifecycle) require(encoder.encode(head,sheet,tail,stream).states==result.states,"retry changed prompt");
    if (mode!="effects") return;
    const auto no_image=encoder.encode(model::prompt_format::format_clip(tokenizer,clip,cfg,0,0),stream);
    save(out/"plain.f32",no_image.bytes().data(),no_image.bytes().size());
    std::vector<std::uint8_t> mirror(raw.size());
    for (int y=0;y<192;++y) for (int x=0;x<320;++x)
      std::memcpy(mirror.data()+3*(320*y+x),sheet.rgb+3*(320*y+319-x),3);
    std::vector<std::uint8_t> tiles(raw.size());
    for (int y=0;y<192;++y) for (int x=0;x<320;++x) {
      const auto i=3*(320*y+x);
      tiles[i]=std::uint8_t(x*255/319);
      tiles[i+1]=std::uint8_t(y*255/191);
      tiles[i+2]=((x/32+y/32)%2)?255:0;
    }
    for (std::string_view effect:{"mirror","tiles","no_merged","no_stack"}) {
      auto alternate=sheet;
      if (effect=="mirror") alternate.rgb=mirror.data();
      if (effect=="tiles") alternate.rgb=tiles.data();
      const te::Fp32Trace ablate{[&](std::string_view name,int i,nn::Tensor<float> x,cudaStream_t s){
        if (name=="merger" && ((effect=="no_merged" && i==3) || (effect=="no_stack" && i<3)))
          CUDA_CHECK(cudaMemsetAsync(x.data,0,x.bytes(),s));
      }};
      const auto changed=encoder.encode(head,alternate,tail,stream,nullptr,ablate);
      require(changed.states!=result.states,"no image effect");
      save(out/(std::string(effect)+".f32"),changed.states.bytes().data(),bytes.size());
    }
  });
}
