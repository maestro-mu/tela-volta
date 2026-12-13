#include "check.h"
#include "int8_oracle.h"
#include "models/h3/dit.h"
#include "models/h3/dit_io.h"
#include "models/h3/kernels/dit_embed.h"

#include <limits>

using namespace tela;

namespace {

void inputs(bool reference, bool wide, bool rotate) {
  model::Request r;
  r.video_t=1; r.video_h=2; r.video_w=4; r.audio_t=2; r.audio_scale=4.f;
  r.shift_video=model::shift_video; r.shift_audio=model::shift_audio; r.visual_aug=0.999f;
  std::vector<layout::Segment> segments{{0,2,layout::Kind::text}};
  int cursor=2;
  if (reference) { segments.push_back({cursor,cursor+3,layout::Kind::ref_img,1,1,3}); cursor+=3; }
  segments.push_back({cursor,cursor+4,layout::Kind::audio}); cursor+=4;
  segments.push_back({cursor,cursor+2,layout::Kind::video,1,1,2}); cursor+=2;
  r.layout=layout::regroup(segments,std::vector<double>(std::size_t(cursor)*3),std::vector<std::uint8_t>{1,0});
  if (rotate) for (auto& row:r.layout.engine_row) row=(row+cursor-2)%cursor;
  layout::validate(r.layout);
  r.video.resize(2*model::video_in); r.audio.resize(4*model::audio_in);
  r.cond_video.resize(reference ? 3*model::video_in : 0);
  std::vector<float> text(2*model::hidden), bias(model::hidden);
  std::vector<__nv_bfloat16> vw(std::size_t(model::hidden)*model::video_in);
  std::vector<__nv_bfloat16> aw(std::size_t(model::hidden)*model::audio_in);
  const float magnitude=wide ? 65504.f : 1.f;
  for (auto* values:{&r.video,&r.audio,&r.cond_video})
    for (std::size_t i=0;i<values->size();++i)
      (*values)[i]=float(int(i%19)-9)/16*(i%3==0 ? magnitude : i%3==1 ? 1e-20f : 1.f);
  for (std::size_t i=0;i<text.size();++i) text[i]=float(int(i%17)-8)/32;
  for (std::size_t i=0;i<vw.size();++i) vw[i]=__float2bfloat16_rn(float(int(i%13)-6)/128);
  for (std::size_t i=0;i<aw.size();++i) aw[i]=__float2bfloat16_rn(float(int(i%11)-5)/128);
  for (int c=0;c<model::hidden;++c) bias[c]=float(c%7)/128;
  oracle::Buffer<float> video(r.video), audio(r.audio), cond(reference ? r.cond_video : std::vector<float>{0});
  oracle::Buffer<float> dt(text), db(bias), x(r.video.size()+r.audio.size());
  oracle::Buffer<float> prediction(std::vector<float>(r.video.size()+r.audio.size(),0.25f));
  oracle::Buffer<float> vrows(r.video.size()), arows(r.audio.size()), h(std::size_t(cursor)*model::hidden);
  oracle::Buffer<__nv_bfloat16> dvw(vw), daw(aw);
  CUDA_CHECK(cudaMemcpy(x.pointer,video.pointer,r.video.size()*sizeof(float),cudaMemcpyDeviceToDevice));
  CUDA_CHECK(cudaMemcpy(x.pointer+r.video.size(),audio.pointer,r.audio.size()*sizeof(float),cudaMemcpyDeviceToDevice));
  const model::HeadIoWeights weights{.video_patch=dvw.pointer,.audio_patch=daw.pointer,
      .video_patch_bias=db.pointer,.audio_patch_bias=db.pointer};
  const model::InputBuffers buffers{h.pointer,dt.pointer,cond.pointer,static_cast<const float*>(nullptr),
      vrows.pointer,arows.pointer,r.video.size()};
  for (float sigma:{1.f,0.5f,1e-7f}) {
    CUDA_CHECK(cudaMemcpy(x.pointer,video.pointer,r.video.size()*sizeof(float),cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(x.pointer+r.video.size(),audio.pointer,r.audio.size()*sizeof(float),cudaMemcpyDeviceToDevice));
    const float carry=model::shift_sigma(sigma,model::shift_video,model::shift_audio)/sigma;
    model::embed_layout_inputs(weights,buffers,r,sigma,x.pointer,nullptr);
    const auto got=h.download();
    const auto packed_audio=arows.download();
    for (int row=0;row<4;++row) for (int c=0;c<model::audio_in;++c)
      check::require(packed_audio[std::size_t(row)*model::audio_in+c]==r.audio[(std::size_t(c)*2+row/2)*2+row%2]*carry,
                     "FP32 audio packing preserves raw tiny-sigma carry without rounding");
    for (const auto& segment:segments) for (int row=segment.begin;row<segment.end;++row) {
      const int mapped=r.layout.engine_row[row], local=row-segment.begin;
      for (int c=0;c<model::hidden;++c) {
        if (segment.kind==layout::Kind::text) {
          check::require(got[std::size_t(mapped)*model::hidden+c]==text[std::size_t(local)*model::hidden+c],
                         "refined text retains FP32 bits at mapped rows");
          continue;
        }
        const bool is_audio=segment.kind==layout::Kind::audio;
        const int k=is_audio ? model::audio_in : model::video_in;
        double sum=bias[c], absolute=std::abs(sum);
        for (int j=0;j<k;++j) {
          float value=0;
          if (is_audio) value=r.audio[(std::size_t(j)*2+local/2)*2+local%2]*carry;
          else if (segment.kind==layout::Kind::ref_img) value=r.cond_video[std::size_t(local)*k+j];
          else value=r.video[(std::size_t(j/4)*2+j/2%2)*4+2*local+j%2];
          const double term=double(value)*__bfloat162float((is_audio ? aw : vw)[std::size_t(c)*k+j]);
          sum+=term; absolute+=std::abs(term);
        }
        const double u=std::numeric_limits<float>::epsilon()/2;
        const double gamma=(k+1)*u/(1-(k+1)*u);
        check::require(std::isfinite(got[std::size_t(mapped)*model::hidden+c]) &&
            std::abs(got[std::size_t(mapped)*model::hidden+c]-sum)<=gamma*absolute+1e-37,
            "mapped reference/generated embedding satisfies the FP64 forward-error bound");
      }
    }
    const auto original=r.cond_video;
    model::Latents latents{.video_floats=r.video.size(),.floats=r.video.size()+r.audio.size()};
    r.sigmas={sigma,0.f};
    model::step_sampler(r,latents,0,prediction.pointer,nullptr,nullptr,x.pointer,nullptr);
    check::require(cond.download()==(reference ? original : std::vector<float>{0}) && r.cond_video==original,
                   "shared sampler touches only generated state and preserves reference conditioning");
  }
}

void outputs() {
  model::Request r;
  r.video_t=1; r.video_h=2; r.video_w=8; r.audio_t=2;
  const std::vector<layout::Segment> segments{{0,1,layout::Kind::text},{1,3,layout::Kind::ref_img,1,1,2},
      {3,7,layout::Kind::audio},{7,11,layout::Kind::video,1,1,4}};
  r.layout=layout::regroup(segments,std::vector<double>(33),std::vector<std::uint8_t>{0});
  std::vector<float> h(std::size_t(11)*model::hidden), modulation(3*2*model::hidden);
  std::vector<__nv_bfloat16> norm(model::hidden,__float2bfloat16_rn(1.f));
  for (std::size_t i=0;i<h.size();++i) h[i]=float(int((i*7+i/model::hidden)%37)-18)/32;
  for (std::size_t i=0;i<modulation.size();++i) modulation[i]=float(i%11)/64;
  oracle::Buffer<float> dh(h), dm(modulation), y(4*model::video_in);
  oracle::Buffer<__nv_bfloat16> dn(norm);
  for (auto kind:{layout::Kind::video,layout::Kind::audio}) {
    const int k=kind==layout::Kind::video ? model::video_in : model::audio_in;
    const int time=kind==layout::Kind::video ? 0 : 1;
    std::vector<__nv_bfloat16> w(std::size_t(k)*model::hidden);
    std::vector<float> bias(k);
    for (std::size_t i=0;i<w.size();++i) w[i]=__float2bfloat16_rn(float(int((i*7+i/model::hidden)%23)-11)/256);
    oracle::Buffer<__nv_bfloat16> dw(w);
    oracle::Buffer<float> db(bias);
    model::project_output(r,0.5f,kind,dh.pointer,dn.pointer,dm.pointer,time,{dw.pointer,db.pointer},y.pointer,nullptr);
    const auto got=y.download();
    const int first=kind==layout::Kind::video ? 5 : 1;
    for (int row=0;row<4;++row) {
      double energy=0;
      for (int j=0;j<model::hidden;++j) energy+=double(h[std::size_t(first+row)*model::hidden+j])*h[std::size_t(first+row)*model::hidden+j];
      for (int col=0;col<k;++col) {
        double sum=0,absolute=0;
        for (int j=0;j<model::hidden;++j) {
          const auto at=std::size_t(time)*2*model::hidden+j;
          const double v=h[std::size_t(first+row)*model::hidden+j]/std::sqrt(energy/model::hidden+model::eps)*
              (1+modulation[at+model::hidden])+modulation[at];
          const double term=v*__bfloat162float(w[std::size_t(col)*model::hidden+j]);
          sum+=term; absolute+=std::abs(term);
        }
        check::require(std::abs(got[row*k+col]-sum)<=absolute*3e-6+1e-6,
                       "mapped generated-only head satisfies the existing FP64 head oracle");
      }
    }
  }
}

}

int main() {
  return check::run("volta_ref2va",[] {
    for (bool ref:{false,true}) for (bool wide:{false,true}) for (bool rotate:{false,true}) inputs(ref,wide,rotate);
    outputs();
  });
}
