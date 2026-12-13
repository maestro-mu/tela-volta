#include "test_gpu_utils.h"
#include "core/arena.h"
#include "models/qwen3vl/sequence.h"
#include "models/qwen3vl/vision.h"
#include "models/qwen3vl/vision_f32.h"

#include <iostream>

using namespace tela;
using namespace tela::text_encoder;
using check::require;
using test_gpu::DeviceBuf;

namespace {
using Bf = __nv_bfloat16;
using Vec = std::vector<double>;

void compare(const char* label, const std::vector<float>& got, const Vec& ref, int width, double limit) {
  require(got.size()==ref.size(), "oracle shape");
  double err=0, norm=0, worst=0, maximum=0;
  for (std::size_t start=0; start<got.size(); start+=width) {
    double e=0, n=0;
    for (int j=0;j<width;++j) {
      const double delta=got[start+j]-ref[start+j];
      e+=delta*delta;
      n+=ref[start+j]*ref[start+j];
      maximum=std::max(maximum,std::abs(delta));
    }
    err+=e;
    norm+=n;
    worst=std::max(worst,std::sqrt(e/(n?n:1.)));
  }
  std::cout<<label<<" rel_l2="<<std::sqrt(err/norm)<<" max_row="<<worst<<" max_abs="<<maximum<<'\n';
  require(std::sqrt(err/norm)<=limit && worst<=.004,label);
}

void pixels() {
  const auto cfg=Config::qwen3vl_32b();
  constexpr int h=64,w=96;
  std::vector<std::uint8_t> rgb(h*w*3);
  for (int i=0;i<h*w*3;++i) rgb[i]=std::uint8_t(i*11+i/251);
  Picture picture{rgb.data(),h,w};
  Span span{picture,picture,{4,6}};
  DeviceBuf<std::uint8_t> stage(rgb.size());
  DeviceBuf<float> patches(24*cfg.patch_cols());
  DeviceBuf<int> segs(std::vector<int>{0,24});
  DeviceBuf<int2> grids(std::vector<int2>{{4,6}});
  DeviceBuf<float2> rope(24*36);
  patchify(std::span(&span,1),cfg,stage.ptr,patches.ptr,nullptr);
  vision_ops::build_rope(segs.ptr,grids.ptr,1,24,cfg.vision_head_dim,cfg.spatial_merge,rope.ptr,nullptr);
  const auto values=patches.download();
  const auto angles=rope.download();
  double rgb_error=0, rope_error=0;
  for (int y=0;y<h;++y) for (int x=0;x<w;++x) {
    const int patch=((y/32)*3+x/32)*4+((y/16)%2)*2+(x/16)%2;
    for (int c=0;c<3;++c) for (int t=0;t<2;++t) {
      const int offset=((patch*3+c)*2+t)*256+(y%16)*16+x%16;
      const double v=rgb[3*(y*w+x)+c]/127.5-1;
      require(std::isfinite(values[offset]),"finite RGB");
      rgb_error=std::max(rgb_error,std::abs(values[offset]-v));
    }
    if (y%16 || x%16) continue;
    for (int j=0;j<36;++j) {
      const double phase=(j<18?y/16:x/16)/std::pow(10000.,(j%18)/18.);
      const auto a=angles[patch*36+j];
      require(std::isfinite(a.x) && std::isfinite(a.y),"finite RoPE");
      rope_error=std::max({rope_error,std::abs(a.x-std::cos(phase)),std::abs(a.y-std::sin(phase))});
    }
  }
  std::cout<<"pixel_max="<<rgb_error<<" rope_max="<<rope_error<<'\n';
  require(rgb_error<=2e-7 && rope_error<=1e-7,"pixel or RoPE mismatch");
}

void inject() {
  const Config cfg=Config::qwen3vl_32b();
  DeviceBuf<int> indices(std::vector<int>{4,1});
  std::vector<float> src(2*cfg.hidden), expected(6*cfg.hidden,1.f);
  for (int i=0;i<2*cfg.hidden;++i) src[i]=float(i-999)/513.f;
  DeviceBuf<float> hidden(expected), features(src);
  scatter(Scatter::copy,hidden.ptr,features.ptr,indices.ptr,2,cfg.hidden,nullptr);
  int taps=0;
  for (int layer=-1;layer<=3;++layer) {
    if (layer>=0)
      run_layer(layer,cfg,hidden.ptr,indices.ptr,2,nullptr,[&] {
        require(hidden.download()==expected,"injection before layer");
      },[&](int i) {
        require(i==taps++,"wrong injection order");
        return features.ptr;
      });
    if (layer<3) for (int i=0;i<2*cfg.hidden;++i) {
      auto& value=expected[(i<cfg.hidden?4:1)*cfg.hidden+i%cfg.hidden];
      value=layer<0?src[i]:value+src[i];
    }
    require(hidden.download()==expected,"wrong FP32 feature rows");
  }
  require(taps==3,"wrong DeepStack count");
}

struct Affine {
  int n,k;
  std::vector<Bf> w,b;
  DeviceBuf<Bf> weights,bias;
  Affine(int rows,int cols,oracle::Random& rng) : n(rows),k(cols),w(n*k),b(n),weights(w.size()),bias(b.size()) {
    for (auto& a:w) a=__float2bfloat16_rn(float(rng.gaussian()/std::sqrt(double(k))));
    for (auto& a:b) a=__float2bfloat16_rn(float(rng.gaussian()/8));
    weights.upload(w);
    bias.upload(b);
  }
  linear::Weight view() const { return {.codes=weights.ptr,.bias=bias.ptr,.rows=n,.cols=k}; }
  Vec eval(const Vec& x) const {
    Vec y(x.size()/k*n);
    for (int row=0;row<int(x.size())/k;++row) for (int j=0;j<n;++j) {
      double v=float(b[j]);
      for (int i=0;i<k;++i) v+=x[row*k+i]*float(w[j*k+i]);
      y[row*n+j]=v;
    }
    return y;
  }
};

void merge(int norm_width) {
  auto cfg=Config::qwen3vl_32b();
  cfg.vision_hidden=72;
  cfg.hidden=256;
  constexpr int rows=12;
  const int width=cfg.merged_cols();
  oracle::Random rng(703036);
  std::vector<float> input(rows*cfg.vision_hidden);
  for (auto& a:input) a=float(rng.gaussian());
  DeviceBuf<float> x(input),y(rows/4*cfg.hidden);
  DeviceBuf<Bf> scale(std::vector<Bf>(norm_width,Bf(0.75f))),bias(std::vector<Bf>(norm_width,Bf(0.125f)));
  Affine fc1(width,width,rng),fc2(cfg.hidden,width,rng);
  Merger m{fc1.view(),fc2.view(),scale.ptr,bias.ptr};
  nn::Tensor<float> source{x.ptr,rows,cfg.vision_hidden};
  DeviceBuf<unsigned> flags(4);
  flags.zero();
  vision::Fp32 backend{{{1,1,0,nullptr},kernels::numeric::Policy::strict,flags.ptr,flags.ptr+1,flags.ptr+2,flags.ptr+3}};
  auto measure=nn::Ctx::measure();
  vision::run_merger(measure,cfg,m,source,norm_width,nullptr,backend);
  Arena arena;
  arena.resize(measure.total_bytes());
  auto c=nn::Ctx::over(arena.at(0),arena.capacity(),nullptr);
  Vec ref(input.begin(),input.end());
  for (int r=0;r<int(ref.size());r+=norm_width) {
    double mean=0,var=0;
    for (int j=0;j<norm_width;++j) mean+=ref[r+j]/norm_width;
    for (int j=0;j<norm_width;++j) var+=std::pow(ref[r+j]-mean,2)/norm_width;
    for (int j=0;j<norm_width;++j) ref[r+j]=.75*(ref[r+j]-mean)/std::sqrt(var+1e-6)+.125;
  }
  {
    auto scope=c.scope();
    const auto z=nn::LayerNorm<float,Bf>{m.norm_w,m.norm_b,k_vision_eps}(c,source.view_as<const float>(
        int(input.size())/norm_width,norm_width));
    compare("layernorm",test_gpu::download_vec<float>(z.data,z.numel()),ref,norm_width,1e-5);
    const auto h=vision::project(c,z.view_as<const float>(rows/4,width),m.fc1,backend);
    ref=fc1.eval(ref);
    const auto host=test_gpu::download_vec<float>(h.data,h.numel());
    compare("w16",host,ref,width,.002);
    for (bool exact:{true,false}) {
      DeviceBuf<float> act(host);
      if (exact) norm::gelu_exact(act.ptr,act.count,nullptr);
      else norm::gelu_tanh(act.ptr,act.count,nullptr);
      const auto output=act.download();
      for (std::size_t j=0;j<host.size();++j) {
        const double a=host[j];
        const auto f=exact?std::erf(a/std::sqrt(2.)):std::tanh(std::sqrt(2./std::acos(-1.))*(a+.044715*a*a*a));
        require(std::abs(output[j]-.5*a*(1+f))<=1e-5,"GELU");
      }
    }
  }
  for (auto& a:ref) a*=.5*(1+std::erf(a/std::sqrt(2.)));
  vision::run_merger(c,cfg,m,source,norm_width,y.ptr,backend);
  compare("merger",y.download(),fc2.eval(ref),cfg.hidden,.004);
  require(flags.download()[0]==0,"strict merger admission");
  for (float bad:{INFINITY,NAN}) {
    input[0]=bad;
    x.upload(input);
    flags.zero();
    vision::run_merger(c,cfg,m,source,norm_width,y.ptr,backend);
    require(flags.download()[0]!=0,"nonfinite merger not flagged");
  }
}

}

int main() {
  return test_gpu::run("volta_vision",[] {
    pixels();
    inject();
    merge(72);
    merge(288);
  });
}
