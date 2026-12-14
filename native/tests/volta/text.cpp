#include "check.h"
#include "int8_oracle.h"
#include "core/os.h"
#include "core/cuda_raii.h"
#include "models/qwen3vl/f32.h"

#include <map>
#include <bit>
#include <limits>

using namespace tela;
namespace {
constexpr int hidden=256, dim=128, vocab=8, length=5;
using Matrix=std::vector<double>;
struct Weight {
  std::vector<__nv_bfloat16> bf16;
  std::vector<std::int8_t> codes;
  std::vector<float> scales;
  int rows=0, cols=0;
};
float fp(__nv_bfloat16 v) { return text_encoder::detail::bf16_to_f32(v); }

Matrix linear(const Matrix& x,const Weight& w) {
  Matrix out(length*w.rows);
  for (int r=0;r<length;++r) {
    Matrix row(x.begin()+r*w.cols,x.begin()+(r+1)*w.cols);
    if (!w.codes.empty()) row=oracle::rotate(row);
    for (int i=0;i<w.rows;++i) for (int j=0;j<w.cols;++j)
      out[r*w.rows+i]+=row[j]*(w.codes.empty() ? fp(w.bf16[i*w.cols+j]) : double(w.codes[i*w.cols+j])*w.scales[i]);
  }
  return out;
}
Matrix norm(const Matrix& x,const Weight& w) {
  Matrix out(x.size());
  const int width=w.rows, groups=int(x.size())/width;
  for (int row=0;row<groups;++row) {
    double square=0;
    for (int i=0;i<width;++i) square+=x[row*width+i]*x[row*width+i];
    const auto scale=1./std::sqrt(square/width+1e-6);
    for (int i=0;i<width;++i) out[row*width+i]=x[row*width+i]*scale*fp(w.bf16[i]);
  }
  return out;
}
void rope(Matrix& x,int heads,const text_encoder::Tokens& tokens) {
  for (int r=0;r<length;++r) for (int h=0;h<heads;++h) for (int j=0;j<dim/2;++j) {
    const int axis=j<60 && j%3==1 ? 1 : j<60 && j%3==2 ? 2 : 0;
    const double angle=tokens.positions[axis*length+r]/std::pow(5e6,2.*j/dim);
    const auto i=r*heads*dim+h*dim+j;
    const double a=x[i],b=x[i+dim/2];
    x[i]=a*std::cos(angle)-b*std::sin(angle); x[i+dim/2]=a*std::sin(angle)+b*std::cos(angle);
  }
}
enum class Storage { bf16, int8, mixed, split_qkv, split_gate };

void run(Storage storage) {
  std::map<std::string,Weight> weights;
  std::vector<std::pair<std::string,TensorView>> tensors;
  oracle::Random random(702026);
  const std::string schema=R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256})";
  auto add=[&](std::string name,int rows,int cols,bool matrix) {
    auto& w=weights[name]; w.rows=rows; w.cols=cols;
    const bool quantized = matrix && [&] {
      switch (storage) {
        case Storage::bf16: return false;
        case Storage::int8: return true;
        case Storage::mixed: return name.ends_with("o_proj") || name.ends_with("down_proj");
        case Storage::split_qkv: return name.ends_with("k_proj");
        case Storage::split_gate: return name.ends_with("gate_proj");
      }
      throw std::logic_error("unknown test storage");
    }();
    if (quantized) {
      w.codes.resize(rows*cols); w.scales.resize(rows);
      for (auto& v:w.codes) v=std::int8_t(int(random.uniform()*127)-63);
      for (int i=0;i<rows;++i) w.scales[i]=float(1+i%5)/4096.f;
      tensors.push_back({name+".weight",{Dtype::i8,{rows,cols},reinterpret_cast<const std::byte*>(w.codes.data()),w.codes.size()}});
      tensors.push_back({name+".weight_scale",{Dtype::f32,{rows,1},reinterpret_cast<const std::byte*>(w.scales.data()),w.scales.size()*sizeof(float)}});
      tensors.push_back({name+".comfy_quant",{Dtype::u8,{std::int64_t(schema.size())},reinterpret_cast<const std::byte*>(schema.data()),schema.size()}});
    } else {
      w.bf16.resize(rows*cols);
      for (auto& v:w.bf16) v=text_encoder::detail::f32_to_bf16(matrix ? float(random.gaussian())/32 : 0.75f+float(random.uniform())/2);
      if (name.ends_with("q_norm") || name.ends_with("k_norm")) {
        for (int i=0;i<rows;++i) {
          const bool high=(i<dim/2)==name.ends_with("q_norm");
          w.bf16[i]=text_encoder::detail::f32_to_bf16(high ? 4.f+float(i%7)/4.f : 0.25f);
        }
      }
      tensors.push_back({name+".weight",{Dtype::bf16,matrix || cols!=1 ? std::vector<std::int64_t>{rows,cols} : std::vector<std::int64_t>{rows},
          reinterpret_cast<const std::byte*>(w.bf16.data()),w.bf16.size()*sizeof(__nv_bfloat16)}});
    }
  };
  add("model.embed_tokens",vocab,hidden,false);
  for (int layer=0;layer<2;++layer) {
    const auto stem="model.layers."+std::to_string(layer)+".";
    add(stem+"input_layernorm",hidden,1,false); add(stem+"post_attention_layernorm",hidden,1,false);
    add(stem+"self_attn.q_norm",dim,1,false); add(stem+"self_attn.k_norm",dim,1,false);
    for (const char* name:{"q_proj","k_proj","v_proj","o_proj"})
      add(stem+"self_attn."+name,std::string_view(name)=="k_proj" || std::string_view(name)=="v_proj" ? dim : hidden,hidden,true);
    for (const char* name:{"gate_proj","up_proj","down_proj"}) add(stem+"mlp."+name,hidden,hidden,true);
  }
  const auto path=std::filesystem::temp_directory_path()/("tela-volta-text-"+std::to_string(os::process_id())+".safetensors");
  struct Cleanup {
    std::filesystem::path path;
    ~Cleanup() { std::error_code ec;std::filesystem::remove(path,ec); }
  } cleanup{path};
  write_safetensors(path,tensors);
  if (storage == Storage::split_qkv || storage == Storage::split_gate) {
    const auto error = check::error_of([&] { text_encoder::Fp32Encoder invalid(path, 0); });
    check::require(error.find("mixed fused projection formats") != std::string::npos, "mixed fused codes rejected");
    return;
  }
  text_encoder::Tokens tokens;
  tokens.ids={1,3,2,7,0}; tokens.tags.assign(length,1);
  for (int axis=0;axis<3;++axis) for (int i=0;i<length;++i) tokens.positions.push_back(float(i*(axis+1)*17+axis));
  Matrix state(length*hidden);
  for (int r=0;r<length;++r) for (int c=0;c<hidden;++c) state[r*hidden+c]=fp(weights.at("model.embed_tokens").bf16[tokens.ids[r]*hidden+c]);
  for (int layer=0;layer<2;++layer) {
    const auto stem="model.layers."+std::to_string(layer)+".";
    const auto normalized=norm(state,weights.at(stem+"input_layernorm"));
    auto q=norm(linear(normalized,weights.at(stem+"self_attn.q_proj")),weights.at(stem+"self_attn.q_norm"));
    auto k=norm(linear(normalized,weights.at(stem+"self_attn.k_proj")),weights.at(stem+"self_attn.k_norm"));
    const auto v=linear(normalized,weights.at(stem+"self_attn.v_proj"));
    rope(q,2,tokens);rope(k,1,tokens);
    Matrix attention(length*hidden);
    for (int r=0;r<length;++r) for (int head=0;head<2;++head) {
      Matrix scores(r+1);
      for (int j=0;j<=r;++j) for (int c=0;c<dim;++c) scores[j]+=q[r*hidden+head*dim+c]*k[j*dim+c]/std::sqrt(double(dim));
      const double maximum=*std::max_element(scores.begin(),scores.end());
      double sum=0;for (auto& score:scores) sum+=(score=std::exp(score-maximum));
      for (int j=0;j<=r;++j) for (int c=0;c<dim;++c) attention[r*hidden+head*dim+c]+=scores[j]/sum*v[j*dim+c];
    }
    const auto delta=linear(attention,weights.at(stem+"self_attn.o_proj"));
    for (std::size_t i=0;i<state.size();++i) state[i]+=delta[i];
    const auto mlp_norm=norm(state,weights.at(stem+"post_attention_layernorm"));
    auto gate=linear(mlp_norm,weights.at(stem+"mlp.gate_proj"));
    const auto up=linear(mlp_norm,weights.at(stem+"mlp.up_proj"));
    for (std::size_t i=0;i<gate.size();++i) gate[i]=gate[i]/(1+std::exp(-gate[i]))*up[i];
    const auto feed=linear(gate,weights.at(stem+"mlp.down_proj"));
    for (std::size_t i=0;i<state.size();++i) state[i]+=feed[i];
  }
  gpu::Stream stream=gpu::Stream::create(false,true);
  text_encoder::Fp32Encoder encoder(path,0);
  const auto pinned=Pinned::total_pinned_bytes();
  CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
  const auto capture=check::error_of([&]{encoder.encode(tokens,stream);});
  cudaGraph_t graph=nullptr;
  CUDA_CHECK(cudaStreamEndCapture(stream,&graph));
  if (graph) CUDA_CHECK(cudaGraphDestroy(graph));
  check::require(capture.find("eager stream")!=std::string::npos,"TE must refuse capture without invalidating it");
  const auto actual=encoder.encode(tokens,stream);
  double error=0,square=0,maximum=0;
  for (std::size_t i=0;i<state.size();++i) { const double diff=actual.fp32()[i]-state[i]; error+=diff*diff;square+=state[i]*state[i];maximum=std::max(maximum,std::abs(diff)); }
  check::require(std::isfinite(error) && std::sqrt(error/square)<0.003,"all-output two-layer FP64 TE oracle (A16/half attention boundaries)");
  encoder.release_gpu();
  check::require(encoder.encode(tokens,stream)==actual,"TE release and reload exact");
  auto bad_position=tokens;
  bad_position.positions[0]=std::numeric_limits<float>::quiet_NaN();
  check::require(!check::error_of([&]{encoder.encode(bad_position,stream);}).empty(),"nonfinite RoPE refused");
  check::require(Pinned::total_pinned_bytes()==pinned,"TE failure retained pinned staging");
  check::require(encoder.encode(tokens,stream)==actual,"TE retry after numeric failure");
  auto invalid=tokens;invalid.ids[0]=vocab;
  check::require(!check::error_of([&]{encoder.encode(invalid,stream);}).empty(),"invalid token refused");
  std::printf("text storage=%d relative_l2=%.9g max_abs=%.9g\n",int(storage),std::sqrt(error/square),maximum);
}
}
int main() {
  return check::run("volta_text", [] {
    for (auto storage : {Storage::bf16, Storage::int8, Storage::mixed, Storage::split_qkv, Storage::split_gate})
      run(storage);
  });
}
