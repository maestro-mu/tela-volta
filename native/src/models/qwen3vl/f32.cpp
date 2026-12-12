#include "models/qwen3vl/f32.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/duty.h"
#include "core/pinned_uploader.h"
#include "kernels/attn/compat.h"
#include "kernels/norm/f32.h"
#include "models/common/checkpoint.h"
#include "models/common/vram.h"
#include "nn/f32/linear.h"

#include <cmath>
#include <numeric>

namespace tela::text_encoder {
namespace {

using bf16 = __nv_bfloat16;
namespace ac = attn::compat;

struct Block {
  bf16 *norm1 = nullptr, *norm2 = nullptr, *q_norm = nullptr, *k_norm = nullptr;
  nn::f32::Linear qkv, out, up, down;
};

nn::f32::Linear projection(Bump& bump, const Safetensors& file, const std::string& prefix,
                          std::span<const std::pair<const char*,int>> pieces, int cols,
                          PinnedUploader* uploader, cudaStream_t stream) {
  int rows = 0;
  const auto format = checkpoint::linear_format(file,prefix+pieces[0].first,pieces[0].second,cols);
  for (const auto& [name,n] : pieces) {
    if (checkpoint::linear_format(file,prefix+name,n,cols) != format)
      throw std::runtime_error("Qwen FP32: mixed fused projection formats");
    rows += n;
  }
  linear::Weight w{.rows=rows,.cols=cols};
  auto* codes = bump.alloc<std::byte>(std::size_t(rows)*cols*(format==linear::Format::int8 ? 1 : sizeof(bf16)));
  w.codes = codes;
  if (format==linear::Format::int8) w.scale = bump.alloc<float>(rows);
  std::size_t offset = 0;
  for (const auto& [name,n] : pieces) {
    const auto& value = file.at(prefix+name+".weight");
    if (format==linear::Format::bf16 && value.dtype != Dtype::bf16)
      throw std::runtime_error("Qwen FP32: W16 requires BF16 storage");
    if (uploader) {
      uploader->upload(codes+offset,file.slice(value),stream);
      if (w.scale) uploader->upload(w.scale+(offset/cols),file.slice(file.at(prefix+name+".weight_scale")),stream);
    }
    offset += value.bytes;
  }
  return {.weight=w,.storage=format};
}

std::vector<Block> carve_weights(Bump& bump, const Safetensors& file, const Config& cfg,
                                 PinnedUploader* uploader, cudaStream_t stream) {
  std::vector<Block> blocks;
  const std::array<std::pair<const char*,int>,3> qkv{{{"self_attn.q_proj",cfg.q_dim()},
      {"self_attn.k_proj",cfg.kv_dim()},{"self_attn.v_proj",cfg.kv_dim()}}};
  const std::array<std::pair<const char*,int>,2> up{{{"mlp.gate_proj",cfg.ffn},{"mlp.up_proj",cfg.ffn}}};
  const std::array<std::pair<const char*,int>,1> out{{{"self_attn.o_proj",cfg.hidden}}}, down{{{"mlp.down_proj",cfg.hidden}}};
  for (int index = 0; index < cfg.layers; ++index) {
    const auto prefix = std::string(cfg.lm_root())+"layers."+std::to_string(index)+".";
    Block b;
    for (const auto& [name,target,n] : std::array<std::tuple<const char*,bf16**,int>,4>{{
        {"input_layernorm.weight",&b.norm1,cfg.hidden},{"post_attention_layernorm.weight",&b.norm2,cfg.hidden},
        {"self_attn.q_norm.weight",&b.q_norm,cfg.head_dim},{"self_attn.k_norm.weight",&b.k_norm,cfg.head_dim}}}) {
      const auto& v = expect_tensor(file,prefix+name,Dtype::bf16,{n});
      *target = bump.alloc<bf16>(n);
      if (uploader) uploader->upload(*target,file.slice(v),stream);
    }
    b.qkv = projection(bump,file,prefix,qkv,cfg.hidden,uploader,stream);
    b.out = projection(bump,file,prefix,out,cfg.q_dim(),uploader,stream);
    b.up = projection(bump,file,prefix,up,cfg.hidden,uploader,stream);
    b.down = projection(bump,file,prefix,down,cfg.ffn,uploader,stream);
    blocks.push_back(b);
  }
  return blocks;
}

void forward(nn::Ctx& c, const Config& cfg, const Block& block, nn::Tensor<float> hidden,
              float2* rope, const float* ones, nn::f32::Execution execution) {
  auto add = [&](nn::Tensor<const float> delta) {
    if (!c.is_measuring()) norm::f32::gate(hidden.data,delta.data,ones,{.stride=cfg.hidden},0,
        hidden.rows,hidden.cols,execution.fatal,c.stream);
  };
  {
    auto scope = c.scope();
    auto attended = c.alloc<float>(hidden.rows,cfg.q_dim());
    {
      auto qscope = c.scope();
      auto normalized = c.alloc<float>(hidden.rows,cfg.hidden);
      auto qkv = c.alloc<float>(hidden.rows,cfg.qkv_rows());
      if (!c.is_measuring()) linear::compat::a16::rms_norm(hidden.data,block.norm1,normalized.data,
          hidden.rows,cfg.hidden,cfg.rms_eps,c.stream);
      block.qkv.forward(c,nn::Tensor<const float>{normalized.data,normalized.rows,normalized.cols},qkv,execution);
      const ac::Shape shape{hidden.rows,hidden.rows,cfg.q_heads,1,cfg.kv_heads,cfg.head_dim,cfg.head_dim};
      auto scratch = c.alloc_ws(ac::scratch_bytes(shape,ac::NumericPolicy::normal));
      auto lse = c.alloc<float>(cfg.q_heads,hidden.rows);
      if (!c.is_measuring()) {
        const ac::SplitRope rotation{rope,cfg.head_dim/2,cfg.head_dim/2,std::int64_t(hidden.rows)*(cfg.head_dim/2)};
        const ac::Raw<float> raw{
            {qkv.data,cfg.qkv_rows(),cfg.head_dim,std::int64_t(hidden.rows)*cfg.qkv_rows()},
            {qkv.data+cfg.q_dim(),cfg.qkv_rows(),cfg.head_dim,std::int64_t(hidden.rows)*cfg.qkv_rows()},
            {qkv.data+cfg.q_dim()+cfg.kv_dim(),cfg.qkv_rows(),cfg.head_dim,std::int64_t(hidden.rows)*cfg.qkv_rows()},
            {{cfg.rms_eps,block.q_norm},rotation},{{cfg.rms_eps,block.k_norm},rotation}};
        const auto plan = ac::plan(shape,{.input=raw,.output=ac::View<float>{attended.data,cfg.q_dim(),cfg.head_dim,
            std::int64_t(hidden.rows)*cfg.q_dim()},.lse=lse.data,.admission=execution.operation,
            .scale=1.f/std::sqrt(float(cfg.head_dim)),.causal=true},execution.binding.device,c.stream);
        ac::attend(plan,scratch.data,scratch.bytes,c.stream);
        norm::f32::accumulate(execution.fatal,execution.operation,c.stream);
      }
    }
    auto delta = c.alloc<float>(hidden.rows,cfg.hidden);
    block.out.forward(c,nn::Tensor<const float>{attended.data,attended.rows,attended.cols},delta,execution);
    add(delta);
  }
  {
    auto scope = c.scope();
    auto normalized = c.alloc<float>(hidden.rows,cfg.hidden);
    auto dual = c.alloc<float>(hidden.rows,2*cfg.ffn);
    auto gated = c.alloc<float>(hidden.rows,cfg.ffn);
    auto delta = c.alloc<float>(hidden.rows,cfg.hidden);
    if (!c.is_measuring()) linear::compat::a16::rms_norm(hidden.data,block.norm2,normalized.data,
        hidden.rows,cfg.hidden,cfg.rms_eps,c.stream);
    block.up.forward(c,nn::Tensor<const float>{normalized.data,normalized.rows,normalized.cols},dual,execution);
    if (!c.is_measuring()) norm::f32::swiglu(dual.data,gated.data,hidden.rows,cfg.ffn,execution.fatal,c.stream);
    block.down.forward(c,nn::Tensor<const float>{gated.data,gated.rows,gated.cols},delta,execution);
    add(delta);
  }
}

}

struct Fp32Encoder::Impl {
  Safetensors file;
  Config cfg;
  int device;
  std::size_t budget_bytes = 0;
  Arena weights,work;
  std::vector<Block> blocks;
  PinnedUploader uploader{"qwen_f32_upload",std::size_t(32)<<20};
  Impl(const std::filesystem::path& path,int dev) : file(path),cfg(Config::load(file)),device(dev) {
    if (!cfg.has_qk_norm || cfg.has_qkv_bias || cfg.has_final_norm)
      throw std::runtime_error("Qwen FP32: requires Qwen3-VL unnormalized hidden output and QK norms");
    auto measure = Bump::measure();
    carve_weights(measure,file,cfg,nullptr,nullptr);
  }
};

Fp32Encoder::Fp32Encoder(const std::filesystem::path& checkpoint,int device,std::size_t budget_bytes) {
  gpu::DeviceGuard guard(device);
  impl_ = std::make_unique<Impl>(checkpoint,device);
  impl_->budget_bytes=budget_bytes;
}
Fp32Encoder::~Fp32Encoder() {
  int previous = -1;
  const bool switched = cudaGetDevice(&previous)==cudaSuccess && previous!=impl_->device;
  if (switched) (void)cudaSetDevice(impl_->device);
  impl_.reset();
  if (switched) (void)cudaSetDevice(previous);
}
const Config& Fp32Encoder::config() const noexcept { return impl_->cfg; }
void Fp32Encoder::release_gpu() {
  gpu::DeviceGuard guard(impl_->device);
  impl_->weights.release(); impl_->work.release(); impl_->blocks.clear();
  impl_->uploader.release_gpu();
}

TextStates Fp32Encoder::encode(const Tokens& tokens,cudaStream_t stream,const std::atomic<bool>* cancel) {
  auto& e = *impl_;
  gpu::DeviceGuard guard(e.device);
  int owner = e.device;
  if (stream) CUDA_CHECK(cudaStreamGetDevice(stream,&owner));
  if (owner!=e.device || tokens.ids.empty() || tokens.ids.size()>32768 || !tokens.vision.empty())
    throw std::runtime_error("Qwen FP32: invalid stream/token count or unsupported vision input");
  const auto& cfg = e.cfg;
  const int rows = int(tokens.ids.size());
  for (const int id:tokens.ids)
    if (id<0 || id>=cfg.vocab) throw std::runtime_error("Qwen FP32: token outside vocabulary");
  const auto positions = text_encoder::rope(tokens,cfg);
  auto wm = Bump::measure();
  const auto planned = carve_weights(wm,e.file,cfg,nullptr,stream);
  auto measure = nn::Ctx::measure();
  auto carve = [&](nn::Ctx& c) {
    auto hidden = c.alloc<float>(rows,cfg.hidden);
    auto rotations = c.alloc<float2>(rows,cfg.head_dim/2);
    auto flags = c.alloc<unsigned>(4,1);
    auto ones = c.alloc<float>(1,cfg.hidden);
    return std::tuple{hidden,rotations,flags,ones};
  };
  const auto [mh,mr,mf,mo] = carve(measure);
  forward(measure,cfg,planned[0],mh,nullptr,nullptr,{});
  const auto available = vram::usable_bytes(e.device,e.weights.capacity()+e.work.capacity(),e.budget_bytes);
  if (wm.bytes()+measure.total_bytes()>available) throw std::runtime_error("Qwen FP32: full resident TE exceeds VRAM plan");
  PinnedUploader::DrainGuard drain(e.uploader);
  gpu::StreamSyncGuard sync(stream);
  if (!e.weights.capacity()) {
    Arena staged;
    staged.resize(wm.bytes());
    auto bump = Bump::over(staged.at(0),staged.capacity());
    auto blocks = carve_weights(bump,e.file,cfg,&e.uploader,stream);
    e.uploader.drain();
    e.weights = std::move(staged);
    e.blocks = std::move(blocks);
  }
  e.work.resize(measure.total_bytes());
  auto c = nn::Ctx::over(e.work.at(0),e.work.capacity(),stream);
  const auto [hidden,rotations,flags,ones] = carve(c);
  const auto& embed = expect_tensor(e.file,std::string(cfg.lm_root())+"embed_tokens.weight",Dtype::bf16,{cfg.vocab,cfg.hidden});
  std::vector<float> states(hidden.numel());
  for (int row=0;row<rows;++row) {
    const int id=tokens.ids[row];
    if (id<0 || id>=cfg.vocab) throw std::runtime_error("Qwen FP32: token outside vocabulary");
    const auto* src = reinterpret_cast<const bf16*>(embed.data)+std::size_t(id)*cfg.hidden;
    for (int col=0;col<cfg.hidden;++col) states[std::size_t(row)*cfg.hidden+col]=detail::bf16_to_f32(src[col]);
  }
  const std::vector<float> host_ones(cfg.hidden,1.f);
  CUDA_CHECK(cudaMemcpyAsync(ones.data,host_ones.data(),ones.bytes(),cudaMemcpyHostToDevice,stream));
  CUDA_CHECK(cudaMemcpyAsync(hidden.data,states.data(),hidden.bytes(),cudaMemcpyHostToDevice,stream));
  CUDA_CHECK(cudaMemcpyAsync(rotations.data,positions.data(),rotations.bytes(),cudaMemcpyHostToDevice,stream));
  CUDA_CHECK(cudaMemsetAsync(flags.data,0,flags.bytes(),stream));
  const nn::f32::Execution execution{{1,1,e.device,stream},kernels::numeric::Policy::normal,
                                    flags.data,flags.data+1,flags.data+2,flags.data+3};
  gpu::PaceWindow pace_window;
  for (const auto& block:e.blocks) {
    if (cancel && cancel->load(std::memory_order_acquire)) throw std::runtime_error("text encode cancelled");
    forward(c,cfg,block,hidden,rotations.data,ones.data,execution);
    gpu::pace(stream);
  }
  std::array<unsigned,4> status{};
  CUDA_CHECK(cudaMemcpyAsync(states.data(),hidden.data,hidden.bytes(),cudaMemcpyDeviceToHost,stream));
  CUDA_CHECK(cudaMemcpyAsync(status.data(),flags.data,flags.bytes(),cudaMemcpyDeviceToHost,stream));
  gpu::sync_download(stream);
  for (float value:states) if (!std::isfinite(value)) throw std::runtime_error("Qwen FP32: nonfinite conditioning");
  if (status[0]) throw std::runtime_error("Qwen FP32: numeric admission failure "+std::to_string(status[0]));
  sync.dismiss();
  return TextStates(std::move(states), rows, cfg.hidden);
}

}
