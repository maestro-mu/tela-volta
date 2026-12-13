#include "models/qwen3vl/f32.h"
#include "models/qwen3vl/sequence.h"
#include "models/qwen3vl/vision.h"
#include "models/qwen3vl/vision_f32.h"
#include "models/qwen3vl/weight_layout.h"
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
#include <cstring>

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
                                 PinnedUploader* uploader, cudaStream_t stream,
                                 const std::atomic<bool>* cancel = nullptr) {
  std::vector<Block> blocks;
  const std::array<std::pair<const char*,int>,3> qkv{{{"self_attn.q_proj",cfg.q_dim()},
      {"self_attn.k_proj",cfg.kv_dim()},{"self_attn.v_proj",cfg.kv_dim()}}};
  const std::array<std::pair<const char*,int>,2> up{{{"mlp.gate_proj",cfg.ffn},{"mlp.up_proj",cfg.ffn}}};
  const std::array<std::pair<const char*,int>,1> out{{{"self_attn.o_proj",cfg.hidden}}}, down{{{"mlp.down_proj",cfg.hidden}}};
  for (int index = 0; index < cfg.layers; ++index) {
    if (cancel && cancel->load(std::memory_order_acquire)) throw std::runtime_error("text encode cancelled");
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

struct Resident {
  Arena weights, work;
  std::vector<Block> blocks;
  PinnedUploader uploader{"qwen_f32_upload", std::size_t(32) << 20};

  void clear() noexcept {
    uploader.release_gpu();
    weights.release();
    work.release();
    blocks.clear();
  }
};

struct MappedEmbeds {
  const Config& cfg;
  const TensorView& table;

  MappedEmbeds(const Config& c, const Safetensors& file)
      : cfg(c), table(expect_tensor(file, std::string(c.lm_root()) + "embed_tokens.weight",
                                    Dtype::bf16, {c.vocab, c.hidden})) {}

  void append_row(int id, std::vector<bf16>& dst) const {
    if (id < 0 || id >= cfg.vocab) throw std::runtime_error("Qwen FP32: token outside vocabulary");
    const auto at = dst.size();
    dst.resize(at + cfg.hidden);
    const auto bytes = std::size_t(cfg.hidden) * sizeof(bf16);
    std::memcpy(dst.data() + at, table.data + std::size_t(id) * bytes, bytes);
  }
};

void check_clip(const Tokens& tokens, std::size_t prefix) {
  if (tokens.ids.empty() || tokens.ids.size() > 32768 || prefix > 32768 - tokens.ids.size() ||
      !tokens.vision.empty() || !tokens.grids.empty() || tokens.positions.size() != 3 * tokens.ids.size())
    throw std::invalid_argument("Qwen FP32: invalid text sequence");
}

void check_sheet(const Config& cfg, const Picture& sheet, const Tokens& head, const Tokens& clip) {
  check_clip(clip, head.ids.size());
  constexpr auto model = Config::qwen3vl_32b();
  if (cfg.vision_heads != model.vision_heads || cfg.vision_head_dim != model.vision_head_dim ||
      cfg.vision_hidden != model.vision_hidden || !detail::is_32b_vision_layout(cfg) ||
      cfg.vision_ffn != model.vision_ffn || cfg.pos_grid != model.pos_grid ||
      cfg.patch_size != model.patch_size || cfg.temporal_patch != model.temporal_patch ||
      cfg.spatial_merge != model.spatial_merge || cfg.hidden != model.hidden || cfg.layers != model.layers ||
      cfg.q_heads != model.q_heads || cfg.kv_heads != model.kv_heads || cfg.ffn != model.ffn)
    throw std::invalid_argument("Qwen FP32: unsupported multimodal configuration");
  if (!sheet.rgb || !sheet.vision_keep.empty() || sheet.h <= 0 || sheet.w <= 0 ||
      sheet.h > 32768 || sheet.w > 32768 || head.grids.size() != 1 || head.vision.empty() ||
      head.positions.size() != 3 * head.ids.size() || head.tags.size() != head.ids.size() ||
      clip.tags.size() != clip.ids.size() || std::ranges::any_of(clip.tags, [](auto tag) { return tag != 1; }))
    throw std::invalid_argument("Qwen FP32: expected one dense RGB sheet and one text clip");
  const auto [h, w] = smart_resize(sheet.h, sheet.w, cfg.patch_size, cfg.spatial_merge);
  const auto grid = head.grids.front();
  const int first = head.vision.front();
  if (grid.h != h / cfg.patch_size || grid.w != w / cfg.patch_size ||
      head.vision.size() != std::size_t(grid.h / cfg.spatial_merge) * (grid.w / cfg.spatial_merge) ||
      first <= 0 || std::size_t(first) + head.vision.size() + 1 != head.ids.size())
    throw std::invalid_argument("Qwen FP32: grid and Vision span mismatch");
  for (int i = 0; i < int(head.ids.size()); ++i) {
    if (head.tags[i] != (i < first - 1) ||
        (i >= first && i < int(head.ids.size()) - 1 && (head.vision[i - first] != i || head.ids[i] != 0)))
      throw std::invalid_argument("Qwen FP32: invalid Vision row mapping");
  }
}

Pieces vision_copies(const Safetensors& file, const Config& cfg) {
  detail::Placer at(std::vector<std::byte*>(vision_pieces), &file);
  detail::walk_vision(at, cfg, vision_pieces);
  Pieces pieces{at.take_copies()};
  for (int i = 0; i < vision_pieces; ++i) {
    pieces.slot_bytes = std::max(pieces.slot_bytes, round_up(at.end(i), LayerTable::k_align_bytes));
    for (auto& copy : pieces.copies[i]) copy.file = file.slice(copy.host, copy.bytes).file;
  }
  return pieces;
}

struct LmBuffers {
  nn::Tensor<float> hidden;
  nn::Tensor<float2> rotations;
  nn::Tensor<unsigned> flags;
  nn::Tensor<float> ones;
  nn::Tensor<bf16> embeds;
  nn::Tensor<int> text, vision;

  LmBuffers(nn::Ctx& c, const Stack& s, const Config& cfg)
      : hidden(c.alloc<float>(s.rows, cfg.hidden)), rotations(c.alloc<float2>(s.rows, cfg.head_dim / 2)),
        flags(c.alloc<unsigned>(4, 1)), ones(c.alloc<float>(1, cfg.hidden)),
        embeds(c.alloc<bf16>(int(s.text.size()), cfg.hidden)), text(c.alloc<int>(1, int(s.text.size()))),
        vision(c.alloc<int>(1, int(s.vision.size()))) {}
};

nn::f32::Execution begin_stage(unsigned* flags, int device, cudaStream_t stream) {
  CUDA_CHECK(cudaMemsetAsync(flags, 0, 4 * sizeof(unsigned), stream));
  return {{1, 1, device, stream}, kernels::numeric::Policy::normal, flags, flags + 1, flags + 2, flags + 3};
}

void finish_stage(const nn::f32::Execution& e) {
  unsigned fatal = 0;
  CUDA_CHECK(cudaMemcpyAsync(&fatal, e.fatal, sizeof(unsigned), cudaMemcpyDeviceToHost, e.binding.stream));
  gpu::sync_download(e.binding.stream);
  if (fatal) throw std::runtime_error("Qwen FP32: numeric admission failure " + std::to_string(fatal));
}

}

struct Fp32Encoder::Impl {
  Safetensors file;
  Config cfg;
  int device;
  std::size_t budget_bytes = 0;
  Resident resident;
  TextStates run(const Stack& stack, cudaStream_t stream, const std::atomic<bool>* cancel, const Fp32Trace& trace);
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
  impl_->resident.clear();
}

TextStates Fp32Encoder::encode(const Tokens& tokens, cudaStream_t stream, const std::atomic<bool>* cancel,
                               const Fp32Trace& trace) {
  check_clip(tokens, 0);
  Stack stack;
  MappedEmbeds embeds(impl_->cfg, impl_->file);
  append_token_rows(stack, tokens, impl_->cfg, embeds, {});
  return impl_->run(stack, stream, cancel, trace);
}

Prompt Fp32Encoder::encode(const Tokens& head, const Picture& sheet, const Tokens& clip, cudaStream_t stream,
                           const std::atomic<bool>* cancel, const Fp32Trace& trace) {
  const auto& cfg = impl_->cfg;
  check_sheet(cfg, sheet, head, clip);
  Stack stack;
  MappedEmbeds embeds(cfg, impl_->file);
  append_sheet_rows(stack, head, cfg, std::span(&sheet, 1), embeds, {});
  append_token_rows(stack, clip, cfg, embeds, {});
  Prompt out;
  out.tags = head.tags;
  out.tags.insert(out.tags.end(), clip.tags.begin(), clip.tags.end());
  out.keep.assign(stack.rows, 1);
  out.vision_rows = stack.vision;
  out.sheet_vision_count = int(stack.vision.size());
  out.states = impl_->run(stack, stream, cancel, trace);
  return out;
}

TextStates Fp32Encoder::Impl::run(const Stack& stack, cudaStream_t stream, const std::atomic<bool>* cancel,
                                  const Fp32Trace& trace) {
  gpu::DeviceGuard guard(device);

  cudaStreamCaptureStatus capture{};
  CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
  if (capture != cudaStreamCaptureStatusNone)
    throw std::invalid_argument("Qwen FP32: expected an eager stream on the encoder device");
  int owner = device;
  if (stream) CUDA_CHECK(cudaStreamGetDevice(stream, &owner));
  if (owner != device) throw std::invalid_argument("Qwen FP32: wrong stream device");
  ScopeGuard release{[&] { resident.clear(); }};
  const auto check_cancel = [&] {
    if (cancel && cancel->load(std::memory_order_acquire)) throw std::runtime_error("text encode cancelled");
  };
  const auto observe = [&](std::string_view name, int layer = -1, nn::Tensor<float> value = {}) {
    if (trace.observe) trace.observe(name, layer, value, stream);
  };
  check_cancel();
  const bool image = !stack.spans.empty();
  auto wm = Bump::measure();
  const auto planned = carve_weights(wm, file, cfg, nullptr, stream);
  auto measure = nn::Ctx::measure();
  const LmBuffers shape(measure, stack, cfg);
  forward(measure, cfg, planned[0], shape.hidden, nullptr, nullptr, {});
  const auto available = vram::usable_bytes(device, resident.weights.capacity() + resident.work.capacity(), budget_bytes);
  const std::size_t feature_bytes = stack.vision.size() * cfg.hidden * sizeof(float);
  const auto carry_bytes = feature_bytes * (cfg.deepstack_count + 1);
  const auto lm_bytes = wm.bytes() + measure.total_bytes();
  if (lm_bytes + carry_bytes > available) throw std::runtime_error("Qwen FP32: full resident TE exceeds VRAM plan");

  Arena carry;
  VisionFeatures<float> features;
  if (image) {
    const auto pieces = vision_copies(file, cfg);
    constexpr int ring_slots = 2;
    const auto slot_bytes = pieces.slot_bytes * ring_slots;
    const auto scratch_bytes = vision::measure<vision::Fp32>(stack.spans, 0, cfg);
    const auto stage_bytes = slot_bytes + scratch_bytes + LayerTable::k_align_bytes;
    if (stage_bytes + carry_bytes > available) throw std::runtime_error("Qwen FP32: Vision exceeds VRAM plan");
    resident.clear();
    carry.resize(carry_bytes);
    features.merged = reinterpret_cast<float*>(carry.at(0));
    for (int i = 0; i < cfg.deepstack_count; ++i)
      features.deepstack[i] = reinterpret_cast<float*>(carry.at((i + 1) * feature_bytes));
    Arena stage;
    stage.resize(stage_bytes);
    gpu::StreamSyncGuard sync(stream);
    PinnedUploader::DrainGuard drain(resident.uploader);
    const auto execution = begin_stage(reinterpret_cast<unsigned*>(stage.at(slot_bytes + scratch_bytes)), device, stream);
    vision::Fp32 backend{execution, cancel, &trace};
    Ring ring(pieces, ring_slots, stage.at(0), stream, &resident.uploader, trace.upload);
    observe("vision");
    ring.prefetch();
    vision::run(ring, cfg, vision_pieces, stack.spans, stage.at(slot_bytes), features, 0, stream, backend);
    finish_stage(execution);
    sync.dismiss();
    if (trace.on_stage_done) trace.on_stage_done();
    observe("vision_done");
  }
  check_cancel();
  observe("switch");
  Arena staged;
  std::vector<float> states(shape.hidden.numel());
  const std::vector<float> host_ones(cfg.hidden, 1.f);
  gpu::StreamSyncGuard sync(stream);
  PinnedUploader::DrainGuard drain(resident.uploader);
  if (!resident.weights.capacity()) {
    staged.resize(wm.bytes());
    auto bump = Bump::over(staged.at(0), staged.capacity());
    observe("upload");
    auto blocks = carve_weights(bump, file, cfg, &resident.uploader, stream, cancel);
    resident.uploader.drain();
    resident.weights = std::move(staged);
    resident.blocks = std::move(blocks);
    observe("uploaded");
  }
  resident.work.resize(measure.total_bytes());
  auto c = nn::Ctx::over(resident.work.at(0), resident.work.capacity(), stream);
  const LmBuffers b(c, stack, cfg);
  const auto execution = begin_stage(b.flags.data, device, stream);
  const auto upload = [&](auto dst, const auto& src) {
    if (dst.bytes()) CUDA_CHECK(cudaMemcpyAsync(dst.data, src.data(), dst.bytes(), cudaMemcpyHostToDevice, stream));
  };
  upload(b.ones, host_ones);
  upload(b.rotations, stack.rope);
  upload(b.embeds, stack.embeds);
  upload(b.text, stack.text);
  upload(b.vision, stack.vision);
  embed_rows(stack, cfg, b.hidden.data, b.embeds.data, b.text.data, b.vision.data, features, stream);
  observe("initial", -1, b.hidden);
  gpu::PaceWindow pace_window;
  for (int layer = 0; layer < cfg.layers; ++layer) {
    check_cancel();
    run_layer(layer, cfg, b.hidden.data, b.vision.data, int(stack.vision.size()), stream, [&] {
      forward(c, cfg, resident.blocks[layer], b.hidden, b.rotations.data, b.ones.data, execution);
      observe("lm", layer, b.hidden);
    }, [&](int tap) { return features.deepstack[tap]; });
    if (image && layer < cfg.deepstack_count) observe("post", layer, b.hidden);
    gpu::pace(stream);
  }
  CUDA_CHECK(cudaMemcpyAsync(states.data(), b.hidden.data, b.hidden.bytes(), cudaMemcpyDeviceToHost, stream));
  finish_stage(execution);
  sync.dismiss();
  if (trace.on_stage_done) trace.on_stage_done();
  observe("readback");
  check_cancel();
  TextStates result(std::move(states), stack.rows, cfg.hidden);
  if (!image) release.dismiss();
  return result;
}

}
