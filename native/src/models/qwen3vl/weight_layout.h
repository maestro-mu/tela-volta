#pragma once

#include "models/qwen3vl/qwen3vl.h"
#include "core/math.h"
#include "models/common/checkpoint.h"

namespace tela::text_encoder::detail {

struct Job {
  std::byte* to;
  const std::byte* from;
  std::size_t bytes;
};

class Placer {
  static constexpr std::size_t k_align = LayerTable::k_align_bytes;

 public:
  Placer(std::vector<std::byte*> bases, const Safetensors* checkpoint = nullptr)
      : bases_(std::move(bases)), ends_(bases_.size(), 0), checkpoint_(checkpoint), copies_(bases_.size()) {}

  std::byte* operator()(int slot, const std::string& name, std::size_t bytes, Dtype dtype,
                        std::initializer_list<std::int64_t> shape) {
    return place_at(slot, round_up(ends_[slot], k_align), name, bytes, dtype, shape);
  }

  std::byte* append(int slot, const std::string& name, std::size_t bytes, Dtype dtype,
                    std::initializer_list<std::int64_t> shape) {
    return place_at(slot, ends_[slot], name, bytes, dtype, shape);
  }

  std::byte* reserve(int slot, std::size_t bytes) {
    const std::size_t at = round_up(ends_[slot], k_align);
    ends_[slot] = at + bytes;
    return bases_[slot] ? bases_[slot] + at : nullptr;
  }

  std::byte* reserve_cont(int slot, std::size_t bytes) {
    const std::size_t at = ends_[slot];
    ends_[slot] = at + bytes;
    return bases_[slot] ? bases_[slot] + at : nullptr;
  }

  const Safetensors* checkpoint() const { return checkpoint_; }
  std::size_t end(int slot) const { return ends_[slot]; }
  const std::vector<Job>& jobs() const { return jobs_; }
  std::vector<std::vector<Copy>> take_copies() { return std::move(copies_); }

 private:
  std::byte* place_at(int slot, std::size_t at, const std::string& name, std::size_t bytes, Dtype dtype,
                      std::initializer_list<std::int64_t> shape) {
    ends_[slot] = at + bytes;
    std::byte* to = bases_[slot] ? bases_[slot] + at : nullptr;
    if (checkpoint_) {
      const TensorView& tensor = expect_tensor(*checkpoint_, name, dtype, shape);
      if (to) {
        jobs_.push_back({to, tensor.data, bytes});
      } else {
        auto& list = copies_[slot];
        if (!list.empty() && list.back().host + list.back().bytes == tensor.data &&
            list.back().offset + list.back().bytes == at)
          list.back().bytes += bytes;
        else
          list.push_back({tensor.data, at, bytes});
      }
    }
    return to;
  }

  std::vector<std::byte*> bases_;
  std::vector<std::size_t> ends_;
  const Safetensors* checkpoint_;
  std::vector<Job> jobs_;
  std::vector<std::vector<Copy>> copies_;
};

inline const __nv_bfloat16* bf16s(Placer& at, int slot, const std::string& name, std::size_t count) {
  return reinterpret_cast<const __nv_bfloat16*>(
      at(slot, name, count * sizeof(__nv_bfloat16), Dtype::bf16, {std::int64_t(count)}));
}

inline const __nv_bfloat16* bf16s_append(Placer& at, int slot, const std::string& name, std::size_t count) {
  return reinterpret_cast<const __nv_bfloat16*>(
      at.append(slot, name, count * sizeof(__nv_bfloat16), Dtype::bf16, {std::int64_t(count)}));
}

template <class LayerT>
void walk_lm_norms(Placer& at, int slot, const std::string& p, const Config& cfg, LayerT& l) {
  l.ln1 = bf16s(at, slot, p + "input_layernorm.weight", std::size_t(cfg.hidden));
  l.ln2 = bf16s(at, slot, p + "post_attention_layernorm.weight", std::size_t(cfg.hidden));
  if (cfg.has_qk_norm) {
    l.q_norm = bf16s(at, slot, p + "self_attn.q_norm.weight", std::size_t(cfg.head_dim));
    l.k_norm = bf16s(at, slot, p + "self_attn.k_norm.weight", std::size_t(cfg.head_dim));
  }
}

struct DenseFormats {
  linear::Format qkv, gate_up, o, down;
  explicit DenseFormats(linear::Format format = linear::Format::int8)
      : qkv(format), gate_up(format), o(format), down(format) {}
};

template <class LayerT>
void walk_layer_tail(Placer& at, int slot, const std::string& p, const Config& cfg, LayerT& l,
                     const DenseFormats& formats = DenseFormats{}) {
  const int q = cfg.q_dim(), kv = cfg.kv_dim();
  const std::string a = p + "self_attn.", m = p + "mlp.";
  const auto scales = [&](const std::string& name, int rows, bool cont) {
    const std::size_t bytes = std::size_t(rows) * sizeof(float);
    return reinterpret_cast<float*>(cont ? at.append(slot, name + ".weight_scale", bytes, Dtype::f32, {rows, 1})
                                         : at(slot, name + ".weight_scale", bytes, Dtype::f32, {rows, 1}));
  };
  if (formats.qkv == linear::Format::int8) {
    l.qkv.scale = scales(a + "q_proj", q, false);
    scales(a + "k_proj", kv, true);
    scales(a + "v_proj", kv, true);
  }
  if (formats.gate_up == linear::Format::int8) {
    l.gate_up.scale = scales(m + "gate_proj", cfg.ffn, false);
    scales(m + "up_proj", cfg.ffn, true);
  }
  if (formats.o == linear::Format::int8) l.o.scale = scales(a + "o_proj", cfg.hidden, false);
  if (formats.down == linear::Format::int8) l.down.scale = scales(m + "down_proj", cfg.hidden, false);
  walk_lm_norms(at, slot, p, cfg, l);
}

inline Layer walk_dense_layer(Placer& at, int slot, const std::string& p, const Config& cfg,
                              DenseFormats& formats, const Safetensors* stored = nullptr) {
  const int q = cfg.q_dim(), kv = cfg.kv_dim();
  const std::string a = p + "self_attn.", m = p + "mlp.";
  const auto mat = [&](linear::Format& format, const std::string& name, int rows, int cols, bool cont) {
    if (stored) {
      const auto actual = checkpoint::linear_format(*stored, name, rows, cols);
      if (cont && actual != format) throw std::runtime_error("Qwen FP32: mixed fused projection formats");
      format = actual;
    }
    const auto dtype = format == linear::Format::bf16 ? Dtype::bf16 : Dtype::i8;
    const std::size_t bytes = std::size_t(rows) * cols * (dtype == Dtype::bf16 ? sizeof(__nv_bfloat16) : 1);
    return cont ? at.append(slot, name + ".weight", bytes, dtype, {rows, cols})
                : at(slot, name + ".weight", bytes, dtype, {rows, cols});
  };
  Layer l;
  l.qkv = {.rows = cfg.qkv_rows(), .cols = cfg.hidden};
  l.gate_up = {.rows = 2 * cfg.ffn, .cols = cfg.hidden};
  l.o = {.rows = cfg.hidden, .cols = q};
  l.down = {.rows = cfg.hidden, .cols = cfg.ffn};
  l.qkv.codes = mat(formats.qkv, a + "q_proj", q, cfg.hidden, false);
  mat(formats.qkv, a + "k_proj", kv, cfg.hidden, true);
  mat(formats.qkv, a + "v_proj", kv, cfg.hidden, true);
  l.gate_up.codes = mat(formats.gate_up, m + "gate_proj", cfg.ffn, cfg.hidden, false);
  mat(formats.gate_up, m + "up_proj", cfg.ffn, cfg.hidden, true);
  l.o.codes = mat(formats.o, a + "o_proj", cfg.hidden, q, false);
  l.down.codes = mat(formats.down, m + "down_proj", cfg.hidden, cfg.ffn, false);
  walk_layer_tail(at, slot, p, cfg, l, formats);
  if (cfg.has_qkv_bias) {
    l.qkv.bias = bf16s(at, slot, a + "q_proj.bias", std::size_t(q));
    bf16s_append(at, slot, a + "k_proj.bias", std::size_t(kv));
    bf16s_append(at, slot, a + "v_proj.bias", std::size_t(kv));
  }
  return l;
}

template<Dtype W>
Layer walk_dense_layer(Placer& at, int slot, const std::string& p, const Config& cfg) {
  static_assert(W == Dtype::i8 || W == Dtype::bf16);
  DenseFormats formats(W == Dtype::bf16 ? linear::Format::bf16 : linear::Format::int8);
  return walk_dense_layer(at, slot, p, cfg, formats);
}

Vision walk_vision(Placer& at, const Config& cfg, int v_pieces);
bool is_32b_vision_layout(const Config& cfg) noexcept;

template<class Walk>
void walk_host_layers(Placer& at, const Config& cfg, int v_pieces, Walk walk) {
  if (v_pieces > 0) walk_vision(at, cfg, v_pieces);
  const std::string lm = std::string(cfg.lm_root()) + "layers.";
  for (int i = 0; i < cfg.layers; ++i)
    walk(at, v_pieces + i, lm + std::to_string(i) + ".");
}

}
