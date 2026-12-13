#include "models/qwen3vl/vision.h"
#include "models/qwen3vl/weight_layout.h"

namespace tela::text_encoder {
namespace detail {
namespace {

linear::Weight bf16_linear(Placer& at, int slot, const std::string& name, int rows, int cols) {
  linear::Weight w{.rows = rows, .cols = cols};
  w.codes = at(slot, name + ".weight", std::size_t(rows) * cols * sizeof(__nv_bfloat16), Dtype::bf16, {rows, cols});
  w.bias = bf16s(at, slot, name + ".bias", std::size_t(rows));
  return w;
}

Merger walk_merger(Placer& at, int slot, const std::string& p, const Config& cfg, int norm_width) {
  const int mcols = cfg.merged_cols();
  return {bf16_linear(at, slot, p + "linear_fc1", mcols, mcols),
          bf16_linear(at, slot, p + "linear_fc2", cfg.hidden, mcols),
          bf16s(at, slot, p + "norm.weight", std::size_t(norm_width)),
          bf16s(at, slot, p + "norm.bias", std::size_t(norm_width))};
}

}

Vision walk_vision(Placer& at, const Config& cfg, int v_pieces) {
  Vision v;
  if (v_pieces <= 0 || !cfg.has_vision()) return v;
  const std::string vis(cfg.visual_root());
  const std::vector<VisionStage> sched = vision_schedule(cfg, v_pieces);
  const int vh = cfg.vision_hidden;
  const int pcols = cfg.patch_cols();
  const int mcols = cfg.merged_cols();

  v.patch = {.rows = vh, .cols = pcols};
  v.patch.codes = at(0, vis + "patch_embed.proj.weight", std::size_t(vh) * pcols * sizeof(__nv_bfloat16), Dtype::bf16,
                     {vh, 3, cfg.temporal_patch, cfg.patch_size, cfg.patch_size});
  v.patch.bias = bf16s(at, 0, vis + "patch_embed.proj.bias", std::size_t(vh));
  v.pos = reinterpret_cast<const __nv_bfloat16*>(
      at(0, vis + "pos_embed.weight", std::size_t(cfg.pos_grid) * cfg.pos_grid * vh * sizeof(__nv_bfloat16),
         Dtype::bf16, {std::int64_t(cfg.pos_grid) * cfg.pos_grid, vh}));

  v.blocks.resize(std::size_t(cfg.vision_blocks));
  auto place_block = [&](int slot, int b) {
    const std::string p = vis + "blocks." + std::to_string(b) + ".";
    VisionBlock& block = v.blocks[std::size_t(b)];
    block.qkv = bf16_linear(at, slot, p + "attn.qkv", 3 * vh, vh);
    block.proj = bf16_linear(at, slot, p + "attn.proj", vh, vh);
    block.fc1 = bf16_linear(at, slot, p + "mlp.linear_fc1", cfg.vision_ffn, vh);
    block.fc2 = bf16_linear(at, slot, p + "mlp.linear_fc2", vh, cfg.vision_ffn);
    block.norm1_w = bf16s(at, slot, p + "norm1.weight", std::size_t(vh));
    block.norm1_b = bf16s(at, slot, p + "norm1.bias", std::size_t(vh));
    block.norm2_w = bf16s(at, slot, p + "norm2.weight", std::size_t(vh));
    block.norm2_b = bf16s(at, slot, p + "norm2.bias", std::size_t(vh));
  };

  for (int piece = 0; piece < int(sched.size()); ++piece) {
    const VisionStage& st = sched[std::size_t(piece)];
    for (int b = st.pre_begin; b < st.pre_end; ++b) place_block(piece, b);
    if (st.ds_tap >= 0 && st.ds_tap < cfg.deepstack_count) {
      v.deepstack[std::size_t(st.ds_tap)] =
          walk_merger(at, piece, vis + "deepstack_merger_list." + std::to_string(st.ds_tap) + ".", cfg, mcols);
    }
    for (int b = st.post_begin; b < st.post_end; ++b) place_block(piece, b);
    if (st.emit_final) v.merger = walk_merger(at, piece, vis + "merger.", cfg, vh);
  }
  return v;
}

bool is_32b_vision_layout(const Config& cfg) noexcept {
  return cfg.vision_blocks == 27 && cfg.deepstack_count == 3 && cfg.deepstack_blocks[0] == 8 &&
         cfg.deepstack_blocks[1] == 16 && cfg.deepstack_blocks[2] == 24;
}

}

std::vector<VisionStage> vision_schedule(const Config& cfg, int v_pieces) {
  if (v_pieces <= 0 || !cfg.has_vision()) return {};
  if (cfg.deepstack_count < 0 || cfg.deepstack_count > int(cfg.deepstack_blocks.size()) ||
      cfg.deepstack_count > cfg.layers)
    throw std::invalid_argument("vision_schedule: invalid DeepStack count");
  for (int i = 0; i < cfg.deepstack_count; ++i) {
    const int tap = cfg.deepstack_blocks[i];
    if (tap < 0 || tap >= cfg.vision_blocks || (i && tap <= cfg.deepstack_blocks[i - 1]))
      throw std::invalid_argument("vision_schedule: unordered or out-of-range DeepStack tap");
  }
  if (v_pieces == k_vision_pieces_w4 && detail::is_32b_vision_layout(cfg)) {
    return {
        {0, 8, -1, 0, 0, false},
        {8, 9, 0, 9, 13, false},
        {13, 17, 1, 17, 18, false},
        {18, 25, -1, 0, 0, false},
        {25, 25, 2, 25, 27, true},
    };
  }
  if (v_pieces == vision_pieces && cfg.deepstack_count == 3) {
    return {
        {0, cfg.deepstack_blocks[0] + 1, 0, 0, 0, false},
        {cfg.deepstack_blocks[0] + 1, cfg.deepstack_blocks[1] + 1, 1, 0, 0, false},
        {cfg.deepstack_blocks[1] + 1, cfg.deepstack_blocks[2] + 1, 2, cfg.deepstack_blocks[2] + 1, cfg.vision_blocks,
         true},
    };
  }
  if (v_pieces == vision_pieces && cfg.deepstack_count == 0) {
    const int b1 = cfg.vision_blocks / 3;
    const int b2 = (2 * cfg.vision_blocks) / 3;
    return {
        {0, b1, -1, 0, 0, false},
        {b1, b2, -1, 0, 0, false},
        {b2, cfg.vision_blocks, -1, 0, 0, true},
    };
  }
  throw std::invalid_argument("vision_schedule: unsupported vision piece count " + std::to_string(v_pieces));
}

Vision vision_at(std::span<const std::byte* const> slot_ptrs, const Config& cfg) {
  const int n = int(slot_ptrs.size());
  std::vector<std::byte*> bases(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) bases[std::size_t(i)] = const_cast<std::byte*>(slot_ptrs[std::size_t(i)]);
  detail::Placer view(std::move(bases));
  return walk_vision(view, cfg, n);
}

Vision vision_at(const std::byte* v0, const std::byte* v1, const std::byte* v2, const Config& cfg) {
  const std::byte* const ptrs[3] = {v0, v1, v2};
  return vision_at(ptrs, cfg);
}

void patchify(std::span<const Span> spans, const Config& cfg, void* rgb_scratch, float* out, cudaStream_t stream) {
  auto* stage = static_cast<std::uint8_t*>(rgb_scratch);
  const int pcols = cfg.patch_cols();
  int offset = 0;
  for (const Span& s : spans) {
    const std::size_t bytes0 = vision::rgb_bytes(s.first);
    CUDA_CHECK(cudaMemcpyAsync(stage, s.first.rgb, bytes0, cudaMemcpyHostToDevice, stream));
    const std::uint8_t* rgb1 = stage;
    if (!vision::same_picture(s.first, s.second)) {
      std::uint8_t* stage1 = stage + round_up(bytes0, vision::k_align);
      CUDA_CHECK(cudaMemcpyAsync(stage1, s.second.rgb, vision::rgb_bytes(s.second), cudaMemcpyHostToDevice, stream));
      rgb1 = stage1;
    }
    vision_ops::patchify_span(stage, s.first.h, s.first.w, rgb1, s.second.h, s.second.w, s.grid.h, s.grid.w,
                              cfg.patch_size, cfg.temporal_patch, cfg.spatial_merge,
                              out + std::size_t(offset) * pcols, stream);
    offset += s.grid.h * s.grid.w;
  }
}

}
