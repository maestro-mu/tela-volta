#pragma once

#include "core/check.h"
#include "core/math.h"
#include "kernels/norm/norm.h"
#include "models/qwen3vl/kernels/qwen3vl_kernels.h"
#include "nn/ctx.h"
#include "nn/norm.h"

#include <algorithm>

namespace tela::text_encoder::vision {

inline constexpr std::size_t k_align = LayerTable::k_align_bytes;

inline std::size_t rgb_bytes(const Picture& p) { return std::size_t(p.h) * p.w * 3; }

inline bool same_picture(const Picture& a, const Picture& b) { return a.rgb == b.rgb && a.h == b.h && a.w == b.w; }

inline std::size_t max_rgb_stage(std::span<const Span> spans) {
  std::size_t peak = 0;
  for (const Span& s : spans) {
    const std::size_t bytes =
        round_up(rgb_bytes(s.first), k_align) +
        (same_picture(s.first, s.second) ? 0 : round_up(rgb_bytes(s.second), k_align));
    peak = std::max(peak, bytes);
  }
  return peak;
}

struct SpanChunk {
  std::size_t span_begin = 0, span_count = 0;
  int patch_begin = 0, patches = 0;
  int merged_begin = 0;
  std::size_t seg_offset = 0;
};

inline std::vector<SpanChunk> partition_spans(std::span<const Span> spans, int max_chunk_patches, int spatial_merge) {
  std::vector<SpanChunk> chunks;
  std::size_t seg_off = 0;
  int patch_off = 0;
  std::size_t i = 0;
  const int m2 = spatial_merge * spatial_merge;
  while (i < spans.size()) {
    SpanChunk c;
    c.span_begin = i;
    c.patch_begin = patch_off;
    c.merged_begin = patch_off / m2;
    c.seg_offset = seg_off;
    while (i < spans.size()) {
      const int p = spans[i].grid.h * spans[i].grid.w;
      if (c.span_count > 0 && max_chunk_patches > 0 && c.patches + p > max_chunk_patches) break;
      c.patches += p;
      ++c.span_count;
      ++i;
    }
    patch_off += c.patches;
    seg_off += c.span_count + 1;
    chunks.push_back(c);
  }
  return chunks;
}

struct VisionScratch {
  nn::Tensor<float> x{};
  nn::Tensor<float2> rope{};
  nn::Tensor<std::int32_t> segs{};
  nn::Tensor<int2> grids{};
  nn::Workspace rgb{};
  int work_patches = 0;
};

inline VisionScratch alloc_vision_scratch(nn::Ctx& c, const Config& cfg, std::span<const Span> spans,
                                   std::span<const SpanChunk> chunks) {
  VisionScratch vs;
  int total_patches = 0;
  for (const SpanChunk& ch : chunks) {
    total_patches += ch.patches;
    vs.work_patches = std::max(vs.work_patches, ch.patches);
  }
  vs.x = c.alloc<float>(total_patches, cfg.vision_hidden);
  vs.rope = c.alloc<float2>(vs.work_patches, cfg.vision_head_dim / 2);
  vs.segs = c.alloc<std::int32_t>(1, int(spans.size() + chunks.size()));
  vs.grids = c.alloc<int2>(1, int(spans.size()));
  vs.rgb = c.alloc_ws(max_rgb_stage(spans));
  return vs;
}

template<class Backend>
nn::Tensor<float> project(nn::Ctx& c, nn::Tensor<const float> x, const linear::Weight& w, Backend& backend) {
  auto y = c.alloc<float>(x.rows, w.rows);
  backend.linear_into(c, x, w, y);
  return y;
}

template<class Backend>
void run_vision_block(nn::Ctx& c, const Config& cfg, const VisionBlock& blk, nn::Tensor<float> x, const float2* rope,
                      const std::int32_t* segs, int span_count, Backend& backend) {
  {
    auto sc = c.scope();
    // QKV consumes the normalized input before attention overwrites it on the same stream.
    auto attended = nn::LayerNorm<float, __nv_bfloat16>{blk.norm1_w, blk.norm1_b, k_vision_eps}(c, x);
    {
      auto qkv_sc = c.scope();
      auto qkv = project(c, attended, blk.qkv, backend);
      backend.attention(c, cfg, qkv, attended, rope, segs, span_count);
    }
    auto proj = project(c, attended, blk.proj, backend);
    if (!c.is_measuring()) vision_ops::add_residual(x.data, proj.data, x.numel(), c.stream);
  }
  {
    auto sc = c.scope();
    auto normed = nn::LayerNorm<float, __nv_bfloat16>{blk.norm2_w, blk.norm2_b, k_vision_eps}(c, x);
    auto h = project(c, normed, blk.fc1, backend);
    if (!c.is_measuring()) norm::gelu_tanh(h.data, h.numel(), c.stream);
    backend.linear_into(c, h, blk.fc2, normed);
    if (!c.is_measuring()) vision_ops::add_residual(x.data, normed.data, x.numel(), c.stream);
  }
}

template<class Backend>
void run_merger(nn::Ctx& c, const Config& cfg, const Merger& m, nn::Tensor<const float> x, int norm_width,
                typename Backend::Output* out, Backend& backend) {
  auto sc = c.scope();
  if (!c.is_measuring()) backend.observe("merge_begin", -1, {});
  const int m2 = cfg.spatial_merge * cfg.spatial_merge;
  const int mcols = cfg.merged_cols();
  const int merged_rows = x.rows / m2;
  const int norm_rows = (norm_width == mcols) ? merged_rows : x.rows;
  auto normed = nn::LayerNorm<float, __nv_bfloat16>{m.norm_w, m.norm_b, k_vision_eps}(
      c, x.view_as<const float>(norm_rows, norm_width));
  auto h = project(c, nn::Tensor<const float>(normed).view_as<const float>(merged_rows, mcols), m.fc1, backend);
  if (!c.is_measuring()) norm::gelu_exact(h.data, h.numel(), c.stream);
  auto y = project(c, h, m.fc2, backend);
  if (!c.is_measuring()) backend.store(y, out, c.stream);
}

template<class Backend>
void embed_vision_patches(nn::Ctx& c, const Config& cfg, const Vision& v, nn::Tensor<const float> patches,
                          nn::Tensor<float> x, const std::int32_t* segs, const int2* grids, int span_count,
                          Backend& backend) {
  auto sc = c.scope();
  if (!c.is_measuring()) backend.observe("patch_begin", -1, {});
  auto patch_out = project(c, patches, v.patch, backend);
  if (!c.is_measuring()) {
    backend.observe("patch", -1, patch_out);
    vision_ops::add_pos_embed(patch_out.data, v.pos, segs, grids, span_count, x.rows, cfg.vision_hidden, cfg.pos_grid,
                              cfg.spatial_merge, x.data, c.stream);
  }
}

template<class Backend>
std::size_t measure(std::span<const Span> spans, int max_chunk_patches, const Config& cfg) {
  if (spans.empty() || !cfg.has_vision()) return 0;
  const std::vector<SpanChunk> chunks = partition_spans(spans, max_chunk_patches, cfg.spatial_merge);
  nn::Ctx c = nn::Ctx::measure();
  Backend backend;
  backend.reserve(c, cfg);
  const VisionScratch vs = alloc_vision_scratch(c, cfg, spans, chunks);
  const nn::Tensor<float> x_chunk = vs.x.slice(0, vs.work_patches);

  Vision v{};
  v.patch = {.rows = cfg.vision_hidden, .cols = cfg.patch_cols()};
  v.blocks.resize(1);
  v.blocks[0].qkv = {.rows = 3 * cfg.vision_hidden, .cols = cfg.vision_hidden};
  v.blocks[0].proj = {.rows = cfg.vision_hidden, .cols = cfg.vision_hidden};
  v.blocks[0].fc1 = {.rows = cfg.vision_ffn, .cols = cfg.vision_hidden};
  v.blocks[0].fc2 = {.rows = cfg.vision_hidden, .cols = cfg.vision_ffn};
  v.deepstack[0].fc1 = {.rows = cfg.merged_cols(), .cols = cfg.merged_cols()};
  v.deepstack[0].fc2 = {.rows = cfg.hidden, .cols = cfg.merged_cols()};
  v.merger.fc1 = {.rows = cfg.merged_cols(), .cols = cfg.merged_cols()};
  v.merger.fc2 = {.rows = cfg.hidden, .cols = cfg.merged_cols()};

  {
    auto patch_sc = c.scope();
    auto patches_buf = c.alloc<float>(vs.work_patches, cfg.patch_cols());
    embed_vision_patches(c, cfg, v, patches_buf, x_chunk, nullptr, nullptr, 0, backend);
  }
  run_vision_block(c, cfg, v.blocks[0], x_chunk, nullptr, nullptr, 0, backend);
  if (cfg.deepstack_count > 0) run_merger(c, cfg, v.deepstack[0], x_chunk, cfg.merged_cols(), nullptr, backend);
  run_merger(c, cfg, v.merger, x_chunk, cfg.vision_hidden, nullptr, backend);
  return c.total_bytes();
}

template<class Backend>
void run(Ring& ring, const Config& cfg, int v_pieces, std::span<const Span> spans, void* scratch,
                       const VisionFeatures<typename Backend::Output>& out, int max_chunk_patches, cudaStream_t stream, Backend& backend) {
  const std::vector<VisionStage> schedule = vision_schedule(cfg, v_pieces);
  if (spans.empty()) {
    for (int p = 0; p < v_pieces; ++p) {
      auto guard = ring.lease(p);
      guard.release();
    }
    return;
  }

  const std::vector<SpanChunk> chunks = partition_spans(spans, max_chunk_patches, cfg.spatial_merge);
  nn::Ctx c = nn::Ctx::over(scratch, measure<Backend>(spans, max_chunk_patches, cfg), stream);
  backend.reserve(c, cfg);
  const VisionScratch vs = alloc_vision_scratch(c, cfg, spans, chunks);

  std::vector<std::int32_t> all_segs;
  all_segs.reserve(spans.size() + chunks.size());
  std::vector<int2> all_grids(spans.size());
  for (const SpanChunk& ch : chunks) {
    std::int32_t off = 0;
    all_segs.push_back(0);
    for (std::size_t j = 0; j < ch.span_count; ++j) {
      const Span& s = spans[ch.span_begin + j];
      off += s.grid.h * s.grid.w;
      all_segs.push_back(off);
      all_grids[ch.span_begin + j] = make_int2(s.grid.h, s.grid.w);
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(vs.segs.data, all_segs.data(), all_segs.size() * sizeof(std::int32_t),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(vs.grids.data, all_grids.data(), all_grids.size() * sizeof(int2),
                             cudaMemcpyHostToDevice, stream));

  const bool single_chunk = chunks.size() == 1;
  auto single_patch_sc = c.scope();
  auto single_patches = single_chunk ? c.alloc<float>(vs.work_patches, cfg.patch_cols()) : nn::Tensor<float>{};
  if (single_chunk) {
    backend.observe("preprocess", -1, {});
    patchify(spans, cfg, vs.rgb.data, single_patches.data, stream);
    backend.observe("pixels", -1, single_patches);
    vision_ops::build_rope(vs.segs.data, vs.grids.data, int(spans.size()), vs.work_patches, cfg.vision_head_dim,
                           cfg.spatial_merge, vs.rope.data, stream);
  }

  std::vector<const std::byte*> slot_ptrs(static_cast<std::size_t>(v_pieces));
  for (int p = 0; p < v_pieces; ++p) slot_ptrs[std::size_t(p)] = ring.slot(p);
  const Vision v = vision_at(slot_ptrs, cfg);

  for (int piece = 0; piece < int(schedule.size()); ++piece) {
    const VisionStage& st = schedule[std::size_t(piece)];
    auto guard = ring.lease(piece);
    for (const SpanChunk& ch : chunks) {
      const auto x_chunk = vs.x.slice(ch.patch_begin, ch.patches);
      const std::int32_t* segs_c = vs.segs.data + ch.seg_offset;
      const int2* grids_c = vs.grids.data + ch.span_begin;
      if (!single_chunk) {
        vision_ops::build_rope(segs_c, grids_c, int(ch.span_count), ch.patches, cfg.vision_head_dim, cfg.spatial_merge,
                               vs.rope.data, stream);
      }
      if (piece == 0) {
        if (single_chunk) {
          embed_vision_patches(c, cfg, v, single_patches, x_chunk, segs_c, grids_c, int(ch.span_count), backend);
          single_patch_sc.rewind();
        } else {
          auto patch_sc = c.scope();
          auto patches_buf = c.alloc<float>(ch.patches, cfg.patch_cols());
          patchify(spans.subspan(ch.span_begin, ch.span_count), cfg, vs.rgb.data, patches_buf.data, stream);
          embed_vision_patches(c, cfg, v, patches_buf, x_chunk, segs_c, grids_c, int(ch.span_count), backend);
        }
      }
      if (piece == 0) backend.observe("positioned", -1, x_chunk);
      const auto block = [&](int i) {
        backend.observe("block_begin", i, {});
        run_vision_block(c, cfg, v.blocks[std::size_t(i)], x_chunk, vs.rope.data, segs_c, int(ch.span_count), backend);
        backend.observe("block", i, x_chunk);
      };
      for (int i = st.pre_begin; i < st.pre_end; ++i) block(i);
      if (st.ds_tap >= 0 && st.ds_tap < cfg.deepstack_count) {
        run_merger(c, cfg, v.deepstack[std::size_t(st.ds_tap)], x_chunk, cfg.merged_cols(),
                   out.deepstack[std::size_t(st.ds_tap)] + std::size_t(ch.merged_begin) * cfg.hidden, backend);
      }
      for (int i = st.post_begin; i < st.post_end; ++i) block(i);
      if (st.emit_final) {
        run_merger(c, cfg, v.merger, x_chunk, cfg.vision_hidden,
                   out.merged + std::size_t(ch.merged_begin) * cfg.hidden, backend);
      }
    }
    guard.release();
  }
}

}
