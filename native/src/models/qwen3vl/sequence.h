#pragma once

#include "models/qwen3vl/qwen3vl_tokens.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace tela::text_encoder {

class EmbedReader {
 public:
  EmbedReader(const Config& cfg, const detail::EmbedMeta& meta, const Safetensors* file)
      : meta_(meta), hidden_(cfg.hidden) {
    if (meta.hidden != cfg.hidden || meta.vocab_rows != std::size_t(cfg.vocab))
      throw std::runtime_error("text encoder: embedding shape mismatch");
    if (file) {
      mapped_ = expect_tensor(*file, std::string(cfg.lm_root()) + "embed_tokens.weight",
                              meta.dtype, {cfg.vocab, cfg.hidden}).data;
    } else {
      stream_.open(meta_.shard_path, std::ios::binary);
      if (!stream_) throw std::runtime_error("text encoder: cannot open " + meta_.shard_path.string());
      if (meta_.dtype == Dtype::i8) i8_buf_.resize(std::size_t(hidden_));
    }
  }

  void append_row(std::int32_t token_id, std::vector<__nv_bfloat16>& dst) {
    if (token_id < 0 || static_cast<std::size_t>(token_id) >= meta_.vocab_rows)
      throw std::out_of_range("text encoder: token id out of embed_tokens range");
    const std::size_t row = static_cast<std::size_t>(token_id);
    const std::size_t at = dst.size();
    dst.resize(at + std::size_t(hidden_));
    auto read_bytes = [&](void* out, std::size_t row_bytes) {
      const std::uint64_t pos =
          static_cast<std::uint64_t>(meta_.offset_bytes) + static_cast<std::uint64_t>(row) * row_bytes;
      stream_.seekg(static_cast<std::streamoff>(pos));
      stream_.read(static_cast<char*>(out), static_cast<std::streamsize>(row_bytes));
      if (!stream_) throw std::runtime_error("text encoder: failed reading embed_tokens row");
    };
    if (meta_.dtype == Dtype::bf16) {
      const std::size_t row_bytes = std::size_t(hidden_) * sizeof(__nv_bfloat16);
      if (mapped_) std::memcpy(dst.data() + at, mapped_ + row * row_bytes, row_bytes);
      else read_bytes(dst.data() + at, row_bytes);
      return;
    }
    const std::int8_t* codes = mapped_ ? (reinterpret_cast<const std::int8_t*>(mapped_) + row * std::size_t(hidden_))
                                       : (read_bytes(i8_buf_.data(), std::size_t(hidden_)), i8_buf_.data());
    detail::dequant_embed_int8(codes, meta_.scales[row], dst.data() + at, hidden_);
  }

 private:
  const detail::EmbedMeta& meta_;
  int hidden_ = 0;
  const std::byte* mapped_ = nullptr;
  std::ifstream stream_;
  std::vector<std::int8_t> i8_buf_;
};

struct Stack {
  int prefix_rows = 0, rows = 0;
  std::vector<Span> spans;
  std::vector<std::int32_t> segments;
  std::vector<std::int32_t> text, vision;
  std::vector<__nv_bfloat16> embeds;
  std::vector<float2> rope;
  bool capture_saliency = false;
  int capture_prompt_begin = 0, capture_clip_rows = 0;
};

template <class OnVision, class OnText>
void walk_tokens(const Tokens& t, std::span<const std::uint8_t> vision_keep, OnVision&& on_vision, OnText&& on_text) {
  if (!vision_keep.empty() && vision_keep.size() != t.vision.size())
    throw std::runtime_error("text encoder: vision_keep size " + std::to_string(vision_keep.size()) +
                             " != vision tokens " + std::to_string(t.vision.size()));
  for (std::size_t r = 0, v = 0; r < t.ids.size(); ++r) {
    if (v < t.vision.size() && t.vision[v] == int(r)) {
      on_vision(r, vision_keep.empty() || vision_keep[v] != 0);
      ++v;
    } else {
      on_text(r);
    }
  }
}

template<class Reader>
void append_token_rows(Stack& s, const Tokens& t, const Config& cfg, Reader& embeds,
                       std::span<const std::uint8_t> vision_keep) {
  const int base = s.rows;
  const auto table = rope(t, cfg);
  const std::size_t pairs = std::size_t(cfg.head_dim / 2);
  int kept = 0;
  walk_tokens(
      t, vision_keep,
      [&](std::size_t r, bool keep) {
        if (!keep) {
          s.vision.push_back(-1);
          return;
        }
        s.vision.push_back(base + kept++);
        s.rope.insert(s.rope.end(), table.begin() + r * pairs, table.begin() + (r + 1) * pairs);
      },
      [&](std::size_t r) {
        s.text.push_back(base + kept++);
        embeds.append_row(t.ids[r], s.embeds);
        s.rope.insert(s.rope.end(), table.begin() + r * pairs, table.begin() + (r + 1) * pairs);
      });
  s.rows += kept;
}

template<class Reader>
void append_sheet_rows(Stack& s, const Tokens& t, const Config& cfg, std::span<const Picture> sheets,
                       Reader& embeds, std::span<const std::uint8_t> vision_keep) {
  append_token_rows(s, t, cfg, embeds, vision_keep);
  for (std::size_t g = 0; g < t.grids.size(); ++g) s.spans.push_back({sheets[g], sheets[g], t.grids[g]});
}

template<class Reader>
void append_clip_rows(Stack& s, const Tokens& t, const Config& cfg, const Clip& clip, Reader& embeds,
                      std::span<const std::uint8_t> vision_keep) {
  append_token_rows(s, t, cfg, embeds, vision_keep);
  std::size_t g = 0;
  for (const Video& video : clip.videos) {
    const std::size_t n = video.frames.size();
    for (std::size_t i = 0; i < n; i += 2, ++g)
      s.spans.push_back({video.frames[i], video.frames[std::min(i + 1, n - 1)], t.grids[g]});
  }
}

template<class Features>
void embed_rows(const Stack& s, const Config& cfg, float* hidden, const __nv_bfloat16* embeds,
                const std::int32_t* text, const std::int32_t* vision, const Features& out, cudaStream_t stream) {
  scatter(Scatter::copy, hidden, embeds, text, int(s.text.size()), cfg.hidden, stream);
  if (!s.vision.empty())
    scatter(Scatter::copy, hidden, out.merged, vision, int(s.vision.size()), cfg.hidden, stream);
}

template<class Forward, class Feature>
void run_layer(int layer, const Config& cfg, float* hidden, const std::int32_t* vision, int count,
               cudaStream_t stream, Forward&& forward, Feature&& feature) {
  forward();
  if (layer < cfg.deepstack_count && count)
    scatter(Scatter::add, hidden, feature(layer), vision, count, cfg.hidden, stream);
}

}
