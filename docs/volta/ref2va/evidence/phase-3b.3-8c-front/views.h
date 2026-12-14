#include "models/h3/dit.h"
#include <iostream>
#include <iomanip>

extern "C" unsigned char* SHA256(const unsigned char*, std::size_t, unsigned char*);

namespace tela::model::probe {

inline void tensor(std::string key, const void* view, int rows, int cols, std::string_view dtype) {
  const auto bytes = std::size_t(rows) * cols * (dtype == "F32" ? 4 : dtype == "BF16" ? 2 : 1);
  std::vector<unsigned char> data(bytes);
  unsigned char digest[32]{};
  CUDA_CHECK(cudaMemcpy(data.data(), view, bytes, cudaMemcpyDeviceToHost));
  if (!SHA256(data.data(), bytes, digest)) throw std::runtime_error("SHA256");
  std::cout << "view " << key << ' ' << dtype << ' ' << rows << ' ' << cols << ' ' << bytes << ' ';
  for (auto v : digest) std::cout << std::hex << std::setfill('0') << std::setw(2) << int(v);
  std::cout << std::dec << '\n';
}

inline void projection(const std::string& key, const linear::Weight& w) {
  tensor(key + ".weight", w.codes, w.rows, w.cols, w.scale ? "I8" : "BF16");
  if (w.scale) tensor(key + ".weight_scale", w.scale, w.rows, 1, "F32");
  if (w.bias) tensor(key + ".bias", w.bias, w.rows, 1, "BF16");
}

inline void block(const std::string& key, const auto& b) {
  projection(key + "attn.qkv_proj", b.qkv);
  projection(key + "attn.out_proj", b.out);
  projection(key + "mlp.fc1", b.fc1);
  projection(key + "mlp.fc2", b.fc2);
  tensor(key + "norm1.weight", b.norm1, hidden, 1, "BF16");
  tensor(key + "norm2.weight", b.norm2, hidden, 1, "BF16");
  tensor(key + "attn.q_norm.weight", b.q_norm, head_dim, 1, "BF16");
  tensor(key + "attn.k_norm.weight", b.k_norm, head_dim, 1, "BF16");
}

inline void fixed(const Weights& w) {
  projection("condition_proj", w.condition);
  tensor("token_refiner.final_norm.weight", w.refiner_norm, hidden, 1, "BF16");
  tensor("video_patch_proj.weight", w.io.video_patch, hidden, video_in, "BF16");
  tensor("video_patch_proj.bias", w.io.video_patch_bias, hidden, 1, "F32");
  tensor("audio_patch_proj.weight", w.io.audio_patch, hidden, audio_in, "BF16");
  tensor("audio_patch_proj.bias", w.io.audio_patch_bias, hidden, 1, "F32");
  tensor("adaln_t_table", w.curve_table, curve_rows, curve_dim, "F32");
  tensor("rope.inv_freq", w.inv_freq, rope_freqs, 1, "F32");
  tensor("final_layer.norm.weight", w.head_norm, hidden, 1, "BF16");
  tensor("final_layer.adaln_proj.linear.weight", w.io.head_adaln, 2 * hidden, curve_dim, "BF16");
  tensor("final_layer.adaln_proj.linear.bias", w.io.head_adaln_bias, 2 * hidden, 1, "F32");
  tensor("final_layer.video_out.weight", w.head.video_w, video_in, hidden, "BF16");
  tensor("final_layer.video_out.bias", w.head.video_b, video_in, 1, "F32");
  tensor("final_layer.audio_out.weight", w.head.audio_w, audio_in, hidden, "BF16");
  tensor("final_layer.audio_out.bias", w.head.audio_b, audio_in, 1, "F32");
}

inline void main_block(int i, const Block& b) {
  const auto key = "blocks." + std::to_string(i) + ".";
  block(key, b);
  tensor(key + "adaln_proj.linear.weight", b.adaln, modalities * 6 * hidden, curve_dim, "BF16");
  tensor(key + "adaln_proj.linear.bias", b.adaln_bias, modalities * 6 * hidden, 1, "F32");
}

}
