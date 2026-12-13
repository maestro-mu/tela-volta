#include "models/h3/dit.h"
#include "models/h3/checkpoint.h"

#include <algorithm>

namespace tela::model {
namespace detail {

std::string strip_diffusion_prefix(std::string_view key) {
  constexpr std::string_view pfx = "diffusion_model.";
  return std::string(key.starts_with(pfx) ? key.substr(pfx.size()) : key);
}

std::string_view detect_root(const Safetensors& file) {
  return file.has("adaln_t_table") ? std::string_view("") : detail::root;
}

}

namespace {

void add_block_linears(std::vector<lora::Linear>& out, const std::string& prefix) {
  out.push_back({prefix + "attn.qkv_proj", 3 * heads * head_dim, hidden});
  out.push_back({prefix + "attn.out_proj", hidden, heads * head_dim});
  out.push_back({prefix + "mlp.fc1", 2 * ffn, hidden});
  out.push_back({prefix + "mlp.fc2", hidden, ffn});
}

}

H3Linears linears_for(bool has_audio, int pdd_steps, int pdd_audio_steps) {
  H3Linears h{};
  h.all.reserve(264);
  h.block_gemms_begin = 0;
  for (int block = 0; block < block_count; ++block)
    add_block_linears(h.all, "diffusion_model.blocks." + std::to_string(block) + ".");
  h.block_gemms_count = h.all.size() - h.block_gemms_begin;

  h.block_adalns_begin = h.all.size();
  for (int block = 0; block < block_count; ++block) {
    h.all.push_back({"diffusion_model.blocks." + std::to_string(block) + ".adaln_proj.linear",
                     6 * modalities * hidden, curve_dim, 0, lora::BranchKind::shadow_fold, true});
  }
  h.block_adalns_count = h.all.size() - h.block_adalns_begin;

  h.refiner_gemms_begin = h.all.size();
  for (int block = 0; block < refiner_block_count; ++block)
    add_block_linears(h.all, "diffusion_model.token_refiner.blocks." + std::to_string(block) + ".");
  h.refiner_gemms_count = h.all.size() - h.refiner_gemms_begin;

  h.condition_idx = h.all.size();
  h.all.push_back({"diffusion_model.condition_proj", hidden, text_dim, 0, lora::BranchKind::kernel, true});

  h.head_io_begin = h.all.size();
  h.all.push_back({"diffusion_model.video_patch_proj", hidden, video_in, 0, lora::BranchKind::shadow_fold, true});
  if (has_audio)
    h.all.push_back({"diffusion_model.audio_patch_proj", hidden, audio_in, 0, lora::BranchKind::shadow_fold, true});
  h.all.push_back({"diffusion_model.final_layer.adaln_proj.linear", 2 * hidden, curve_dim, 0,
                   lora::BranchKind::shadow_fold, true});
  const int v_steps = std::max(1, pdd_steps);
  h.all.push_back({"diffusion_model.final_layer.video_out", v_steps * video_in, hidden, video_in,
                   lora::BranchKind::shadow_fold, true});
  if (has_audio) {
    const int a_steps = std::max(1, pdd_audio_steps);
    h.all.push_back({"diffusion_model.final_layer.audio_out", a_steps * audio_in, hidden, audio_in,
                     lora::BranchKind::shadow_fold, true});
  }
  h.head_io_count = h.all.size() - h.head_io_begin;
  return h;
}

}
