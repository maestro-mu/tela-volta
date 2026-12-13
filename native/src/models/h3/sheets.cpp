#include "models/h3/sheets.h"

#include <stdexcept>

namespace tela::engine {

PrefixSheet fit_vision_sheet(const tela_picture& picture, const SheetGeometry& shape, int label_index) {
  const int w = shape.vision_width > 0 ? shape.vision_width : shape.width;
  const int h = shape.vision_height > 0 ? shape.vision_height : shape.height;
  return {w, h, label_index, vae::fit_sheet(picture.rgb, picture.width, picture.height, w, h)};
}

std::vector<Sheet> encode_sheets(std::span<const tela_picture> pictures, std::span<const SheetGeometry> shapes,
                                 vae::Encoder& encoder, Arena& arena, cudaStream_t stream,
                                 const std::atomic<bool>* cancel, std::size_t budget_bytes) {
  if (pictures.size() != shapes.size()) throw std::runtime_error("encode_sheets: sheet count does not match geometry");
  std::vector<Sheet> out;
  out.reserve(pictures.size());
  for (std::size_t i = 0; i < pictures.size(); ++i) {
    const auto& pic = pictures[i];
    const int w = shapes[i].width, h = shapes[i].height;
    const auto bytes = encoder.scratch_bytes(1, h, w);
    if (bytes > budget_bytes) throw std::runtime_error("video encoder exceeds VRAM budget");
    const auto rgb = vae::fit_sheet(pic.rgb, pic.width, pic.height, w, h);
    if (arena.capacity() < bytes) arena.resize(bytes);
    auto latent = encoder.encode(rgb.data(), 1, h, w, arena.at(0), arena.capacity(), stream, nullptr, cancel);
    out.push_back({std::move(latent), h / 16, w / 16, {}});
  }
  return out;
}

}
