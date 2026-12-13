#pragma once

#include "models/h3/stages.h"

#include <atomic>
#include <limits>

namespace tela::engine {

struct PrefixSheet {
  int width = 0, height = 0, label_index = 0;
  std::vector<std::uint8_t> rgb;
  bool operator==(const PrefixSheet&) const = default;
};

PrefixSheet fit_vision_sheet(const tela_picture& picture, const SheetGeometry& shape, int label_index);

std::vector<Sheet> encode_sheets(std::span<const tela_picture> pictures, std::span<const SheetGeometry> shapes,
                                 vae::Encoder& encoder, Arena& arena, cudaStream_t stream,
                                 const std::atomic<bool>* cancel = nullptr,
                                 std::size_t budget_bytes = std::numeric_limits<std::size_t>::max());

}
