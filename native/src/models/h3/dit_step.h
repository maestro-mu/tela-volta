#pragma once

#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/os.h"

#include <array>
#include <memory>

namespace tela::model {

struct StepNoiseStage {
  std::unique_ptr<Pinned> pinned;
  std::array<float*, 2> slots{};
  std::array<gpu::Event, 2> done{};
  std::array<bool, 2> busy{false, false};

  void init(std::size_t floats) {
    if (floats == 0) return;
    const std::size_t stride = round_up(floats, std::size_t(64));
    pinned = try_pin(2 * stride * sizeof(float), os::host_pin_headroom_bytes());
    if (!pinned || !pinned->is_pinned()) {
      pinned.reset();
      return;
    }
    done = {gpu::Event::create(), gpu::Event::create()};
    float* base = reinterpret_cast<float*>(pinned->data());
    slots[0] = base;
    slots[1] = base + stride;
  }

  ~StepNoiseStage() noexcept {
    if (!pinned) return;
    for (int i = 0; i < 2; ++i) {
      if (busy[i]) done[i].sync_nothrow();
    }
  }
};

}
