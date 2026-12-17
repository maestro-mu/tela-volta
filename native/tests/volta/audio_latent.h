#pragma once

#include "check.h"
#include "models/h3/config.h"
#include "tela/engine.h"

#include <algorithm>
#include <cmath>
#include <span>

namespace audio_latent {

inline std::span<const float> read(tela_engine* engine, int ticks) {
  const float* data = nullptr;
  std::size_t count = 0;
  int shape[4]{}, rank = 0;
  check::require(!tela_get_audio_latent(engine, &data, &count, shape, &rank) && data && rank == 3 &&
                 shape[0] == tela::model::audio_in && shape[1] == tela::model::audio_streams && shape[2] == ticks &&
                 !shape[3] && count == std::size_t(shape[0]) * shape[1] * shape[2] &&
                 std::all_of(data, data + count, [](float x) { return std::isfinite(x); }), "finite audio latent");
  return {data, count};
}

inline void require_empty(tela_engine* engine) {
  float sentinel = 0;
  const float* data = &sentinel;
  std::size_t count = 1;
  int shape[4]{1,1,1,1}, rank = 1;
  check::require(!tela_get_audio_latent(engine, &data, &count, shape, &rank) && !data && !count && !rank &&
                 std::all_of(std::begin(shape), std::end(shape), [](int n) { return n == 0; }), "stale audio latent");
  check::require(!tela_get_audio_latent(engine, &data, nullptr, nullptr, nullptr) && !data,
                 "audio latent optional output pointers may be null");
}

}
