#pragma once

#include "kernels/linear/compat/a16.h"
#include "kernels/common/regions.h"

#include <array>

namespace tela::linear::compat::w4 {

inline constexpr int group = 256, i16e_group = 16, rank = 32;
inline constexpr int walsh = 1;

struct Status {
  unsigned *operation, *fatal, *warnings;
};

struct Regions {
  std::array<kernels::Region, 6> views;
  auto begin() const { return views.begin(); }
  auto end() const { return views.end() - (views.back().bytes == 0); }
};

Regions regions(const Weight& w);
std::size_t scratch_bytes(a16::Plan plan);
void multiply(a16::Plan plan, const Weight& weight, a16::Binding binding, const float* x, float* y,
              Status status, void* scratch, std::size_t bytes, Trace trace = {});

}
