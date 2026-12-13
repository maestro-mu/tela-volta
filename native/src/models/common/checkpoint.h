#pragma once

#include "core/safetensors.h"
#include "kernels/linear/linear.h"

namespace tela::checkpoint {
enum class Schema { exact, convrot };
linear::Format linear_format(const Safetensors& file, const std::string& stem, int rows, int cols,
                             Schema schema = Schema::exact);
}
