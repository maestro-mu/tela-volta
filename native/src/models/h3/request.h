#pragma once

#include "models/h3/dit.h"

#include <filesystem>

namespace tela::engine::request {

model::Request read(const std::filesystem::path& file, bool reject_unknown = false);
void write(const model::Request& request, const std::filesystem::path& file);

}
