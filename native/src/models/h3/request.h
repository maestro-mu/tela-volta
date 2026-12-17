#pragma once

#include "models/h3/dit.h"

#include <filesystem>

namespace tela::engine::request {

model::Request read(const std::filesystem::path& file, bool reject_unknown = false);
void write(const model::Request& request, const std::filesystem::path& file);
model::Request read_split(const std::filesystem::path& path);
void check_split(const model::Request& request);
void adapt_modern_text(TextStates& text);

}
