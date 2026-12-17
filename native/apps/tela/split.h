#pragma once

#include "tela/engine.h"

#include <filesystem>

namespace tela::cli::split {

class Pending {
 public:
  explicit Pending(const std::filesystem::path& output);
  ~Pending();
  Pending(const Pending&) = delete;
  Pending& operator=(const Pending&) = delete;
  const std::filesystem::path& path() const { return temp_; }
  void commit();

 private:
  std::filesystem::path output_, temp_;
};

void save_raw(const std::filesystem::path& dir, const tela_outputs& out);

}
