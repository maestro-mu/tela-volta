#pragma once

#include "engine/options.h"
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
  const std::filesystem::path& output() const { return output_; }
  void commit();

 private:
  std::filesystem::path output_, temp_;
};

void check_option(engine::RenderRole role, std::string_view key);
void prepare_options(std::vector<std::string>& options, const Pending& request);
void finish_prepare(Pending& request, const tela_inputs& in, const tela_outputs& out);
std::string denoise_options(std::vector<std::string>& options, const std::filesystem::path& request,
                      const std::filesystem::path& av);
void finish_denoise(Pending& av, const std::filesystem::path& request, std::string_view job_digest,
                    const tela_outputs& out, int cc);
void save_raw(const std::filesystem::path& dir, const tela_outputs& out);

}
