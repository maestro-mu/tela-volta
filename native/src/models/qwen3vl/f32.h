#pragma once

#include "models/qwen3vl/qwen3vl_tokens.h"

#include <atomic>

namespace tela::text_encoder {

class Fp32Encoder {
 public:
  Fp32Encoder(const std::filesystem::path& checkpoint, int device, std::size_t budget_bytes = 0);
  ~Fp32Encoder();
  Fp32Encoder(const Fp32Encoder&) = delete;
  Fp32Encoder& operator=(const Fp32Encoder&) = delete;
  const Config& config() const noexcept;
  TextStates encode(const Tokens& tokens, cudaStream_t stream, const std::atomic<bool>* cancel = nullptr);
  void release_gpu();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}
