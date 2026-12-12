#include "models/qwen3vl/f32.h"
#include "models/h3/prompt_format.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>

int main(int argc,char** argv) {
  using namespace tela;
  try {
    if (argc!=5 && !(argc==6 && std::string_view(argv[5])=="--tokens-only"))
      throw std::runtime_error("usage: tela-volta-text checkpoint tokenizer prompt-file output [--tokens-only]");
    const text_encoder::Tokenizer tokenizer(argv[2],model::prompt_format::added_tokens());
    const auto config=text_encoder::Config::load(Safetensors(argv[1]));
    std::ifstream file(argv[3],std::ios::binary);
    if (!file) throw std::runtime_error("cannot read prompt");
    const std::string prompt{std::istreambuf_iterator<char>(file),{}};
    const auto tokens = model::prompt_format::format_clip(tokenizer,{.prompt=prompt},config,0,0);
    const auto start = std::chrono::steady_clock::now();
    TextStates states;
    if (argc==5) {
      gpu::DeviceGuard device(0);
      gpu::Stream stream = gpu::Stream::create(true,true);
      text_encoder::Fp32Encoder encoder(argv[1],0);
      states=encoder.encode(tokens,stream);
    }
    const auto ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    std::vector<std::pair<std::string,TensorView>> tensors{
        {"token_ids",{Dtype::i32,{std::int64_t(tokens.ids.size())},reinterpret_cast<const std::byte*>(tokens.ids.data()),tokens.ids.size()*sizeof(std::int32_t)}},
        {"positions",{Dtype::f32,{3,std::int64_t(tokens.ids.size())},reinterpret_cast<const std::byte*>(tokens.positions.data()),tokens.positions.size()*sizeof(float)}}};
    if (!states.empty()) tensors.push_back({"states",{Dtype::f32,{std::int64_t(tokens.ids.size()),config.hidden},states.bytes().data(),states.size()*sizeof(float)}});
    write_safetensors(argv[4],tensors);
    std::printf("text_rows=%zu encode_ms=%.6f\n",tokens.ids.size(),ms);
    return 0;
  } catch (const std::exception& error) { std::fprintf(stderr,"%s\n",error.what());return 1; }
}
