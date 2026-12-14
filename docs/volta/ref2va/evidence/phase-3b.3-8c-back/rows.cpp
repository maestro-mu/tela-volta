#include "core/sha256.h"
#include "models/h3/prompt_format.h"
#include "models/qwen3vl/sequence.h"

#include <iostream>

int main(int argc, char** argv) {
  using namespace tela;
  namespace te = text_encoder;
  if (argc != 5) return 2;
  const Safetensors file(argv[1]);
  const auto cfg = te::Config::load(file);
  const auto meta = te::detail::read_embed_meta(file);
  if (meta.dtype != Dtype::bf16 || meta.vocab_rows != 151936 || meta.hidden != 5120) return 1;
  const te::Tokenizer tokenizer(argv[2], model::prompt_format::added_tokens());
  const os::MappedFile raw(argv[3]), text(argv[4]);
  if (raw.size() != 192 * 320 * 3) return 1;
  const te::Picture sheet{reinterpret_cast<const std::uint8_t*>(raw.data()), 192, 320};
  const te::Clip clip{.prompt=std::string(reinterpret_cast<const char*>(text.data()), text.size())};
  const auto head = model::prompt_format::format_sheets(tokenizer, sheet, cfg);
  const auto tail = model::prompt_format::format_clip(tokenizer, clip, cfg, int(head.ids.size()), head.next);
  auto ids = head.ids;
  ids.insert(ids.end(), tail.ids.begin(), tail.ids.end());
  auto positions = head.positions;
  positions.insert(positions.end(), tail.positions.begin(), tail.positions.end());
  if (ids.size() != 180 || positions.size() != 3 * ids.size()) return 1;
  const auto digest = [](const auto& v) { return Sha256::hex_of(v.data(), v.size() * sizeof(v[0])); };
  std::cout << "token_ids=" << digest(ids) << " positions_head_tail=" << digest(positions) << '\n';
  const auto* base = file.at(std::string(cfg.lm_root()) + "embed_tokens.weight").data;
  for (bool mapped : {true, false}) {
    te::Stack stack;
    te::EmbedReader reader(cfg, meta, mapped ? &file : nullptr);
    te::append_sheet_rows(stack, head, cfg, std::span(&sheet, 1), reader, {});
    te::append_token_rows(stack, tail, cfg, reader, {});
    if (stack.vision.size() != 60 || stack.text.size() != 120 || stack.embeds.size() != 120 * 5120) return 1;
    for (std::size_t i = 0; i < stack.text.size(); ++i) {
      const auto id = std::size_t(ids.at(stack.text[i]));
      if (id >= meta.vocab_rows || std::memcmp(stack.embeds.data() + i * 5120, base + id * 10240, 10240)) return 1;
    }
    std::cout << "mapped=" << mapped << " bf16=" << digest(stack.embeds) << " rope=" << digest(stack.rope)
              << " text_rows=" << digest(stack.text) << '\n';
  }
}
