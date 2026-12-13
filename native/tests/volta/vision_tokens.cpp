#include "check.h"
#include "core/sha256.h"
#include "models/h3/prompt_format.h"
#include "models/qwen3vl/sequence.h"

#include <iostream>
#include <iterator>
#include <fstream>

using namespace tela;
using namespace tela::text_encoder;

namespace {

std::string digest(const auto& values) {
  const auto bytes = std::as_bytes(std::span(values));
  return Sha256::hex_of(bytes.data(), bytes.size());
}

struct Reader {
  void append_row(int id, std::vector<__nv_bfloat16>&) { check::require(id > 0, "unexpected placeholder"); }
};

}

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  return check::run("vision_tokens", [&] {
    const Tokenizer tok(argv[1], model::prompt_format::added_tokens());
    std::ifstream file(argv[2], std::ios::binary);
    const std::string prompt{std::istreambuf_iterator<char>(file), {}};
    const Config cfg = Config::qwen3vl_32b();
    const Picture image{.h=192, .w=320};
    const auto head = model::prompt_format::format_sheets(tok, image, cfg);
    const auto tail = model::prompt_format::format_clip(tok, {.prompt=prompt}, cfg, int(head.ids.size()), head.next);
    Stack stack;
    Reader reader;
    append_sheet_rows(stack, head, cfg, std::span(&image, 1), reader, {});
    append_token_rows(stack, tail, cfg, reader, {});
    check::require(stack.rows == 180 && stack.vision.size() == 60 && stack.text.size() == 120 &&
                   stack.spans.size() == 1 && stack.spans[0].grid.h == 12 && stack.spans[0].grid.w == 20,
                   "mug grid or row count");
    for (int i = 0; i < 60; ++i) check::require(stack.vision[i] == 7 + i, "feature row mismatch");
    for (int i = 0; i < 120; ++i) check::require(stack.text[i] == (i < 7 ? i : i + 60), "text row mismatch");
    auto ids = head.ids;
    ids.insert(ids.end(), tail.ids.begin(), tail.ids.end());
    auto tags = head.tags;
    tags.insert(tags.end(), tail.tags.begin(), tail.tags.end());
    std::vector<float> pos;
    for (int a = 0; a < 3; ++a) for (const auto* part : {&head, &tail}) {
      const auto begin = part->positions.begin() + a * part->ids.size();
      pos.insert(pos.end(), begin, begin + part->ids.size());
    }
    std::cout << "ids=" << digest(ids) << " positions=" << digest(pos) << " tags=" << digest(tags) << '\n';
    check::require(digest(ids) == "f16a4fe1b075b400bde435fdcfe3686c4b8aa77dce0605a5d95557e321dbcec6" &&
                   digest(pos) == "7857feb49d498892325939da9fd37ca95f610b1f23b62ac61889374f46c57f60" &&
                   digest(tags) == "9269b32a752d54e8acc5dfe8de4d3c965235cbe7d49e6eb63f74af9e837c1e3e",
                   "mug tokens");
    const auto stages = vision_schedule(cfg, vision_pieces);
    int next = 0;
    for (const auto& stage : stages) {
      check::require(stage.pre_begin == next && stage.pre_end == cfg.deepstack_blocks[stage.ds_tap] + 1,
                     "tap must follow the selected block");
      next = stage.pre_end;
      if (stage.post_end) {
        check::require(stage.post_begin == next && stage.emit_final, "post tap range");
        next = stage.post_end;
      }
    }
    check::require(next == cfg.vision_blocks && stages.back().emit_final, "missing final block");
    for (int bad : {-1, 8, 24, cfg.vision_blocks}) {
      Config invalid = cfg;
      invalid.deepstack_blocks[1] = bad;
      check::require(!check::error_of([&] { vision_schedule(invalid, vision_pieces); }).empty(), "invalid tap");
    }
    check::require(!check::error_of([&] { smart_resize(0, 320, cfg.patch_size, cfg.spatial_merge); }).empty(),
                   "zero image");
  });
}
