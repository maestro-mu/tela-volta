#include "check.h"
#include "models/common/text_states.h"

#include <bit>
#include <limits>

using namespace tela;

int main() {
  return check::run("text_states", [] {
    TextStates empty;
    check::require(empty.empty() && empty.rows() == 0 && empty.features() == 0 && empty.dtype() == Dtype::bf16,
                   "default empty state");
    TextStates fp_empty(std::vector<float>{}, 0, 4);
    check::require(fp_empty.empty() && fp_empty.fp32().empty() && fp_empty.features() == 4, "typed empty state");
    std::vector<float> values{1.00000011920928955078125f, -0.f, 1e-37f, 12345.6787109375f};
    const auto* owned = values.data();
    TextStates fp(std::move(values), 2, 2);
    check::require(fp.dtype() == Dtype::f32 && fp.rows() == 2 && fp.features() == 2 && fp.size() == 4, "FP32 shape");
    check::require(fp.fp32().data() == owned, "ownership transferred without copy");
    check::require(float(__nv_bfloat16(fp.fp32()[0])) != fp.fp32()[0], "fixture has precision beyond BF16");
    const auto view = fp.fp32();
    TextStates moved(std::move(fp));
    check::require(fp.empty() && fp.rows() == 0 && fp.features() == 0, "moved-from state is empty");
    check::require(moved.fp32().data() == view.data() && std::bit_cast<unsigned>(view[1]) == 0x80000000u,
                   "view remains backed by moved owner; negative zero bit-exact");
    TextStates copy = moved;
    check::require(copy == moved && copy.fp32().data() != moved.fp32().data(), "copy owns its values");
    empty = std::move(moved);
    check::require(moved.empty() && empty == copy, "move assignment preserves bits");
    TextStates bf(std::vector<__nv_bfloat16>{__nv_bfloat16(1.f), __nv_bfloat16(-2.f)}, 1, 2);
    const auto* bf_owned = bf.bf16().data();
    TextStates bf_moved(std::move(bf));
    check::require(bf.empty() && bf_moved.bf16().data() == bf_owned && bf_moved.rows() == 1, "BF16 ownership and move");
    check::require(!check::error_of([&] { empty.bf16(); }).empty() &&
                       !check::error_of([&] { bf_moved.fp32(); }).empty(), "dtype mismatch rejected");
    for (const auto shape : {std::pair{1, 3}, std::pair{-1, 2}, std::pair{1, 0},
                             std::pair{std::numeric_limits<int>::max(), std::numeric_limits<int>::max()}})
      check::require(!check::error_of([&] { TextStates(std::vector<float>{1.f, 2.f}, shape.first, shape.second); }).empty(),
                     "bad shape and oversized dimensions rejected before allocation");
    for (float v : {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                    std::numeric_limits<float>::quiet_NaN()}) {
      check::require(!check::error_of([&] { TextStates(std::vector<float>{v}, 1, 1); }).empty(), "nonfinite FP32 rejected");
      check::require(!check::error_of([&] { TextStates(std::vector<__nv_bfloat16>{__nv_bfloat16(v)}, 1, 1); }).empty(),
                     "nonfinite BF16 rejected");
    }
  });
}
