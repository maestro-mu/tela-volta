#include "kernels/attn/compat/component.h"
#include "variants.h"
#include <string_view>

namespace ac = tela::attn::compat;
using Dispatch = decltype(ac::dispatch);
extern Dispatch reference asm("__real_" SYMBOL);
extern Dispatch selected asm("__wrap_" SYMBOL);

int layout_index = 0;

namespace tela::attn::compat {
void inspect_current();
void inspect_semantic();
Dispatch fallback;
#define DECLARE(v) Dispatch launch_##v; void configure_##v(); void inspect_##v();
VARIANTS(DECLARE)
#undef DECLARE

void setup(bool inspect) {
  configure();
#define SETUP(v) configure_##v();
  VARIANTS(SETUP)
#undef SETUP
  if (inspect) {
    inspect_current();
    inspect_semantic();
#define INSPECT(v) inspect_##v();
    VARIANTS(INSPECT)
#undef INSPECT
  }
}
}

void selected(ac::Execution e, ac::Segment s, int prefix, int rows, bool causal, cudaStream_t stream) {
#define ENTRY(v) ac::launch_##v,
  static constexpr Dispatch* paths[] = {reference, VARIANTS(ENTRY)};
#undef ENTRY
  paths[layout_index](e, s, prefix, rows, causal, stream);
  if (layout_index) ac::fallback(e, s, prefix, rows, causal, stream);
}

#ifdef ORACLE
int component_suite();
int main(int argc, char** argv) {
  if (argc != 2) return 2;
#define NAME(v) #v,
  constexpr const char* names[] = {"current", VARIANTS(NAME)};
#undef NAME
  for (int i = 0; i < int(std::size(names)); ++i) {
    if (std::string_view(argv[1]) == names[i]) {
      layout_index = i;
      ac::setup(false);
      return component_suite();
    }
  }
  return 2;
}
#endif
