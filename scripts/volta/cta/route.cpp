#include "kernels/attn/compat/component.h"
#include "layout.cuh"
#include <string_view>

namespace ac = tela::attn::compat;
namespace tela::attn::compat {
void configure_mapped();
void dispatch_mapped(int, Execution, Segment, int, int, bool, cudaStream_t);
}

int layout_index = 0;

using Dispatch = decltype(ac::dispatch);
extern Dispatch reference asm("__real_" SYMBOL);
extern Dispatch selected asm("__wrap_" SYMBOL);

void selected(ac::Execution e, ac::Segment s, int prefix, int rows, bool causal, cudaStream_t stream) {
  if (layout_index == 0) reference(e, s, prefix, rows, causal, stream);
  else ac::dispatch_mapped(layout_index, e, s, prefix, rows, causal, stream);
}

#ifdef ORACLE
int component_suite();
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  for (int i = 0; i < int(std::size(layouts)); ++i) {
    if (std::string_view(argv[1]) == layouts[i]) {
      layout_index = i;
      ac::configure_mapped();
      return component_suite();
    }
  }
  return 2;
}
#endif
