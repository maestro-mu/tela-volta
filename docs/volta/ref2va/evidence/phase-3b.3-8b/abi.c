#include <tela/engine.h>
#include <stdio.h>

#define CHECK(type) do { \
  size_t bytes = type##_bytes(); \
  printf(#type " %zu\n", bytes); \
  if (bytes != sizeof(type)) return 1; \
} while (0)

int main(void) {
  printf("ABI %u\n", (unsigned)tela_abi_version());
  if (tela_abi_version() != TELA_ABI_VERSION) return 1;
  CHECK(tela_picture);
  CHECK(tela_video);
  CHECK(tela_audio_ref);
  CHECK(tela_inputs);
  CHECK(tela_outputs);
  CHECK(tela_output_spec);
  CHECK(tela_progress_event);
  return 0;
}
