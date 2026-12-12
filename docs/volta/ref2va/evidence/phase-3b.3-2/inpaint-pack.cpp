#define main tela_full_inpaint_main
#include "engine_inpaint.cpp"
#undef main
int main() { return check::run("engine_inpaint_pack", [] { test_pack_and_modulation_invariants(); }); }
