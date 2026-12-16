#include "check.h"
#include "tela/engine.h"
#include <iostream>
#include <memory>
#include <vector>

struct Monitor {
  tela_engine* engine;
  std::string_view quant;
  int blocks = 0;
  bool valid = true;
  bool cancel = false;
};

void progress(void* ptr, const tela_progress_event* event) {
  auto& m = *static_cast<Monitor*>(ptr);
  m.valid &= event->quant && event->quant == m.quant && event->cc == 70;
  if (event->stage == TELA_STAGE_BLOCK && ++m.blocks == 3 && m.cancel) tela_cancel(m.engine);
}

int main(int argc, char** argv) {
  if (argc != 5) return 2;
  return check::run("W4 C ABI", [&] {
    const std::string trial = std::string("checkpoint=")+argv[1], old = std::string("checkpoint=")+argv[2];
    const std::string models = std::string("models=")+argv[3];
    const char* options[]{trial.c_str(), models.c_str(), "quant=text=int8", "cfg=1", "spark=off", "reuse=off",
                          "shift=12/3", "cuda-graph=off", "quant=dit=w4a16"};
    using Handle = std::unique_ptr<tela_engine, decltype(&tela_close)>;
    Handle implicit(tela_open(options, 8), tela_close);
    check::require(!implicit && std::string_view(tela_error(nullptr)).find("dit=w4a16") != std::string_view::npos,
                   std::string("missing explicit selection: ")+tela_error(nullptr));
    Handle e(tela_open(options, 9), tela_close);
    check::require(bool(e), std::string("open: ")+tela_error(nullptr));
    const auto set = [&](std::initializer_list<const char*> args, bool ok) {
      const int rc = tela_set(e.get(), args.begin(), int(args.size()));
      check::require((rc == 0) == ok, std::string("set: ")+tela_error(e.get()));
      if (rc) std::cout << "rejected " << tela_error(e.get()) << std::endl;
    };
    tela_inputs in{};
    in.request = argv[4];
    in.cfg_scale = 1;
    Monitor m{e.get(),"W4A16"};
    tela_set_progress(e.get(), progress, &m);
    const auto run = [&](bool cancel=false) {
      m.blocks = 0;
      m.cancel = cancel;
      tela_outputs out{};
      const int rc = tela_render(e.get(), &in, &out);
      std::cout << m.quant << " blocks=" << m.blocks << " rc=" << rc << " error=" << tela_error(e.get()) << std::endl;
      check::require(m.valid && !out.audio && !out.frames && m.blocks == (cancel ? 3 : 400), "progress, label, or request");
      if (cancel) {
        check::require(rc && !out.latent && std::string_view(tela_error(e.get())).find("cancel") != std::string_view::npos,
                       "cancel must clear outputs");
        return std::vector<float>{};
      }
      check::require(!rc && out.latent && out.latent_floats, "request result");
      return std::vector<float>(out.latent, out.latent+out.latent_floats);
    };
    run(true);
    const auto ref = run();
    set({"quant=dit=w4a8"}, false);
    set({"quant=dit=int8"}, false);
    set({old.c_str()}, false);
    check::require(ref == run(), "failed set invalidated previous binding");
    set({"cuda-graph=on"}, true);
    tela_outputs empty{};
    check::require(tela_render(e.get(), &in, &empty) != 0 && !empty.latent &&
                   std::string_view(tela_error(e.get())).find("cuda-graph off") != std::string_view::npos,
                   "saved reference graph rejection");
    set({old.c_str(), "quant=dit=int8", "cuda-graph=off"}, true);
    m.quant = "W8A16";
    check::require(ref != run(), "W8 rollback returned stale results");
    set({trial.c_str(), "quant=dit=w4a16"}, true);
    m.quant = "W4A16";
    check::require(ref == run(), "reopened W4 mismatch");
  });
}
