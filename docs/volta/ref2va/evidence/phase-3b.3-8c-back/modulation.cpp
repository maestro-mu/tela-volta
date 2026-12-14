#include "core/sha256.h"
#include "models/h3/dit_execution.h"
#include "models/h3/request.h"
#include "models/common/sampler.h"

#include <iostream>

int main(int argc, char** argv) {
  using namespace tela;
  if (argc != 5) return 2;
  for (int i = 1; i < argc; ++i) {
    const auto request = engine::request::read(argv[i]);
    const auto evals = model::eval_schedule(request.sampler, request.sigmas);
    if (evals.size() != 8 || request.sigmas.size() != 9) return 1;
    Sha256 digest;
    for (int step = 0; step < 8; ++step) {
      const auto& eval = evals[step];
      if (eval.step != step || eval.sigma != request.sigmas[step] || eval.sigma_next != request.sigmas[step+1]) return 1;
      const auto before = model::assign_modulation(request, request.sigmas[step]);
      const auto after = model::detail::modulation_at(request, eval);
      const auto check = [&](const auto& left, const auto& right) {
        const auto a = std::as_bytes(std::span(left));
        const auto b = std::as_bytes(std::span(right));
        if (!std::equal(a.begin(), a.end(), b.begin(), b.end())) throw std::runtime_error("modulation mismatch");
        digest.update_val(a.size()).update(a.data(), a.size());
      };
      check(before.timesteps, after.timesteps);
      check(before.row_mod, after.row_mod);
      check(before.video_head_t, after.video_head_t);
      if (before.ranges.size() != after.ranges.size() || before.video_t != after.video_t ||
          before.audio_t != after.audio_t || before.use_row_mod != after.use_row_mod ||
          int(after.row_mod.size()) != request.layout.rows) return 1;
      digest.update_val(after.video_t).update_val(after.audio_t).update_val(after.use_row_mod);
      for (std::size_t j = 0; j < before.ranges.size(); ++j) {
        const auto a = before.ranges[j], b = after.ranges[j];
        if (a.begin != b.begin || a.end != b.end || a.mod != b.mod) return 1;
        digest.update_val(b.begin).update_val(b.end).update_val(b.mod);
      }
    }
    std::cout << argv[i] << " steps=8 rows=" << request.layout.rows << " sha256=" << digest.hex() << '\n';
  }
}
