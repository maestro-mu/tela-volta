"""Separate, diagnostic-only observer of the 64-key semantic check, never the full output."""
from pathlib import Path
import subprocess

from instrument import compile_unit, objects, overlay

# Only after error_budget and the host snapshot. The leaf reads half K/V, not staged FP32 K/V.
compile_unit("kernels/attn/compat/leaf.cu", [
    ("          score[i] = value;", """          score[i] = value;
          if constexpr (diagnostics) {
            auto* scores = key < 128 ? e.memory.k : e.memory.v;
            scores[q_item * 128 + key % 128] = value;
          }"""),
    ("    if (!fast_head) e.lse[at]", """    if constexpr (diagnostics)
      e.memory.q_error[at] = {double(probability_error[tid]), double(shared.s_prime[tid])};
    if (!fast_head) e.lse[at]""")
])
compile_unit("kernels/attn/compat/prepare.cu", [
    ("  event(trace.prepared, stream, trace.flags);", """  if (e.policy != NumericPolicy::diagnostic || e.shape.batches != 1 || e.keys > 256 ||
      e.shape.queries != e.keys || e.shape.heads != e.shape.kv_heads || !e.fast)
    throw std::runtime_error("unexpected diagnostic shape or policy");
  const auto n = std::size_t(s.queries) * s.heads;
  const auto summary = probe::read(m.scaled + 2 * s.heads, 2, stream);
  if (summary[0] || !summary[1]) throw std::runtime_error("expected full plus semantic diagnostic");
  event(trace.prepared, stream, trace.flags);"""),
    ("  event(trace.attended, stream, trace.flags);", """  event(trace.attended, stream, trace.flags);
  probe::save(probe::stage() + ".pcheck", m.q_error, n, stream);
  probe::save(probe::stage() + ".score0", m.k, n * 128, stream);
  if (e.keys > 128) probe::save(probe::stage() + ".score1", m.v, n * 128, stream);""")
])
objects = list(dict.fromkeys(objects))
subprocess.run(["g++-14", *objects, "-Lbuild", "-Wl,--start-group", "-ltela_volta_dit", "-ltela_volta_nn",
                "-ltela_volta", "-ltela_core", "-Wl,--end-group", "-L/usr/local/cuda-12.9/lib64", "-lcudart",
                "-lcublasLt", "-pthread", "-ldl", "-lrt", "-o", "semantic"], check=True)
subprocess.run(["sha256sum", "semantic", "semantic.py", *map(str, sorted(overlay.glob("*.cu*")))], check=True)
