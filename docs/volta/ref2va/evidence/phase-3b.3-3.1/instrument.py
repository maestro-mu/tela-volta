"""Generate host-only trace hooks outside the source tree and link before unchanged archives."""
import json
from pathlib import Path
import shlex
import subprocess

from identity import prior

commands = json.loads(Path("build/compile_commands.json").read_text())
overlay = Path("overlay")
overlay.mkdir(exist_ok=True)
objects = []


def compile_unit(relative, edits, original=None):
    src = (Path("source/native/src") / relative).resolve()
    entry, = (x for x in commands if x["file"] == str(src))
    text = (original or src).read_text()
    for needle, replacement in edits:
        assert text.count(needle) == 1, needle
        text = text.replace(needle, replacement)
    target = overlay / (original or src).name
    target.write_text('#include "capture.h"\n' + text)
    args = shlex.split(entry["command"])
    obj = str(target) + ".o"
    args[args.index("-o") + 1] = obj
    args[args.index(str(src))] = str(target)
    if target.suffix == ".cpp":
        args.append("-Werror")
    subprocess.run(["ccache", *args, "-I."], check=True)
    objects.append(obj)


compile_unit("models/h3/trajectory.cpp", [
    ("    const int rows=", """    probe::replay = std::string_view(argv[3]) == "replay";
    const int rows="""),
    ("    const model::dense::TrajectoryInput input", """    if (std::string_view(argv[3]) == "normal") options.policy = kernels::numeric::Policy::normal;
    options.resident = 0;
    const model::dense::TrajectoryInput input""")
], prior / "refiner-probe.cpp")

compile_unit("models/h3/trajectory.cpp", [
    ("      refiner_bound.back()->run(1, 1, 1);", """      probe::block = i;
      Trace trace;
      Arena recording;
      const auto bytes = std::size_t(text) * hidden * sizeof(float);
      recording.resize(bytes + 9 * heads * sizeof(int));
      trace.values[3] = {reinterpret_cast<float*>(recording.at(0)), bytes};
      trace.scales = {reinterpret_cast<int*>(recording.at(bytes)), 9 * heads};
      gpu::StreamSyncGuard wait(stream);
      refiner_bound.back()->run(1, 1, 1, false, trace);
      probe::save(probe::stage() + ".scales", trace.scales.data(), trace.scales.size(), stream);
      probe::save(probe::stage() + ".residual", trace.values[3].data, bytes / sizeof(float), stream);
      probe::save(probe::stage() + ".end", h, bytes / sizeof(float), stream);
      probe::status(probe::stage() + ".end", status, stream);"""),
    ("  if (!result.refiner_status.ok())", """  probe::save("final", refined, std::size_t(text) * hidden, stream);
  probe::status("final", workspace->status(), stream);
  if (!result.refiner_status.ok())"""),
    ("  result.refiner_event_ms =", "  return result;\n  result.refiner_event_ms =")
])

compile_unit("nn/f32/linear.cpp", [
    ("  norm::f32::accumulate(e.warnings, e.diagnostic, c.stream);", """  norm::f32::accumulate(e.warnings, e.diagnostic, c.stream);
  if constexpr (std::is_same_v<T, float>) {
    if (x.rows > layer.chunk_rows) throw std::runtime_error("probe requires single chunk");
    probe::linear(x.data, y.data, weight, scratch.data, scratch.bytes, x.rows, e.fatal, c.stream);
  }""")
])

compile_unit("models/h3/dense.cpp", [
    ("    if (!c.is_measuring()) record(trace.normalized, c.stream);",
     '    if (!c.is_measuring()) probe::status(probe::stage() + ".norm1", status, c.stream);'),
    ("      snapshot(trace.values[2], out, c.stream);", """      probe::status(probe::stage() + ".attention", status, c.stream);
      probe::result(probe::stage(), out.data, std::size_t(s.rows) * width, c.stream);
      snapshot(trace.values[2], out, c.stream);"""),
    ("    if (!c.is_measuring()) record(trace.out, c.stream);",
     '    if (!c.is_measuring()) probe::status(probe::stage() + ".residual", status, c.stream);')
])

compile_unit("nn/f32/mlp.cpp", [
    ("    fc1.forward", '    if (!c.is_measuring()) probe::status(probe::stage() + ".norm2", execution.fatal, c.stream);\n    fc1.forward'),
    ("    fc2.forward", '    if (!c.is_measuring()) probe::status(probe::stage() + ".swiglu", execution.fatal, c.stream);\n    fc2.forward')
])

attn = []
for boundary, needle in [
        ("transform", "  event(trace.transformed, stream, trace.flags);"),
        ("qk", "  quantize_values<diagnostics><<<"),
        ("v", "  if constexpr (diagnostics) {\n    error_budget<<<"),
        ("budget", "  event(trace.prepared, stream, trace.flags);"),
        ("attended", "  event(trace.attended, stream, trace.flags);"),
        ("finished", "  event(trace.finished, stream, trace.flags);")]:
    hook = f'  probe::status(probe::stage() + ".{boundary}", e.admission - 4, stream);\n'
    if boundary == "budget":
        hook += "  probe::prepared(e, stream);\n"
    if boundary == "finished":
        hook += '  probe::save(probe::stage() + ".lse", e.lse, std::size_t(s.heads) * s.queries, stream);\n'
    attn.append((needle, hook + needle))
compile_unit("kernels/attn/compat/prepare.cu", attn)

subprocess.run(["g++-14", *objects, "-Lbuild", "-Wl,--start-group", "-ltela_volta_dit", "-ltela_volta_nn",
                "-ltela_volta", "-ltela_core", "-Wl,--end-group", "-L/usr/local/cuda-12.9/lib64", "-lcudart",
                "-lcublasLt", "-pthread", "-ldl", "-lrt", "-o", "probe"], check=True)
subprocess.run(["sha256sum", "probe", "capture.h", "instrument.py", *map(str, sorted(overlay.iterdir()))], check=True)
