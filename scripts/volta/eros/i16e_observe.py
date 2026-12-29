"""Build a private, one-shot boat observer against the current SM70 Release objects.

Run from the job directory containing repo/ and build/. Only observer/ is created.
For rendering use DETAIL=1, no CALIBRATION, a fresh CAPTURE directory and a
consumer for its hidden.f32 FIFO. See stream_hidden for the record contract.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def replace_once(text, marker, value):
    if text.count(marker) != 1:
        raise ValueError(f"missing or ambiguous observer anchor: {marker}")
    return text.replace(marker, value)


def header(base):
    setup = r"""
inline std::ofstream in38, out38, gate38;
inline int next_hidden = 0, next_sample = 0;
inline std::vector<float> host_block;

inline void start() {
  static_assert(sizeof(float) == 4 && std::endian::native == std::endian::little);
  if (!detailed || calibration || !std::filesystem::is_fifo(std::filesystem::symlink_status(root / "hidden.f32")))
    throw std::runtime_error("expected DETAIL only and hidden.f32 FIFO");
  host_block.resize(585 * 5376);
  for (auto f : {&in38, &out38, &gate38}) f->exceptions(std::ios::badbit | std::ios::failbit);
  in38.open(root / "in38.f32", std::ios::binary);
  out38.open(root / "out38.f32", std::ios::binary);
  gate38.open(root / "gate38.f32", std::ios::binary);
"""
    capture = r"""
template<class T>
inline void dump(const std::string& name, const T* src, int n, cudaStream_t stream) {
  if (!src || n <= 0 || std::size_t(n) > host_block.size()) throw std::runtime_error("invalid block side input");
  std::ofstream file;
  file.exceptions(std::ios::badbit | std::ios::failbit);
  file.open(root / name, std::ios::binary);
  std::vector<T> values(n);
  copy(values.data(), src, n, stream);
  file.write(reinterpret_cast<const char*>(values.data()), n * sizeof(T));
  file.close();
}

// Headerless FP32 [8 steps, 50 blocks, 585 rows, 5376 columns].
// The same host allocation is reused after every synchronous FIFO write.
[[gnu::noipa]] inline void stream_hidden(const float* h, int rows, int cols, int id, cudaStream_t stream) {
  if (rows != 585 || cols != 5376 || id != block || next_hidden >= 400 ||
      step != next_hidden / 50 || block != next_hidden % 50)
    throw std::runtime_error("unexpected after-MLP shape or order");
  copy(host_block.data(), h, host_block.size(), stream);
  hidden.write(reinterpret_cast<const char*>(host_block.data()), host_block.size() * sizeof(float));
  if (++next_hidden == 400) hidden.close();
}

// Input to attention out, projection after optional bias, then gated hidden.
// Each file has shape [8 steps, 8 saved rows, cols], in engine row order.
[[gnu::noipa]] inline void sample38(int slot, const float* p, int rows, int cols, cudaStream_t stream) {
  if (step < 0 || block != 38) return;
  if (rows != 585 || cols != (slot == 0 ? 7168 : 5376) || next_sample != step * 3 + slot ||
      next_hidden != step * 50 + block)
    throw std::runtime_error("unexpected block 38 shape or order");
  auto& file = slot == 0 ? in38 : slot == 1 ? out38 : gate38;
  for (int j = 0; j < 8; ++j) {
    copy(host_block.data(), p + ((rows - 1) * j / 7) * cols, cols, stream);
    file.write(reinterpret_cast<const char*>(host_block.data()), cols * sizeof(float));
  }
  ++next_sample;
}

inline void finish_capture() {
  if (next_hidden != 400 || next_sample != 24)
    throw std::runtime_error("incomplete block capture");
  for (auto f : {&in38, &out38, &gate38, &samples, &latent, &status, &log}) f->close();
}
"""
    base = replace_once(base, "#pragma once", "#pragma once\n#include <bit>\n#include <stdexcept>")
    base = replace_once(base, "inline void start() {", setup)
    return replace_once(base, "} // namespace record", capture + "} // namespace record")


def overlay(base):
    # Keep all original 4F.1c Request, per-operation, sample and scheduler hooks.
    base = replace_once(base, 'Path("source/native/src")', 'Path("repo/native/src")')
    base = replace_once(base, 'Path("observed")', 'Path("observer")')
    # The split decoder added two other return statements since the old capture.
    base = replace_once(base, 'before("return out;",', 'before("ctx.capture_peak();\\n  return out;",')
    flags = '''target = {"linear": "tela_nn", "codecs_fp32": "tela_h3_pipeline",
              "volta": "tela_h3_pipeline"}.get(file.stem, "tela_h3_dit")
    flags = (build / f"CMakeFiles/{target}.dir/flags.make")'''
    base = replace_once(base, 'flags = (build / "CMakeFiles/tela_h3_dit.dir/flags.make")', flags)
    hooks = 'instrument("models/h3/dense", ['
    setup = """
    if (!c.is_measuring() && ::record::step >= 0) {
      if (::record::step == 0 && ::record::block == 0) {
        ::record::dump("585-w4-input", h.data, s.rows*s.hidden, c.stream);
        ::record::dump("585-w4-map", input.map.row_mod, s.rows, c.stream);
        ::record::dump("585-w4-ada", input.modulation, input.map.mods*input.map.stride, c.stream);
        ::record::dump("585-w4-rope", input.rope, s.rows*4*3*rope_freqs, c.stream);
      }
      if (::record::block == 38) {
        const auto step = std::to_string(::record::step);
        ::record::dump("map38-" + step, input.map.row_mod, s.rows, c.stream);
        ::record::dump("ada38-" + step, input.modulation, input.map.mods*input.map.stride, c.stream);
      }
    }
    """
    entries = [f'    before("n1.forward(c, h, normalized,", {setup!r}),']
    for slot, (index, name) in enumerate(((2, "out"), (4, "y"), (3, "h"))):
        marker = f"snapshot(trace.values[{index}], {name}, c.stream);"
        call = (f"if (!c.is_measuring()) ::record::sample38({slot}, {name}.data, "
                f"{name}.rows, {name}.cols, c.stream);")
        entries.append(f"    after({marker!r}, {call!r}),")
    base = replace_once(base, hooks, "\n".join([hooks, *entries]))
    base = replace_once(base, "if (record::detailed) record::save(record::hidden, h, std::size_t(rows)*hidden, stream);",
                        "record::stream_hidden(h, rows, hidden, at.block, stream);")
    marker = 'instrument("models/h3/dit_render_fp32", ['
    return replace_once(base, marker, marker + '\n    after("stats = std::move(metrics);", "record::finish_capture();"),')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if not __debug__:
        raise RuntimeError("run without -O")
    lab = Path(__file__).resolve().parent
    out = Path("observer")
    build = Path("build")
    normal = sha(build / "tela")
    out.mkdir(mode=0o700)
    for name, update in (("observe.h", header), ("relink.py", overlay)):
        (out / name).write_text(update((lab / name).read_text()))
    subprocess.run([sys.executable, "-B", out / "relink.py"], check=True)
    exe = out / "tela"
    libs = subprocess.check_output(["ldd", exe], text=True)
    symbols = subprocess.check_output(["nm", "-C", "--defined-only", exe], text=True)
    assert "not found" not in libs and normal == sha(build / "tela")
    assert all(f"record::{name}(" in symbols for name in ("stream_hidden", "sample38"))
    objects = {p.name: sha(p) for p in sorted(out.glob("*.o"))}
    assert set(objects) == {"linear.o", "dense.o", "dit_render_fp32.o", "dit_fp32.o", "volta.o", "codecs_fp32.o"}
    sources = [out / "observe.h", out / "relink.py", *sorted(out.glob("*.cpp"))]
    doc = dict(binary=sha(exe), normal=normal, objects=objects, sources={p.name: sha(p) for p in sources},
               builder=sha(Path(__file__)), hidden_shape=[8, 50, 585, 5376], dtype="<f4",
               sample_rows=[584*j//7 for j in range(8)], sample_cols=dict(in38=7168, out38=5376, gate38=5376))
    (out / "observer.json").write_text(json.dumps(doc, indent=2) + "\n")
    print("verified observer", doc["binary"])


if __name__ == "__main__":
    main()
