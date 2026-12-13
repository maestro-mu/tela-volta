"""Build a diagnostic host TU against the unchanged Phase 5 SM70 archive."""
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.with_name("phase-3b.3-5")))
import host

# Like same-input.py, capture the operands before in-place residuals are overwritten.
code = (Path("source/native/src/models/h3") / host.enc).read_text()
code = "#include <fstream>\n" + code.replace("struct DevConv {", "struct DevConv {\n  std::string key;")
code = code.replace("dev_convs[i] = {w, fmt};", "dev_convs[i] = {s.name, w, fmt};")
before = r"""
  static int calls = 0;
  const bool first = calls++ < 34;
  const bool observe = first && (dc.key.starts_with("encoder.down.5.") ||
      dc.key == "encoder.conv_out" || dc.key == "quant_conv" || dc.key == "encoder.conv_in");
  const auto save = [&](const char* suffix, const void* ptr, std::size_t bytes, bool right = true) {
    TELA_CHECK(shape.n == 2 && shape.d == 1 && ptr, "mug batch");
    std::vector<char> data(bytes);
    const auto* p = static_cast<const char*>(ptr) + (right ? bytes : 0);
    CUDA_CHECK(cudaMemcpyAsync(data.data(), p, bytes, cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    std::ofstream f("tmp/" + dc.key + suffix, std::ios::binary);
    f.exceptions(std::ios::failbit | std::ios::badbit);
    f.write(data.data(), bytes);
    f.close();
  };
  const auto& w = dc.w;
  const int rows = shape.h * shape.w;
  const auto output_bytes = std::size_t(rows) * w.k * sizeof(__half);
  if (first && norm) {
    save(".left.stats", act.stats, 2 * k_groups * sizeof(float), false);
    save(".left.input", x, std::size_t(rows) * shape.c * sizeof(__half), false);
    const auto s = in.shape;
    save(".left.prepared", in.codes, std::size_t(s.h) * s.w * s.c * sizeof(__half), false);
  }
  if (observe || (first && norm)) {
    TELA_CHECK(stride_hw == 1 && w.t == 1, "focused shapes");
    if (norm) save(".stats", act.stats, 2 * k_groups * sizeof(float));
    save(".input", x, std::size_t(rows) * shape.c * sizeof(__half));
    const auto s = in.shape;
    save(".prepared", in.codes, std::size_t(s.h) * s.w * s.c * sizeof(__half));
    if (residual) save(".residual", residual, output_bytes);
  }
"""
after = r"""
  if (observe) {
    save(".output", y, output_bytes);
    // leaf.cu::carve leaves the final GEMM chunk intact after the epilogue.
    const int m = std::min(rows, 1024);
    TELA_CHECK(rows % m == 0, "unexpected tail");
    auto ws = Bump::over(in.workspace.data, in.workspace.bytes);
    ws.alloc<unsigned>(1);
    ws.alloc(std::size_t(4) << 20);
    if (w.r > 1) ws.alloc<__half>(std::size_t(m) * w.r * w.s * w.c);
    const auto elems = std::size_t(m) * w.k;
    save(".sum", ws.alloc<float>(elems), elems * sizeof(float), false);
    save(".status", in.workspace.status, sizeof(unsigned), false);
  }
"""
start = code.index("  conv::convolve(")
end = code.index("\n}", start)
probe = host.root / "tmp/probe.cpp"
probe.write_text(code[:start] + before + code[start:end] + after + code[end:])
obj = probe.with_suffix(".o")
host.compile_one(host.enc, obj, [], probe)
host.link("probe", [obj], [])
