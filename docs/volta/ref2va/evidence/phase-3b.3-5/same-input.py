"""Instrument a temporary copy of the shared host TU to score each real Conv on identical operands.
Production device code, model, reference and the preregistered C++ oracle/row selection stay unchanged.
Use the same SM70 tree as host.py. Run tmp/local-check in profile mode under locked.py.
"""
from pathlib import Path
import host

native = Path("source/native").resolve()
tests = native/"tests"
unit = (native/"src/models/h3/video_vae_encode.cpp").read_text()
checks = (tests/"volta/encoder_conv.cpp").read_text()
# Reuse the all-coefficient KCTRS check and its test dependencies, without another test main.
head = checks[:checks.index("conv::Weight pack(")] + "\n}\n"
unit = head + unit
unit = unit.replace("struct DevConv {", """struct DevConv {
  const ConvSpec* spec;
  const std::byte* raw;""")
unit = unit.replace("dev_convs[i] = {w, fmt};","dev_convs[i] = {&s, pinned->data(), w, fmt};")
before = """
  static int calls = 0;
  const bool measure = calls++ < 34;
  const auto& src = *dc.spec;
  Case c{src.name, shape.n, shape.h, shape.w, shape.c, src.k, src.t, src.r, stride_t, stride_hw};
  Data d;
  if (measure) {
    gpu::sync_download(stream);
    const auto* raw = reinterpret_cast<const __half*>(dc.raw + src.weight_off_bytes);
    const auto* bias = reinterpret_cast<const __half*>(dc.raw + src.bias_off_bytes);
    d.kctrs.assign(raw, raw + std::size_t(c.filters) * c.time * c.taps());
    d.bias.assign(bias, bias + c.filters);
    check_weight(c, d, dc.w, c.time - 1);
    if (residual) d.residual = test_gpu::download_vec<__half>(residual, c.outputs());
    // Copy only the unpadded interior. The oracle mirrors the original rows itself.
    const auto s = in.shape;
    const auto raw_in = test_gpu::download_vec<__half>(in.codes, std::size_t(s.n)*s.h*s.w*s.c);
    require(s.n == 2 && s.d == 1 && s.h == shape.h + c.before() + c.after() &&
            s.w == shape.w + c.before() + c.after() && s.c >= shape.c, c.name);
    d.x.resize(std::size_t(shape.n) * c.height * c.width * c.channels);
    for (int n = 0; n < s.n; ++n)
      for (int i = 0; i < c.height; ++i)
        for (int j = 0; j < c.width; ++j) {
          const auto from = ((n*s.h + i + c.before())*s.w + j + c.before())*s.c;
          const auto to = ((n*c.height+i)*c.width+j)*c.channels;
          std::copy_n(raw_in.data()+from, c.channels, d.x.data()+to);
        }
  }
"""
after = r"""
  if (measure) {
    gpu::sync_download(stream);
    const auto result = test_gpu::download_vec<__half>(y, c.outputs());
    const auto rows = encoder_oracle::positions(c, false);
    const auto e = encoder_oracle::compare(c, d, rows, result);
    const auto status = test_gpu::download_vec<unsigned>(in.workspace.status, 1).front();
    const nlohmann::json row{
        {"layer", src.name}, {"checked", rows.size()*c.filters}, {"status", status},
        {"fp64", e.relative(e.actual2)}, {"fp32_half", std::sqrt(e.vs_fma_half2/e.fma_half_norm2)},
        {"floor", e.relative(e.floor2)}, {"upstream_floor", e.relative(e.upstream_floor2)},
        {"max_abs", e.max_abs}, {"accepted", e.accepted() && !status}};
    std::printf("%s\n", row.dump().c_str());
  }
"""
point = unit.index("  conv::convolve(")
end = unit.index("\n}",point)
unit = unit[:point]+before+unit[point:end]+after+unit[end:]
probe = host.root/"tmp/local-check.cpp"
probe.write_text(unit)
obj = host.root/"tmp/local-check.o"
host.compile_one(host.enc,obj,["-I"+str(tests),"-I"+str(tests/"volta"),"-isystem",str(native/"third_party"),
                               "-fno-fast-math","-ffp-contract=off"],probe)
host.link("local-check",[obj],[])
