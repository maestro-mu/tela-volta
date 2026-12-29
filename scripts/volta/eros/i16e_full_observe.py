"""Use the 4F.1c full trajectory recorder on the frozen 0B Release build."""
import csv
import json
import os
from pathlib import Path
import subprocess as sp
import sys

from i16e_observe import replace_once, sha

LAB = Path(__file__).resolve().parent
OUT = Path("observed")


def build():
    OUT.mkdir(mode=0o700)
    src = (LAB/"relink.py").read_text()
    src = replace_once(src, 'before("return out;",', 'before("ctx.capture_peak();\\n  return out;",')
    src = replace_once(src, 'flags = (build / "CMakeFiles/tela_h3_dit.dir/flags.make")',
                       '''target = {"linear": "tela_nn", "codecs_fp32": "tela_h3_pipeline",
              "volta": "tela_h3_pipeline"}.get(file.stem, "tela_h3_dit")
    flags = (build / f"CMakeFiles/{target}.dir/flags.make")''')
    (OUT/"relink.py").write_text(src)
    (OUT/"observe.h").write_bytes((LAB/"observe.h").read_bytes())
    sp.run([sys.executable, "-B", OUT/"relink.py"], check=True)
    assert len(list(OUT.glob("*.o"))) == 6
    # Exercise the actual capture hooks on a tiny GPU buffer before full-length runs.
    (OUT/"smoke.cpp").write_text(r"""
#include "observe.h"
#include <array>
int main() {
  if (record::calibration || record::detailed) return 2;
  record::start();
  record::stage("load");
  auto stream = tela::gpu::Stream::create(false, true);
  std::array<float, 5> row{};
  float* ptr = nullptr;
  CUDA_CHECK(cudaMalloc(&ptr, sizeof(row)));
  for (int s = 0; s < 8; ++s) {
    record::step = s;
    record::block = s + 1;
    for (int j = 0; j < 5; ++j) row[j] = float(s * 5 + j);
    CUDA_CHECK(cudaMemcpyAsync(ptr, row.data(), sizeof(row), cudaMemcpyHostToDevice, stream));
    record::save(record::latent, ptr, row.size(), stream);
    CUDA_CHECK(cudaMemsetAsync(ptr, 0, sizeof(row), stream));
    record::op(reinterpret_cast<unsigned*>(ptr), stream);
  }
  record::stage("mux");
  CUDA_CHECK(cudaFree(ptr));
}
""")
    sp.run("""g++-14 -std=c++20 -O3 -DNDEBUG -DTELA_VOLTA_DENSE=1 -Isource/native/src
           -Isource/native/include -Isource/native/third_party -I/usr/local/cuda-12.9/include
           observed/smoke.cpp -Lbuild -Wl,--start-group -ltela_common -ltela_gpu -ltela_core -Wl,--end-group
           -L/usr/local/cuda-12.9/lib64 -lcudart -lcublas -lcublasLt -lpthread -ldl -o observed/smoke""".split(), check=True)


def smoke():
    import struct
    d = Path("data/smoke")
    d.mkdir()
    sp.run([OUT/"smoke"], env=dict(os.environ, CAPTURE=str(d.resolve())), check=True)
    assert (d/"post.f32").read_bytes() == struct.pack("<40f", *range(40))
    assert [r[1] for r in csv.reader((d/"stages.csv").open())] == ["load", "mux"]
    assert [(int(r["step"]), int(r["block"]), r["fatal"]) for r in csv.DictReader((d/"ops.csv").open())] == [
        (s, s+1, "0") for s in range(8)]
    assert not (d/"hidden.f32").exists() and not (d/"samples.f32").exists()
    paths = [*sorted(OUT.iterdir()), Path("build/tela"), Path("build/libtela.so")]
    libs = {}
    for f in ("build/tela", "build/libtela.so", "observed/tela"):
        ldd = sp.check_output(["ldd", f], text=True)
        assert "not found" not in ldd
        libs[f] = [l.split(" (0x")[0].strip() for l in ldd.splitlines()]
    Path("evidence/build.json").write_text(json.dumps(dict(hashes={str(p): sha(p) for p in paths},
        libraries=libs, smoke=dict(exit=0, ordered_steps=8, bytes=(d/"post.f32").stat().st_size)), indent=2)+"\n")


if __name__ == "__main__":
    assert __debug__ and not any(k in os.environ for k in ("CAPTURE", "CALIBRATION", "DETAIL"))
    {"build": build, "smoke": smoke}[sys.argv[1]]()
