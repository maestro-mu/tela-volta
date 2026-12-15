"""Extra numerical pass. Snapshot dispatch before check_output restores V."""
from pathlib import Path
import shutil

target = Path("before")
target.mkdir(mode=0o700)
(target / "tmp").mkdir(mode=0o700)
for name in ("gpu.sh", "variants", "variants.h", "pack.h", "cases.inc", "actions.inc", "layout_bench.h"):
    shutil.copyfile(name, target / name)


def edit(text, old, new):
    if text.count(old) != 1:
        raise ValueError(old)
    return text.replace(old, new)


route = Path("route.cpp").read_text()
signature = "void selected(ac::Execution e, ac::Segment s, int prefix, int rows, bool causal, cudaStream_t stream)"
route = edit(route, signature, signature.replace("selected", "run_dispatch"))
route += """
float* before_restore = nullptr;
""" + signature + """ {
  run_dispatch(e, s, prefix, rows, causal, stream);
  const auto n = std::size_t(e.shape.batches) * e.shape.queries * e.shape.heads * 128;
  if (before_restore && n)
    CUDA_CHECK(cudaMemcpyAsync(before_restore, e.memory.out, n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
}
"""
(target / "route.cpp").write_text('#include "core/check.h"\n' + route)
fixture = Path("fixture.inc").read_text()
fixture = edit(fixture, "  Array<unsigned> diff(7);", """  Array<unsigned> diff(8);
  Array<float> first(f.q.size), second(f.q.size);
  before_restore = first.ptr();""")
(target / "fixture.inc").write_text(fixture)
bench = "extern float* before_restore;\n" + Path("bench.cpp").read_text()
bench = edit(bench, "    test.numeric(i, stream);", """    before_restore = second.ptr();
    test.numeric(i, stream);
    before_restore = nullptr;""")
bench = edit(bench, "    compare(baseline.out, test.out, 0);", """    compare(baseline.out, test.out, 0);
    if (!state[0]) compare(first, second, 7);""")
bench = edit(bench, 'std::printf(",%u,%u", d[6], workspace.mask);',
             'std::printf(",%u,%u,%zu,%u", d[6], workspace.mask, state[0] ? std::size_t(0) : first.size, d[7]);')
bench = edit(bench, "k_diff,v_diff,packed_mask", "k_diff,v_diff,packed_mask,before_words,before_diff")
(target / "bench.cpp").write_text(bench)
