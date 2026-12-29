"""Extend the frozen 4F.1b measurement harness, without changing its CUDA event boundaries."""
from pathlib import Path

from i16e_observe import replace_once

EVIDENCE = Path(__file__).resolve().parents[3] / "docs/volta/optimization/evidence"


def extend():
    src = (EVIDENCE / "phase-4f.1b/probe.cpp").read_text()
    for old, new in (
        ("bits == 4 || bits == 8", "bits == 4 || bits == 8 || bits == 16"),
        ("bits == 4 && exponents", "bits != 8 && exponents"),
        ("const bool four = bits == 4;", "const bool four = bits != 8, i16e = bits == 16;"),
        ("2*(nk/group + k + rank*(k+n))", "(i16e ? nk/16+4 : 2*(nk/group)) + 2*(k + rank*(k+n))"),
        ("source.alloc<__half>(nk/group);", """if (i16e) {
      source.alloc<unsigned char>(nk/16);
      source.alloc<float>(1);
    } else source.alloc<__half>(nk/group);"""),
        ("w.w_scale = weights.copy<__half>(host[2], nk/group);", """if (i16e) {
      w.block_scale = weights.copy<unsigned char>(host[2], nk/16);
      w.scale = weights.copy<float>(host[7], 1);
    } else w.w_scale = weights.copy<__half>(host[2], nk/group);"""),
        ("w.group_size = group;", "w.group_size = i16e ? w4::i16e_group : group;"),
        ("w.scale_stride = k/group;", "w.scale_stride = k/w.group_size;"),
        ("a16::NumericPolicy::strict", "a16::NumericPolicy::diagnostic"),
        ("if (result) return int(result);", "if (result && (!expanded || repeats)) return int(result);"),
        ("return 0;", "return int(result);"),
        ("download(exponents,", "if (!i16e) download(exponents,"),
        ("if (repeats) replay", """unsigned warning;
  download(&warning, status+1, sizeof(warning));
  memory[7] = warning;
  if (repeats) replay"""),
        ("if (repeats) replay(run, stream, y, status, output, mn);", """if (repeats) {
    replay(run, stream, y, status, output, mn);
    download(&warning, status+1, sizeof(warning));
    TELA_CHECK(memory[7] == warning, "Graph diagnostic mismatch");
  }"""),
    ):
        src = replace_once(src, old, new)
    return src


if __name__ == "__main__":
    Path("read/probe.cpp").write_text(extend())
