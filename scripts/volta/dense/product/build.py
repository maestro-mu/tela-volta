"""Build only test drivers. Use the same production archives as test_volta_component."""
import hashlib
from pathlib import Path
import shlex
import subprocess as sp
import sys

here = Path(__file__).resolve().parent
source = here.parents[3]
build = Path(sys.argv[1]).resolve()
out = Path.cwd()


def read(path, digest):
    text = (source / path).read_text()
    if hashlib.sha256(text.encode()).hexdigest() != digest:
        raise ValueError(f"review changed fixture {path}")
    return text


def part(text, start, end):
    begin = text.index(start)
    return text[begin:text.index(end, begin)]


cta = read("scripts/volta/cta/l0.cpp", "b17d4907bdeccd43500934f92c364974444790f7d13d87499fbf1e641dfb6de7")
stress = read("scripts/volta/dense/bench.cpp", "51b889147957a5006aba23a4a1a06097d7d565541b4b0c7f024d1554637057a2")
component = read("native/tests/volta/component.cpp", "53bf435cea8ab1c5802afb4ac9e8d6e81ff218d2898a78d17bea89481037fdde")
fixtures = part(stress, "constexpr const char* stress", '#include "fixture.inc"')
fixtures += part(cta, "constexpr int full", "void validate_mapping")
fixtures += part(cta, "struct Case", "struct Run").replace("    a.set(data);", "    challenge(c, seed, data);\n    a.set(data);")
fixtures += part(component, "struct Graph {", "void print_errors").replace("check::require(", "TELA_CHECK(")
Path("fixture.inc").write_text(fixtures)
Path("cases.inc").write_text(part(cta, "void check_case", "void timing") + part(cta, "Case workload", "int run("))
Path("actions.inc").write_text(part(cta, '  if (action == "focus")', "  return 0;"))

flags = ["-O3", "-std=c++20", "-DNDEBUG", "-DTELA_VOLTA_DENSE=1", "-I" + str(source / "native/src")]
for path in (here / "compare.cu", here.parents[1] / "cta/compare.cu"):
    target = "layout.o" if path.parent == here else "words.o"
    sp.run(["ccache", "nvcc", "-ccbin", "/usr/bin/g++-14", "-arch=sm_70", *flags, "-c", path, "-o", target], check=True)
sp.run(["ccache", "g++-14", *flags, "-Wall", "-Wextra", "-Werror", "-Wno-missing-field-initializers",
        "-ffp-contract=off", "-I.", "-isystem", "/usr/local/cuda-12.9/include",
        "-c", here / "benchmark.cpp", "-o", "benchmark.o"], check=True)
link = shlex.split((build / "CMakeFiles/test_volta_component.dir/link.txt").read_text())
link = [x for x in link if "--dependency-file" not in x]
i = link.index("-o")
link[i + 1] = out / "product"
link[i - 1:i] = [out / obj for obj in ("benchmark.o", "words.o", "layout.o")]
sp.run(link, cwd=build, check=True)
