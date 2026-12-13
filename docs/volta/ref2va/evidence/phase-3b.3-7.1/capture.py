"""Relink a separate diagnostic CLI with GNU ld. Keep the production binary intact."""
from pathlib import Path
import shlex
import subprocess as sp

b = Path("build-sm70")
symbols = {}
for line in (b / "symbols.h").read_text().splitlines():
    _, name, value = shlex.split(line)
    symbols[name] = value
link = shlex.split((b / "CMakeFiles/tela-cli.dir/link.txt").read_text())
link = [x.replace(r"\$ORIGIN", "$ORIGIN") for x in link if "--dependency-file" not in x]
link[link.index("-o") + 1] = "../capture"
link.insert(1, "capture.o")
for sym in ("SYMBOL_audio", "SYMBOL_denoise"):
    link.append("-Wl,--wrap=" + symbols[sym])
src = Path(__file__).with_suffix(".cpp").resolve()
sp.run(["ccache", "g++-14", "-std=c++20", "-O3", "-DNDEBUG", "-DTELA_VOLTA_DENSE=1",
        "-Wall", "-Wextra", "-Werror", "-Wno-missing-field-initializers",
        "-I.", "-I../source/native/src", "-I../source/native/include", "-I/usr/local/cuda-12.9/include",
        "-isystem", "../source/native/third_party", "-c", src, "-o", "capture.o"], cwd=b, check=True)
sp.run(link, cwd=b, check=True)
