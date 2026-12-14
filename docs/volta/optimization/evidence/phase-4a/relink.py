"""Use the release CLI's exact static link list with three diagnostic GNU ld wrappers."""
from pathlib import Path
import shlex
import subprocess as sp

build = Path("build-sm70")
out = Path("observed")
out.mkdir()
symbols = {}
for label, archive, needle in (("denoise", "h3_pipeline", "5dense7denoise"),
                               ("finish", "h3_dit", "5dense9Workspace6finish"),
                               ("gemm", "kernels", "6linear10dense_gemm")):
    lines = sp.check_output(["nm", "-u", build / f"libtela_{archive}.a"], text=True).splitlines()
    symbols[label], = {s.split()[-1] for s in lines if needle in s}
(out / "symbols.h").write_text("".join(f'#define SYMBOL_{key} "{value}"\n' for key, value in symbols.items()))
for unit in ("observe", "reference"):
    sp.run(["ccache", "g++-14", "-std=c++20", "-O3", "-DNDEBUG", "-DTELA_VOLTA_DENSE=1",
            "-Wall", "-Wextra", "-Werror", "-Wno-missing-field-initializers", "-Iobserved", "-Isource/native/src",
            "-Isource/native/include", "-I/usr/local/cuda-12.9/include", "-isystem", "source/native/third_party",
            "-c", f"{unit}.cpp", "-o", f"observed/{unit}.o"], check=True)
link = shlex.split((build / "CMakeFiles/tela-cli.dir/link.txt").read_text())
link = [x.replace(r"\$ORIGIN", "$ORIGIN") for x in link if "--dependency-file" not in x]
link[link.index("-o") + 1] = "../observed/tela"
link.insert(1, "../observed/observe.o")
sp.run(link + ["-Wl,--wrap=" + symbol for symbol in symbols.values()], cwd=build, check=True)
flags = link[link.index("-o") + 2:]
sp.run([link[0], "../observed/reference.o", "-o", "../observed/reference", *flags, "-lcupti"], cwd=build, check=True)
sp.run(["sha256sum", build / "tela", out / "tela", out / "reference"], check=True)
