"""Relink only the diagnostic executable, from the exact release .o and .a files."""
from pathlib import Path
import shlex
import subprocess as sp

build = Path("build").resolve()
out = Path("observed").resolve()
out.mkdir(exist_ok=True)
symbols = sp.check_output(["nm", build / "tela"], text=True).splitlines()
aliases = {}
for key, match in {
    "denoise": "5dense7denoiseERKNSt10filesystem7__cxx114pathERKNS0_7Request",
    "finite": "4norm3f3212check_finiteEPKfm",
    "dense_check": "12check_outputIfEEvNS1_9ExecutionE",
    "select_keys": "8generate11select_keysE",
    "complement": "8generate10complementE",
    "spark_check": "6sparse12check_resultE",
}.items():
    aliases[key], = {x.split()[-1] for x in symbols if match in x and "stub" not in x
                     and x.split()[-1].startswith("_ZN4tela") and "." not in x}
(out / "symbols.h").write_text("".join(f'#define SYM_{k} "{s}"\n' for k, s in aliases.items()))
sp.run(["ccache", "g++-14", "-std=c++20", "-O3", "-DNDEBUG", "-DTELA_VOLTA_DENSE=1",
        "-Wall", "-Wextra", "-Werror", "-Wno-missing-field-initializers", "-Iobserved",
        "-Isource/native/src", "-Isource/native/include", "-isystem", "/usr/local/cuda-12.9/include",
        "-isystem", "source/native/third_party", "-c", "observe.cpp", "-o", out / "observe.o"], check=True)
link = shlex.split((build / "CMakeFiles/tela-cli.dir/link.txt").read_text())
link = [x.replace(r"\$ORIGIN", "$ORIGIN") for x in link if "--dependency-file" not in x]
link[link.index("-o") + 1] = out / "tela"
link.insert(1, out / "observe.o")
wrappers = [aliases["denoise"], aliases["finite"], "cudaLaunchKernel", "cudaHostRegister", "cudaHostUnregister"]
sp.run(link + ["-Wl,--wrap=" + symbol for symbol in wrappers], cwd=build, check=True)
sp.run(["sha256sum", "bin/tela", "observed/tela"], check=True)
