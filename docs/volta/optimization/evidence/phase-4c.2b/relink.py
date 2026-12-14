"""Replace the test main in the existing CMake link, wrapping only compat::dispatch."""
from pathlib import Path
import shlex
import subprocess as sp

build = Path("tests70")
target = "test_volta_ref2va_request"
lines = sp.check_output(["nm", "-u", build / "libtela_kernels.a"], text=True).splitlines()
symbol, = {s.split()[-1] for s in lines if "6compat8dispatch" in s}
print(symbol, flush=True)
sp.run(["ccache", "g++-14", "-std=c++20", "-O3", "-DNDEBUG", "-DTELA_VOLTA_DENSE=1",
        "-Wall", "-Wextra", "-Werror", "-Wno-missing-field-initializers", "-Isource/native/src",
        "-Isource/native/include", "-I/usr/local/cuda-12.9/include", "-isystem", "source/native/third_party",
        f'-DSYMBOL="{symbol}"', "-c", "observe.cpp", "-o", "observe.o"], check=True)
link = shlex.split((build / f"CMakeFiles/{target}.dir/link.txt").read_text())
link = [x for x in link if "--dependency-file" not in x]
link[link.index("-o") + 1] = "../observe"
obj, = [i for i, x in enumerate(link) if x.endswith("ref2va_request.cpp.o")]
link[obj] = "../observe.o"
sp.run(link + ["-Wl,--wrap=" + symbol], cwd=build, check=True)
sp.run(["sha256sum", build / target, "observe", "observe.cpp"], check=True)
