"""Relink the existing Release objects. Count copies in CLI, inject cancellation only in the dedicated DSO."""
from pathlib import Path
import shlex
import subprocess as sp

build = Path("build-sm70")
src = (build / "observe.cpp").resolve()
prior = Path(__file__).resolve().parent.parent / "phase-3b.3-7"
sp.run(["patch", "--fuzz=0", "-s", "-o", src, prior / "observe.cpp", Path(__file__).with_name("observe.patch")],
       check=True)
objects = [f"tela_volta_pipeline.dir/src/models/h3/{unit}.cpp.o"
           for unit in ("pipeline", "pipeline/conditioning", "pipeline/volta", "codecs_fp32")]
objects += ["tela.dir/src/engine/c_api.cpp.o", "tela-cli.dir/apps/tela/render.cpp.o"]
symbols = sp.check_output(["nm", "-u"] + [build / "CMakeFiles" / p for p in objects], text=True).splitlines()
need = dict(refresh="5Cache7refresh", encode="6encodeERKNS0_6TokensERKNS0_7Picture", denoise="5dense7denoise",
            render="6detail6render", video="11Fp16Decoder6decode", audio="audio_vae6decode", sheets="6engine13encode_sheets",
            media="18write_output_media")
names = {}
for key, sub in need.items():
    names[key], = {s.split()[-1] for s in symbols if sub in s}
names.update(open="tela_open_ex", sync_copy="cudaMemcpy", copy="cudaMemcpyAsync", launch="cudaLaunchKernel")
(build / "symbols.h").write_text("".join(f'#define SYMBOL_{k} "{s}"\n' for k,s in names.items()))
for label, flag in [("observed", "-DCLI"), ("cancel", "-DINTERRUPTS"), ("observed-api", "-DAPI")]:
    cli = flag == "-DCLI"
    out = Path(label) / ("tela" if cli else "libtela.so")
    out.parent.mkdir(exist_ok=True)
    cmd = ["ccache", "g++-14", "-std=c++20", "-fPIC", "-O3", "-DNDEBUG", "-DTELA_VOLTA_DENSE=1",
           "-Wall", "-Wextra", "-Werror", "-Wno-missing-field-initializers", flag,
           "-I.", "-I../source/native/src", "-I../source/native/include", "-I/usr/local/cuda-12.9/include",
           "-isystem", "../source/native/third_party", "-c", src, "-o", f"{label}.o"]
    sp.run(cmd, cwd=build, check=True)
    target = "tela-cli" if cli else "tela"
    link = shlex.split((build / f"CMakeFiles/{target}.dir/link.txt").read_text())
    link = [x.replace(r"\$ORIGIN", "$ORIGIN") for x in link if "--dependency-file" not in x]
    link[link.index("-o")+1] = "../" + str(out)
    link.insert(1, f"{label}.o")
    for k, name in names.items():
        if k == "launch" and label != "cancel":
            continue
        if k in ("copy", "sync_copy") and label == "observed-api":
            continue
        if k in ("open", "media") and not cli:
            continue
        link.append("-Wl,--wrap=" + name)
    sp.run(link, cwd=build, check=True)
    sp.run(["sha256sum", out], check=True)
