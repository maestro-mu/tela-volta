"""Build an isolated host timing probe and an ASan/UBSan encoder using the tested SM70 archive."""
from pathlib import Path
import json
import shlex
import subprocess

root = Path.cwd()
build = root / "build-sm70"
commands = json.loads((build/"compile_commands.json").read_text())

def compile_one(name, output, flags, source=None):
    cmd = next(c for c in commands if c["file"].endswith("/"+name) and "encoder_check" not in c["output"])
    args = shlex.split(cmd["command"])
    if source:
        args[args.index(cmd["file"])] = str(source)
    args[args.index("-o")+1] = str(output)
    subprocess.run(["ccache",*args,*flags],cwd=build,check=True)

def link(name, objs, extra):
    link = (build/"CMakeFiles/test_volta_video_encoder.dir/link.txt").read_text()
    args = [s for s in shlex.split(link) if not s.startswith("-Wl,--dependency-file")]
    args[args.index("-o")+1] = str(root/"tmp"/name)
    if len(objs)>1:
        args = [a for a in args if not a.endswith("video_encoder.cpp.o")]
    idx = args.index("libtela_volta_codecs.a")
    args[idx:idx] = [*map(str,objs),*extra]
    subprocess.run(args,check=True,cwd=build)

enc = "video_vae_encode.cpp"
if __name__ == "__main__":
    flags = ["-fsanitize=address,undefined","-fno-sanitize-recover=all","-fno-omit-frame-pointer","-O1","-g"]
    objs = []
    for name in [enc,"video_encoder.cpp"]:
        obj = root/"tmp"/(name+".o")
        compile_one(name, obj, flags)
        objs.append(obj)
    link("sanitized",objs,flags)

    code = (root/"source/native/src/models/h3"/enc).read_text()
    code = "#include <chrono>\n#include <cstdio>\n" + code
    code = code.replace("  int out_y = 0;", """  using Clock = std::chrono::steady_clock;
      const auto start = Clock::now();
      double normalization_us = 0;
      int out_y = 0;""")
    code = code.replace("      for (int c = 0; c < k_latent_channels; ++c) {",
                        "      const auto before = Clock::now();\n      for (int c = 0; c < k_latent_channels; ++c) {")
    code = code.replace("      out_x += keep_w;", """      normalization_us += std::chrono::duration<double, std::micro>(Clock::now()-before).count();
          out_x += keep_w;""")
    code = code.replace("    out_y += keep_h;\n  }", """    out_y += keep_h;
      }
      const double stitch_us = std::chrono::duration<double, std::micro>(Clock::now()-start).count();
      std::printf("stitch_excluding_norm_us=%.3f norm_us=%.3f\\n", stitch_us-normalization_us, normalization_us);""")
    probe = root/"tmp"/enc
    probe.write_text(code)
    obj = root/"tmp/clock.o"
    compile_one(enc,obj,[],probe)
    link("clocked",[obj],[])
