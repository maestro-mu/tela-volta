"""Build an isolated broken ModelSpec, leaving CMake products untouched."""
import json
from pathlib import Path
import shlex
import subprocess as sp

b = Path("build-sm70")
work = Path("tmp/mutation").resolve()
work.mkdir()
src = Path("source/native/src/models/h3/pipeline.h")
dest = work / "models/h3/pipeline.h"
dest.parent.mkdir(parents=True)
old = ".supports_image = variant != ModelVariant::video_only"
assert src.read_text().count(old) == 1
dest.write_text(src.read_text().replace(old, ".supports_image = true"))
link = shlex.split((b / "CMakeFiles/test_volta_contract.dir/link.txt").read_text())
link = [v for v in link if "--dependency-file" not in v]
for row in json.loads((b / "compile_commands.json").read_text()):
    if not row["file"].endswith(("/volta/contract.cpp", "/h3/pipeline_dense.cpp")):
        continue
    cmd = shlex.split(row["command"])
    obj = str(work / Path(row["output"]).name)
    cmd[cmd.index("-o") + 1] = obj
    sp.run(["ccache", cmd[0], "-I" + str(work), *cmd[1:]], cwd=b, check=True)
    if row["output"] in link:
        link[link.index(row["output"])] = obj
    else:
        link.insert(1, obj)
exe = work / "contract"
link[link.index("-o") + 1] = str(exe)
sp.run(link, cwd=b, check=True)
bad = sp.run([exe], capture_output=True, text=True)
print("supports_image forced true, exit", bad.returncode, bad.stdout, bad.stderr)
assert bad.returncode == 1 and "Volta H3 probe and pipeline" in bad.stdout + bad.stderr
sp.run([b / "test_volta_contract"], check=True)
