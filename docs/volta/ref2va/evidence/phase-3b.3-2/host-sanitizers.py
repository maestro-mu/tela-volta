import concurrent.futures
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

work = Path(sys.argv[1])
source = work / "source"
build = work / "build-sm70"
output = work / "host-sanitizers"
output.mkdir(exist_ok=True)
commands = json.loads((build / "compile_commands.json").read_text())
entries = {str(Path(e["file"]).relative_to(source)): e for e in commands}
files = ["native/src/models/h3/" + name + ".cpp" for name in ["cache", "request", "layout", "timestep", "dit_window_request", "pack", "geometry"]]
files += ["native/src/models/common/blob_store.cpp", "native/src/models/common/quantize_cache.cpp", "native/src/core/safetensors.cpp"]
tests = ["text_states", "text_precision", "layout_regroup", "model_modulation", "engine_request", "engine_cache", "model_blob_store"]
files += ["native/tests/cpu/" + name + ".cpp" for name in tests]
records = []

def compile_file(path):
    e = entries[path]
    args = shlex.split(e["command"])
    args = ["-O1" if arg == "-O3" else arg for arg in args]
    obj = output / (Path(path).stem + ".o")
    args[args.index("-o") + 1] = str(obj)
    args += ["-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-g1"]
    args.insert(0, "/usr/bin/ccache")
    p = subprocess.run(args, cwd=e["directory"], capture_output=True, text=True)
    (output / (Path(path).stem + ".compile.log")).write_text(p.stdout + p.stderr)
    return {"file": path, "argv": args, "exit_code": p.returncode}

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    records = list(pool.map(compile_file, files))
(work / "logs/host-sanitizer-build.json").write_text(json.dumps(records, indent=2) + "\n")
if any(r["exit_code"] for r in records):
    sys.exit(1)
objects = [output / (Path(path).stem + ".o") for path in files if "/tests/" not in path]
libs = ["-L", str(build), "-Wl,--start-group"]
libs += ["-l" + name for name in ["tela_volta_pipeline", "tela_volta_text", "tela_volta_codecs", "tela_volta_dit", "tela_volta_nn", "tela_volta", "tela_core"]]
libs += ["-Wl,--end-group", "-L", "/usr/local/cuda-12.9/lib64", "-lcudart", "-lcublasLt", "-pthread", "-ldl", "-lrt"]
env = dict(os.environ, ASAN_OPTIONS="detect_leaks=1:halt_on_error=1", UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1")
results = []

def execute(name, obj_list, expected_failure=False):
    binary = output / name
    args = ["g++-14", "-fsanitize=address,undefined", "-fno-omit-frame-pointer", str(output / ("text_precision.o" if expected_failure else name + ".o")), *map(str, obj_list), *libs, "-o", str(binary)]
    subprocess.run(args, check=True)
    p = subprocess.run([binary], env=env, capture_output=True, text=True, timeout=180)
    (work / "logs" / ("host-" + name + ".log")).write_text(p.stdout + p.stderr)
    results.append({"label": name, "argv": [str(binary)], "exit_code": p.returncode, "expected_failure": expected_failure})
    (work / "logs/host-sanitizers.json").write_text(json.dumps(results, indent=2) + "\n")
    if (p.returncode != 0) != expected_failure:
        raise RuntimeError("unexpected result: " + name)

for name in tests:
    execute(name, objects)
for name in ["request", "cache"]:
    path = "native/src/models/h3/" + name + ".cpp"
    text = (source / path).read_text()
    if name == "request":
        start = text.index('  for (const auto name : {"text_uncond"')
        end = text.index('  r.text =', start)
        text = text[:start] + text[end:]
    else:
        text = text.replace("    validate_prompt(p);\n", "")
    mutated = output / (name + "-before-fix.cpp")
    mutated.write_text(text)
    args = shlex.split(entries[path]["command"])
    args = ["-O1" if arg == "-O3" else arg for arg in args]
    args[args.index("-c") + 1] = str(mutated)
    obj = output / (name + "-before-fix.o")
    args[args.index("-o") + 1] = str(obj)
    subprocess.run(["/usr/bin/ccache", *args, "-fsanitize=address,undefined", "-fno-omit-frame-pointer"], cwd=build, check=True)
    execute(name + "-before-fix", [obj if p.stem == name else p for p in objects], True)
