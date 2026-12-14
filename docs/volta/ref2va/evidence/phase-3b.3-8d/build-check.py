"""Record evaluated options and gates, without running a GPU or parsing terminal progress."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import sys

if not __debug__:
    raise RuntimeError("run without -O")
arch = int(sys.argv[1])
assert arch in (70, 86)
sm = arch == 70
release, debug, off = ("build-sm70", "debug", "off") if sm else ("modern", "modern-debug", "modern-off")


def output(*cmd):
    return subprocess.check_output(cmd, text=True)


def suite(build):
    result = {}
    tests = json.loads(output("ctest", "--test-dir", build, "--show-only=json-v1"))["tests"]
    for test in tests:
        props = {p["name"]: p["value"] for p in test["properties"]}
        result[test["name"]] = sorted(props.get("LABELS", []))
        if sm and "volta" in result[test["name"]]:
            assert props["RESOURCE_LOCK"] == ["gpu"]
    return result


def check(build):
    folder = Path(build)
    config = dict(re.findall(r"^(\w+):\w+=(.*)$", (folder / "CMakeCache.txt").read_text(), re.M))
    assert config["CMAKE_CUDA_ARCHITECTURES"] == str(arch)
    assert config["CMAKE_BUILD_TYPE"] == ("Debug" if build == debug else "Release")
    assert config["TELA_TESTS"] == ("OFF" if build == off or (sm and build == debug) else "ON")
    for lang in ("CUDA", "CXX"):
        assert config[f"CMAKE_{lang}_COMPILER_LAUNCHER"] == "ccache"
    commands = json.loads((folder / "compile_commands.json").read_text())
    by_path = {}
    for row in commands:
        by_path.setdefault(Path(row["file"]).name, []).append(row["command"])
    unit = "capability.cpp" if sm else "dit_sampler.cpp"
    command, = by_path[unit]
    if not sm:
        assert config["TELA_WARNINGS_AS_ERRORS"] == "ON" and "-Werror" in command
        assert "TELA_VOLTA_FMHA_ROOT" not in config and "TELA_VOLTA_CUTLASS_ROOT" not in config
        if build != debug:
            assert "-O3" in command and "-DNDEBUG" in command
    else:
        assert "-DTELA_VOLTA_DENSE=1" in command
        for row in commands:
            assert ("-DTELA_H3_ONLY" in row["command"]) == row["file"].endswith("/src/engine/registry.cpp")
        assert all("compute_70" in r["command"] for r in commands if r["file"].endswith(".cu"))
    engine, = [r["command"] for r in commands if r["file"].endswith("/src/engine/engine.cpp")]
    assert "tela_engine_core_obj" in engine and "-DTELA_STATIC" in engine
    for cmd in by_path["c_api.cpp"]:
        assert ("-DTELA_BUILDING_SHARED" in cmd) != ("-DTELA_STATIC" in cmd)
    products = {}
    for name in ("tela", "libtela.so", "libtela_engine.a"):
        path = folder / name
        products[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if name.endswith(".a"):
            continue
        deps = output("ldd", "-r", path)
        assert not re.search("undefined symbol|not found", deps)
        symbols = output("nm", "-C", path)
        assert "H3Pipeline::render(" in symbols and not re.search("Dense(Pipeline|Codecs)", symbols)
        for family in ("seedvr2", "relayvsr"):
            assert (f"models::{family}::family()" in symbols) != sm
    return dict(command=command, tests=config["TELA_TESTS"], products=products)


old, new = suite("old"), suite(release)
assert old == new and not suite(off)
if sm:
    assert [sum(label in values for values in new.values()) for label in ("cpu", "l0", "l1", "volta")] == [13, 10, 1, 11]
results = {b: check(b) for b in (release, debug, off)}
assert results[release]["products"] == results[off]["products"]
print(json.dumps(dict(arch=arch, compiler=output("g++-14", "--version").splitlines()[0],
                      cmake=output("cmake", "--version").splitlines()[0], nvcc=output("nvcc", "--version").splitlines()[-1],
                      builds=results, unchanged_labels=new), indent=2, sort_keys=True))
