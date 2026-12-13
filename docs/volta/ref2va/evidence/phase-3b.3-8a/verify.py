"""Reconcile the published 8A records without a GPU, checkpoint or media files."""
import json
from pathlib import Path
import re

root = Path(__file__).resolve().parent
prior = root.parent / "phase-3b.3-7.1"


def read(name, folder=root):
    return (folder / name).read_text(encoding="utf-8")


def load(name, folder=root):
    return json.loads(read(name + ".json", folder))


def log(name, folder=root):
    return read(name + ".log", folder)


def build():
    result = log("build")
    exports = re.findall(r"^tela_\w+$", result, re.M)
    assert "#define TELA_ABI_VERSION 5u" in result
    assert len(set(exports)) == 21 and exports == re.findall(r"^tela_\w+$", log("build-final", prior), re.M)
    for file in ("tela", "libtela.so", "pipeline_dense.cpp.o"):
        old, new = re.findall(r"^([0-9a-f]{64})  (?:base|build-sm70)/(?:.*/)?" + re.escape(file) + "$", result, re.M)
        assert old == new
    assert log("inputs").count(": OK") == 13
    for name, n in (("cpu", 13), ("l0", 10), ("shapes", 1)):
        assert f"0 tests failed out of {n}" in log(name) and log(name).count("Passed") == n
    assert "volta_contract ok" in log("mutation") and "forced true, exit 1" in log("mutation")
    assert "**0** hot spill(s), **2** allowlisted cold spill(s), **223**" in log("spills")
    assert "perf-lint OK (0 violations" in log("perf")
    assert re.findall(r":\s+(\d+) /\s+\d+ dirty files", log("style")) == ["0"] * 4
    closure = load("closure")
    paths = []
    for name, targets, units, unique in (("build-sm70", 10, 99, 96), ("modern", 21, 182, 180)):
        files = [path for sources in closure[name].values() for path in sources]
        assert (len(closure[name]), len(files), len(set(files))) == (targets, units, unique)
        paths.append(set(files))
    assert len(paths[0] & paths[1]) == 81
    before, after = log("modern-base"), log("modern-final")
    for record in (before, after):
        assert len(re.findall(r"^[0-9a-f]{64}  CMakeFiles/.*\.cpp\.o$", record, re.M)) == 4
        assert "build_h3_modes" in record and "dit_sampler.cpp FAILED" in record
        assert record.count("[-Werror=stringop-overflow=]") == 2
    assert re.findall(r"^.*error:.*$", before, re.M) == re.findall(r"^.*error:.*$", after, re.M)


def normalize(line):
    return re.sub(r"vram_bytes=\d+ ", "", line)


def compare():
    baseline = load("baseline")
    full = baseline["full"]
    old_lcm = load("lcm-compare", prior)
    assert full["t2va"]["lcm"]["mp4_sha256"] == old_lcm["toy"]["file_sha256"]
    assert full["ref2va"]["lcm"]["mp4_sha256"] == old_lcm["lcm-full"]["file_sha256"]
    assert full["ref2va"]["res_multistep"]["mp4_sha256"] == load("media", prior)["media"]["B"]["file_sha256"]
    old = load("steps", prior)
    short = load("short")
    suite = log("short-suite")
    for name, n in (("lcm", 26), ("res1", 42), ("toy-lcm", 25), ("toy-res", 33)):
        row = short[name]
        ref = not name.startswith("toy-")
        sampler = "lcm" if name.endswith("lcm") else "res_multistep"
        assert row["sampler"] == sampler and row["matched_files"] == n
        assert f"byte match {name}: {n} diagnostic files" in suite
        assert f"{row['mp4']}  run/{name}-cli.mp4" in suite
        if name != "toy-lcm":
            key = ("ref2va_" if ref else "t2va_") + sampler
            assert row["mp4"] == baseline["short"]["mp4_sha256"][key]
        trace = log(name)
        comparator = log(name, prior) if ref else log("base-" + name)
        for line in trace.splitlines():
            if line.startswith(("prompt rows=", "sheet h=", "layout rows=", "trajectory ref_", "raw rgb=")):
                assert normalize(line) in normalize(comparator)
        assert f"raw rgb={row['rgb24']} pcm={row['pcm']}" in trace
        assert "trajectory ref_unchanged=1 pinned_bytes=0" in trace
        assert len(re.search(r"^step_ms (.*)$", trace, re.M)[1].split()) == 8
        assert f"--sampler {sampler}" in log(name + "-cli")
        tensors = row["inputs"]
        assert all(t["dtype"] == "F32" for t in tensors.values())
        assert tensors["text"]["shape"] == [180 if ref else 91, 5120]
        assert tensors["text"]["sha256"] in trace
        assert tensors["cond_video"]["shape"] == [60 if ref else 0, 96]
        assert tensors["sigmas"]["sha256"] == old["inputs"]["sigmas"]["sha256"]
        if ref:
            assert row["mp4"] == old[name]
            for key in ("text", "cond_video", "noise_video", "noise_audio"):
                assert tensors[key]["sha256"] == old["inputs"][key]["sha256"]
        for part in ("video", "audio"):
            assert tensors["step_noise_" + part]["shape"][0] == (7 if sampler == "lcm" else 0)
        steps = row["steps"]
        pred = steps["prediction"]
        assert len(pred) == len(steps["latent"]) == 8 and pred[-1] == steps["latent"][-1]
        assert steps["history"] == ([] if sampler == "lcm" else pred[:7] + [pred[6]])
        assert steps["reference"] == ([tensors["cond_video"]["sha256"]] * 8 if name == "res1" else [])
    for a, b in (("lcm", "res1"), ("toy-lcm", "toy-res")):
        assert short[a]["steps"]["prediction"][0] == short[b]["steps"]["prediction"][0]
        assert short[a]["mp4"] != short[b]["mp4"]


def lifecycle():
    cases = ("l0 shapes vae pipeline base-toy-lcm base-toy-res lcm res1 toy-lcm toy-res "
             "lcm-cli res1-cli toy-lcm-cli toy-res-cli lcm-read res1-read reject request samplers lifecycle")
    for name in cases.split():
        record = log(name)
        assert "locked /tmp/tela-volta-phase2a.lock " in record
        assert record.count("idle ['Tesla V100-PCIE-32GB") == 2 and "\nexit 0\n" in record
    assert "retry exact" in log("vae") and "pinned_after_bytes=0" in log("vae")
    assert "volta_pipeline ok" in log("pipeline") and log("reject").count("tela: ") == 10
    assert log("saved-suite").count("archived request vs direct: video bit-exact") == 2
    assert "retry: both latent files bit-exact" in log("saved-suite")
    request = log("request")
    assert re.findall(r"^step=(\d+) .* warnings=0$", request, re.M) == list("01234567") * 2
    before, after = re.search(r"memory_before=(\d+) memory_after=(\d+) pins_before=0 pins_after=0", request).groups()
    assert before == after and "volta_ref2va_request ok" in request
    for name, count in (("samplers", 6), ("lifecycle", 13)):
        record = log(name)
        assert record.count("blocks=400 previews=8 stages=6") == count and "volta_ref2va_api ok" in record
        assert "refused render cancelled" in record and "hit=0 blocks=" in record and "hit=1 blocks=" in record
    assert "LCM/res_multistep/LCM, block 53 cancel/retry" in log("samplers")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    build()
    compare()
    lifecycle()
    print("8A records agree. Modern dit_sampler.cpp remains a known compile failure.")
