"""Collect only small derived data on sweet. Keep traces, checkpoint data and media private."""
import hashlib
import json
from pathlib import Path
import re
import subprocess as sp
import sys

E = Path("source/docs/volta/ref2va/evidence")
PREV = E / "phase-3b.3-8d"
sys.path.insert(0, str((E / "phase-3b.3-7").resolve()))
from compare import decode, fields


def check(value, context):
    if not value:
        raise ValueError(context)


def digest(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def save(name, value):
    Path(name + ".json").write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def command(*args):
    return sp.check_output(args, text=True).strip()


def stages(log):
    matches = re.findall(r"^\[tela:perf\] (prompt_ms=.*|pack_ms=.*)$|^clip i=(.*)$", log, re.M)
    check(len(matches) == 3, matches)
    times = {k: float(v) for k, v in re.findall(r"(\w+_ms)=([0-9.]+)", str(matches))}
    check(len(times) == 11, times)
    times["clip_s"] = float(re.search(r"^clip .* s=([0-9.]+)", log, re.M)[1])
    check("cache prompt=miss sheet=miss guide=miss sound=miss" in log and "hit=0" in log and
          "backend=volta_native dit=W8A16 text=W8A16 state=fp32 video_vae=fp16 audio_vae=fp32" in log, log[-600:])
    return times


def baseline():
    text = Path("baseline.log").read_text()
    check(text.count("clip i=") == 3 and "exit 0" in text, "incomplete baseline")
    runs = []
    for i in range(1, 4):
        run = json.loads(Path(f"base{i}.json").read_text())
        clip = re.search(r"^clip .*?base" + str(i) + r"\.mp4 .*?$", text, re.M)
        record, text = text[:clip.end()], text[clip.end():]
        check(run["run_index"] == i and run["exit_code"] == 0 and not run["failures"], run)
        check("steps=8 shift=12/3" in record, "schedule")
        runs.append(dict(memory=run, stages=stages(record), nfe_from_lcm_schedule=8))
    save("baseline", runs)


def compare_outputs():
    archive = Path.home() / "tela-phase3b3-8d/run"
    base, _, _ = decode(archive / "lcm-full.mp4", None)
    verified = json.loads((PREV / "lcm-full-decoded.json").read_text())["lcm-full"]
    check(all(base[k] == v for k, v in verified.items() if k != "matching_frame_hashes"), "archive")
    result = {}
    for name in ("base1", "base2", "base3", "full"):
        record = decode(Path(f"run/{name}.mp4"), name if name == "base1" else None)[0]
        check(all(record[k] == base[k] for k in fields), name)
        result[name] = {k: record[k] for k in verified if k != "matching_frame_hashes"}
        result[name]["matching_frame_hashes"] = len(record["frame_sha256"])
    for kind in ("strip", "crop"):
        value = digest(f"run/base1-{kind}.png")
        check(value == digest(archive / f"lcm-full-{kind}.png"), kind)
        result["base1"][kind + "_sha256"] = value
    for name in ("warmup", "short", "probe"):
        value = digest(f"run/{name}.mp4")
        check(value == digest(archive / "lcm-cli.mp4"), name)
        result[name] = dict(file_sha256=value)
    for name, old in (("probe", "lcm"), ("full", "observed-lcm-full")):
        log = (PREV / "logs" / (old + ".log")).read_text()
        stats = json.loads(Path(f"run/{name}/stats.json").read_text())
        for key in ("video_sha256", "audio_sha256", "raw_audio_sha256"):
            check(stats[key] in log, key)
        request = digest(f"run/{name}/request.safetensors")
        expected = (json.loads((E / "phase-3b.3-7/request.json").read_text())["native"] if name == "full"
                    else json.loads((PREV / "short-direct.json").read_text())["lcm"]["files"]["request.safetensors"])
        check(request == expected, name + " request")
        result[name].update(request_sha256=request, latent_hashes_match_8d=True)
    save("regression", result)


def capture():
    data = {}
    for label in ("short", "probe", "full"):
        trace = Path(label + ".nvvp").resolve()
        log = Path(label + ".log").read_text()
        check("exit 0" in log and "Generated result file:" in log, label)
        data[label] = dict(file=str(trace), bytes=trace.stat().st_size, sha256=digest(trace), stages=stages(log),
                           profiler_wall_s=float(re.search(r"profile_wall_s=([0-9.]+)", log)[1]),
                           warnings=[s.split("Warning:")[-1].strip() for s in log.splitlines() if "Warning:" in s])
    save("captures", data)
    inputs = dict(line.split("  ", 1)[::-1] for line in (E / "phase-3b.3-7/inputs.log").read_text().splitlines())
    check(Path("inputs.log").read_text().splitlines() == [k + ": OK" for k in inputs], "inputs")
    cache = Path("build-sm70/CMakeCache.txt").read_text().splitlines()
    flags = ("CMAKE_CUDA_ARCHITECTURES", "CMAKE_CUDA_COMPILER", "CMAKE_CXX_COMPILER", "CMAKE_BUILD_TYPE",
             "TELA_VOLTA_FMHA_ROOT", "TELA_VOLTA_CUTLASS_ROOT")
    build = [s for s in cache if s.split(":")[0] in flags]
    roots = [Path.home() / ("tela-phase2c-" + k) for k in ("1cat", "cutlass")]
    for root in roots:
        check(not command("git", "-C", root, "status", "--porcelain"), root)
    metrics = re.findall(r"^\s*(\w+):  ", Path("metrics.txt").read_text(), re.M)
    save("identity", dict(commit="3a664079bd522853fb722d61335f62cb15504358",
         command_template_8d=json.loads((PREV / "lcm-full-memory.json").read_text())["command"][1:-1],
         inputs=inputs, binaries={n: digest(n) for n in ("build-sm70/tela", "observed/tela", "observed/reference")},
         configure=build, clean_dependencies={p.name: command("git", "-C", p, "rev-parse", "HEAD") for p in roots},
         cuda=command("nvcc", "--version"), gcc=command("g++-14", "--version").splitlines()[0],
         nvprof=command("nvprof", "--version"), listed_metrics=metrics,
         gpu=command("nvidia-smi", "--query-gpu=name,memory.total,driver_version,power.limit,clocks.max.sm,clocks.max.mem",
                     "--format=csv"), restriction=command("grep", "RmProfilingAdminOnly", "/proc/driver/nvidia/params")))


if __name__ == "__main__":
    baseline()
    capture()
    compare_outputs()
