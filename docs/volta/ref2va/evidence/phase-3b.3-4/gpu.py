"""Run from the new sweet work directory. All child processes finish under the existing lock."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

os.environ["TMPDIR"] = str(Path.cwd() / "tmp")
os.environ["PATH"] = "/usr/local/cuda-12.9/bin:" + os.environ["PATH"]
models = Path.home() / "ComfyUI/models"
prior = Path.home() / "tela-phase3b3-3"
fixture = json.loads(Path("docs/volta/ref2va/evidence/phase-3b.3-3/fixture-manifest.json").read_text())
test = "build-sm70/test_kernels_conv_prepare"
logs = Path("logs")


def query(option):
    return subprocess.check_output(["nvidia-smi", "--query-" + option, "--format=csv,noheader,nounits"],
                                   text=True).strip().splitlines()


def idle():
    for _ in range(15):
        with urllib.request.urlopen("http://127.0.0.1:8188/prompt", timeout=5) as reply:
            queued = json.load(reply)["exec_info"]["queue_remaining"]
        with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=5) as reply:
            health = json.load(reply)["status"]
        apps = query("compute-apps=process_name,used_memory")
        busy = int(query("gpu=utilization.gpu")[0])
        allowed = {"/home/mune/llama.cpp/build-cuda/bin/llama-server", "/home/mune/venvs/comfy-v100/bin/python"}
        if queued == 0 and health == "ok" and busy == 0 and len(apps) <= 2 and all(
                line.split(", ")[0] in allowed and int(line.split(", ")[1]) < 500 for line in apps):
            print("queue=0 health=ok utilization=0 background MiB", [int(x.split(", ")[1]) for x in apps], flush=True)
            return
        time.sleep(1)
    raise RuntimeError("GPU activity or unknown client")


def run(name, args):
    idle()
    print(name, *args, flush=True)
    with (logs / (name + ".log")).open("w") as output:
        proc = subprocess.run(args, stdout=output, stderr=subprocess.STDOUT)
    print(name, "exit", proc.returncode, flush=True)
    return proc.returncode


with open("/tmp/tela-volta-phase2a.lock", "a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    print("locked", lock.name, query("gpu=name,driver_version,memory.total,memory.used"), flush=True)
    try:
        ctest = ["ctest", "--test-dir", "build-sm70", "--output-on-failure", "-L", "l0", "--no-tests=error"]
        if sys.argv[1:] == ["--l0"]:
            if run("l0-all", ctest):
                raise RuntimeError("l0-all")
            if (logs / "l0-all.log").read_text().count("   Passed") != 8:
                raise RuntimeError("expected eight passing suites without skips")
            raise SystemExit(0)
        if sys.argv[1:]:
            raise SystemExit("usage: gpu.py [--l0]")
        failures = []
        if run("l0", ctest + ["-E", "^kernels_conv_prepare$"]):
            failures.append("l0")
        if run("conv-small", [test, "small"]):
            failures.append("conv-small")
        else:
            if run("conv-full", [test]):
                failures.append("conv-full")
            for tool in ["memcheck", "initcheck", "racecheck", "synccheck"]:
                if run(tool, ["compute-sanitizer", "--error-exitcode", "90", "--tool", tool, test, "small"]):
                    failures.append(tool)
        subprocess.run(["python3", "regression.py", "inputs"], check=True, stdout=subprocess.DEVNULL)
        for mode in ("one", "eight"):
            if run(mode, ["build-sm70/test_volta_ref2va_request", models / "diffusion_models" / fixture["checkpoint"],
                          prior / "fixture/short-request.safetensors", mode, mode]):
                failures.append(mode)
                break
        else:
            if run("decode", ["build-sm70/decode", models, "eight/result", "short.mp4"]):
                failures.append("decode")
            else:
                with (logs / "short.json").open("w") as out:
                    subprocess.run(["python3", "regression.py", "short"], check=True, stdout=out)
        if failures:
            raise RuntimeError(str(failures))
    finally:
        idle()
        print("before unlock", query("gpu=memory.used"), flush=True)
