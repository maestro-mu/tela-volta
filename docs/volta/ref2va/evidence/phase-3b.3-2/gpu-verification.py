import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

work = Path(sys.argv[1])
source = work / "source"
build = work / "build-sm70"
logs = work / "logs"
model_root = Path("/home/mune/ComfyUI/models")
checkpoint = model_root / "diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors"
reference = Path("/home/mune/tela-phase3a/build-phase3a/reference/tensors/inputs.safetensors")
fixture = work / "fresh-fixture"
prompt = source / "native/tests/fixtures/volta_t2va.txt"
results = []
os.environ["TMPDIR"] = str(work / "tmp")
os.environ["PATH"] = "/usr/local/cuda-12.9/bin:" + os.environ["PATH"]

def run(label, argv, timeout=1800):
    print("START", label, flush=True)
    start = time.monotonic()
    with (logs / (label + ".log")).open("w") as out:
        try:
            code = subprocess.run(list(map(str, argv)), cwd=source, stdout=out, stderr=subprocess.STDOUT,
                                  timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            code = 124
    results.append({"label": label, "argv": list(map(str, argv)), "exit_code": code, "wall_s": time.monotonic() - start})
    (logs / "gpu-commands.json").write_text(json.dumps(results, indent=2) + "\n")
    print("END", label, code, round(results[-1]["wall_s"], 3), flush=True)
    if code:
        raise RuntimeError(label + " failed; see log")

lock = open("/tmp/tela-volta-phase2a.lock", "a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
try:
    run("gpu-before", ["nvidia-smi", "--query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu,clocks.sm,clocks.mem,power.limit,temperature.gpu", "--format=csv,noheader"])
    run("gpu-processes-before", ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader"])
    util = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.free", "--format=csv,noheader,nounits"], text=True)
    usage, free = map(int, util.strip().split(","))
    if usage or free < 30000:
        raise RuntimeError("GPU is busy or does not have the reserved memory")
    run("l0", ["ctest", "--test-dir", build, "--output-on-failure", "-L", "l0", "--no-tests=error"])
    sanitizer = "/usr/local/cuda-12.9/bin/compute-sanitizer"
    for mode in ["memcheck", "initcheck", "racecheck", "synccheck"]:
        for test in ["a16", "component", "integration", "text", "trajectory", "video_ops"]:
            args = [sanitizer, "--tool", mode, "--error-exitcode", "99"]
            if mode == "memcheck":
                args += ["--leak-check", "full"]
            run(f"{mode}-{test}", args + [build / ("test_volta_" + test)])
    request_args = [build / "test_volta_pipeline", checkpoint, model_root, prompt, work / "request-lifecycle", reference, "--request-only"]
    run("request-lifecycle", request_args)
    request_args[4] = work / "request-memcheck"
    run("memcheck-request-lifecycle", [sanitizer, "--tool", "memcheck", "--error-exitcode", "99", "--leak-check", "full", *request_args])
    run("fresh-fp32-request", [work / "native-request", "encode", checkpoint, model_root, prompt, reference, fixture])
    run("baseline-latents", [work / "baseline-sm70/tela-volta-trajectory", checkpoint, fixture, work / "baseline-latents"])
    run("candidate-latents", [work / "native-request", "run", checkpoint, fixture / "request.safetensors", work / "candidate-latents"])
    for name in ["video", "audio"]:
        a = (work / "baseline-latents" / (name + ".safetensors")).read_bytes()
        b = (work / "candidate-latents" / (name + ".safetensors")).read_bytes()
        if a != b:
            raise RuntimeError(name + " latent is not bit exact")
    knots = "1,0.9882352948188782,0.9729729890823364,0.9523809552192688,0.9230769276618958,0.8780487775802612,0.800000011920929,0.6315789222717285,0"
    command = [build / "tela", "render", "--checkpoint", checkpoint, "--models", model_root, "--prompt", "@" + str(prompt),
               "--size", "640x1152", "--frames", "141", "--seed", "702026", "--sampler", "lcm", "--knots", knots,
               "--cfg", "1", "--shift", "12/3", "--spark", "off", "--reuse", "off", "--audio", "generate", "--lora", "none",
               "--quant", "dit=int8", "--quant", "text=int8", "--quant", "vae-video-dec=fp16", "--cuda-graph", "off", "-o", work / "native.mp4"]
    run("native-repeat2", [sys.executable, work / "profile-repeat.py", work, *command], timeout=2400)
finally:
    run("gpu-after", ["nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu", "--format=csv,noheader"])
    run("gpu-processes-after", ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader"])
    fcntl.flock(lock, fcntl.LOCK_UN)
    lock.close()
