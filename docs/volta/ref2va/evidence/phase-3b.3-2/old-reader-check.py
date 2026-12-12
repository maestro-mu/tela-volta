import fcntl
import json
from pathlib import Path
import subprocess
import sys

work = Path(sys.argv[1])
target = work / "old-reader-rejected.safetensors"
if target.exists():
    raise RuntimeError("expected fresh rejection output path")
models = Path("/home/mune/ComfyUI/models")
argv = ["/home/mune/tela-pr1-api-migration/candidate/install-sm70/bin/tela", "render", "--request",
        str(work / "request-lifecycle/fp32/diagnostic-request.safetensors"), "--checkpoint",
        str(models / "diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors"),
        "--models", str(models), "--quant", "dit=int8", "--quant", "text=int8", "--quant", "vae-video-dec=fp16",
        "--spark", "off", "--reuse", "off", "--lora", "none", "--cuda-graph", "off", "-o", str(target)]
with open("/tmp/tela-volta-phase2a.lock", "a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    p = subprocess.run(argv, capture_output=True, text=True, timeout=120)
    log = p.stdout + p.stderr
    (work / "logs/old-reader.log").write_text(log)
    expected = p.returncode != 0 and "text" in log and "dtype" in log and not target.exists()
    (work / "logs/old-reader.json").write_text(json.dumps({"argv": argv, "exit_code": p.returncode,
        "expected_rejection": expected, "output_exists": target.exists(), "log": log}, indent=2) + "\n")
    if not expected:
        raise RuntimeError("old reader did not reject FP32 at the expected dtype boundary")
print("old installed reader rejects FP32 Request dtype: PASS")
