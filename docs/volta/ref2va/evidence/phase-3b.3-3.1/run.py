"""Launch from the prior gpu-run.py wrapper, which owns the sweet lock."""
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

from identity import checkpoint, fixtures, digest


def idle():
    for _ in range(15):
        apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=process_name,used_memory",
                                        "--format=csv,noheader,nounits"], text=True).splitlines()
        busy = int(subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu",
                                            "--format=csv,noheader,nounits"], text=True))
        if busy == 0 and len(apps) <= 2 and all(line.split(", ")[0] in (
                "/home/mune/llama.cpp/build-cuda/bin/llama-server", "/home/mune/venvs/comfy-v100/bin/python")
                and int(line.split(", ")[1]) < 500 for line in apps):
            break
        time.sleep(1)
    else:
        raise RuntimeError("GPU busy")
    with urllib.request.urlopen("http://127.0.0.1:8188/prompt", timeout=5) as f:
        assert json.load(f)["exec_info"]["queue_remaining"] == 0
    with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=5) as f:
        assert json.load(f)["status"] == "ok"
    print("idle queue=0 health=ok utilization=0 background_MiB=",
          [int(line.split(", ")[1]) for line in apps], flush=True)


def execute(key, mode):
    identity = json.loads(Path("identity.json").read_text())
    assert digest(fixtures[key]) == identity[key]["sha256"]
    assert checkpoint.stat().st_size == identity["checkpoint"]["bytes"]
    idle()
    folder = Path(key, mode)
    folder.mkdir(parents=True)
    replay = mode not in ("normal", "diagnostic", "strict")
    if replay:
        from oracle import replace
    command = [Path("probe").resolve(), checkpoint, fixtures[key], "replay" if replay else mode]
    print(folder, "start", flush=True)
    with subprocess.Popen(command, cwd=folder, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT) as p:
        try:
            for line in p.stdout:
                print(line, end="", flush=True)
                if line.startswith("replace "):
                    action = replace(folder, line.split()[1])
                    print(action, file=p.stdin, flush=True)
        finally:
            p.stdin.close()
        code = p.wait()
    print(folder, "exit", code, "final_sha256", digest(folder / "final"), flush=True)
    assert code == (1 if mode == "strict" else 0)
    if key == "B" and mode in ("normal", "diagnostic"):
        assert digest(folder / "final") == "2a2d74f1cd5f287c680387eafabbd040123fa84522c75e26081585e536a6ab62"


if __name__ == "__main__":
    for fixture in fixtures:
        for policy in sys.argv[1:]:
            execute(fixture, policy)
    idle()
