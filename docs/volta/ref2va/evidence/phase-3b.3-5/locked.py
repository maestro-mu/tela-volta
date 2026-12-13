"""One foreground test or profile per invocation, on the existing sweet lock."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

def query(fields):
    return subprocess.check_output(["nvidia-smi", "--query-" + fields, "--format=csv,noheader,nounits"],
                                   text=True).strip().splitlines()

def idle():
    allowed = {"/home/mune/llama.cpp/build-cuda/bin/llama-server", "/home/mune/venvs/comfy-v100/bin/python"}
    for _ in range(30):
        with urllib.request.urlopen("http://127.0.0.1:8188/prompt", timeout=5) as response:
            queue = json.load(response)["exec_info"]["queue_remaining"]
        with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=5) as response:
            health = json.load(response)["status"]
        apps = [entry.split(", ") for entry in query("compute-apps=process_name,used_memory")]
        if (queue == 0 and health == "ok" and query("gpu=utilization.gpu") == ["0"] and len(apps) <= 2
                and all(name in allowed and int(size) < 500 for name, size in apps)):
            print("idle", query("gpu=name,driver_version,memory.total,memory.used"), flush=True)
            return
        time.sleep(1)
    raise RuntimeError("GPU busy or unknown client")

with Path("/tmp/tela-volta-phase2a.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    idle()
    print("locked", lock.name, *sys.argv[1:], flush=True)
    try:
        code = subprocess.call(sys.argv[1:])
        print("exit", code, flush=True)
        sys.exit(code)
    finally:
        idle()
