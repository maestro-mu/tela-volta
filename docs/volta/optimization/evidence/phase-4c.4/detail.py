"""One private, instrumented run. Use locked.py as for run.py."""
import hashlib
import json
from pathlib import Path
import subprocess as sp
import sys
import time

from run import command


def main(label):
    base = Path.cwd()
    here = base / "profiles" / label
    here.mkdir()
    cmd = [base / "observed/tela", *command(label), here / "clip.mp4"]
    if not label.endswith("alt"):
        cmd[:0] = ["nvprof", "--profile-api-trace", "all", "--concurrent-kernels", "on",
                   "--unified-memory-profiling", "off", "--export-profile", "clip.nvvp"]
    start = time.monotonic()
    sp.run(cmd, cwd=here, check=True)
    elapsed = time.monotonic() - start
    mp4 = here / "clip.mp4"
    data = dict(observer_wall_s=elapsed, sha256=hashlib.sha256(mp4.read_bytes()).hexdigest())
    if not label.endswith("alt"):
        trace = here / "clip.nvvp"
        data["trace_sha256"] = hashlib.sha256(trace.read_bytes()).hexdigest()
        data["trace_bytes"] = trace.stat().st_size
        data["same_mp4"] = mp4.read_bytes() == (base / "run" / (label + "1.mp4")).read_bytes()
    else:
        mp4.rename(base / "run" / f"{label}.mp4")
    (here / "capture.json").write_text(json.dumps(data, indent=2) + "\n")
    print(label, data, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
