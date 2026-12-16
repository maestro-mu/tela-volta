"""Separate 4C.4 diagnostic executable. Run under locked.py, never in the ordinary sample."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess as sp
import sys
import time

from prior import mem
from run import command


def profile(label):
    root = Path("profiles", label).resolve()
    root.mkdir()
    mp4 = root / "clip.mp4"
    cli = Path("observed/tela").resolve()
    cmd = ["nvprof", "--profile-api-trace", "all", "--concurrent-kernels", "on",
           "--unified-memory-profiling", "off", "--export-profile", "clip.nvvp", cli, *command(label), mp4]
    gpu = mem.GpuMonitor(0)
    assert gpu._nvml
    ambient = set(gpu.sample()[1])
    with (root / "memory.csv").open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["time_ns", "process_MiB", "board_MiB"])
        start = time.monotonic()
        with sp.Popen(cmd, cwd=root) as process:
            while process.poll() is None:
                total, by_pid = gpu.sample()
                sample = [v for k, v in by_pid.items() if k not in ambient]
                assert len(sample) <= 1
                writer.writerow([time.time_ns(), sum(sample), total])
                time.sleep(.02)
            if process.returncode:
                raise sp.CalledProcessError(process.returncode, cmd)
        elapsed = time.monotonic() - start
    gpu.close()
    assert mp4.read_bytes() == Path("run", label + "1.mp4").read_bytes()
    data = dict(observer_wall_s=elapsed, sha256=hashlib.sha256(mp4.read_bytes()).hexdigest(),
                trace_sha256=hashlib.sha256((root / "clip.nvvp").read_bytes()).hexdigest())
    (root / "capture.json").write_text(json.dumps(data, indent=2) + "\n")
    print(label, data)


if __name__ == "__main__":
    profile(sys.argv[1])
