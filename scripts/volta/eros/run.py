"""One render per locked.py invocation. Include CLI startup, model admission and MP4 mux."""
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import time

from inputs import args, packed, private, public, sha
sys.path.insert(0, str(Path("source/scripts").resolve()))
from profile_mem import GpuMonitor

titles = ["01_dense_w8", "02_dense_w4", "03_spark_cache_w8", "04_spark_cache_w4"]


def monitor(cmd, folder):
    mon = GpuMonitor(0)
    assert mon._nvml
    trace = []
    wall = time.monotonic_ns()
    try:
        with (folder / "cli.log").open("x") as log, sp.Popen(cmd, stdout=log, stderr=sp.STDOUT) as child:
            while child.poll() is None:
                total, pids = mon.sample()
                rss = swap = 0
                try:
                    for line in Path(f"/proc/{child.pid}/status").read_text().splitlines():
                        if line.startswith("VmHWM:"):
                            rss = int(line.split()[1])
                        if line.startswith("VmSwap:"):
                            swap = int(line.split()[1])
                except (FileNotFoundError, ProcessLookupError):
                    pass
                trace.append([time.monotonic_ns(), total, pids.get(child.pid, 0), rss, swap])
                try:
                    child.wait(timeout=.02)
                except sp.TimeoutExpired:
                    pass
            end = time.monotonic_ns()
            rc = child.returncode
        time.sleep(.2)
        leak = mon.sample()[1].get(child.pid, 0)
    finally:
        mon.close()
    with (folder / "nvml.csv").open("x") as f:
        for row in trace:
            print(*row, file=f, sep=",")
    doc = dict(wall_s=(end-wall)/1e9, exit=rc, begin_ns=wall, end_ns=end, leak_mib=leak,
               **dict(zip(["device_mib","process_mib","rss_kib","swap_kib"], map(max, list(zip(*trace))[1:]))))
    log = (folder / "cli.log").read_text()
    doc["perf"] = {k:float(v) for k,v in re.findall(r"(\w+_ms)=([0-9.]+)",log)}
    (folder/"wall.json").write_text(json.dumps(doc))
    if rc:
        print(log[-800:], flush=True)
        raise RuntimeError(f"CLI exited {rc}")
    assert doc["process_mib"] and not leak and not doc["swap_kib"]
    return doc


def render(scene, number, group):
    title = titles[number-1]
    bits = int(title[-1])
    spark = number > 2
    capture = group == "observed"
    base = Path(os.environ["REVIEW"]).resolve()
    media = base if scene == "mug" and group == "first" else base/scene/group
    media.mkdir(parents=True, exist_ok=True)
    dest = media/(title+".mp4")
    assert not dest.exists()
    tag = f"{scene}_{group}_{title}"
    folder = private/tag
    folder.mkdir()
    if capture:
        os.environ["CAPTURE"] = str(folder)
    cmd = ["observed/tela" if capture else "build/tela", *args(scene,bits,spark,False), str(dest)]
    print(time.strftime("%FT%T%z"), tag, "start", flush=True)
    doc = monitor(cmd, folder)
    log = (folder/"cli.log").read_text()
    assert f"dit=W{bits}A16" in log and "steps=8 shift=12/3" in log
    if spark:
        assert "spark=eager" in log and "reblock_reuse=true" in log
    doc.update(scene=scene, number=number, group=group, sha256=sha(dest), binary=sha(Path(cmd[0])),
               path=str(dest.relative_to(base)))
    (public/(tag+".json")).write_text(json.dumps(doc, indent=2))
    print(time.strftime("%FT%T%z"), tag, doc, flush=True)


if __name__ == "__main__":
    render(sys.argv[1], int(sys.argv[2]), sys.argv[3])
