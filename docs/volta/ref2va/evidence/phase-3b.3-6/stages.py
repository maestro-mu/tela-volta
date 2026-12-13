"""Sample only the child's resident VRAM, separately from the CUDA event benchmarks."""
import json
from pathlib import Path
import select
import subprocess
import sys
import time

sys.path.insert(0, "source/scripts")
from profile_mem import GpuMonitor

monitor = GpuMonitor(0)
assert monitor.available
sections = {}
stage = "start"
begin = time.monotonic()
try:
    with subprocess.Popen(["stdbuf", "-oL", *sys.argv[1:], "bench"], stdout=subprocess.PIPE, bufsize=0) as child:
        while True:
            if select.select([child.stdout], [], [], .0005)[0]:
                line = child.stdout.readline().decode()
                if not line:
                    break
                if " device_used_bytes=" in line:
                    stage = line.split()[0]
                if line.startswith("encode_ms="):
                    stage = "released"
                    assert "text=f91d2d42351ab19a9cd4af1f71b79766cf45e33d3612bc942cf47f050a2fac7c" in line
            used = monitor.sample()[1].get(child.pid)
            if used is None:
                continue
            r = sections.setdefault(stage, dict(first_ms=1000*(time.monotonic()-begin), samples=0,
                                                 min_mib=used, max_mib=used))
            r["samples"] += 1
            r["min_mib"] = min(r["min_mib"], used)
            r["max_mib"] = max(r["max_mib"], used)
        assert child.wait() == 0
finally:
    monitor.close()
assert {"vision","vision_done","switch","uploaded","initial","released"} <= sections.keys()
Path("logs/stages.json").write_text(json.dumps(sections,indent=2)+"\n")
