"""Use the release CLI and profile_mem's user scope. Sample NVML only from the parent."""
import csv
import ctypes as ct
import datetime
import json
from pathlib import Path
import subprocess as sp
import sys
import time

sys.path.insert(0, str(Path("source/scripts").resolve()))
import profile_mem as mem

EVIDENCE = Path("source/docs/volta/ref2va/evidence")
REFERENCE = EVIDENCE / "phase-3b.3-8d"
PREVIOUS = Path.home() / "tela-phase3b3-8d/run"


class Monitor(mem.GpuMonitor):
    def __init__(self, output):
        super().__init__(0)
        if not self._nvml:
            raise RuntimeError("NVML required")
        self.output = output
        self.start = self.last = 0
        self.index_run = 0

    def read(self, name, *args, size=1):
        values = (ct.c_uint * size)()
        rc = getattr(self._nvml, "nvmlDeviceGet" + name)(self._handle, *args, values)
        if rc:
            raise RuntimeError(f"{name} failed: {rc}")
        return list(values)

    def sample(self):
        total, processes = super().sample()
        now = time.monotonic()
        if now - self.last >= 0.49:
            self.last = now
            self.output.writerow([self.index_run, round(now - self.start, 4), round(total, 2),
                                  *self.read("Temperature", 0), *self.read("ClockInfo", 1),
                                  *self.read("ClockInfo", 2), *self.read("PowerUsage"),
                                  *self.read("UtilizationRates", size=2)])
        return total, processes


def main():
    cmd = json.loads((REFERENCE / "lcm-full-memory.json").read_text())["command"]
    cmd[0] = str(Path("build-sm70/tela").resolve())
    args = mem.build_parser().parse_args("--ram-cap 50G --max-swap-mb 0 --max-vram-leak-mb 0 "
                                        "--warm-max-write-mb 10 --forbid-nonzero --forbid-oom "
                                        "--forbid-orphans --timeout-s 1200".split())
    sp.run(["systemd-run", "--user", "--scope", "--quiet", "-p", "MemoryAccounting=yes", "--", "/bin/true"],
           check=True)
    with open("telemetry.csv", "x", buffering=1) as file:
        csv_out = csv.writer(file, lineterminator="\n")
        csv_out.writerow("run elapsed_s device_MiB temp_C sm_MHz mem_MHz power_mW gpu_pct mem_busy_pct".split())
        gpu = Monitor(csv_out)
        try:
            for i in range(1, 4):
                cmd[-1] = str(Path(f"run/base{i}.mp4").resolve())
                if Path(cmd[-1]).exists():
                    raise FileExistsError(cmd[-1])
                gpu.index_run = i
                gpu.start, gpu.last = time.monotonic(), 0
                start = datetime.datetime.now().astimezone().isoformat()
                run = mem.run_once(cmd, i, f"base{i}", args, gpu, "user")
                print(start, run, flush=True)
                run["start"] = start
                Path(f"base{i}.json").write_text(json.dumps(run, indent=2) + "\n")
                if run["failures"] or not run["peak_vram_mb"]:
                    raise RuntimeError(run)
                sp.run(["cmp", cmd[-1], PREVIOUS / "lcm-full.mp4"], check=True)
                sp.run(["sha256sum", cmd[-1]], check=True)
        finally:
            gpu.close()


if __name__ == "__main__":
    main()
