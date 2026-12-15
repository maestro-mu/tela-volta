"""Run a single native CLI in the Phase 4A memory monitor, under locked.py."""
import csv
import datetime
import hashlib
import json
from pathlib import Path
import subprocess as sp
import sys
import time

from prior import Monitor, mem


def command(label):
    identity = json.loads(Path("phase4a.json").read_text())
    c = identity["command_template_8d"].copy()
    assert c[-1] == "-o" and c[c.index("--prompt") + 1] == Path(
        next(p for p in identity["inputs"] if p.endswith("/prompt.txt"))).read_text()
    if label.endswith("alt"):
        c[c.index("--seed") + 1] = "703034"
    if label[0] in "BC":
        c[c.index("--spark") + 1] = "on"
        c[-1:-1] = ["--spark-reblock-reuse", "on" if label[0] == "C" else "off",
                    "--spark-warmup", "0.2", "--spark-topk", "0.2", "--spark-min-rows", "12288",
                    "--spark-tau", "1"]
    return c


def run(label):
    dest = Path("run", label + ".mp4").resolve()
    if dest.exists():
        raise FileExistsError(dest)
    cmd = [str(Path("bin/tela").resolve()), *command(label), str(dest)]
    args = mem.build_parser().parse_args("--ram-cap 50G --max-swap-mb 0 --max-vram-leak-mb 0 "
                                        "--warm-max-write-mb 10 --forbid-nonzero --forbid-oom "
                                        "--forbid-orphans --timeout-s 1200".split())
    with Path("logs", label + ".csv").open("x", buffering=1) as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow("run elapsed_s device_MiB temp_C sm_MHz mem_MHz power_mW gpu_pct mem_busy_pct".split())
        gpu = Monitor(writer)
        try:
            gpu.index_run = 1
            gpu.start = time.monotonic()
            start = datetime.datetime.now().astimezone().isoformat()
            data = mem.run_once(cmd, 1, label, args, gpu, "user")
        finally:
            gpu.close()
    data.update(start=start, seed=int(cmd[cmd.index("--seed") + 1]))
    result = Path("logs", label + ".json")
    result.write_text(json.dumps(data, indent=2) + "\n")
    if data["failures"] or not data["peak_vram_mb"]:
        raise RuntimeError(data)
    print(label, data["wall_s"], data["peak_vram_mb"], data["peak_gpu_total_mb"])
    data["sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()
    streams = json.loads(sp.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", dest]))["streams"]
    video, = [s for s in streams if s["codec_type"] == "video"]
    assert any(s["codec_type"] == "audio" for s in streams)
    assert (video["width"], video["height"], video["nb_frames"], video["avg_frame_rate"]) == (640, 1152, "141", "24/1")
    result.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
