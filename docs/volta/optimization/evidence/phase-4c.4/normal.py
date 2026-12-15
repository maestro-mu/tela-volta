"""Extract per-process measurements. Do not include runs under the diagnostic relink."""
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics as st


def normal(path):
    data = json.loads(path.read_text())
    label = data["label"]
    log = path.with_suffix(".log").read_text()
    assert log.count("idle [") == 2 and "exit 0\n" in log
    assert "schedule source=explicit --knots steps=8 shift=12/3" in log
    assert "cache prompt=miss sheet=miss guide=miss sound=miss" in log and " hit=0 " in log
    assert "backend=volta_native dit=W8A16 text=W8A16 state=fp32 video_vae=fp16 audio_vae=fp32" in log
    assert data["status"] == "OK" and not data["failures"] and data["seed"] == 703033
    assert data["sha256"] == hashlib.sha256(Path("run", label + ".mp4").read_bytes()).hexdigest()
    assert not data["orphan_count"] and not data["peak_swap_mb"] and not data["vram_leak_mb"]
    assert data["peak_vram_mb"] and data["peak_gpu_total_mb"] >= data["peak_vram_mb"]
    stages = {k: float(v) for k, v in re.findall(r"(\w+_ms)=([0-9.]+)", log)}
    assert len(stages) == 11
    stages["clip_s"] = float(re.search(r"^clip .* s=([0-9.]+)", log, re.M)[1])
    hits = re.findall(r"spark_misses=(\d+) spark_hits=(\d+)", log)
    if label[0] == "A":
        assert not hits and "spark=eager" not in log
        miss = hit = 0
    else:
        assert "spark=eager reason=active rows=30950 warmup=2 topk=0.2" in log
        (miss, hit), = hits
        miss, hit = int(miss), int(hit)
        assert (miss, hit) == ((300, 0) if label[0] == "B" else (150, 150))
    with path.with_suffix(".csv").open() as f:
        telemetry = list(csv.DictReader(f))
    board = {}
    for name in ("temp_C", "sm_MHz", "mem_MHz", "power_mW", "gpu_pct"):
        x = [int(r[name]) for r in telemetry]
        board[name] = [min(x), round(st.mean(x), 3), max(x)]
    return dict(process=data, stages=stages, dense=400-miss-hit, miss=miss, hit=hit,
                samples=len(telemetry), min_mean_max=board, perf_log=[line for line in log.splitlines()
                                                                     if line.startswith("[tela:perf]")])


if __name__ == "__main__":
    files = sorted(Path("logs").glob("[ABC][123].json"))
    rows = sorted(map(normal, files), key=lambda r: r["process"]["start"])
    for row in rows:
        p = row["process"]
        print(p["label"], p["wall_s"], row["stages"]["denoise_ms"], p["peak_vram_mb"], p["sha256"][:12])
    Path("public/normal.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
