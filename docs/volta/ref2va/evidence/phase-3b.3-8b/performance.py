"""Pair CLI wall/peak counters with CLI stage timing. Observed counters are kept separate."""
import json
from pathlib import Path
import re
import statistics

here = Path(__file__).resolve().parent


def stages(line):
    return {k: float(v) for k, v in re.findall(r"(\w+_ms)=([0-9.]+)", line)}


def report(label, old):
    metrics = json.loads((here / f"{label}-memory.json").read_text())
    log = (here / f"{label}-profile.log").read_text().splitlines()
    phases = [[stages(line) for line in log if line.startswith(start)]
              for start in ("[tela:perf] prompt_ms=", "[tela:perf] pack_ms=", "clip i=")]
    old_runs = json.loads((here.parent / old).read_text())["runs"]
    runs = metrics["runs"]
    assert len(runs) == len(old_runs) and metrics["passed"]
    mean = statistics.mean(r["wall_s"] for r in runs)
    prior = statistics.mean(r["wall_s"] for r in old_runs)
    out = {"baseline": old, "baseline_mean_s": prior, "mean_s": mean, "delta_pct": round((mean / prior - 1) * 100, 4),
           "baseline_peak_MiB": max(r["peak_vram_mb"] for r in old_runs),
           "observed_peak_MiB": max(r["peak_vram_mb"] for r in runs), "processes": []}
    for r, prompt, pack, clip in zip(runs, *phases, strict=True):
        assert r["status"] == "OK" and len(prompt) == 2 and len(pack) == 6 and len(clip) == 3
        out["processes"].append(dict(wall_s=r["wall_s"], **clip, **prompt, **pack))
    return out


records = {label: report(label, old) for label, old in [
    ("lcm-full", "phase-3b.3-7/release-memory.json"),
    ("res", "phase-3b.3-7.1/res-memory.json"),
    ("toy", "phase-3b.3-7.1/toy-memory.json")]}
print(json.dumps(records, indent=2))
