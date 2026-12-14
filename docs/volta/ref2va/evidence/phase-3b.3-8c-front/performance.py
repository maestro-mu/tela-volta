"""Compare ordinary processes with 8B. Keep the observed relink's counters on a separate row."""
import json
from pathlib import Path
import re
from statistics import mean
import sys


here = Path(__file__).resolve().parent
previous = here.parent / "phase-3b.3-8b"
if sys.argv[1:] == ["--before"]:
    here = here / "before-map"


def numbers(line):
    return {k: float(v) if '.' in v else int(v) for k, v in re.findall(r"(\w+)=([0-9.]+)", line)}


def compare(label):
    memory = json.loads((here / f"{label}-memory.json").read_text())
    old = json.loads((previous / f"{label}-memory.json").read_text())
    runs = memory["runs"]
    assert memory["passed"] and len(runs) == len(old["runs"]) == (1 if label == "toy" else 2)
    log = (here / "logs" / f"{label}-profile.log").read_text().splitlines()
    timing = [[numbers(line) for line in log if line.startswith(prefix)]
              for prefix in ("[tela:perf] prompt_ms=", "[tela:perf] pack_ms=", "clip i=")]
    processes = []
    for r, prompt, pack, clip in zip(runs, *timing, strict=True):
        assert r["status"] == "OK" and not any(r[k] for k in ["peak_swap_mb", "vram_leak_mb", "orphan_count"])
        io = r["io_bytes"]
        io_write = {k: d["write_bytes"] for k, d in io["last_by_pid"].items()}
        assert str(io["root"]) in io_write and io["tree_peak"]["write_bytes"] <= 10*1024**2
        keys = ["label", "wall_s", "peak_vram_mb", "peak_gpu_total_mb", "peak_rss_mb", "write_mb"]
        times = {k: v for src in (prompt, pack, clip) for k, v in src.items() if k.endswith("_ms")}
        assert len(times) == 11
        processes.append({**{k: r[k] for k in keys}, **times, "write_bytes": {
            "root_pid": io["root"], "sampled_by_pid": io_write, "tree_peak": io["tree_peak"]["write_bytes"],
            "wait4": io["wait4_write"], "cgroup": io["cgroup_write"]}})
    current = mean(r["wall_s"] for r in runs)
    base = mean(r["wall_s"] for r in old["runs"])
    obs = (here / "logs" / f"observed-{label}.log").read_text().splitlines()
    allocation, = [numbers(line) for line in obs if line.startswith("allocation ")]
    bounds = {line.split()[1]: numbers(line) for line in obs if line.startswith("boundary ")}
    dit = {key: bounds["dit_return"][key] - bounds["dit"][key] for key in ("h2d", "d2h", "ms")}
    assert allocation["noise_pairs"] == (0 if label == "res" else 7)
    assert allocation["generation_bytes"] == 11672320 and allocation["heap"] == 20208156672
    assert allocation["pinned"] == allocation["ring"] == 0
    return {"baseline": "phase-3b.3-8b", "baseline_mean_s": base, "mean_s": current,
            "delta_pct": round(100*(current/base-1), 4), "baseline_peak_MiB": max(r["peak_vram_mb"] for r in old["runs"]),
            "peak_MiB": max(r["peak_vram_mb"] for r in runs), "processes": processes,
            "observed": {**allocation, "dit": dit, "boundaries": bounds}}


print(json.dumps({name: compare(name) for name in ["lcm-full", "res", "toy"]}, indent=2))
