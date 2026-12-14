"""Aggregate ordinary CLI and instrumented runs separately, with both historical comparisons."""
import json
from pathlib import Path
import re
from statistics import mean

here = Path(__file__).resolve().parent
front = here.parent / "phase-3b.3-8c-front"
previous = json.loads((front / "performance.json").read_text())


def numbers(line):
    return {k: float(v) if "." in v else int(v) for k, v in re.findall(r"(\w+)=([0-9.]+)", line)}


def compare(label):
    memory = json.loads((here / f"{label}-memory.json").read_text())
    old = previous[label]
    runs = memory["runs"]
    assert memory["passed"] and len(runs) == len(old["processes"]) == (1 if label == "toy" else 2)
    lines = (here / f"logs/{label}-profile.log").read_text().splitlines()
    timing = [[numbers(line) for line in lines if line.startswith(prefix)]
              for prefix in ("[tela:perf] prompt_ms=", "[tela:perf] pack_ms=", "clip i=")]
    processes = []
    for run, prompt, pack, clip in zip(runs, *timing, strict=True):
        assert run["status"] == "OK" and not any(run[k] for k in ("peak_swap_mb", "vram_leak_mb", "orphan_count"))
        io = run["io_bytes"]
        assert str(io["root"]) in io["last_by_pid"]
        peak = io["tree_peak"]["write_bytes"]
        assert sum(io["at_write_peak"]["live"].values()) + io["at_write_peak"]["dead"] == peak <= 10 * 1024**2
        times = {k: v for row in (prompt, pack, clip) for k, v in row.items() if k.endswith("_ms")}
        assert len(times) == 11
        keys = ("label", "wall_s", "peak_vram_mb", "peak_gpu_total_mb", "peak_rss_mb", "write_mb")
        processes.append({**{k: run[k] for k in keys}, **times, "tree_peak_bytes": peak,
                          "wait4_write": io["wait4_write"], "cgroup_write": io["cgroup_write"]})

    def average(rows, key):
        return mean(row[key] for row in rows)

    wall = average(processes, "wall_s")
    result = {"mean_s": wall, "peak_MiB": max(p["peak_vram_mb"] for p in processes)}
    for name, reference in [("front", old["mean_s"]), ("8b", old["baseline_mean_s"])]:
        result[name] = {"mean_s": reference, "delta_s": round(wall-reference, 6),
                        "delta_pct": round(100*(wall/reference-1), 5)}
    result["delta_from_front_ms"] = {k: round(average(processes, k) - average(old["processes"], k), 3) for k in times}
    result["processes"] = processes

    lines = (here / f"logs/observed-{label}.log").read_text().splitlines()
    alloc, = [numbers(line) for line in lines if line.startswith("allocation ")]
    bounds = {line.split()[1]: numbers(line) for line in lines if line.startswith("boundary ")}
    steps = [numbers(line) for line in lines if line.startswith("iteration ")]
    assert len(steps) == 8
    for key in ("heap", "arena", "ring", "scratch", "pinned", "generation_bytes", "noise_pairs"):
        assert alloc[key] == old["observed"][key], (label, key)
    assert alloc["noise_pairs"] == (0 if label == "res" else 7) and alloc["generation_bytes"] == 11672320
    assert alloc["heap"] == 20208156672 and alloc["ring"] == alloc["pinned"] == 0
    dit = {key: bounds["dit_return"][key] - bounds["dit"][key] for key in ("h2d", "d2h", "ms")}
    result["observed"] = {**alloc, "dit": dit, "steps": steps, "boundaries": bounds}
    return result


if not __debug__:
    raise RuntimeError("run without -O")
print(json.dumps({k: compare(k) for k in ["lcm-full", "res", "toy"]}, indent=2))
