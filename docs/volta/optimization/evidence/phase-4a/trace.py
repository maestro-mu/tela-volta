"""Read CUDA 12.9 nvprof SQLite activity records on sweet. No GPU or profiler required."""
import argparse
from collections import Counter, defaultdict, namedtuple
import csv
import json
from pathlib import Path
import re
import sqlite3
from statistics import median
import subprocess as sp

PREFIX = "CUPTI_ACTIVITY_KIND_"
Activity = namedtuple("Activity", "start end cid name launch bytes", defaults=[(), 0])
MS = 1_000_000
DIMS = {"condition": (5376, 5120), "qkv": (21504, 5376), "out": (5376, 7168),
        "fc1": (28672, 5376), "fc2": (5376, 14336)}
ROLE = {v: k for k, v in DIMS.items()}


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def csv_file(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def describe_ns(values):
    v = sorted(values)
    return dict(count=len(v), sum_ms=sum(v) / MS, mean_us=round(sum(v) / len(v) / 1000, 4),
                median_us=median(v) / 1000, p95_us=v[(len(v) - 1) * 95 // 100] / 1000, max_us=v[-1] / 1000)


def by_name(records, count_bytes=False):
    times, sizes = defaultdict(list), Counter()
    for r in records:
        times[r.name].append(r.end - r.start)
        sizes[r.name] += r.bytes
    result = {n: describe_ns(times[n]) for n in sorted(times, key=lambda n: -sum(times[n]))}
    if count_bytes:
        for n in times:
            result[n]["bytes"] = sizes[n]
    return result


def read_activities(db):
    raw = dict(db.execute("SELECT _id_, value FROM StringTable"))
    demangled = sp.check_output(["c++filt"], text=True, input="\n".join(raw.values())).splitlines()
    names = {}
    for i, symbol in zip(raw, demangled, strict=True):
        name = re.sub(r"^void |tela::|\(anonymous namespace\)::", "", symbol)
        names[i] = name.split("(")[0]
    device = db.execute(f"""SELECT numMultiprocessors, l2CacheSize, coreClockRate, globalMemoryBandwidth,
                        maxSharedMemoryPerMultiprocessor, maxRegistersPerMultiprocessor, maxWarpsPerMultiprocessor
                        FROM {PREFIX}DEVICE""").fetchone()
    kernels = [Activity(s, e, cid, names[i], tuple(launch)) for s, e, cid, i, *launch in db.execute(
        f"""SELECT start,end,correlationId,name,gridX,gridY,gridZ,blockX,blockY,blockZ,registersPerThread,
            staticSharedMemory,dynamicSharedMemory,localMemoryPerThread,sharedMemoryExecuted,streamId
            FROM {PREFIX}CONCURRENT_KERNEL ORDER BY start""")]
    directions = {1: "H2D", 2: "D2H", 8: "D2D"}
    copies = [Activity(s, e, cid, directions[kind], bytes=n) for s, e, cid, kind, n in db.execute(
        f"SELECT start,end,correlationId,copyKind,bytes FROM {PREFIX}MEMCPY ORDER BY start")]
    copies += [Activity(s, e, cid, "memset", bytes=n) for s, e, cid, n in db.execute(
        f"SELECT start,end,correlationId,bytes FROM {PREFIX}MEMSET ORDER BY start")]
    api = []
    for domain in ("runtime", "driver"):
        header = Path("/usr/local/cuda-12.9/include", f"cupti_{domain}_cbid.h").read_text()
        ids = {int(n): re.sub(r"_v\d+$", "", s) for s, n in re.findall(r"CBID_(\w+)\s*=\s*(\d+)", header)}
        api.extend(Activity(s, e, cid, ids[i]) for s, e, cid, i in db.execute(
            f"SELECT start,end,correlationId,cbid FROM {PREFIX}{domain}"))
    api.sort()
    events = list(db.execute(f"SELECT deviceTimestamp,eventId,correlationId FROM {PREFIX}CUDA_EVENT ORDER BY 1"))
    check(all(0 < r.start <= r.end for r in kernels + copies + api), "invalid interval")
    check(all(k.end > k.start for k in kernels), "missing kernel timestamp")
    return dict(device), kernels, copies, api, events


def union_ns(records, lo, hi):
    covered = 0
    gaps = []
    end = lo
    for r in sorted(records):
        if r.end <= lo or r.start >= hi:
            continue
        if r.start > end:
            gaps.append((end, r.start))
        covered += max(0, min(hi, r.end) - max(end, r.start))
        end = max(end, r.end)
    if end < hi:
        gaps.append((end, hi))
    check(covered + sum(b - a for a, b in gaps) == hi - lo, "union")
    return covered, gaps


def control(lo, hi, kernels, copies, api):
    def inside(records):
        return [r for r in records if lo <= r.start < hi]
    calls, ks, cp = map(inside, (api, kernels, copies))
    active, gaps = union_ns(ks + cp, lo, hi)
    launches = {r.cid: r for r in calls if "LaunchKernel" in r.name}
    check(all(r.cid in launches for r in ks), "unmatched kernel launch")
    queue = [r.start - launches[r.cid].start for r in ks]
    sync = [r for r in calls if "Synchronize" in r.name or "Memcpy" in r.name or r.name == "cudaMemGetInfo"]
    busy_api, _ = union_ns(calls, lo, hi)
    waiting, _ = union_ns(sync, lo, hi)
    both, _ = union_ns(sync + ks + cp, lo, hi)
    launch_times = sorted(r.start for r in launches.values())
    return dict(span_ms=(hi - lo) / MS, kernel_ms=sum(k.end - k.start for k in ks) / MS,
                kernel_count=len(ks), copy=by_name(cp, True), gpu_union_ms=active / MS,
                uncovered=describe_ns([b - a for a, b in gaps]),
                gaps_over_100us_ms=sum(b - a for a, b in gaps if b - a > 100000) / MS,
                host_api_union_ms=busy_api / MS, api=by_name(calls),
                sync_copy_meminfo_union_ms=waiting / MS, sync_copy_meminfo_uncovered_ms=(both - active) / MS,
                launch_start_interval=describe_ns([y - x for x, y in zip(launch_times, launch_times[1:])]),
                gpu_start_interval=describe_ns([y.start - x.start for x, y in zip(ks, ks[1:])]),
                launch_to_gpu_start=describe_ns(queue))


def category(name):
    short = name.split("::")[-1].split("<")[0]
    if name.startswith("attn::compat::"):
        return {"key_metadata": "visibility", "visibility": "visibility", "transform_rows": "transform",
                "quantize_rows": "scale_qk", "quantize_values": "scale_v", "full": "full",
                "mixed_full": "mixed", "semantic": "semantic", "check_output": "check", "finish": "restore"}[short]
    if name.startswith("linear::compat::a16::"):
        if "pack<__nv_bfloat16" in name:
            return "bf16_weight_pack"
        return {"decode": "int8_decode", "metadata": "metadata", "pack": "activation_pack",
                "finish": "rescale_bias_check", "rms": "norm"}[short]
    if "splitKreduce" in name:
        return "splitk"
    if "gemm" in name:
        return "gemm"
    if name.startswith("norm::"):
        if short == "apply":
            return "gate_add" if "<true>" in name else "modulate"
        return {"project_kernel": "adaln", "merge": "status_merge", "activate": "swiglu",
                "finite_values": "finite"}[short]
    if name.startswith("embed::"):
        return "head" if "head" in name or "denoise" in name else "embedding"
    if name.startswith("model::step_"):
        return "sampler"
    raise ValueError(name)


def expected_shapes(m):
    chunks = [min(4096, m - start) for start in range(0, m, 4096)]
    return [(n, *DIMS[op]) for op in ("qkv", "out") for n in chunks] + [
        (n, *DIMS[op]) for n in chunks for op in ("fc1", "fc2")]


def process(path, label):
    run = path / "run" / label
    stats = json.loads((run / "stats.json").read_text())
    m = stats["rows"]
    check(m in (734, 30950) and stats["text"] == 180 and stats["chunk"] == 4096 and
          stats["nfe"] == len(stats["steps"]) == 8 and stats["fp16_fp32"] and stats["ring_bytes"] == 0, stats.keys())
    check(stats["refiner_status"] == [0] * 4 and all(s["status"] == [0] * 4 for s in stats["steps"]), "numeric status")
    check(len(stats["finish_us"]) == 33, "Workspace::finish count")
    shapes = [tuple(d) for d in json.loads((run / "shapes.json").read_text())]
    expected = [(180, *DIMS["condition"])] + expected_shapes(180) * 2 + expected_shapes(m) * 400
    check(shapes == expected, ("GEMM shape/order", len(shapes), len(expected)))
    db = sqlite3.connect(f"file:{path / (label + '.nvvp')}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    device, kernels, copies, api, events = read_activities(db)
    db.close()
    # 5 step, 3 head and 51 block events, in device order, reused on every step.
    count = Counter(i for _, i, _ in events)
    repeated = [e for e in events if count[e[1]] == 8]
    check(len(repeated) == 59 * 8, "unexpected number of step events")
    anchor = repeated[0][1]
    pattern = [0, 1, *range(8, 59), 2, 5, 6, 7, 3, 4]
    check([i - anchor for _, i, _ in repeated] == pattern * 8, "CUDA event order")
    ref_begin, ref_end = [t for t, i, _ in events if i in (anchor - 2, anchor - 1)]
    host = {r.cid: r for r in api if r.name == "cudaEventRecord"}
    lo = host[repeated[0][2]].start
    hi = next(r.end for r in api if r.start >= repeated[-1][0] and r.name == "cudaMemGetInfo")
    summary = dict(device=device, rows=m, refiner_event_ms=(ref_end - ref_begin) / MS,
                   loop=control(lo, hi, kernels, copies, api),
                   process_cuda=control(api[0].start, max(r.end for r in api), kernels, copies, api),
                   process_top_kernels=dict(list(by_name(kernels).items())[:24]))
    first = next(k.start for k in kernels if k.start >= hi and "vae::denorm_pack_tiles_kernel" in k.name)
    last = next(k.end for k in reversed(kernels) if "vae::finalize_frames_kernel" in k.name)
    summary["video_kernel_window_ms"] = (last - first) / MS
    summary["video_kernels"] = by_name([k for k in kernels if first <= k.start < last])
    summary["before_refiner"] = by_name([c for c in copies if c.start < ref_begin], True)
    summary["after_loop"] = by_name([c for c in copies if c.start >= hi], True)
    summary["loop_host_gap_ms"] = (hi - lo) / MS - sum(s["wall_ms"] for s in stats["steps"])
    loop_copies = [r for r in copies if lo <= r.start < hi and r.name == "D2H"]
    check(len(loop_copies) == 32 and all(r.bytes == 16 for r in loop_copies), "loop D2H")
    steps, blocks = [], []
    by_config, by_shape = defaultdict(list), defaultdict(list)
    phases, components = defaultdict(Counter), defaultdict(Counter)
    cost = defaultdict(Counter)
    idx = 0

    def classify(ks, scope):
        nonlocal idx
        current = None
        duration = Counter()
        for r in ks:
            name, dt = r.name, r.end - r.start
            kind = category(name)
            if kind in ("int8_decode", "bf16_weight_pack", "activation_pack"):
                current = shapes[idx]
                if kind == "activation_pack":
                    check(r.launch[0] == current[0], (name, r.launch, current))
            if kind in ("activation_pack", "gemm", "rescale_bias_check", "metadata", "int8_decode",
                        "bf16_weight_pack", "splitk"):
                role = ROLE[current[1:]]
                if kind == "gemm":
                    check(current == shapes[idx], current)
                    by_shape[(scope, role, *current, name)].append(dt)
                    idx += 1
            elif name.startswith("attn::"):
                role = "attention"
            elif kind in ("gate_add", "swiglu"):
                role = "residual" if kind == "gate_add" else "mlp"
            elif kind in ("norm", "modulate", "adaln"):
                role = "norm_mod"
            elif kind in ("finite", "status_merge"):
                role = "status"
            else:
                role = kind
            phases[scope][kind] += dt
            components[scope][role] += dt
            if scope == "loop":
                cost[role][kind] += dt
            duration[kind] += dt
            by_config[(scope, kind, name, *r.launch)].append(dt)
        return duration

    classify([r for r in kernels if ref_begin <= r.start < ref_end], "refiner")
    check(idx == 9, ("refiner", idx))
    cursor = 0
    for step in range(8):
        ev = [t for t, _, _ in repeated[step * 59:(step + 1) * 59]]
        cpu = stats["steps"][step]
        ks = [r for r in kernels if ev[0] <= r.start < ev[-1]]
        totals = classify(ks, "loop")
        check(idx == 9 + (step + 1) * 50 * len(expected_shapes(m)), ("step", step, idx))
        block_events = ev[2:53]
        for block, (s, e) in enumerate(zip(block_events, block_events[1:])):
            while kernels[cursor].start < s:
                cursor += 1
            duration = Counter()
            while kernels[cursor].start < e:
                r = kernels[cursor]
                duration[category(r.name)] += r.end - r.start
                cursor += 1
            check(duration["gemm"] > 0 and duration["full"] > 0 and duration["adaln"] > 0, (step, block))
            blocks.append(dict(step=step + 1, block=block, native_ms=cpu["block_ms"][block],
                               event_ms=(e - s) / MS, kernel_ms=sum(duration.values()) / MS,
                               **{k + "_ms": v / MS for k, v in duration.items()}))
        steps.append(dict(step=step + 1, **{k: cpu[k] for k in ("wall_ms", "embed_ms", "blocks_ms", "head_ms", "sampler_ms")},
                          event_ms=(ev[-1] - ev[0]) / MS, kernel_ms=sum(totals.values()) / MS,
                          **{"gpu_" + k + "_ms": totals[k] / MS for k in phases["loop"]}))
    summary["loop_role_breakdown_ms"] = {role: {k: v / MS for k, v in c.items()} for role, c in cost.items()}
    summary["max_block_event_difference_ms"] = max(abs(b["event_ms"] - b["native_ms"]) for b in blocks)
    check(abs(summary["loop"]["span_ms"] - stats["denoise_ms"]) < 1, "host boundary")
    check(summary["max_block_event_difference_ms"] < 1, "device event drift")
    check(sum(phases["loop"].values()) == round(summary["loop"]["kernel_ms"] * MS), "lost loop kernels")
    for key, table in (("kernels_ms", phases), ("roles_ms", components)):
        summary[key] = {s: {k: n / MS for k, n in c.most_common()} for s, c in table.items()}
    fields = "scope class kernel gx gy gz bx by bz regs smem_static_B smem_dynamic_B local_B_thread carveout_B stream".split()
    configs = [dict(zip(fields, group, strict=True), **describe_ns(v))
               for group, v in sorted(by_config.items(), key=lambda item: -sum(item[1]))]
    gemms = []
    for (scope, role, rows, n, k, name), samples in by_shape.items():
        rate = 2 * rows * n * k * len(samples) / sum(samples) / 1000
        traffic = 2 * rows * k + 2 * k * n + 4 * rows * n
        gemms.append(dict(scope=scope, projection=role, format="W16A16" if role == "condition" else "W8A16",
                          M=rows, N=n, K=k, kernel=name, **describe_ns(samples), TFLOP_s=round(rate, 4),
                          pct_spec112=round(rate * 100 / 112, 4), logical_B=traffic,
                          logical_GB_s=round(traffic * len(samples) / sum(samples), 4),
                          logical_FLOP_B=round(2 * rows * n * k / traffic, 4)))
    for name, records in (("steps", steps), ("blocks", blocks), ("kernels", configs), ("gemm", gemms)):
        csv_file(path / f"{label}-{name}.csv", records)
    (path / f"{label}-trace.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=("probe", "full"))
    process(Path("."), parser.parse_args().label)
