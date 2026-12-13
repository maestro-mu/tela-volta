"""Summarize the two nvprof traces without including generated tensors or timeline data."""
import csv
from collections import Counter
from pathlib import Path
import hashlib
import json
import math
import statistics

shapes = json.loads(Path("docs/volta/ref2va/evidence/phase-3b.3-4/shapes.json").read_text())["per_conv"]
order = ["encoder.conv_in"]
for level in range(6):
    for j in range(2):
        prefix = f"encoder.down.{level}.block.{j}."
        order += [prefix + c for c in ("conv1", "nin_shortcut", "conv2") if prefix + c in shapes]
    if level < 4:
        order.append(f"encoder.down.{level}.downsample.conv")
order += ["encoder.conv_out", "quant_conv"]
assert len(order) == 34 and set(order) == shapes.keys()
trace = Path("tmp/events.csv")
rows = list(csv.reader(trace.open()))
start = next(i for i, r in enumerate(rows) if r[:2] == ["Start","Duration"])
units = rows[start+1]
assert units[0] == units[1] == "ms"
events = [r for r in rows[start+2:] if len(r)==20]
offsets = [i for i,r in enumerate(events) if r[18]=="[CUDA memcpy HtoD]" and float(r[11])==0.041504]
assert len(offsets) == 2 and offsets[0] == 0
offsets.append(len(events))
runs = []
for begin,end in zip(offsets,offsets[1:]):
    times, count = Counter(), Counter()
    layers = {name: Counter() for name in order}
    epilogues = [name for name in order for _ in range(2 * math.ceil(shapes[name]["m_per_tile"]/1024))]
    step = 0
    last_pack = max(i for i in range(begin,end) if "prepare_weight_kernel" in events[i][18])
    for i in range(begin,end):
        r = events[i]
        name, ms = r[18], float(r[1])
        if name.startswith("[CUDA"):
            kind = name[1:-1].split()[-1]
            if kind == "HtoD":
                kind += "_weights" if i < last_pack else "_input"
        elif "gemm" in name or "splitKreduce" in name:
            kind = "gemm"
        else:
            kind = next(k for k in ["im2col","epilogue","prepare_weight","partial","finalize","write","extract_tiles"]
                        if k+"_kernel" in name)
        times[kind] += ms
        count[kind] += 1
        if kind in ("im2col","gemm","epilogue","write","partial","finalize"):
            layers[epilogues[step]][kind] += ms
            step += int(kind=="epilogue")
    assert step == len(epilogues) and count["prepare_weight"]==34 and count["partial"]==count["finalize"]==25
    runs.append(dict(gpu_busy_ms=times, counts=count, per_layer_gpu_ms=layers,
                     weight_stage_elapsed_ms=float(events[last_pack][0])+float(events[last_pack][1])-float(events[begin][0]),
                     stream_interval_ms=float(events[end-1][0])+float(events[end-1][1])-float(events[begin][0])))
lines = Path("logs/memory.log").read_text().splitlines()
warm = [float(line.split()[1].split("=")[1]) for line in lines if line.startswith("run=") and not line.startswith("run=0 ")]
assert len(warm)==20
print(json.dumps(dict(trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(), profiler="nvprof GPU trace",
                      runs=runs, unprofiled_kernel_trace_off_warm_host_median_ms=statistics.median(warm)),indent=2))
