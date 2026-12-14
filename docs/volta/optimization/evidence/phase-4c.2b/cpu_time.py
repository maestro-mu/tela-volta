"""Repeat the full pack step in isolation, with fixed routing and preallocated destinations."""
import csv
from statistics import median
import time
import numpy as np
import oracle as o
from pack import DATA, D, open_array, shape

n, h, t = shape("full")
root = DATA/"full"
w = (t+15)//16*16
raw = open_array(root/"raw", "<f4", (h, 3, n, D))
anchors = [o.routing(q, k, 30240)[0] for q, k, _ in raw]
kv = np.full((2, h, w, D), 19, np.float16)
bias = np.full((h, w), 100, np.float32)
times = []
for rep in range(-1, 11):
    start = time.perf_counter()
    for i, (_, k, v) in enumerate(raw):
        key, value, b, _ = o.summarize(anchors[i], k, v)
        kv[0, i, :t], kv[1, i, :t], bias[i, :t] = key, value, b
    elapsed = (time.perf_counter()-start)*1000
    for file, x in (("kv", kv), ("bias", bias)):
        o.require(np.array_equal(x, open_array(root/file, x.dtype, x.shape)), "pack drift")
    if rep >= 0:
        times.append(elapsed)
with open("cpu_time.csv", "w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["rep", "summary_ms"])
    writer.writerows(enumerate(times))
print("CPU summary (ms):", min(times), median(times), max(times))
