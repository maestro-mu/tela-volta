"""Extend 4C.1 tile accounting and per-replicate checks to all four variants."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median


def check(ok):
    if not ok:
        raise RuntimeError("inconsistent measurements")


def benchmark():
    data = defaultdict(list)
    with open("events.csv") as f:
        for r in csv.DictReader(f):
            data[r["case"], r["mode"], r["variant"]].append(r)
    output = []
    for fixture in json.loads(Path("fixtures.json").read_text()):
        n, h = fixture["rows"], fixture["heads"]
        tiles = (n+63)//64
        jobs = [("dense", "A")] + [(m, v) for m in fixture["masks"] for v in "BFC"]
        for mode, variant in jobs:
            runs = data.pop((fixture["name"], mode, variant))
            check([int(r["rep"]) for r in runs] == list(range(11)))
            times = [float(r["ms"]) for r in runs]
            check(min(times) > 0)
            ms = median(times)
            width = 128 if mode == "dense" else 64
            cols = (n+width-1)//width
            capacity = h*tiles*cols
            count = capacity if mode == "dense" else fixture["masks"][mode]["tiles"]
            pairs = int(runs[0]["valid_pairs"])
            check(all((int(r["blocks"]), int(r["valid_pairs"]), int(r["rows"]), int(r["heads"]))
                      == (count, pairs, n, h) for r in runs))
            # All fixtures select the final column in every row, except diagonal-only.
            last_col = h if mode == "single" else h*tiles
            last_row = h if mode == "single" else h*cols
            pad_q, pad_k = tiles*64-n, cols*width-n
            check(pairs == count*64*width - last_col*64*pad_k - last_row*width*pad_q + h*pad_q*pad_k)
            logical = 4*128*pairs
            padded = 4*128*count*64*width
            # MM0 evaluates a whole tile. MM1 loops in units of 32 keys.
            mma = padded - 2*128*last_col*64*(pad_k//32*32)
            output.append(dict(case=fixture["name"], rows=n, heads=h, mode=mode, variant=variant, k_width=width,
                               executions=count, tile_fraction=count/capacity, pair_fraction=pairs/(n*n*h),
                               logical_flop=logical, padded_flop=padded, mma_flop=mma,
                               median_ms=ms, min_ms=min(times), max_ms=max(times),
                               useful_TF_s=logical/ms/1e9, padded_TF_s=padded/ms/1e9, mma_TF_s=mma/ms/1e9))
    check(not data)
    return output


def contrasts(rows):
    ms = {r["variant"]: r["median_ms"] for r in rows
          if r["case"] == "full" and r["mode"] in ("dense", "p20")}
    return dict(fp32_ms=ms["F"]-ms["B"], add_lse_ms=ms["C"]-ms["F"],
                C_vs_B=ms["C"]/ms["B"]-1, speedup=ms["A"]/ms["C"])


if __name__ == "__main__":
    rows = benchmark()
    with open("performance.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    Path("performance.json").write_text(json.dumps(dict(results=rows, full=contrasts(rows)),
                                                   indent=2, allow_nan=False) + "\n")
    print(len(rows), "conditions x 11", contrasts(rows))
