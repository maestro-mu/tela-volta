"""CUDA Events only. Re-derive counts without QKV, CUDA or profiler data."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median


def check(ok):
    if not ok:
        raise ValueError("inconsistent measurement")


def load(name):
    return json.loads(Path(name+".json").read_text())


def table(name):
    with open(name+".csv") as f:
        return list(csv.DictReader(f))


def counts(f, mode, kind, fixtures):
    n, h, t = f["rows"], f["heads"], f["tiles"]
    width = 128 if kind == "A" else 64
    cols = (n+width-1)//width
    # Each class contains #query rows, tile cardinality and whether it includes the tail.
    if mode in ("dense", "all"):
        groups = [(n, cols, True)]
    elif mode == "single":
        groups = [((t-1)*64, 1, False), (n-(t-1)*64, 1, True)]
    elif f["case"] == "anchor":
        groups = [(n, dict(first=1, last=1, odd=32, omit_one=64)[mode], mode == "last")]
    else:
        s = fixtures[f["case"]]["sparse"]//64
        keep = {"one_sink": 1, "ties": 3, "p10": round(.1*s),
                "p20": round(.2*s), "p50": round(.5*s)}[mode]
        groups = [(s*64, t-s+max(1, keep), True), (n-s*64, t, True)]
    blocks = pairs = active = summary = last = 0
    for rows, exact, tail in groups:
        tiles = (rows+63)//64
        blocks += tiles*exact*h
        last += tail*tiles*h
        pairs += rows*(exact*width-tail*(cols*width-n))*h
        if kind == "S" and exact < t:
            active += (rows+15)//16*h
            summary += rows*(t-exact)*h
    if f["case"] in fixtures and kind != "A":
        check(blocks == fixtures[f["case"]]["masks"][mode]["tiles"])
    return blocks, pairs, active, summary, last


def benchmark():
    data = defaultdict(list)
    for r in table("events"):
        data[r["case"], r["mode"], r["variant"]].append(r)
    output = []
    fixtures = {f["name"]: f for f in load("fixtures")}
    for f in load("packed"):
        n, h, t = f["rows"], f["heads"], f["tiles"]
        jobs = [("dense", "A")] + [(m, v) for m in f["bitmap_sha256"] for v in "MS"]
        for mode, kind in jobs:
            runs = data.pop((f["case"], mode, kind))
            check([int(r["rep"]) for r in runs] == list(range(11)))
            blocks, pairs, active, summary, last = counts(f, mode, kind, fixtures)
            for r in runs:
                check([int(r[k]) for k in ("rows", "heads", "kernels", "blocks", "valid_pairs",
                                           "summary_ctas", "summary_pairs")] ==
                      [n, h, 1+bool(active), blocks, pairs, active, summary])
                check(float(r["ms"]) > 0 and
                      abs(float(r["ms"])-float(r["exact_ms"])-float(r["summary_ms"])) < .002)
            width = 128 if kind == "A" else 64
            logical = 512*(pairs+summary)
            extra = 512*active*16*f["width"]
            padded = 512*blocks*64*width + extra
            mma = padded - 256*last*64*((-n % width)//32*32)
            times = [float(r["ms"]) for r in runs]
            ms = median(times)
            stamps = {}
            for key in ("exact_ms", "summary_ms", "map_ms", "bitmap_ms"):
                values = [float(r[key]) for r in runs]
                stamps.update({key: median(values), "min_"+key: min(values), "max_"+key: max(values)})
            output.append(dict(case=f["case"], mode=mode, variant=kind, rows=n, heads=h,
                               kernels=1+bool(active), blocks=blocks, valid_pairs=pairs, summary_ctas=active,
                               summary_pairs=summary, summary_tiles=active*(f["width"]//16),
                               logical_flop=logical, padded_flop=padded, mma_flop=mma, summary_flop=extra,
                               median_ms=ms, min_ms=min(times), max_ms=max(times), **stamps,
                               useful_TF_s=logical/ms/1e9, padded_TF_s=padded/ms/1e9))
    check(not data)
    return output


if __name__ == "__main__":
    rows = benchmark()
    with open("performance.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    Path("performance.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")
    for row in rows:
        if row["case"] == "full" and row["mode"] in ("dense", "p20"):
            print(row)
