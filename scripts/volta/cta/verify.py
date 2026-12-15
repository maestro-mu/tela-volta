"""Audit the published tables and regenerate derived timing statistics."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics as stats

here = Path(__file__).resolve().parent
root = here.parents[2]
evidence = root / "docs/volta/optimization/evidence/phase-4d.1"
layouts = "current query head g4 g16 g64 g128 q64".split()
cases = ("ordinary", "mixed")
lengths = (734, 30950)


def read(name):
    with (evidence / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def require(value, where):
    if not value:
        raise ValueError(where)


def grid(n, layout):
    tiles = (n + 63) // 64
    if layout in ("current", "query"):
        return tiles, 56, 1
    if layout == "head":
        return 56, tiles, 1
    g = min(tiles, int(layout[1:]))
    chunks = (tiles + g - 1) // g
    if layout == "q64":
        return g, chunks, 56
    return g, 56, chunks


def timings():
    values = {}
    rows = read("samples.csv")
    require(len(rows) == 512, "sample count")
    for row in rows:
        n, r, p = map(int, (row["rows"], row["round"], row["position"]))
        layout = row["layout"]
        require(layout == layouts[(p + 3 * r) % 8] and 0 <= p < 8, row)
        key = n, row["case"], layout, r
        t = float(row["ms"])
        require(key not in values and 0 < t < math.inf, row)
        values[key] = t
    out = io.StringIO()
    table = csv.writer(out, lineterminator="\n")
    table.writerow(["rows", "case", "layout", "n", "median_ms", "mean_ms", "min_ms", "max_ms",
                    "median_TFLOPS", "paired_delta_ms", "faster_rounds"])
    for n in lengths:
        for case in cases:
            for layout in layouts:
                samples = [values[n, case, layout, r] for r in range(16)]
                delta = [t - values[n, case, "current", r] for r, t in enumerate(samples)]
                numbers = (stats.median(samples), stats.mean(samples), min(samples), max(samples),
                           4 * n * n * 56 * 128 / stats.median(samples) / 1e9, stats.median(delta))
                table.writerow([n, case, layout, len(samples), *(f"{v:.6f}" for v in numbers),
                                sum(d < 0 for d in delta)])
    return out.getvalue()


def validate_numerics():
    edge = {("edge", n) for n in (0, 1, 63, 64, 65, 127, 128, 129)} | {("reuse", 321)}
    edge |= {(name, 387) for name in ("prefix", "empty_prefix", "causal", "weighted", "mask")}
    edge |= {(name, 129) for name in ("bad_weight", "nan", "inf", "loss", "tiny")}
    expected = {"edges": edge, "shapes": {(c, n) for c in cases for n in lengths},
                "real": {(f"{s}-{b}", 30950) for s in (2, 7) for b in (0, 24, 40, 45, 48, 49)}}
    total = 0
    for filename, tests in expected.items():
        keys = {(c, n, p, layout) for c, n in tests for p in ("normal", "strict", "diagnostic")
                for layout in layouts[1:]}
        results = {}
        for row in read(filename + ".csv"):
            c, n, p = row["case"], int(row["rows"]), row["policy"]
            keys.remove((c, n, p, row["layout"]))
            require(all(int(row[name + "_diff"]) == 0 for name in ("out", "lse", "status", "scale", "scratch")), row)
            words = n * int(row["heads"]) * int(row["batches"])
            require(int(row["out_words"]) == words * 128 and int(row["lse_words"]) == words, row)
            status = tuple(int(row[k]) for k in ("admission", "warnings", "corrected_heads"))
            require(results.setdefault((c, n, p), status) == status, row)
            if filename == "shapes":
                require(int(row["heads"]) == int(row["kv_heads"]) == 56 and row["batches"] == "1", row)
                require(status == ((64 if p == "strict" else 0, 64 if p == "diagnostic" else 0, 15)
                                   if c == "mixed" else (0, 0, 0)), row)
            if filename == "real":
                require(int(row["heads"]) == 3 and (p != "normal" or status[:2] == (0, 0)), row)
            if c in ("nan", "inf", "bad_weight"):
                require(status[0] & (2 if c == "bad_weight" else 4), row)
            total += 1
        require(not keys, keys)
    print(total, "bit-exact comparisons")


def validate_profile():
    data = json.loads((evidence / "environment.json").read_text())["build"]
    require(data["arch"] == "sm_70" and data["checked"] == 28 and not data["hot_spills"], data)
    for name, info in data["kernels"].items():
        require(not any(info[f] for f in ("stack", "local", "ldl", "stl")), name)
        require(info["hmma"] == data["kernels"][name.removeprefix("mapped_")]["hmma"] > 0, name)
    kernels = ("full", "mixed_full", "semantic")
    launches = {(1, n, c, layout, k) for n in lengths for c in cases for layout in layouts for k in kernels}
    launches |= {(rep, 30950, "ordinary", layout, k) for rep in (2, 3)
                 for layout in ("current", "query", "head", "g64", "q64") for k in kernels}
    hmma = {}
    for row in read("counters.csv"):
        n, c, layout, k = int(row["rows"]), row["case"], row["layout"], row["kernel"]
        launches.remove((int(row["rep"]), n, c, layout, k))
        dims = grid(n, layout)
        require(tuple(map(int, row["grid"].split("x"))) == dims and math.prod(dims) == float(row["ctas"]), row)
        require(float(row["duration_ns"]) > 0 and float(row["local"]) == 0, row)
        require(float(row["registers"]) == (247 if k == "semantic" else 255), row)
        require(float(row["dynamic_B"]) == (26112 if k == "semantic" else 34304), row)
        require(float(row["static_B"]) == 0, row)
        v = float(row["hmma"])
        require(hmma.setdefault((n, c, k), v) == v and ((v > 0) == ((k == "full") == (c == "ordinary"))), row)
    require(not launches, launches)
    log = (evidence / "checks.log").read_text()
    require("100% tests passed, 0 tests failed out of 13" in log, "CPU suite")
    cases_fp64 = read("oracle.csv")
    require(len(cases_fp64) == 49 and all(int(r["graph_diff"]) == 0 for r in cases_fp64), "FP64 / graph")
    require(log.count("volta_component ok") == 8, "oracle")
    require(log.count("ERROR SUMMARY: 0 errors") == 3 and "RACECHECK SUMMARY: 0 hazards" in log, "sanitizer")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="create summary and hashes for a fresh evidence set")
    args = parser.parse_args()
    validate_numerics()
    validate_profile()
    name = evidence / "summary.csv"
    expected = timings()
    if args.write:
        with name.open("x", newline="\n") as f:
            f.write(expected)
    require(name.read_text() == expected, "derived statistics changed")
    manifest = evidence / "evidence.sha256"
    paths = sorted([*here.glob("*.py"), *here.glob("*.cpp"), *here.glob("*.cu"), *here.glob("*.cuh"),
                    *here.glob("*.sh"), *evidence.glob("*.csv"), evidence / "environment.json", evidence / "checks.log"])
    digest = "".join(hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() +
                     "  " + p.relative_to(root).as_posix() + "\n" for p in paths)
    if args.write:
        with manifest.open("x", newline="\n") as f:
            f.write(digest)
    require(manifest.read_text() == digest, "source or evidence digest")
    print("512 samples, 32 summaries, 126 profiled launches, checks and hashes OK")


if __name__ == "__main__":
    main()
