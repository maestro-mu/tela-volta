"""Offline checks on the published evidence, no CUDA or model required."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

from performance import benchmark, check, model


def load(filename):
    return json.loads(Path(filename).read_text())


def verify():
    for line in Path("sources.sha256").read_text().splitlines():
        expected, name = line.split()
        check(sha256(Path(name).read_bytes()).hexdigest() == expected)
    check(sha256(Path("l0.cu").read_bytes()).hexdigest() in Path("build.log").read_text())
    spills = load("spills.json")
    check(spills["arches"] == ["sm_70"] and spills["total_entries"] == 2 and spills["hot_spill_count"] == 0)
    check({r["name"] for r in spills["all"]} == {"dense_body", "mask_only"})
    runs = benchmark()
    summary = load("performance.json")
    check(runs == summary["results"])
    with open("performance.csv") as f:
        check([{k: str(v) for k, v in r.items()} for r in runs] == list(csv.DictReader(f)))
    check(summary["projections"] == model({r["mode"]: r for r in runs if r["case"] == "full"}))
    numeric = load("numeric.json")
    with open("numeric.csv") as f:
        stats = list(csv.DictReader(f))
    fixtures = {r["name"]: r for r in load("fixtures.json")}
    expected = {r["case"]: r["sampled_queries"] for r in numeric["anchors"]}
    coverage = Counter()
    for r in stats:
        case, head, test, mode = r["case"], int(r["head"]), r["test"], r["mode"]
        check(0 <= head < fixtures[case]["heads"])
        if test in ("mask_gpu", "dense_gpu"):
            check(bool(r["lse"]) == (test == "dense_gpu"))
            coverage[case, mode, head] += int(r["rows"])
        if test in ("spark_vs_A", "B_vs_A", "operand", "round_only"):
            check(r["status"] == "observe")
            continue
        if case == "zero":
            check(r["status"] == "zero_pass" and not r["cos"] and float(r["abs"]) == 0)
        else:
            check(r["status"] == "pass" and float(r["rel"]) <= .002 and float(r["cos"]) >= .99999)
            check(float(r["abs"]) <= .01 * max(1., float(r["peak"])))
        if r["lse"]:
            check(float(r["lse"]) <= .01)
    for r in runs:
        case = r["case"]
        for h in range(r["heads"]):
            check(coverage[case, r["mode"], h] * r["heads"] == expected[case])
    for test, s in numeric["summary"].items():
        group = [r for r in stats if r["test"] == test]
        check(len(group) == s["groups"] and s["failed"] == 0)
        for metric in ["abs", "cos", "rel", "lse"]:
            fun, prefix = (min, "min") if metric == "cos" else (max, "max")
            value = fun((float(r[metric]) for r in group if r[metric]), default=None)
            check(value == s[prefix + "_" + metric])
    check(len(stats) == sum(s["groups"] for s in numeric["summary"].values()))
    print(len(fixtures), "fixtures,", len(runs), "conditions,", sum(expected.values()), "queries per mode set")
    print("numeric.csv", len(stats), dict(Counter(r["status"] for r in stats)))


if __name__ == "__main__":
    verify()
