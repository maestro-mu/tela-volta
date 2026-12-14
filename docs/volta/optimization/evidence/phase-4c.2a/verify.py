"""Offline audit adapted from phase-4c.1/verify.py. Standard library only."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

from performance import benchmark, check, contrasts


def load(name):
    return json.loads(Path(name).read_text(encoding="utf8"))


def table(name):
    with open(name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def verify_numeric():
    numeric, stats = load("numeric.json"), table("numeric.csv")
    cases = {r["case"]: r for r in numeric["cases"]}
    fixtures = {r["name"]: r for r in load("fixtures.json")}
    check(cases.keys() == fixtures.keys() and len(cases) == 11)
    coverage = Counter()
    seen = set()
    for r in stats:
        case, head, test, mode = r["case"], int(r["head"]), r["test"], r["mode"]
        check(0 <= head < fixtures[case]["heads"] and int(r["rows"]) > 0)
        key = case, mode, head, test
        item = key + (r["modality"],)
        check(item not in seen)
        seen.add(item)
        coverage[key] += int(r["rows"])
        check(bool(r["lse"]) == (test in ("A_D", "C_D", "C_A")))
        if case == "zero":
            check(r["status"] == "zero_pass" and not r["cos"] and not r["rel"] and float(r["abs"]) == 0)
        else:
            check(r["status"] == "pass" and 0 <= float(r["rel"]) <= .002 and float(r["cos"]) >= .99999)
            check(0 <= float(r["abs"]) <= .01 * max(1., float(r["peak"])))
        if r["lse"]:
            check(0 <= float(r["lse"]) <= .01)
        if test == "roundC_B":
            check(float(r["abs"]) == 0)
    for case, info in cases.items():
        f = fixtures[case]
        n, h = f["rows"], f["heads"]
        queries = 24 if case == "full" else n
        check(info["sampled_queries"] == queries*h and info["all_lse_max_C_A"] <= .01)
        check(info["modes"].keys() == f["masks"].keys())
        if "p20" in info["modes"]:
            check(info["disjoint_rows"] > 0)
        for m, counts in info["modes"].items():
            check(counts["lse_rows"] == n*h and counts["valid_elements"] == n*h*128)
            check(counts["F_C_bitdiff"] == counts["rounded_C_B_bitdiff"] == 0)
            b, c = counts["B_squared_error"], counts["C_squared_error"]
            check(counts["error_norm_reduction"] == (1 - (c/b)**.5 if b else None))
            for head in range(h):
                tests = ["B_D", "C_D", "roundC_B"] + (["A_D", "C_A"] if m == "all" else [])
                for test in tests:
                    check(coverage.pop((case, m, head, test)) == queries)
    check(not coverage)
    for test, summary in numeric["summary"].items():
        group = [r for r in stats if r["test"] == test]
        check(len(group) == summary["groups"] and summary["failed"] == 0)
        for metric in ["abs", "cos", "rel", "lse"]:
            fun, prefix = (min, "min") if metric == "cos" else (max, "max")
            value = fun((float(r[metric]) for r in group if r[metric]), default=None)
            check(value == summary[prefix + "_" + metric])
    check(len(stats) == sum(s["groups"] for s in numeric["summary"].values()))
    print("numeric", dict(Counter(r["status"] for r in stats)))


def verify_counters(runs):
    measures = defaultdict(dict)
    for r in table("counters.csv"):
        group = measures[r["variant"], r["mode"]]
        check(r["metric"] not in group and math.isfinite(float(r["value"])))
        group[r["metric"]] = float(r["value"])
    full = {(r["variant"], r["mode"]): r for r in runs if r["case"] == "full"}
    check(set(measures) == {("A", "dense"), ("B", "p20"), ("C", "p20"), ("C", "all"), ("C", "fixed")})
    for k, values in measures.items():
        run = full[k if k[1] != "fixed" else ("C", "p20")]
        check(values["sm__ctas_launched.sum"] == 484*56)
        check(values["sm__inst_executed_pipe_tensor_op_hmma.sum"] * 512 == run["mma_flop"])
        if k[1] != "fixed":
            check(values["sm__sass_inst_executed_op_local.sum"] == 0)
            check(values.keys() == measures["A", "dense"].keys() and len(values) == 36)
        else:
            check(len(values) == 7 and values.keys() <= measures["C", "p20"].keys())
    control = table("locality.csv")
    check(len(control) == 7*11)
    for m in ("p20", "fixed"):
        subset = [r for r in control if r["variant"] == "C" and r["mode"] == m]
        check([int(r["rep"]) for r in subset] == list(range(11)))
        check(all(int(r["blocks"]) == 3127040 and int(r["valid_pairs"])*512 == full["C", "p20"]["logical_flop"]
                  for r in subset))
        print(m, "locality control ms", median(float(r["ms"]) for r in subset))
    print("counters", sum(map(len, measures.values())))


def verify():
    for line in Path("sources.sha256").read_text().splitlines():
        expected, name = line.split()
        check(sha256(Path(name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == expected)
    build = Path("build.log").read_text(encoding="utf8")
    for name in ("l0.cu", "mask.cuh"):
        check(sha256(Path(name).read_text(encoding="utf8").encode()).hexdigest() in build)
    spills = load("spills.json")
    check(spills["arches"] == ["sm_70"] and spills["total_entries"] == 4 and spills["hot_spill_count"] == 0)
    check(len(spills["all"]) == 4 and all(r["hot"] and not any(r[k] for k in ("stl", "ldl", "local", "stack"))
                                         for r in spills["all"]))
    check(Path("sass.log").read_text().count("HMMA.884.F32.F32") == 4)
    san = Path("sanitize.log").read_text(encoding="utf8")
    check(san.count("ERROR SUMMARY: 0 errors") == 9 and san.count("0 hazards displayed (0 errors, 0 warnings)") == 3)
    runs = benchmark()
    check(load("performance.json") == dict(results=runs, full=contrasts(runs)))
    check([{k: str(v) for k, v in r.items()} for r in runs] == table("performance.csv"))
    check(len(runs) == 107)
    print("events", len(runs), "conditions x 11", contrasts(runs))
    verify_numeric()
    verify_counters(runs)


if __name__ == "__main__":
    verify()
