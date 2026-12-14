"""Offline review, standard library only. Run from this directory, no tensor files."""
from collections import Counter
from hashlib import sha256
from itertools import product
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import median
import json
import re

from performance import benchmark, check, load, table

HERE = Path(__file__).resolve().parent
REF = HERE.parent if (HERE.parent/"phase-4c.1").exists() else HERE/"source/docs/volta/optimization/evidence"


def validate_sources():
    for line in Path("sources.sha256").read_text().splitlines():
        digest, name = line.split()
        check(sha256(Path(name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == digest)
    for filename, log in (("l0.cu", "build"), ("summary.cuh", "build"), ("observe.cpp", "relink")):
        check(sha256(Path(filename).read_text().encode()).hexdigest() in Path(log+".log").read_text())
    base = json.loads((REF/"phase-4c.1/fixtures.json").read_text())
    actual = load("fixtures")
    check(len(actual) == len(base) == 11)
    for a, b in zip(actual, base):
        check(max(a.pop("cholesky_max"), b.pop("cholesky_max")) < 1e-11 and a == b)
    meta = load("packed")
    check([x["case"] for x in meta] == [r["name"] for r in actual]+["anchor"])
    for p in meta:
        n, h = p["rows"], p["heads"]
        t = (n+63)//64
        w = (t+15)//16*16
        check((p["width"], p["tiles"]) == (w, t))
        check(p["kv_bytes"] == 512*w*h and p["bias_bytes"] == 4*w*h)
        check(p["bitmap_bytes"] == 4*h*t*((t+31)//32))
        check(p["summary_pad_bytes"] == 516*h*(w-t))
        check(max(p["maxima"][k] for k in ("mass64", "value64", "numerator64")) < 1e-11)
    print("sources, 11 fixtures, anchor and buffers OK")


def validate_numeric():
    records = table("numeric")
    result = load("numeric")
    summary = result["summary"]
    check(len(result["coverage"]) == 12)
    expected = Counter()
    for f, coverage in zip(load("packed"), result["coverage"]):
        case, h, n = f["case"], f["heads"], f["rows"]
        modes = list(f["bitmap_sha256"])
        samples = 24 if case == "full" else n
        check(coverage["case"] == case and coverage["sampled"] == samples*h)
        count = h*(1+2*len(modes))
        check(coverage["finite_lse"] == count*n and coverage["finite_output"] == count*n*128)
        check(coverage["untouched_pad_rows"] == count*(-n % 64))
        equal = n*h
        if case in ("forced", "short", "full"):
            sparse = {"forced": 1121, "short": 420, "full": 30240}[case]
            equal += (len(modes)-2)*h*(n-sparse//64*64)
        check(coverage["bit_equal_rows"] == equal)
        for head in range(h):
            expected[case, str(head), "dense", "dense_gpu"] = samples
            expected[case, str(head), "all", "all_vs_dense"] = samples
            for mode in modes:
                for test in ("spark_gpu", "mask_gpu"):
                    expected[case, str(head), mode, test] = samples
                if case == "anchor" or mode == "p20":
                    for test in ("B_vs_A", "C_vs_A", "qkv_round", "summary_round"):
                        expected[case, str(head), mode, test] = samples
    seen = set()
    counts = Counter()
    for r in records:
        key = (r["case"], r["head"], r["mode"], r["test"])
        expected[key] -= int(r["rows"])
        check((key, r["modality"]) not in seen and int(r["rows"]) > 0)
        seen.add((key, r["modality"]))
        for field in ("rel", "cos", "abs", "peak", "lse"):
            check((r[field] == "" and r["case"] == "zero" and field in ("cos", "rel"))
                  or isfinite(float(r[field])))
        if r["test"] in ("B_vs_A", "C_vs_A", "qkv_round", "summary_round"):
            check(r["status"] == "observe")
        else:
            check(float(r["lse"]) <= .01)
            if r["case"] == "zero":
                check(r["status"] == "zero_pass" and float(r["abs"]) == 0)
            else:
                check(r["status"] == "pass" and float(r["rel"]) <= .002 and float(r["cos"]) >= .99999)
                check(float(r["abs"]) <= .01*max(1, float(r["peak"])))
        counts[r["status"]] += 1
    check(not any(expected.values()) and set(summary) == {r["test"] for r in records})
    for test, ref in summary.items():
        group = [r for r in records if r["test"] == test]
        check(ref["groups"] == len(group) and ref["failed"] == 0)
        for k, fun in (("rel", max), ("cos", min), ("abs", max), ("lse", max)):
            check(ref[fun.__name__+"_"+k] == fun(float(r[k]) for r in group if r[k]))
    print("numeric", dict(counts), summary["spark_gpu"])


def validate_quality():
    ref = json.loads((REF/"phase-4a/full-stats.json").read_text())
    cap, data = load("capture"), load("quality")
    for k in ("video_sha256", "raw_audio_sha256", "refiner_status"):
        check(cap[k] == ref[k])
    check(cap["step_status"] == [r["status"] for r in ref["steps"]])
    targets = list(product((2, 7), (0, 24, 40, 45, 48, 49), (0, 27, 55)))
    def key(r):
        return tuple(int(r[k]) for k in ("step", "block", "head"))
    check([key(r) for r in cap["captures"]] == [key(r) for r in data["heads"]] == targets)
    check(all(r["admission"] == 0 and not r["warnings"] for r in cap["captures"]))
    scaled = {}
    for r in data["heads"]:
        check(len(set(r["sample"])) == 24 and sum(r["qe"].values()) == sum(r["ke"].values()) == 30950)
        scaled[key(r)] = bool(r["ve"] or set(r["qe"]) != {"0"} or set(r["ke"]) != {"0"})
        check(scaled[key(r)] == r["scaled"] and r["cholesky_max"] < 1e-11)
    rows = table("quality")
    modes = ("p10", "p20", "p50")
    tags = ("text", "sheet", "audio", "video")
    check(Counter((key(r), r["mode"], r["modality"]) for r in rows) == Counter(product(targets, modes, tags)))
    for r in rows:
        check(scaled[key(r)] == int(r["scaled"]))
        check(isclose(float(r["selected"])+float(r["omitted"]), 1.))
        if r["modality"] == "video":
            check(isclose(float(r["improvement"]), 1-float(r["spark_rel"])/float(r["mask_rel"])))
        else:
            check(r["sinks"] == r["rows"] and not r["improvement"] and float(r["omitted"]) == 0.)
    for mode in modes:
        video = [r for r in rows if r["mode"] == mode and r["modality"] == "video"]
        for name, values in data["video"][mode].items():
            if name == "improved":
                check(sum(float(r["improvement"]) > 0 for r in video) == values)
            else:
                x = sorted(float(r[name]) for r in video)
                for j, q in enumerate((0, .05, .5, .95, 1)):
                    i = q*(len(x)-1)
                    low, high = int(i), min(int(i)+1, len(x)-1)
                    check(isclose(values[j], x[low]+(i-low)*(x[high]-x[low]), abs_tol=1e-14))
        print(mode, "video median B C", *(median(float(r[k]) for r in video)
                                            for k in ("mask_rel", "spark_rel")))
    print("model heads", len(targets), "scaled", sum(scaled.values()), "groups", len(rows))


def validate_gpu():
    spills = load("spills")
    check(spills["arches"] == ["sm_70"] and spills["total_entries"] == 3 and spills["hot_spill_count"] == 0)
    check(len(spills["all"]) == 3 and all(r["hot"] and not any(r[k] for k in ("stl", "ldl", "local", "stack"))
                                         for r in spills["all"]))
    check(Path("sass.log").read_text().count("HMMA.884.F32.F32") == 3)
    san = Path("sanitize.log").read_text()
    check(san.count("ERROR SUMMARY: 0 errors") == 9 and san.count("0 hazards displayed (0 errors, 0 warnings)") == 3)
    perf = benchmark()
    check(perf == load("performance"))
    check([{k: str(v) for k, v in r.items()} for r in perf] == table("performance"))
    full = {r["variant"]: r for r in perf if r["case"] == "full" and r["mode"] in ("dense", "p20")}
    print("events", len(perf), "x 11, full medians", {k: v["median_ms"] for k, v in full.items()})
    measures = {"M": {}, "S": {}}
    for r in table("counters"):
        entry = measures[r["variant"]]
        check(r["metric"] not in entry and isfinite(float(r["value"])))
        entry[r["metric"]] = float(r["value"])
    check(measures["M"].keys() == measures["S"].keys() and len(measures["M"]) == 36)
    for k, entry in measures.items():
        check(entry["sm__ctas_launched.sum"] == (484 if k == "M" else 1935)*56)
        check(entry["sm__sass_inst_executed_op_local.sum"] == 0)
        check(entry["sm__inst_executed_pipe_tensor_op_hmma.sum"]*512 ==
              (full["M"]["mma_flop"] if k == "M" else full["S"]["summary_flop"]))
    check("100% tests passed, 0 tests failed out of 13" in Path("cpu-tests.log").read_text())
    check("100% tests passed, 0 tests failed out of 1" in Path("focused.log").read_text())
    check("Ran 8 tests" in Path("cpu.log").read_text() and "Ran 4 tests" in Path("summary-tests.log").read_text())
    check(all("OK" in Path(k+".log").read_text() for k in ("cpu", "summary-tests")))
    check(Path("smoke.log").read_text().count("bad complement") == 3)
    repeat = Path("repeat.log").read_text()
    check(repeat.count("no experiment process") == 15 and repeat.count("full,30950,56,p20,S,") == 12)
    for label in ("bench", "counters", "final"):
        check(Path(label+".log").read_text().count("no experiment process") == 3)
    times = table("cpu_time")
    check([int(r["rep"]) for r in times] == list(range(11)))
    cpu = [float(r["summary_ms"]) for r in times]
    copy = [float(x) for x in re.findall(r"kv_bias_ms=([0-9.]+)", repeat)][1:]
    check(len(copy) == 11 and min(cpu+copy) > 0)
    releases = re.findall(r"32768 MiB, (\d+) MiB, (\d+) MiB", repeat)
    check(len(releases) == 15)
    peak = max(int(r[" memory.used [MiB]"]) for r in table("peak"))
    print("CPU and KV+bias H2D median ms", median(cpu), median(copy),
          "peak MiB", peak, "post-exit free MiB", sorted({int(x[1]) for x in releases[1:13]}))
    print("SM70, SASS, sanitizer, counters and process checks OK")
    rounded = table("rounding")
    check([int(r["head"]) for r in rounded] == list(range(56)) and all(int(r["rows"]) == 24 for r in rounded))
    def norm(field):
        return sqrt(sum(float(r[field]) for r in rounded))
    print("P rounding controls", {k: norm(k)/norm("reference_sq") for k in
                                  ("exact_sq", "summary_sq", "both_sq", "gpu_sq", "residual_sq")})


if __name__ == "__main__":
    validate_sources()
    validate_numeric()
    validate_quality()
    validate_gpu()
