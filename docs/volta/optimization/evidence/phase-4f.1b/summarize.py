"""Recompute reported numbers using the two phases' archived measurements."""
import csv
import json
from pathlib import Path
from statistics import median

prior = Path(__file__).resolve().parent.parent / "phase-4f.1a"


def read(name, root=Path(".")):
    return json.loads((root / (name+".json")).read_text())


def key(r):
    return r["name"], r["m"], r["bits"]


def analyze(runs):
    totals = {}
    for ref in read("exhaustive"):
        name, m, bits = key(ref)
        pair = [x for x in runs if key(x) == key(ref)]
        assert len(pair) == 2
        assert all(x["graph_bit_exact"] and x["status"] == 0 and len(x["ms"]) == 15 for x in pair)
        assert ref["count"] == m * ref["n"] and ref["relative_l2"] < .001
        samples = pair[0]["ms"] + pair[1]["ms"]
        assert all(abs(sum(s[:-1]) - s[-1]) < .0001 for s in samples)
        w, a, g, acc, post, total = map(median, zip(*samples))
        mem = pair[0]["memory"]
        totals[key(ref)] = dict(name=name, m=m, bits=bits, weight_ms=w, activation_ms=a,
                               product_ms=g, post_ms=median(s[3]+s[4] for s in samples),
                               total_ms=total, tflops=2*m*ref["n"]*ref["k"]/g/1e9,
                               scratch_mib=mem["scratch"]/2**20, rel_l2=ref["relative_l2"])
    estimate = {}
    for bits in (4, 8):
        cost = 0.
        for name in ("qkv", "out", "fc1", "fc2"):
            full, tail = (totals[name, m, bits] for m in (4096, 2278))
            cost += 7*full["total_ms"] + tail["total_ms"]
            if name in ("qkv", "out"):
                cost -= 6*full["weight_ms"] + tail["weight_ms"]
        estimate[bits] = 400 * cost / 1000
    estimate["delta_s"] = estimate[4] - estimate[8]
    return totals, estimate


if __name__ == "__main__":
    assert __debug__
    for test in ["small", "exhaustive"]:
        assert read(test) == read(test, prior)
    table, current = analyze(read("bench"))
    old, first = analyze(read("bench", prior))
    _, second = analyze(read("bench", prior/"replay"))
    for case, row in table.items():
        row["vs_1a_ms"] = row["total_ms"] - old[case]["total_ms"]
    with open("summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=next(iter(table.values())), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table.values())
    w4 = [r for k,r in table.items() if k[-1] == 4]
    assert len(w4) == 8
    rate = [r["tflops"] for r in w4]
    extra = max(r["scratch_mib"] - table[r["name"],r["m"],8]["scratch_mib"] for r in w4)
    timings = {}
    for name in ("w4", "w8"):
        for line in Path(name+".log").read_text().splitlines():
            if "scratch=" not in line: continue
            values = list(map(float, line.split(" ms=")[1].split(" status")[0].split()))
            assert len(values) == 15 and "status=0,0,0" in line
            timings[line.split("-scratch=")[0]] = median(values)
    print(json.dumps(dict(current_s=current, phase_1a_s=first, replay_s=second,
                          incremental_s=current[4]-first[4], tflops=[min(rate),max(rate)],
                          max_extra_mib=extra, block_medians_ms=timings), indent=2))
