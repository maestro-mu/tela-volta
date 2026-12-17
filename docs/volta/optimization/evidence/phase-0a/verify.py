"""Check the published Phase 0A measurement using only the standard library."""
import csv
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

if not __debug__:
    raise RuntimeError("Run without -O")

here = Path(__file__).resolve().parent
prior = here.parent / "phase-4f.1c"
summary = json.loads((here / "summary.json").read_text())
ledger = json.loads((prior / "ledger.json").read_text())
source = summary["inputs"]
assert source["w4"] == ledger["checkpoint"] and source["w8"] == ledger["source"]
for name, ext in (("ledger", "json"), ("split", "json"), ("projections", "csv")):
    contents = (prior / f"{name}.{ext}").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(contents).hexdigest() == source[name]
assert len({r["request_fields_sha256"] for r in source["inputs"].values()}) == 4


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def close(a, b):
    assert isclose(float(a), float(b), abs_tol=1e-10, rel_tol=1e-11), (a, b)


fixed = read(prior / "projections.csv")
old = {(int(r["index"]), r["scope"], scope): r for scope, rows in
       (("fixed", fixed), ("all", read(prior / "outliers.csv"))) for r in rows}
indices = [153, 191, 36, 134, 104, 85, 22, 103]
assert [r["index"] for r in summary["projections"]] == indices
for family in range(4):
    ranked = sorted(range(family, 200, 4), key=lambda i: float(old[i, "both", "fixed"]["requant_rel"]))
    assert ranked[-1] in indices[:4] and ranked[24] in indices[4:]

rows = read(here / "results.csv")
data = {(int(r["index"]), r["scene"], r["scope"], r["method"]): r for r in rows}
assert len(data) == len(rows) == 96
for rec in summary["projections"]:
    i = rec["index"]
    ref = ledger["projections"][i]
    n, k = ref["shape"]
    assert rec["outputs"]["A"] == ref["outputs"]
    assert rec["stem"] == ref["stem"] and rec["peak_bytes"] > 0 and rec["seconds"] > 0
    close(rec["weight_rel"], ref["weight"]["rel"])
    close(rec["weight_max"], ref["weight"]["max_abs"])
    for part in ("smooth_scale", "lora_up", "lora_down"):
        assert rec["outputs"]["B"][part] == ref["outputs"][part]
    assert 0 <= rec["search"]["B"]["selected"] <= rec["search"]["B"]["initial"]
    for scope in ("fixed", "all"):
        for m in ("A", "B"):
            c = rec["search"][m]
            scenes = ("boat", "mug", "both")
            group = [data[i, scene, scope, m] for scene in scenes]
            for scene, r in zip(scenes, group):
                assert r["stem"] == rec["stem"] and int(r["block"]) == i // 4 and int(r["k"]) == k
                assert r["group"] == ("max" if i in indices[:4] else "middle")
                assert int(r["cols"]) == (n if scope == "all" else int(old[i, scene, scope]["cols"]))
                assert int(r["rows"]) == (128 if scene == "both" else 64) and int(r["nonfinite"]) == 0
                hist = [int(v) for name, v in r.items() if name.startswith("groups_")]
                assert hist == c["histogram"] and sum(hist) == n*k//256 and min(hist) >= 0
                close(r["clip_rate"], c["clipped"]/(n*k))
                assert -1 <= float(r["cosine"]) <= 1 and isfinite(float(r["max_abs"]))
                a = data[i, scene, scope, "A"]
                close(r["ref_l2"], a["ref_l2"])
                close(r["rel_l2"], float(r["abs_l2"])/float(r["ref_l2"]))
                close(r["improvement_pct"], 100*(1-float(r["rel_l2"])/float(a["rel_l2"])))
                if m == "A" and (i, scene, scope) in old:
                    baseline = old[i, scene, scope]
                    for metric, key in (("rel_l2", "rel"), ("cosine", "cos"), ("max_abs", "abs")):
                        close(r[metric], baseline["requant_" + key])
            for key in ("abs_l2", "ref_l2"):
                close(float(group[2][key])**2, sum(float(r[key])**2 for r in group[:2]))
            close(group[2]["max_abs"], max(float(r["max_abs"]) for r in group[:2]))

for scope, scores in summary["scores"].items():
    stats = scores["B"]
    gains = {(i, s): float(data[i, s, scope, "B"]["improvement_pct"]) for i in indices for s in ("boat", "mug")}
    means = {i: (gains[i, "boat"] + gains[i, "mug"]) / 2 for i in indices}
    for i in indices:
        close(stats["means_pct"][str(i)], means[i])
    close(stats["median_pct"], median(means.values()))
    close(stats["max_median_pct"], median(means[i] for i in indices[:4]))
    close(stats["middle_median_pct"], median(means[i] for i in indices[4:]))
    assert stats["wins"] == sum(v > 0 for v in means.values()) >= 6
    for scene in ("boat", "mug"):
        value = median(gains[i, scene] for i in indices)
        close(stats["scene_medians_pct"][scene], value)
        assert value >= 0
    assert min(gains, key=gains.get) == (stats["worst_index"], stats["worst_scene"])
    close(stats["worst_pct"], min(gains.values()))
    assert median(means.values()) >= 5 and min(gains.values()) >= -5
    assert stats["status"] == "pass" and scores["C"]["status"] == "incomplete"
    print(scope, f"B median {median(means.values()):.6f}% / worst {min(gains.values()):.6f}%")
assert summary["decision"] == "0B (B)"
print("Verified 96 rows, 8 projections. B passes. C unmeasured.")
