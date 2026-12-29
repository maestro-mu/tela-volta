"""Verify the saved eight-projection retest with the Python standard library only."""
import csv
import hashlib
from itertools import product
import json
from math import hypot, isclose, isfinite, sqrt
from pathlib import Path
from statistics import median
import struct

if not __debug__:
    raise RuntimeError("Run without -O")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
OLD = HERE.parent / "phase-0a"
SOURCE = HERE.parent / "phase-4f.1c"
INDICES = (153, 191, 36, 134, 104, 85, 22, 103)
METHODS = ("A", "B", "I16", "N16")
SCENES = ("boat", "mug")
SCOPES = ("fixed", "all")
PAIRS = (("N16", "B"), ("I16", "B"), ("N16", "I16"), ("B", "A"))
SAMPLES = {"boat": [0, 83, 166, 250, 333, 417, 500, 584], "mug": [0, 104, 209, 314, 418, 523, 628, 733]}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def table(path, fields):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    result = {}
    for r in rows:
        key = tuple(int(r[k]) if k in ("index", "step") else r[k] for k in fields)
        assert key not in result and None not in r and None not in r.values(), (path, key)
        result[key] = r
    return result


def close(a, b):
    assert isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12), (a, b)


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def verify_inputs(summary, prior, ledger):
    assert summary["base"] == "424c1c11efa6b69fb9286b4a80e12cd26ed6c6eb"
    assert summary["inputs_rechecked"] and summary["prior_rows"] == 96
    assert summary["environment"]["sm"] == [7, 0] and summary["chunk"] == 512
    assert summary["ratios"] == [1, .975, .95, .925, .90, .85, .80]
    assert summary["saved_rows"] == SAMPLES
    lab = ROOT / "scripts/volta/eros"
    files = [lab / (name + ".py") for name in ("w4_nvfp4_quality", "test_w4_nvfp4_quality", "w4_quality",
                                              "w4_screen", "inputs", "convert")]
    files += [OLD / "summary.json", OLD / "results.csv", HERE.parent / "phase-4f.1a/oracle.py",
              HERE.parent / "phase-4f.1b/schema.py", ROOT / "docs/volta/ref2va/evidence/phase-3b.3-5/locked.py"]
    for path in files:
        assert sha(path) == summary["files_sha256"][path.relative_to(ROOT).as_posix()], path
    assert len(summary["files_sha256"]) == len(files)
    inputs = summary["inputs"]
    assert inputs == {k: val for k, val in prior["inputs"].items() if k not in ("torch", "numpy", "gpu")}
    assert inputs["w4"] == ledger["checkpoint"] and inputs["w8"] == ledger["source"]
    assert inputs["rows"] == 10416 == 8 * sum(inputs["inputs"][t]["rows"] for t in ("cal_t", "cal_r"))
    for name in ("ledger.json", "split.json", "projections.csv"):
        assert sha(SOURCE / name) == inputs[Path(name).stem]
    for scene in SCENES:
        m = inputs["inputs"]["short_" + scene + "_w8"]["rows"]
        assert [(m-1)*j//7 for j in range(8)] == SAMPLES[scene]


def verify_record(rec, prior, doc):
    for key in ("index", "stem", "shape", "rms_sha", "inputs"):
        assert rec[key] == doc[key]
    assert rec["index"] == prior["index"]
    n, k = rec["shape"]
    size = n*k
    assert rec["a_bytes_verified"] == size//2 + size//128
    assert rec["seconds"] > 0 and rec["peak_allocated"] > 0 and rec["amax"] > 0
    g = f32(max(f32(rec["amax"])/2688, 1e-12))
    assert rec["global_scale"] == g
    assert set(rec["oracle"]) == {"W8", *METHODS}
    for check in rec["oracle"].values():
        assert 0 <= check["max_fraction"] <= 1 and 0 <= check["max_abs"] < float("inf")
    stats = rec["methods"]
    assert set(stats) == set(METHODS)
    for m, a in stats.items():
        groups = size//(256 if m in ("A", "B") else 16)
        sizes = dict(q_weight=size//2, w_scale=groups*(1 if m == "N16" else 2))
        if m == "N16":
            sizes["global_scale"] = 4
            assert a["hashes"]["global_scale"] == hashlib.sha256(struct.pack("<f", g)).hexdigest()
        else:
            bins = rec["ratio_counts"][m]
            assert len(bins) == 7 and min(bins) >= 0 and sum(bins) == groups
            if m in ("A", "B"):
                assert bins == prior["search"][m]["histogram"]
                assert a["hashes"] == prior["outputs"][m]
        assert a["bytes"] == sizes and a["total_bytes"] == sum(sizes.values())
        for part in ("smooth_scale", "lora_down", "lora_up"):
            assert a["hashes"][part] == doc["outputs"][part]
        for part in sizes:
            assert len(bytes.fromhex(a["hashes"][part])) == 32
        p = a["scale_percentiles"]
        assert 0 <= a["zero_scales"] <= groups and (p[0] == 0) == bool(a["zero_scales"])
        assert len(p) == 5 and sorted(p) == p and 0 <= p[0] <= p[4] <= (448 if m == "N16" else 65504)
        for space in ("weight", "residual"):
            err = a[space]
            assert 0 <= err["rmse"] <= err["max_abs"] <= err["abs_l2"] < float("inf")
            close(err["ref_l2"], stats["A"][space]["ref_l2"])
            close(err["rel_l2"], err["abs_l2"]/err["ref_l2"])
            close(err["rmse"], err["abs_l2"]/sqrt(size))
    assert stats["A"]["hashes"] == doc["outputs"]
    close(stats["A"]["weight"]["rel_l2"], doc["weight"]["rel"])
    close(stats["A"]["weight"]["max_abs"], doc["weight"]["max_abs"])
    for m, field in (("A", "initial"), ("B", "selected")):
        close(stats[m]["residual"]["abs_l2"]**2, prior["search"]["B"][field])


def verify_row(r, doc, ref, step=None):
    i = doc["index"]
    n, k = doc["shape"]
    scene = r["scene"]
    assert int(r["block"]) == i//4 and r["stem"] == doc["stem"] and int(r["k"]) == k
    assert r["group"] == ("max" if i in INDICES[:4] else "middle")
    cols = range(n) if r["scope"] == "all" else {0, 1, 7, 8, 31, 32, 255, 256, *((n-1)*j//63 for j in range(64))}
    assert int(r["cols"]) == len(cols) and int(r["peak_col"]) in cols
    assert int(r["rows"]) == (8 if step is not None else 128 if scene == "both" else 64)
    part = r["peak_scene"]
    assert part in SCENES and scene in (part, "both") and int(r["peak_row"]) in SAMPLES[part]
    assert 0 <= int(r["peak_step"]) < 8
    if step is not None:
        assert r["scope"] == "all" and int(r["peak_step"]) == step
    assert int(r["nonfinite"]) == 0
    num, den, out, peak, cosine = (float(r[t]) for t in ("abs_l2", "ref_l2", "output_l2", "max_abs", "cosine"))
    assert all(map(isfinite, (num, den, out, peak, cosine)))
    assert den > 0 and out > 0 and 0 <= peak <= num <= peak*sqrt(len(cols)*int(r["rows"]))
    close(den, ref["ref_l2"])
    close(r["rel_l2"], num/den)
    assert -1 <= cosine <= 1
    close(cosine, (den*den + out*out - num*num)/(2*den*out))


def combine(r, parts):
    for norm in ("abs_l2", "ref_l2", "output_l2"):
        close(r[norm], hypot(*(float(p[norm]) for p in parts)))
    worst = max(parts, key=lambda p: float(p["max_abs"]))
    for key in ("peak_scene", "peak_step", "peak_row", "peak_col", "max_abs"):
        assert r[key] == worst[key], (key, r, worst)


def verify_scores(rows, summary, prior):
    for scope, old_median in zip(SCOPES, ("14.437688", "11.982040")):
        for t, d in PAIRS:
            gains = {}
            for i, s in product(INDICES, SCENES):
                num, den = (float(rows[i, s, scope, m]["rel_l2"]) for m in (t, d))
                assert den > 0
                gains[i, s] = 100*(1-num/den)
            means = {i: (gains[i, "boat"] + gains[i, "mug"])/2 for i in INDICES}
            mid = median(means.values())
            wins = sum(x > 0 for x in means.values())
            worst = min(gains, key=gains.get)
            scenes = {s: median(gains[i, s] for i in INDICES) for s in SCENES}
            passed = mid >= 5 and wins >= 6 and min(scenes.values()) >= 0 and gains[worst] >= -5
            score = summary["scores"][scope][t + "_vs_" + d]
            assert score["status"] == ("pass" if passed else "fail")
            assert score["wins"] == wins and (score["worst_index"], score["worst_scene"]) == worst
            close(score["worst_pct"], gains[worst])
            close(score["median_pct"], mid)
            close(score["max_median_pct"], median(means[i] for i in INDICES[:4]))
            close(score["middle_median_pct"], median(means[i] for i in INDICES[4:]))
            for i in INDICES:
                close(score["means_pct"][str(i)], means[i])
            for s in SCENES:
                close(score["scene_medians_pct"][s], scenes[s])
            if (t, d) == ("B", "A"):
                assert f"{mid:.6f}" == old_median
                close(mid, prior["scores"][scope]["B"]["median_pct"])
            print(f"{scope:5} {t}/{d} median {mid:+.6f}% wins {wins}/8 worst {gains[worst]:+.6f}% {worst}",
                  score["status"] if (t, d) == ("N16", "B") else "")


def main():
    summary = load(HERE / "summary.json")
    prior, ledger = load(OLD / "summary.json"), load(SOURCE / "ledger.json")
    verify_inputs(summary, prior, ledger)
    key = ("index", "scene", "scope", "method")
    rows = table(HERE / "results.csv", key)
    steps = table(HERE / "steps.csv", ("index", "scene", "step", "method"))
    old = table(OLD / "results.csv", key)
    assert set(rows) == set(product(INDICES, (*SCENES, "both"), SCOPES, METHODS))
    assert set(steps) == set(product(INDICES, SCENES, range(8), METHODS))
    assert set(old) == set(product(INDICES, (*SCENES, "both"), SCOPES, ("A", "B")))
    history = {s: table(SOURCE / name, ("index", "scope")) for s, name in
               zip(SCOPES, ("projections.csv", "outliers.csv"))}
    for family in range(4):
        ranked = sorted(range(family, 200, 4), key=lambda i: float(history["fixed"][i, "both"]["requant_rel"]))
        assert ranked[-1] in INDICES[:4] and ranked[24] in INDICES[4:]
    assert [rec["index"] for rec in summary["projections"]] == list(INDICES)
    locations = 0
    for rec, prev in zip(summary["projections"], prior["projections"], strict=True):
        i = rec["index"]
        doc = ledger["projections"][i]
        verify_record(rec, prev, doc)
        differences = {}
        for scope, m in product(SCOPES, METHODS):
            for scene in (*SCENES, "both"):
                k = i, scene, scope, m
                r = rows[k]
                verify_row(r, doc, rows[i, scene, scope, "A"])
                if k in old:
                    for field in ("block", "stem", "group", "rows", "cols", "k", "nonfinite"):
                        assert r[field] == old[k][field]
                    for field in ("rel_l2", "abs_l2", "ref_l2", "max_abs", "cosine"):
                        close(r[field], old[k][field])
                        diff = abs(float(r[field])-float(old[k][field]))
                        differences[field] = max(differences.get(field, 0.), diff)
                    close(old[k]["improvement_pct"], 100*(1-float(r["rel_l2"])/float(rows[i, scene, scope, "A"]["rel_l2"])))
                if m == "A" and (i, scene) in history[scope]:
                    baseline = history[scope][i, scene]
                    pos = 8*int(r["peak_step"]) + SAMPLES[r["peak_scene"]].index(int(r["peak_row"]))
                    if scene == "both" and r["peak_scene"] == "mug":
                        pos += 64
                    assert int(baseline["max_sample"]) == pos and baseline["max_column"] == r["peak_col"]
                    locations += 1
                if scene == "both":
                    combine(r, [rows[i, s, scope, m] for s in SCENES])
                elif scope == "all":
                    parts = [steps[i, scene, j, m] for j in range(8)]
                    for j, p in enumerate(parts):
                        verify_row(p, doc, steps[i, scene, j, "A"], j)
                    combine(r, parts)
        assert differences == rec["prior_max_deltas"]
    assert locations == 36
    verify_scores(rows, summary, prior)
    for name in ("results.csv", "steps.csv"):
        assert summary["csv_sha256"][name] == sha(HERE / name)
    print(f"Verified {len(rows)} results, {len(steps)} steps, {len(old)} prior rows, {locations} prior A peaks.")


if __name__ == "__main__":
    main()
