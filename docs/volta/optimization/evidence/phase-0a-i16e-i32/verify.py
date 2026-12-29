"""Validate public Phase 0A I16E/I32 evidence using only the Python standard library."""
from collections import Counter
import hashlib
from itertools import product
from math import hypot, isfinite, sqrt
from pathlib import Path
import runpy
from statistics import median
import struct

if not __debug__:
    raise RuntimeError("Run without -O")

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "phase-0a-nvfp4"
ROOT = HERE.parents[4]
old = runpy.run_path(str(PRIOR / "verify.py"))
load, sha, table, close = (old[name] for name in ("load", "sha", "table", "close"))
IDS, SCENES, SCOPES = old["INDICES"], old["SCENES"], old["SCOPES"]
WIDTH = {"A": 256, "B": 256, "I16": 16, "N16": 16, "I16E": 16, "I32": 32}
PAIRS = ("I16E_vs_N16", "I32_vs_N16", "I16E_vs_I32", "I16E_vs_I16", "I32_vs_I16",
         "I16E_vs_B", "I32_vs_B", "N16_vs_B", "I16_vs_B", "N16_vs_I16")
FLOATS = ("rel_l2", "abs_l2", "ref_l2", "cosine", "max_abs", "output_l2")


def verify_source(summary, previous):
    assert summary["base"] == "83738a109caa0fc004c8676a01ba9e8b0e0dac12"
    assert summary["environment"]["sm"] == [7, 0] and summary["measurement_seconds"] > 0
    spec = summary["spec"]
    assert spec["width"] == WIDTH and spec["saved_rows"] == old["SAMPLES"]
    assert (spec["walsh"], spec["rank"], spec["chunk"]) == (256, 32, 512)
    assert spec["ratios"] == previous["ratios"] and spec["diagnostic"] == [153, 2320]
    assert spec["percentiles"] == [0, 25, 50, 75, 100]
    before = summary["before"]
    assert before == summary["after"] and before["inputs"] == previous["inputs"]
    lab = ROOT / "scripts/volta/eros"
    paths = [ROOT / p for p in previous["files_sha256"]]
    paths += [PRIOR / name for name in ("results.csv", "steps.csv", "summary.json", "verify.py")]
    paths += [lab / (name + ".py") for name in ("w4_i16e_i32_quality", "test_w4_i16e_i32_quality", "test_w4_quality")]
    assert before["files_sha256"] == {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}
    assert [r["index"] for r in summary["projections"]] == list(IDS)
    assert set(before["coefficients"]) == set(map(str, IDS))


def check_previous(rows, prior, records, name):
    assert set(prior) == {k for k in rows if k[-1] in old["METHODS"]}
    errors = {i: dict.fromkeys(FLOATS, 0.) for i in IDS}
    for key, ref in prior.items():
        r = rows[key]
        assert list(r) == list(ref)
        for k, val in ref.items():
            if k in FLOATS:
                close(r[k], val)
                delta = errors[key[0]]
                delta[k] = max(delta[k], abs(float(r[k])-float(val)))
            else:
                assert r[k] == val, (key, k)
    for rec in records:
        stats = rec["regression"][name]
        assert stats["rows"] == len(prior)//8 and stats["max_deltas"] == errors[rec["index"]]


def check_weights(rec, prior, coeff):
    for k in ("index", "shape", "stem", "rms_sha", "inputs", "amax", "a_bytes_verified"):
        assert rec[k] == prior[k]
    assert rec["prior_ratio_counts"] == prior["ratio_counts"]
    assert rec["seconds"] > 0 and rec["peak_allocated"] > 0
    assert set(rec["oracle"]) == ({"fixed", "column2320"} if rec["index"] == 153 else {"fixed"})
    for checks in rec["oracle"].values():
        assert set(checks) == {"W8", *WIDTH}
        for check in checks.values():
            assert 0 <= check["max_abs"] < float("inf") and 0 <= check["max_fraction"] <= 1
    n, k = rec["shape"]
    size = n*k
    assert coeff["rms"] == rec["rms_sha"] and set(rec["methods"]) == set(WIDTH)
    for m, width in WIDTH.items():
        stats = rec["methods"][m]
        groups = size//width
        has_g = m in ("I16E", "N16")
        sizes = dict(q_weight=size//2, w_scale=groups*(1 if has_g else 2))
        types = dict(q_weight="uint8", w_scale="uint8" if has_g else "float16")
        if has_g:
            sizes["global_scale"], types["global_scale"] = 4, "float32"
            if m == "I16E":
                b = rec["search"][m]["bmax"]
                assert rec["amax"]/8 <= b <= rec["amax"]/7
                g = old["f32"](max(b/448, 1e-12)) if b else 1.
            else:
                g = prior["global_scale"]
            assert stats["global_scale"] == g
            assert stats["hashes"]["global_scale"] == hashlib.sha256(struct.pack("<f", g)).hexdigest()
        assert stats["dtypes"] == types and stats["bytes"] == sizes and stats["total_bytes"] == sum(sizes.values())
        for part in ("smooth_scale", "lora_up", "lora_down"):
            assert stats["hashes"][part] == coeff[part] == prior["methods"]["A"]["hashes"][part]
        for part in sizes:
            assert len(bytes.fromhex(stats["hashes"][part])) == 32
        if m in old["METHODS"]:
            for field in ("hashes", "zero_scales", "scale_percentiles", "bytes"):
                assert stats[field] == prior["methods"][m][field]
        else:
            search = rec["search"][m]
            assert 0 <= search["clipped"] <= size
            close(search["clipped"]/size, search["clip_rate"])
            for field in (("ratio_counts", "distinct_counts") if m == "I16E" else ("ratio_counts",)):
                bins = search[field]
                assert len(bins) == 7 and min(bins) >= 0 and sum(bins) == groups
            if m == "I16E":
                assert 0 <= search["nonzero_groups_zero_scale"] <= stats["zero_scales"]
                assert search["ratio_counts"][0] >= search["distinct_counts"][0]
        p = stats["scale_percentiles"]
        assert len(p) == 5 and sorted(p) == p and 0 <= p[0] <= p[-1] <= (448 if has_g else 65504)
        assert 0 <= stats["zero_scales"] <= groups and (p[0] == 0) == bool(stats["zero_scales"])
        for space in ("residual", "weight"):
            e = stats[space]
            assert 0 <= e["rmse"] <= e["max_abs"] <= e["abs_l2"] < float("inf")
            close(e["ref_l2"], prior["methods"]["A"][space]["ref_l2"])
            close(e["rmse"], e["abs_l2"]/sqrt(size))
            close(e["rel_l2"], e["abs_l2"]/e["ref_l2"])
            if m in old["METHODS"]:
                for field, val in prior["methods"][m][space].items():
                    close(e[field], val)


def check_totals(summary):
    records, totals = summary["projections"], summary["aggregate"]
    size = sum(p["shape"][0]*p["shape"][1] for p in records)
    assert size == summary["spec"]["weights"] == 770703360
    assert totals["I16E"]["total_bytes"] == totals["N16"]["total_bytes"] == 433520672
    assert totals["I32"]["total_bytes"] == 433520640
    for m, width in WIDTH.items():
        a = totals[m]
        parts = [r["methods"][m] for r in records]
        assert a["bytes"] == {k: sum(p["bytes"][k] for p in parts) for k in parts[0]["bytes"]}
        assert a["total_bytes"] == sum(a["bytes"].values())
        assert a["zero_scales"] == sum(p["zero_scales"] for p in parts)
        if m in ("I16E", "I32"):
            detail = [r["search"][m] for r in records]
            assert a["groups"] == size//width and a["clipped"] == sum(d["clipped"] for d in detail)
            close(a["clip_rate"], a["clipped"]/size)
            for field in ("ratio_counts", "distinct_counts"):
                if field in detail[0]:
                    assert a[field] == [sum(d[field][j] for d in detail) for j in range(7)]
            if m == "I16E":
                assert a["nonzero_groups_zero_scale"] == sum(d["nonzero_groups_zero_scale"] for d in detail)
        for space in ("residual", "weight"):
            num, den = (hypot(*(p[space][k] for p in parts)) for k in ("abs_l2", "ref_l2"))
            for k, val in (("abs_l2", num), ("ref_l2", den), ("rel_l2", num/den),
                           ("rmse", num/sqrt(size)), ("max_abs", max(p[space]["max_abs"] for p in parts))):
                close(a[space][k], val)


def check_column(col, steps):
    assert set(col) == set(product((153,), SCENES, range(8), WIDTH))
    hits = Counter()
    for key, r in col.items():
        i, s, j, m = key
        all_row = steps[key]
        assert int(r["col"]) == 2320 and int(r["rows"]) == 8
        assert int(r["peak_row"]) in old["SAMPLES"][s]
        for field in ("peak_col", "peak_row", "max_abs"):
            assert r["all_"+field] == all_row[field]
        num, ref, peak = (float(r[k]) for k in ("abs_l2", "ref_l2", "max_abs"))
        assert all(map(isfinite, (num, ref, peak))) and 0 <= peak <= num <= sqrt(8)*peak
        close(num/sqrt(8), r["rmse"])
        close(ref, col[i, s, j, "A"]["ref_l2"])
        assert 0 < ref <= float(all_row["ref_l2"]) and num <= float(all_row["abs_l2"])
        assert peak <= float(all_row["max_abs"])
        if int(r["all_peak_col"]) == 2320:
            hits[m, s] += 1
            assert r["max_abs"] == r["all_max_abs"] and r["peak_row"] == r["all_peak_row"]
    for m, counts in (("B", (3, 1)), ("I16", (5, 3)), ("N16", (0, 0))):
        assert tuple(hits[m, s] for s in SCENES) == counts


def improvement(t, d):
    assert isfinite(t) and isfinite(d) and d > 0
    return 100*(1-t/d)


def check_scores(rows, steps, summary):
    medians = {"N16_vs_B": "21.648115", "I16_vs_B": "27.838362", "N16_vs_I16": "-8.630728"}
    for metric in ("rel_l2", "max_abs"):
        scores = summary["scores"][metric]
        for name in PAIRS:
            t, d = name.split("_vs_")
            for scope in SCOPES:
                a = scores[scope][name]
                gains = {(i, s): improvement(*(float(rows[i, s, scope, m][metric]) for m in (t, d)))
                         for i, s in product(IDS, SCENES)}
                means = {i: (gains[i, "boat"] + gains[i, "mug"])/2 for i in IDS}
                scenes = {s: median(gains[i, s] for i in IDS) for s in SCENES}
                worst = min(gains, key=gains.get)
                med = median(means.values())
                wins = sum(x > 0 for x in means.values())
                for i in IDS:
                    close(means[i], a["means_pct"][str(i)])
                for s in SCENES:
                    close(scenes[s], a["scene_medians_pct"][s])
                close(med, a["median_pct"])
                close(median(means[i] for i in IDS[:4]), a["max_median_pct"])
                close(median(means[i] for i in IDS[4:]), a["middle_median_pct"])
                close(gains[worst], a["worst_pct"])
                assert wins == a["wins"] and worst == (a["worst_index"], a["worst_scene"])
                if metric == "rel_l2":
                    if scope == "all" and name in medians:
                        assert f"{med:.6f}" == medians[name]
                    if name in ("I16E_vs_B", "I32_vs_B"):
                        passed = med >= 5 and wins >= 6 and min(scenes.values()) >= 0 and gains[worst] >= -5
                        assert a["status"] == ("pass" if passed else "fail")
                    print(f"{scope:5} {t}/{d} {med:+.6f}% {wins}/8", a.get("status", ""))
            a = scores["steps"][name]
            gains = {(i, s, j): improvement(*(float(steps[i, s, j, m][metric]) for m in (t, d)))
                     for i, s, j in product(IDS, SCENES, range(8))}
            assert a["wins"] == sum(x > 0 for x in gains.values())
            assert a["ties"] == sum(x == 0 for x in gains.values())
            assert a["losses"] == sum(x < 0 for x in gains.values()) and a["missing"] == 0
            assert tuple(a["worst"]) == min(gains, key=gains.get)
            close(a["worst_pct"], min(gains.values()))


def main():
    old["main"]()
    summary = load(HERE / "summary.json")
    prior = load(PRIOR / "summary.json")
    verify_source(summary, prior)
    rk = ("index", "scene", "scope", "method")
    sk = ("index", "scene", "step", "method")
    rows, steps = table(HERE / "results.csv", rk), table(HERE / "steps.csv", sk)
    col = table(HERE / "column2320.csv", sk)
    assert set(rows) == set(product(IDS, (*SCENES, "both"), SCOPES, WIDTH))
    assert set(steps) == set(product(IDS, SCENES, range(8), WIDTH))
    records = summary["projections"]
    check_previous(rows, table(PRIOR / "results.csv", rk), records, "results")
    check_previous(steps, table(PRIOR / "steps.csv", sk), records, "steps")
    for rec, prev in zip(records, prior["projections"], strict=True):
        i = rec["index"]
        check_weights(rec, prev, summary["before"]["coefficients"][str(i)])
        for m, scope in product(WIDTH, SCOPES):
            for s in (*SCENES, "both"):
                r = rows[i, s, scope, m]
                old["verify_row"](r, rec, rows[i, s, scope, "A"])
                if s == "both":
                    old["combine"](r, [rows[i, scene, scope, m] for scene in SCENES])
                elif scope == "all":
                    parts = [steps[i, s, j, m] for j in range(8)]
                    for j, part in enumerate(parts):
                        old["verify_row"](part, rec, steps[i, s, j, "A"], j)
                    old["combine"](r, parts)
    check_totals(summary)
    check_column(col, steps)
    check_scores(rows, steps, summary)
    for name in ("results.csv", "steps.csv", "column2320.csv"):
        assert sha(HERE / name) == summary["csv_sha256"][name], name
    print(f"Verified {len(rows)} results, {len(steps)} steps, {len(col)} column diagnostics, 192+512 prior rows.")


if __name__ == "__main__":
    main()
