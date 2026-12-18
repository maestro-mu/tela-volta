"""Recompute Phase 0B decisions from Git records. No model or external package required."""
import csv
import hashlib
import json
from math import isclose, isfinite, sqrt, ulp
from pathlib import Path
from statistics import median

if not __debug__:
    raise RuntimeError("run without -O")

root = Path(__file__).resolve().parent
a = root.parent/"phase-0a"
prior = root.parent/"phase-4f.1c"
ids = (153, 191, 36, 134, 104, 85, 22, 103)
scenes = ("boat", "mug")
grid = [1., .975, .95, .925, .9, .85, .8, .775, .75, .7]


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads(path.read_text())


def close(x, y):
    assert isclose(float(x), float(y), rel_tol=1e-11, abs_tol=1e-13), (x, y)


def keyed(path, fields):
    rows = table(path)
    data = {tuple(r[k] for k in fields.split()): r for r in rows}
    assert len(data) == len(rows)
    return data


def screen_check():
    screen = load(root/"screen.json")
    assert screen["ratios"] == grid
    original = load(a/"summary.json")
    assert all(original["inputs"][k] == v for k, v in screen["inputs"].items())
    before = keyed(a/"results.csv", "index scene scope method")
    all_rows = keyed(root/"screen.csv", "index scene scope method")
    assert len(all_rows) == 144 and len(before) == 96
    for key, row in before.items():
        for k, val in row.items():
            if k in ("method", "scene", "group", "scope", "stem"):
                assert all_rows[key][k] == val
            else:
                close(all_rows[key][k], val)
    for i, p, old in zip(ids, screen["projections"], original["projections"], strict=True):
        assert i == p["index"] == old["index"]
        for m in ("A", "B"):
            assert p["outputs"][m] == old["outputs"][m]
        for k in ("smooth_scale", "lora_up", "lora_down"):
            assert p["outputs"]["X"][k] == old["outputs"]["A"][k]
        counter = p["search"]
        assert counter["X"]["selected"] <= counter["B"]["selected"] <= counter["B"]["initial"]
        for m in ("A", "B", "X"):
            for scene in (*scenes, "both"):
                for scope in ("fixed", "all"):
                    r = all_rows[str(i), scene, scope, m]
                    base = all_rows[str(i), scene, scope, "A"]
                    n = int(all_rows[str(i), scene, "all", "A"]["cols"])*int(base["k"])
                    assert r["nonfinite"] == "0" and r["stem"] == p["stem"]
                    assert -1 <= float(r["cosine"]) <= 1 and isfinite(float(r["max_abs"]))
                    assert r["rows"] == base["rows"] and r["cols"] == base["cols"] and r["k"] == base["k"]
                    close(r["ref_l2"], base["ref_l2"])
                    close(r["rel_l2"], float(r["abs_l2"])/float(r["ref_l2"]))
                    close(r["improvement_pct"], 100*(1-float(r["rel_l2"])/float(base["rel_l2"])))
                    hist = [int(r[f"groups_{v:.3f}"]) for v in grid]
                    assert hist == counter[m]["histogram"] and sum(hist)*256 == n
                    close(r["clip_rate"], counter[m]["clipped"]/n)
                    loss = counter["B"]["initial"] if m == "A" else counter[m]["selected"]
                    close(r["weight_mse"], loss/n)
    for scope in ("fixed", "all"):
        for m in ("B", "X"):
            gains = {(i, s): float(all_rows[str(i), s, scope, m]["improvement_pct"]) for i in ids for s in scenes}
            means = [(gains[i, "boat"]+gains[i, "mug"])/2 for i in ids]
            record = screen["scores"][scope][m]
            close(record["median_pct"], median(means))
            close(record["worst_pct"], min(gains.values()))
            assert record["wins"] == sum(x > 0 for x in means) >= 6
            assert median(means) >= 5 and min(gains.values()) >= -5
            for s in scenes:
                value = median(gains[i, s] for i in ids)
                close(record["scene_medians_pct"][s], value)
                assert value >= 0
            print(scope, m, "median", median(means))
    scores = screen["scores"]["all"]
    extra = scores["X"]["median_pct"]-scores["B"]["median_pct"]
    close(extra, screen["extra_points"])
    ratios = {}
    for i in ids:
        for s in scenes:
            b, x = [all_rows[str(i), s, "all", m] for m in ("B", "X")]
            ratios[i, s] = (float(x["rel_l2"])/float(b["rel_l2"]), float(x["max_abs"])/float(b["max_abs"]))
    gates = dict(both_scopes=True, extra_point=extra >= 1,
                 relative=max(r[0] for r in ratios.values()) <= 1.02,
                 peak=max(r[1] for r in ratios.values()) <= 1.05, boat38=ratios[153, "boat"][1] <= 1.)
    assert screen["gates"] == gates and not all(gates.values()) and screen["choice"] == "B"
    assert len(screen["changes"]) == len(ratios)
    for change in screen["changes"]:
        rel, peak = ratios[change["index"], change["scene"]]
        close(rel, change["rel_ratio"])
        close(peak, change["peak_ratio"])
    print("X extra points", extra, "peak increases over 5%", sum(p > 1.05 for _, p in ratios.values()))
    return screen


def conversion(screen):
    ledger = load(prior/"ledger.json")
    model = load(root/"model.json")
    assert model["base"] == screen["base"] and model["screen"] == sha(root/"screen.json")
    assert model["source"] == ledger["source"] and model["old_w4"] == ledger["checkpoint"]
    assert model["ledger"] == sha(prior/"ledger.json") and model["method"] == "B" and model["ratios"] == grid[:7]
    for name, value in model["scripts"].items():
        assert value == sha(root.parents[4]/"scripts/volta/eros"/name), name
    assert model["size"] == ledger["size"] == 11003369336 and model["sha256"] != model["old_w4"]
    assert model["unchanged"] == 948 and model["changed"] == 400
    assert model["loader"] in (prior/"layout.log").read_text().splitlines()
    selected = {p["index"]: p["outputs"]["B"] for p in screen["projections"]}
    rows = table(root/"conversion.csv")
    assert len(rows) == 200
    for i, r in enumerate(rows):
        old = ledger["projections"][i]
        assert i == int(r["index"]) and r["stem"] == old["stem"]
        n, k = old["shape"]
        assert n*k == int(r["elements"])
        assert float(r["seconds"]) > 0 and 0 <= float(r["mse"]) <= float(r["mse_a"])
        hist = [int(r[f"groups_{v:.3f}"]) for v in grid[:7]]
        assert min(hist) >= 0 and sum(hist)*256 == n*k
        close(r["clip_rate"], int(r["clipped"])/(n*k))
        for part in ("q_weight", "w_scale"):
            assert len(bytes.fromhex(r[part])) == 32 and r[part] != old["outputs"][part]
            if i in selected:
                assert r[part] == selected[i][part]
    assert all(len({r[k] for r in rows}) == 200 for k in ("q_weight", "w_scale"))
    total = sum(int(r["elements"]) for r in rows)
    assert total == 19267584000
    before, after = (sum(int(r["elements"])*float(r[k]) for r in rows)/total for k in ("mse_a", "mse"))
    print("weighted MSE", before, after, "reduction %", 100*(1-after/before))
    print("clipped %", 100*sum(int(r["clipped"]) for r in rows)/total,
          "groups at 0.8 %", 100*sum(int(r["groups_0.800"]) for r in rows)/(total//256))
    print("200 projections verified against ledger, conversion seconds", sum(float(r["seconds"]) for r in rows))


def trajectory():
    pre, run, wall = (load(root/name) for name in ("preflight.json", "run.json", "wall.json"))
    previous = load(prior/"short_boat-stats.json")
    split = load(prior/"split.json")
    assert pre["seed"] == split["seeds"]["boat"] == 702026 and pre["knots"] == split["knots"]
    assert pre["prompt"] == split["inputs"]["volta_t2va.txt"]
    assert all(split["expected_4e"][k] == h for k, h in pre["assets"].items())
    for name in ("w8", "w4"):
        assert pre["old"][name]["post"] == previous[name]["post"]
        assert pre["old"][name]["ops.csv"] == sha(prior/f"short_boat_{name}-ops.csv")
    assert run["request_matches"] and len(run["status"]) == 8
    assert run["status_count"] == 2011 and run["status"] == previous["w4"]["steps"] == previous["w8"]["steps"]
    assert all(s == [i, 0, 0, 0, 82] for i, s in enumerate(run["status"]))
    assert run["metrics"]["forwards"] == 8 and run["metrics"]["audio_scale"] == 4
    assert wall["exit"] == 0 and wall["process_mib"] > 0 and wall["leak_mib"] == 0
    frames = load(root/"media.json")
    for v in frames.values():
        assert v["frames"] == 22 and v["size"] == [320, 192] and v["fps"] == 24
    for tag, k in (("old", "w4"), ("w8", "w8")):
        assert frames[tag]["sha256"] == pre["old"][k]["short.mp4"]
    old = keyed(prior/"short_boat-latent.csv", "step modality")
    latent = keyed(root/"latent.csv", "step modality pair")
    assert len(latent) == 48
    for (step, modality, pair), row in latent.items():
        x, y, d, dot = [float(row[k]) for k in ("sum_sq", "ref_sq", "diff_sq", "dot")]
        # Cancellation in the identity is governed by the input energy, not the tiny residual.
        assert abs(d-(x+y-2*dot)) <= 16*ulp(x+y)
        close(row["rel"], sqrt(d/y))
        close(row["cos"], dot/sqrt(x*y))
        close(row["rms_ratio"], sqrt(x/y))
        close(row["decoded_scale_max"], float(row["maximum"])/(4 if modality == "audio" else 1))
        if pair == "old_w8":
            for k in ("rel", "cos", "maximum", "rms_ratio"):
                close(row[k], old[step, modality][k])
        if pair == "new_old":
            close(y, latent[step, modality, "old_w8"]["sum_sq"])
            close(x, latent[step, modality, "new_w8"]["sum_sq"])
        if pair == "new_w8":
            close(y, latent[step, modality, "old_w8"]["ref_sq"])
    for modality in ("video", "audio"):
        before, after = (latent["7", modality, p] for p in ("old_w8", "new_w8"))
        delta = 100*(float(after["rel"])/float(before["rel"])-1)
        assert (delta < 0) == (modality == "video")
        print(modality, "relative L2", before["rel"], after["rel"], "change %", delta,
              "cos", before["cos"], after["cos"])
    h = keyed(root/"hidden.csv", "step block pair")
    prev = keyed(prior/"short_boat-hidden.csv", "step block")
    assert len(h) == 1200 and len(prev) == 400
    for (step, block), row in prev.items():
        for k in ("rel", "cos", "maximum", "rms_ratio"):
            close(h[step, block, "old_w8"][k], row[k])
        for p in ("old_w8", "new_w8", "new_old"):
            r = h[step, block, p]
            ratio = float(r["rms_ratio"])
            close(float(r["rel"])**2, 1+ratio**2-2*ratio*float(r["cos"]))
    segments = keyed(root/"segments.csv", "step block pair segment")
    assert len(segments) == 336
    for step, block, pair in {k[:3] for k in segments}:
        cuts = [segments[step, block, pair, s] for s in ("text", "audio", "video")]
        for r in cuts:
            close(r["rel"], sqrt(float(r["diff_sq"])/float(r["ref_sq"])))
        energy = sum(float(r["ref_sq"]) for r in cuts)
        close(h[step, block, pair]["rel"], sqrt(sum(float(r["diff_sq"]) for r in cuts)/energy))
    for step in ("4", "5"):
        d = [float(segments[step, "39", "new_w8", s]["diff_sq"]) for s in ("text", "audio", "video")]
        print("block 39 step", step, "text contribution %", 100*d[0]/sum(d))
    peaks = keyed(root/"block38.csv", "step model")
    assert len(peaks) == 24
    for step in map(str, range(8)):
        new = peaks[step, "new"]
        assert float(new["full_cuda_peak"]) >= float(new["sample_cuda_peak"]) > 0 and float(new["post_gate_peak"]) > 0
        assert 0 <= float(new["sample_cuda_oracle_rel"]) < split["projection_rel_limit"]
        for s in ("old", "w8"):
            assert not peaks[step, s]["full_cuda_peak"]
    added = removed = 0
    warnings = keyed(root/"warnings.csv", "step block operation chunk")
    prior_ops = [table(prior/f"short_boat_{name}-ops.csv") for name in ("w8", "w4")]
    for name, ops in zip(("w8", "old"), prior_ops):
        seen = {}
        assert len(ops) == run["status_count"]
        for op in ops:
            key = tuple(op[k] for k in ("step", "block", "operation"))
            chunk = seen.get(key, 0)
            record = warnings.get((*key, str(chunk)))
            assert int(op["warning"]) == (int(record[name]) if record else 0)
            seen[key] = chunk+1
    for r in warnings.values():
        a, b, w = (int(r[k]) for k in ("old", "new", "w8"))
        assert int(r["added_old"]) == b & ~a and int(r["removed_old"]) == a & ~b
        assert int(r["added_w8"]) == b & ~w
        added += bool(b & ~a)
        removed += bool(a & ~b)
    assert (added, removed) == (6, 7)
    print("warning locations vs old, added / removed", added, removed)


if __name__ == "__main__":
    conversion(screen_check())
    trajectory()
