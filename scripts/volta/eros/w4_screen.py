"""Phase 0B-1. Freeze the scale grid on the same eight projections as 0A."""
import csv
import json
from pathlib import Path
import time

import numpy as np

import w4_quality as q

BASE = "8fb7f589ca0efac1e9b42aa6a67a2784d4bc0b9c"
PRIOR = Path("source/docs/volta/optimization/evidence/phase-0a")
OUT = Path("out")


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save_csv(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def decide(rows):
    scores = {s: {m: q.judge(rows, m, s) for m in ("B", "X")} for s in ("fixed", "all")}
    assert all(r["B"]["status"] == "pass" for r in scores.values())
    values = {(r["index"], r["scene"], r["method"]): r for r in rows
              if r["scope"] == "all" and r["scene"] in q.SCENES}
    changes = []
    for i in q.INDICES:
        for s in q.SCENES:
            b, x = (values[i, s, m] for m in ("B", "X"))
            changes.append(dict(index=i, scene=s,
                                rel_ratio=x["rel_l2"]/b["rel_l2"], peak_ratio=x["max_abs"]/b["max_abs"]))
    extra = scores["all"]["X"]["median_pct"] - scores["all"]["B"]["median_pct"]
    gates = dict(both_scopes=all(r["X"]["status"] == "pass" for r in scores.values()),
                 extra_point=extra >= 1., relative=max(r["rel_ratio"] for r in changes) <= 1.02,
                 peak=max(r["peak_ratio"] for r in changes) <= 1.05,
                 boat38=values[153, "boat", "X"]["max_abs"] <= values[153, "boat", "B"]["max_abs"])
    return dict(choice="X" if all(gates.values()) else "B", gates=gates, scores=scores,
                extra_points=extra, changes=changes)


def run():
    import convert as v

    assert q.torch.cuda.get_device_capability() == (7, 0)
    ledger = json.loads((v.public/"ledger.json").read_text())
    prior = json.loads((PRIOR/"summary.json").read_text())
    old = {(int(r["index"]), r["scope"], r["scene"], r["method"]): r for r in read_csv(PRIOR/"results.csv")}
    baseline = {(int(r["index"]), r["scope"]): r for r in read_csv(v.public/"projections.csv")}
    q.selection(baseline)
    inputs = q.validate_inputs(v, ledger)
    assert all(prior["inputs"][k] == val for k, val in inputs.items())
    rms, count = v.moments()
    start = time.perf_counter()
    data, details = [], []
    for i in q.INDICES:
        rows, rec = q.measure(v, i, ledger["projections"][i], baseline, rms[i], count, None, extended=True)
        orig = next(p for p in prior["projections"] if p["index"] == i)
        assert all(rec["outputs"][m] == orig["outputs"][m] for m in ("A", "B"))
        b, x = rec["search"]["B"], rec["search"]["X"]
        assert b["initial"] == x["initial"] and x["selected"] <= b["selected"] <= b["initial"]
        size = int(np.prod(v.shapes[i]))
        for r in rows:
            if r["method"] != "X":
                before = old[i, r["scope"], r["scene"], r["method"]]
                for key, value in before.items():
                    if isinstance(r[key], float):
                        np.testing.assert_allclose(r[key], float(value), rtol=1e-12, atol=1e-12)
                    else:
                        assert str(r[key]) == value, (i, key)
            r["weight_mse"] = (b["initial"] if r["method"] == "A" else rec["search"][r["method"]]["selected"])/size
        details.append(rec)
        data.extend(rows)
        print(i, rec["stem"], "A/B matched", rec["seconds"], flush=True)
    summary = decide(data)
    print(summary["choice"], summary["gates"], summary["extra_points"], flush=True)
    save_csv(OUT/"screen.csv", data)
    save_json(OUT/"screen.json", dict(**summary, base=BASE, ratios=q.EXTENDED, inputs=inputs,
                                     projections=details, seconds=time.perf_counter()-start))


if __name__ == "__main__":
    run()
