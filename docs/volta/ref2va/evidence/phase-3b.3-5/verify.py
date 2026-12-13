"""Regenerate the compact numerical verdict without a GPU. Exit 1 when any frozen gate fails."""
import hashlib
import json
from pathlib import Path

here = Path(__file__).resolve().parent

def load(name):
    return json.loads((here/name).read_text())

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def require(value, reason):
    if not value:
        raise ValueError(reason)

shapes = here.parent/"phase-3b.3-4/shapes.json"
require(digest(shapes) == load("baseline.json")["shapes_sha256"], "shape manifest changed")
layers = json.loads(shapes.read_text())["per_conv"]
require(len(layers) == 34, "production manifest")
limits = load("limits.json")["comparisons"]
require(len(limits) == 42 and limits["latent"]["limit"] == .002, "external thresholds")
result = {}
for name, file, metric, count in [("synthetic", "conv-full.log", "rel_l2_vs_fp64", "outputs_checked"),
                                  ("mug", "local.log", "fp64", "checked")]:
    lines = (here/file).read_text().splitlines()
    require("exit 0" in lines, file)
    rows = [json.loads(s[s.index("{"):]) for s in lines if "{" in s]
    rows = [r for r in rows if r["layer"] in layers]
    require(len(rows) == 34 and {r["layer"] for r in rows} == layers.keys(), file)
    ratios = {}
    for r in rows:
        key = r["layer"]
        if name == "synthetic":
            shape = layers[key]
            require(r["kctrs"] == shape["kctrs"] and r["t_begin"] == shape["single_t_begin"], key)
            require(r["mnk_per_tile"] == [shape["m_per_tile"], shape["kctrs"][0], shape["inner"]], key)
            require(r["deterministic_runs"] == 3 and r["aligned16"], key)
        require(r["accepted"] and r["status"] == 0, key)
        floor = min(r["floor"], r["upstream_floor"])
        require(0 <= r[metric] <= 1.05*floor, key)
        ratios[key] = r[metric]/floor if floor else 0
    result[name] = dict(layers=len(rows), outputs_checked=sum(r[count] for r in rows),
                        max_floor_ratio=max(ratios.values()), worst_layer=max(ratios, key=ratios.get))

failed = {}
for mode in ("rgb", "model"):
    doc = load(mode+".json")
    require(doc["limits_sha256"] == digest(here/"limits.json"), mode)
    require(doc["run"] == mode and doc["reconstruction"]["bit_exact"], mode)
    scores = doc["comparisons"]
    require(scores.keys() == limits.keys(), mode)
    failures = []
    for key, row in scores.items():
        m = row["comfy"]
        limit = limits[key]["limit"]
        require(row["shape"] == limits[key]["shape"] and row["limit"] == limit, key)
        passed = not m["nonfinite"] and m["rel_l2"] <= limit
        require(passed == row["passed"], key)
        if not passed:
            failures.append(key)
    require(failures == doc["failed"], mode)
    final = scores["latent"]
    failed[mode] = dict(taps=sum(k.startswith("tile") for k in failures),
                        joined="joined" in failures, latent="latent" in failures)
    result[mode] = dict(latent_sha256=final["sha256"], relative_l2=final["comfy"]["rel_l2"],
                        limit=final["limit"], failed=failed[mode])
require(load("rgb.json")["comparisons"] == load("model.json")["comparisons"], "input parity")
identity = load("identity.json")
require(identity["source_manifest"] == digest(here/"source.sha256"), "source manifest")
require(identity["history_identical_sha256"] == digest(here.parent/"phase-3b.3-4/history.json"), "history")
connection = load("request-comparison.json")
require(connection["device_conditioning_bit_exact"] and connection["step_zero_bit_exact"] and
        connection["media"]["fixed_mp4_rgb24_pcm_bit_exact"], "short Request")
require(load("memory.json")["passed"], "profile_mem")
for report in ("spills.json", "modern-spills.json"):
    data = load(report)
    require(data["total_entries"] > 0 and data["hot_spill_count"] == 0, report)
ok = not any(any(v.values()) for v in failed.values())
result["external_encoder_parity"] = "PASS" if ok else "FAIL"
print(json.dumps(result, indent=2, allow_nan=False))
raise SystemExit(0 if ok else 1)
