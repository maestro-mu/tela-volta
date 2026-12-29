"""Offline audit of the checked-in summaries. Requires Python 3.10+ without -O."""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import struct

if not __debug__:
    raise RuntimeError("checks require assertions")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
OLD = HERE.parent / "phase-0b"
AUX = HERE.parent / "phase-4f.1c"
PILOT = HERE.parent / "phase-0a-i16e-i32"
BASE = "d762aa845ea3a4d51de441ca3e8a4ccaff961793"
ORDER = [153, 191, 36, 134, 104, 85, 22, 103]
METHODS = ["A", "B", "I16E"]


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def table(path):
    with (HERE / path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def close(a, b):
    a, b = float(a), float(b)
    assert math.isfinite(a) and math.isclose(a, b, rel_tol=3e-11, abs_tol=1e-13), (a, b)


def identity():
    manifest = (HERE/"SHA256SUMS").read_text().splitlines()
    assert {line.split("  ")[1] for line in manifest} == {
        p.name for p in HERE.iterdir() if p.suffix in (".csv", ".json", ".py", ".sh")}
    for line in manifest:
        sha, filename = line.split("  ")
        assert digest(HERE/filename) == sha, filename
    tests = load("tests.json")
    final = load("analysis.json")
    sources = tests["sources"].copy()
    for change in (final, final["pilot_recheck"]):
        assert change["before"] == sources[change["path"]]
        sources[change["path"]] = change["after"]
    assert final["pilot_recheck"]["after_results"] == digest(HERE/"pilots.json")
    for path, sha in sources.items():
        assert digest(ROOT/path) == sha, path
    assert tests["pre_render_pass"] and tests["wrong_path_rejected"] == 2
    assert {k: len(s) for k, s in tests["ctest"].items()} == dict(cpu=16, gpu=13)
    assert tests["spills"]["hot_spill_count"] == 0 and tests["spills"]["arches"] == ["sm_70"]
    assert len(tests["sass"]) == 20 and len(tests["sanitizer"]) == 6
    assert all("SUMMARY: 0" in v for v in tests["sanitizer"].values())
    assert tests["ring"].startswith("verified=144 ") and tests["memory"]["passed"]
    assert len(tests["memory"]["runs"]) == 2
    assert tests["dependencies"] == {"1cat": "d02a050666497ba88c9c048f656f46ae544fc170",
                                      "cutlass": "da5e086dab31d63815acafdac9a9c5893b1c69e2"}
    before = load("before.json")
    assert before == load("after.json") and before["base"] == BASE
    assert before["reference"] == digest(PILOT/"summary.json")
    assert before["inputs"] == load(PILOT/"summary.json")["before"]["inputs"]
    assert before["B"] == load(OLD/"model.json")["sha256"]
    assert before["preflight"] == digest(HERE/"preflight_before.json") == digest(HERE/"preflight_after.json")
    assert load("preflight_before.json") == load(OLD/"preflight.json")
    for f in ("ledger", "split"):
        assert before["inputs"][f] == digest(AUX/(f+".json"))
    return tests


def conversion(tests):
    doc = load("model.json")
    cfg = doc["config"]
    assert cfg["base"] == BASE and cfg["inputs"] == digest(HERE/"before.json")
    assert cfg["recipe"] == dict(format="tela_w4_i16e_v1", group_size="16", walsh_size="256", rank="32",
                                 symmetric_7="False", self_contained="true", hadamard="walsh")
    assert cfg["ratios"] == [1, .975, .95, .925, .90, .85, .80] and cfg["chunk"] == 512
    for name, sha in cfg["scripts"].items():
        assert sha == digest(ROOT/"scripts/volta/eros"/name)
    assert doc["inspector"] == tests["binaries"]["read/inspect"]
    ledger = load(AUX/"ledger.json")
    pilot = {p["index"]: p for p in load(PILOT/"summary.json")["projections"]}
    assert doc["resumes"] == [0, 2, 8, 200] and len(ledger["unchanged"]) == 348
    assert [p["index"] for p in doc["records"]] == ORDER + [i for i in range(200) if i not in ORDER]
    size = shared = 0
    for p in doc["records"]:
        i = p["index"]
        old = ledger["projections"][i]
        assert all(p[k] == old[k] for k in ("shape", "inputs", "index", "stem"))
        n, k = p["shape"]
        assert k % 256 == 0
        size += n*k
        shared += 2*(k+32*(n+k))
        assert sum(p["ratio_counts"]) == sum(p["distinct_counts"]) == n*k//16
        assert 0 <= p["clipped"] <= n*k and p["zero_scales"] == p["nonzero_groups_zero_scale"] == 0
        assert 0 < p["residual_diff_sq"] < p["residual_ref_sq"] and p["seconds"] >= p["encode_s"] > 0
        assert p["g"] == struct.unpack("<f", struct.pack("<f", max(1e-12, p["bmax"]/448)))[0]
        assert len(p["hashes"]) == 6 and all(len(h) == 64 for h in p["hashes"].values())
        for s in ("smooth_scale", "lora_down", "lora_up"):
            assert p["hashes"][s] == old["outputs"][s]
        if i in pilot:
            assert p["hashes"] == pilot[i]["methods"]["I16E"]["hashes"]
            for s in ("clipped", "ratio_counts", "distinct_counts"):
                assert p[s] == pilot[i]["search"]["I16E"][s]
    assert size == 19267584000 and size//2+size//16+800 == 10838016800
    assert shared+10838016800 == 11139431200
    assert cfg["size"] == 12057087128 and cfg["header_bytes"] == 161800
    assert doc["sha256"] == "33d395a7fb77644f165d946357d90e41fbf317e99459e80aa4f85976bebdb1e0"
    print("200 projections, 948 shared tensors, seconds", sum(p["seconds"] for p in doc["records"]))


def linear():
    doc = load("pilots.json")
    assert doc["verified"] == ORDER
    assert doc["exhaustive"] == dict(pairs=2032, max_abs=0, invalid_status=4, canonical_status=0)
    assert len(doc["legacy"]) == 24 and all(not r["strict_status"] and r["output"] for r in doc["legacy"])
    old = {}
    for name in ("results", "steps", "column2320"):
        for r in table(PILOT/(name+".csv")):
            if r["method"] == "I16E":
                old[int(r["index"]), name, r["scene"], r.get("scope"), r.get("step")] = r
    assert len(old) == 192
    for p in doc["comparisons"]:
        assert p["fatal"] == 0 and p["implementation"]["rel_l2"] < .001
        for name in ("implementation", "requant"):
            m = p[name]
            assert abs(m["cosine"]) <= 1+1e-12 and m["nonfinite"] == 0
            close(m["abs_l2"]/m["ref_l2"], m["rel_l2"])
        for s in p["saved"]:
            step = None if s["step"] is None else str(s["step"])
            r = old.pop((p["index"], s["table"], s["scene"], s["scope"], step))
            for k in s.keys() & r.keys():
                if k in ("scope", "scene", "peak_scene"):
                    assert s[k] == r[k]
                else:
                    close(s[k], r[k])
    assert not old
    bench = table("bench.csv")
    assert len(bench) == 60
    assert {(int(r["index"]), int(r["m"]), r["method"]) for r in bench} == {
        (i, m, method) for i in ORDER[:4] for m in (585, 4096, 2278, 17, 1) for method in ("W8", "B", "I16E")}
    for r in bench:
        assert (r["warmup"], r["repeats"], r["graph_exact"], r["fatal"]) == ("5", "15", "True", "0")
        assert 0 < float(r["gemm_ms"]) < float(r["total_ms"]) and int(r["scratch"]) > 0
    print("2032 pairs, 192 prior comparisons, 60 timings. Max implementation L2",
          max(p["implementation"]["rel_l2"] for p in doc["comparisons"]))


def check_norm(row, prefix=""):
    a, b, d, dot, rel, cos, ratio, maximum = (
        float(row[prefix+k]) for k in ("sum_sq", "ref_sq", "diff_sq", "dot", "rel", "cos", "rms_ratio", "maximum"))
    assert a > 0 and b > 0 and d >= 0 and abs(cos) <= 1+1e-12 and 0 <= maximum <= math.sqrt(d)*(1+1e-12)
    close(math.sqrt(d/b), rel)
    close(math.sqrt(a/b), ratio)
    close(dot/math.sqrt(a*b), cos)
    assert abs(a+b-2*dot-d) <= 2e-12*(a+b+d)


def trajectory(tests):
    render = load("render.json")
    assert render["observer"]["binary"] == tests["binaries"]["observer/tela"]
    assert render["observer"]["normal"] == tests["binaries"]["build/tela"]
    assert render["stream_bytes"] == 5031936000
    cmd = render["command"]
    assert cmd[1] == "render" and "--ref" not in cmd
    for flag, value in (("seed", "702026"), ("frames", "22"), ("size", "320x192"), ("audio", "generate"),
                        ("sampler", "lcm"), ("shift", "12/3"), ("cfg", "1"), ("spark", "off"), ("reuse", "off"),
                        ("cuda-graph", "off"), ("encode-cache", "off"), ("lora", "none"),
                        ("knots", load(AUX/"split.json")["knots"])):
        assert cmd[cmd.index("--"+flag)+1] == value
    assert [cmd[i+1] for i, s in enumerate(cmd) if s == "--quant"] == ["dit=w4a16", "text=int8", "vae-video-dec=fp16"]
    assert all(render["wall"][k] == 0 for k in ("exit", "swap_kib", "leak_mib"))
    runs = load("run.json")
    original = load(AUX/"short_boat-stats.json")["w8"]["inputs"]
    assert len(original) == 21
    for name, run in runs.items():
        assert run["inputs"] == original and run["metrics"]["forwards"] == 8
        assert run["metrics"]["rows"] == 585
        if name in ("I16E", "B"):
            assert run["metrics"]["audio_scale"] == 4
        else:
            assert run == load(AUX/"short_boat-stats.json")["w8" if name == "W8" else "w4"]
        assert run["metrics"]["spark_hits"] == run["metrics"]["spark_misses"] == 0
    assert runs["I16E"]["post"] == render["files"]["post.f32"]
    rows = table("warnings.csv")
    assert len(rows) == len({(r["step"], r["block"], r["operation"], r["chunk"]) for r in rows}) == 2011
    for name, run in runs.items():
        mask = 0
        for step in range(-1, 8):
            phase = [r for r in rows if int(r["step"]) == step]
            assert len(phase) == (11 if step < 0 else 250)
            for r in phase:
                mask |= int(r[name])
                if name != "I16E":
                    assert int(r["added_"+name]) == int(r["I16E"]) & ~int(r[name])
                    assert int(r["removed_"+name]) == int(r[name]) & ~int(r["I16E"])
            if step < 0:
                assert run["metrics"]["refiner"] == mask
            else:
                assert run["steps"][step] == [step, 0, 0, 0, mask]
        print(name, "warning OR", mask, Counter(r["operation"] for r in rows if int(r[name])))
    assert load("block.json")["rel"] < .005


def quality():
    baseline = {(r["pair"], r["step"], r["modality"]): r for r in table(OLD/"latent.csv")}
    latents = table("latent.csv")
    scores = {}
    assert len(latents) == 48
    for r in latents:
        check_norm(r)
        m, step, kind = r["method"], int(r["step"]), r["modality"]
        close(r["decoded_scale_max"], float(r["maximum"])/(4 if kind == "audio" else 1))
        if m in ("A", "B"):
            old = baseline[("old_w8" if m == "A" else "new_w8", str(step), kind)]
            for key in ("rel", "maximum", "decoded_scale_max", "cos", "diff_sq", "ref_sq", "dot"):
                close(r[key], old[key])
        scores[kind, step, m] = float(r["rel"])
    for kind, target in (("video", "B"), ("audio", "A")):
        for m in ("A", "B"):
            gains = [100*(1-scores[kind, s, "I16E"]/scores[kind, s, m]) for s in range(8)]
            losses = [j for j, a in enumerate(gains) if a < 0]
            assert losses == ([] if kind == "video" else ([0] if m == "A" else [2]))
            print(kind, m, "improvement at step 7 (%)", gains[7], "losses", losses)
        assert scores[kind, 7, "I16E"] <= scores[kind, 7, target]
    media = load("media.json")["methods"]
    assert media["I16E"]["sha256"] == load("render.json")["files"]["short.mp4"]
    assert media["I16E"]["sha256"] == "86b48754dda4a3a680d8490f26d5e885a4fcdd2a41d81030e4e7c31f1f29f162"
    for m, entry in media.items():
        assert entry["size"] == [320, 192] and entry["frames"] == 22 and entry["fps"] == 24
        assert (entry["rate"], entry["channels"], entry["clips"]) == (32000, 2, 0)
        for j, channel in enumerate(entry["levels"]):
            close(channel["rms"], entry["rms"][j])
            assert not channel["silent_100ms"] and not channel["clips"]
        if m != "I16E":
            past = load(OLD/"media.json")[dict(W8="w8", A="old", B="new")[m]]
            for field in ("sha256", "rgb", "pcm"):
                assert past[field] == entry[field]
    print("Both proposed numerical targets met on this boat only.")


def propagation():
    hidden = table("hidden.csv")
    parts = table("segments.csv")
    assert (len(hidden), len(parts)) == (1200, 3600)
    entries = {(int(r["step"]), int(r["block"]), r["method"], r["segment"]): r for r in parts}
    assert len(entries) == 3600
    assert {(int(r["step"]), int(r["block"]), r["method"]) for r in hidden} == {
        (s, b, m) for s in range(8) for b in range(50) for m in METHODS}
    for r in hidden:
        check_norm(r)
        group = []
        step, block = int(r["step"]), int(r["block"])
        for seg, lo, hi in (("text", 0, 91), ("audio", 91, 165), ("video", 165, 585)):
            part = entries[step, block, r["method"], seg]
            check_norm(part)
            assert lo <= int(part["peak"])//5376 < hi
            close(part["fraction"], float(part["diff_sq"])/float(r["diff_sq"]))
            if r["method"] == "I16E" and step >= 4 and seg == "audio":
                assert float(part["rel"]) < float(entries[step, block, "B", seg]["rel"])
            group.append(part)
        for k in ("sum_sq", "ref_sq", "diff_sq", "dot"):
            close(sum(float(p[k]) for p in group), r[k])
        assert max(group, key=lambda p: float(p["maximum"]))["peak"] == r["peak"]
    column = table("column2320.csv")
    prior = {(r["step"], r["method"]): r for r in table(PILOT/"column2320.csv") if r["scene"] == "boat"}
    assert len(column) == 136
    assert len({(r["step"], r["method"], r["comparison"], r["location"]) for r in column}) == 136
    for row in column:
        check_norm(row, "col_")
        check_norm(row, "all_")
        close(row["fraction"], float(row["col_diff_sq"])/float(row["all_diff_sq"]))
        assert int(row["col_peak_row"]) == int(row["col_peak"])*584//7
        assert int(row["all_peak_row"]) == int(row["all_peak"])//5376*584//7
        assert int(row["all_peak_col"]) == int(row["all_peak"]) % 5376
        if row["comparison"] == "CUDA_vs_FP64_own_input":
            assert float(row["all_rel"]) < .001
        if row["comparison"] == "requant_W8_input":
            old = prior[row["step"], row["method"]]
            close(row["col_maximum"], old["max_abs"])
            close(float(row["col_diff_sq"])**.5, old["abs_l2"])
            assert row["col_peak_row"] == old["peak_row"]
    print("1200 hidden, 3600 segments, 136 column pairs verified")


if __name__ == "__main__":
    tests = identity()
    conversion(tests)
    linear()
    trajectory(tests)
    propagation()
    quality()
