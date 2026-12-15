"""Offline verification and summary. Run with Python >= 3.10, without -O."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median, stdev

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "phase-4a"
RUNS = ("A", "B", "C", "Aalt", "Calt")
EXPECTED = {"A": (400, 0, 0), "B": (100, 300, 0), "C": (100, 150, 150)}
PAIRS = ("A-B", "A-C", "B-C", "Aalt-Calt")


def read(name, root=HERE):
    return json.loads((root / name).read_text(encoding="utf-8"))


def table(name, root=HERE):
    with (root / name).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def verify():
    identity, details = read("identity.json"), read("details.json")
    ref = read("identity.json", OLD)
    assert identity["base"] == "51faaf867929df69c71fdf8926e19e862d89d347"
    assert sum(identity["native_and_monitor"].values()) == 1070
    assert identity["gpu"] == ref["gpu"].splitlines()[-1] and identity["gcc"] == ref["gcc"]
    assert identity["clean_dependencies"] == ref["clean_dependencies"]
    assert identity["inputs"] == {Path(p).name: h for p, h in ref["inputs"].items()
                                  if not p.endswith(("request.safetensors", "volta_t2va.txt"))}
    assert "exit 0" in (HERE / "boundary.log").read_text()
    old = read("full-stats.json", OLD)
    for key in ("video_sha256", "raw_audio_sha256", "audio_sha256"):
        assert details["A"][key] == old[key]
    media = read("media.json")
    clips = media["clips"]
    frames = table("frames.csv")
    for tag in RUNS:
        label = tag + "1" if len(tag) == 1 else tag
        item = clips[label]
        d = details[tag]
        assert d["sha256"] == item["file_sha256"] and d.get("same_mp4", True)
        assert item["frame_count"] == 141 and item["pcm_finite"] and item["pcm_floats"] == 376832
        v, a = item["streams"]
        assert (v["width"], v["height"], v["r_frame_rate"], v["codec_name"]) == (640, 1152, "24/1", "h264")
        assert (a["sample_rate"], a["channels"], a["codec_name"]) == ("32000", 2, "aac")
        assert float(v["duration"]) == float(a["duration"]) == 141/24
        assert max(item["max_pts_error_s"].values()) < 1e-6
        assert [int(f["frame"]) for f in frames if f["run"] == label] == list(range(141))
        assert d["rows"] == 30950 <= 31744 and d["ring_bytes"] == 0 and d["audio_scale"] == 4
        assert d["refiner_status"] == [0]*4
        assert (d["spark_misses"], d["spark_hits"]) == EXPECTED[tag[0]][1:]
        assert d["inputs"] == details["Aalt" if tag.endswith("alt") else "A"]["inputs"]
        assert d["pins"]["peak_bytes"] >= d["pinned_bytes"]
    for key, digest in details["A"]["inputs"].items():
        assert (digest == details["Aalt"]["inputs"][key]) == (key in ("text", "sigmas"))
    reference = read("regression.json", OLD)["base1"]
    for key in ("file_sha256", "rgb24_sha256", "pcm_f32le_sha256"):
        assert clips["A1"][key] == reference[key]
    for key in ("strip", "crop"):
        assert clips["A1"]["views"][key] == reference[key + "_sha256"]
    normal = read("normal.json")
    results = {}
    for letter in "ABC":
        group = [r for r in normal if r["process"]["label"][0] == letter]
        assert (len(group) == 3 if letter != "B" else 1 <= len(group) <= 3)
        for i, r in enumerate(group, 1):
            p = r["process"]
            assert p["label"] == letter+str(i) and p["seed"] == 703033 and p["exit_code"] == 0
            assert p["sha256"] == details[letter]["sha256"] and p["failures"] == []
            assert (r["dense"], r["miss"], r["hit"]) == EXPECTED[letter]
            assert p["peak_gpu_total_mb"] >= p["peak_vram_mb"] > 0
        times = [r["process"]["wall_s"] for r in group]
        results[letter] = dict(n=len(group), mean_s=mean(times), median_s=median(times), range_s=max(times)-min(times),
                               sd_s=stdev(times) if len(group)>1 else None,
                               stages_ms={k: mean(r["stages"][k] for r in group)
                                          for k in group[0]["stages"] if k.endswith("_ms")})
    routes, steps, blocks = (table(k+".csv") for k in ("routes", "steps", "blocks"))
    costs, scores = {}, {}
    for label in RUNS:
        seq = [r for r in routes if r["run"] == label]
        assert [(int(r["step"]), int(r["block"])) for r in seq] == [divmod(i, 50) for i in range(400)]
        times = [r for r in steps if r["run"] == label]
        assert [int(r["step"]) for r in times] == list(range(8))
        assert all(int(r[k]) == 0 for r in times for k in ("linear", "attention", "epilogue", "warnings"))
        for i, r in enumerate(seq):
            phase = "dense" if i < 100 or label[0] == "A" else "hit" if label[0] == "C" and i//50%2 else "miss"
            assert r["route"] == phase
            bits = int(r["q_mask"], 16) | int(r["k_mask"], 16)
            assert bits.bit_length() <= 56 and bits.bit_count() == int(r["scaled_heads"])
            if phase != "dense":
                assert [int(r[k]) for k in ("pure_min", "pure_max", "sink_min", "sink_max")] == [106,106,484,484]
                assert int(r["mismatched_rows"]) == 0 and float(r["gap_min"]) >= 0
        if len(label) == 1:
            measured = [r for r in blocks if r["run"] == label]
            assert len(measured) == 400
            for r, b in zip(seq, measured):
                assert all(r[k] == b[k] for k in ("step", "block", "route"))
                assert abs(float(b["native_ms"])-float(b["event_ms"])) < 1
                assert (float(b["project_partition_ms"]) > 0) == (b["route"] == "miss")
                assert (float(b["H2D_ms"]) > 0) == (b["route"] == "hit")
                assert (float(b["D2H_ms"]) > 0) == (b["route"] == "miss" and label == "C")
            costs[label] = {}
            for phase in ("dense", "miss", "hit"):
                rows = [b for b in measured if b["route"] == phase]
                if not rows:
                    continue
                ms = {k: mean(float(b[k]) for b in rows) for k in rows[0] if k.endswith("_ms")}
                fields = list(rows[0])
                attention = fields[fields.index("dense_full_ms"):fields.index("other_ms")]
                ms["attention_kernels_ms"] = sum(ms[k] for k in attention)
                costs[label][phase] = ms
        scores[label] = {}
        for phase in ("dense", "miss", "hit"):
            group = [r for r in seq if r["route"] == phase]
            if group:
                out = dict(blocks=len(group), heads=56*len(group),
                           scaled=sum(int(r["scaled_heads"]) for r in group))
                if phase != "dense":
                    out.update(rows_sampled=len(group)*56*11, tied_rows=sum(int(r["ties"]) for r in group),
                               min_score=min(float(r["p0"]) for r in group), max_score=max(float(r["p100"]) for r in group),
                               median_block_median=median(float(r["p50"]) for r in group))
                scores[label][phase] = out
    latent = table("latents.csv")
    gate = {}
    for pair in PAIRS:
        gate[pair] = {}
        for kind in ("video", "audio_raw", "audio_div4"):
            group = [r for r in latent if r["pair"] == pair and r["modality"] == kind]
            assert [int(r["step"]) for r in group] == list(range(8))
            changes = [int(r["bit_differences"]) for r in group]
            first = 3 if pair == "B-C" else 2
            assert not any(changes[:first])
            last = group[-1]
            gate[pair][kind] = (float(last["rel_l2"]) <= .05 and float(last["cos"]) >= .998
                                and .98 <= float(last["rms_ratio"]) <= 1.02)
    return dict(normal=results, profile_mean_ms=costs, routes=scores, provisional_final=gate)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    manifest = HERE / "evidence.sha256"
    if manifest.exists():
        for row in manifest.read_text().splitlines():
            expected, file = row.split("  ")
            assert hashlib.sha256((HERE / file).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == expected, file
    print(json.dumps(verify(), indent=2, allow_nan=False))
