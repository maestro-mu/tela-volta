"""Verify public Phase 4E records with Python 3.10+ and the Phase 4D.4 evidence."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median, stdev
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "phase-4d.4"
ORDER = "AS1 AK1 CK1 CS1 AL1 AD1 CD1 CL1 BK1 AK2 AS2 CS2 CK2 CD2 CL2 AD2 AL2 AS3 AK3 CK3 CS3 AL3 AD3 CL3 CD3".split()
METHODS = ("legacy", "demand", "demand-k")
PAIRS = ("serial-replay", "eager", "graph", "tiled-replay")
POLICIES = ("normal", "strict", "diagnostic")


def data(name, root=HERE):
    return json.loads((root / (name + ".json")).read_text(encoding="utf-8"))


def table(name, root=HERE):
    with (root / (name + ".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def numeric():
    total = snapshots = words = lse = 0
    extras = {"tiles", "v_range", "v_round", "v_invalid", "v_mask", "prefix_only", "no_keys",
              "tail_255", "tail_256", "tail_257", "tail_16385"}
    expected = {"v_range": (0, 64, 0, 64), "v_round": (0, 16, 0, 16), "v_invalid": (44, 108, 44, 64),
                "v_mask": (0, 0, 0, 0), "prefix_only": (0, 0, 0, 0), "no_keys": (0, 0, 0, 0)}
    key = "case rows batches heads kv_heads policy variant".split()
    fields = "packed admission warnings corrected_heads out_words lse_words scratch_B".split()
    for group, count in (("focus", 3), ("edges", 40), ("real", 12), ("shapes", 4)):
        ref = {tuple(r[k] for k in key): [r[k] for k in fields] for r in table(group, BASE) if r["pair"] == "replay"}
        rows = table(group)
        cases = set()
        for r in rows:
            identity = tuple(r[k] for k in key)
            cases.add(identity[:-2])
            if identity in ref:
                assert [r[k] for k in fields] == ref[identity], identity
            else:
                assert r["case"] in extras
                if r["case"] != "tiles":
                    a = expected.get(r["case"], (0, 80, 0, 80))
                    assert int(r["admission"]) == a[POLICIES.index(r["policy"])]
                    assert int(r["warnings"]) == (a[-1] if r["policy"] == "diagnostic" else 0)
            assert all(int(r[k + "_diff"]) == 0 for k in
                       ("out", "lse", "status", "scale", "operand", "exponent_error", "pre", "post"))
            n = int(r["pre_words"])
            assert n == (int(r["out_words"]) if r["pair"] == "graph" and not int(r["admission"]) else 0)
            snapshots += n > 0
            words += n
            if n:
                lse += int(r["lse_words"])
            total += 1
        actual = Counter(tuple(r[k] for k in key + ["pair"]) for r in rows)
        assert len(cases) == count and {x[:-2] for x in ref} <= cases
        assert actual == Counter(c + (p, k, a) for c in cases for k in METHODS for p in POLICIES for a in PAIRS)
        extras -= {c[0] for c in cases}
    assert not extras and total == 2124
    print("comparisons, snapshots, FP32, LSE", total, snapshots, words, lse)


def timing():
    samples = defaultdict(list)
    for r in table("values"):
        samples[int(r["heads"]), int(r["keys"])].append(r)
    for h in (1, 8, 56):
        for n in (1, 32, 64, 127, 128, 129, 192, 256, 257, 384, 734, 4096, 30950):
            rows = samples.pop((h, n))
            assert len(rows) == 24 and len({r["scratch_B"] for r in rows}) == 1
            a, b = [], []
            for i, r in enumerate(rows):
                j, position = divmod(i, 2)
                idx = (j + position) % 2
                assert (int(r["round"]), int(r["position"]), r["method"]) == (j, position, ("serial", "tiled")[idx])
                ms = float(r["values_ms"])
                assert ms > 0
                (a, b)[idx].append(ms)
            print("V ms", h, n, round(median(a), 6), round(median(b), 6), "wins", sum(x > y for x, y in zip(a, b)))
    assert not samples


def generation():
    prev = data("normal", BASE)
    media, clips = data("media"), data("media", BASE)
    samples = data("normal")
    assert [s["process"]["label"] for s in samples] == ORDER and set(media) == set(ORDER)
    for s in samples:
        p = s["process"]
        label = p["label"]
        ref = clips[label[0] + "K1"]
        assert p["seed"] == 703033 and p["status"] == "OK" and not p["failures"]
        assert not any(p[k] for k in ("exit_code", "timed_out", "oom_killed", "peak_swap_mb", "orphan_count", "vram_leak_mb"))
        assert 0 < p["peak_vram_mb"] == p["peak_gpu_delta_mb"] <= p["peak_gpu_total_mb"]
        assert p["wall_s"] > s["stages"]["denoise_ms"] / 1000 > 0
        assert p["sha256"] == ref["file_sha256"] and media[label] == ref
        assert (s["dense"], s["miss"], s["hit"]) == {"A": (400, 0, 0), "B": (100, 300, 0), "C": (100, 150, 150)}[label[0]]
    for group in sorted({x[:2] for x in ORDER}):
        runs = [r for r in samples if r["process"]["label"].startswith(group)]
        old = [r["process"]["wall_s"] for r in prev if r["process"]["label"].startswith(group)]
        wall = [r["process"]["wall_s"] for r in runs]
        dit = [r["stages"]["denoise_ms"]/1000 for r in runs]
        print(group, "wall s, mean, median, SD, denoise, delta vs 4D.4", wall,
              round(mean(wall), 4), round(median(wall), 4), round(stdev(wall), 4) if len(wall) > 1 else "-",
              round(mean(dit), 4), round(mean(wall)-mean(old), 4) if old else "-")
    for mode in "AC":
        for key in ("process", "stages"):
            a, b = [[r[key]["wall_s"] if key == "process" else r[key]["denoise_ms"] / 1000
                     for r in samples if r["process"]["label"].startswith(mode+k)] for k in "SK"]
            print(mode, key, "serial minus parallel s", [round(x-y, 4) for x, y in zip(a, b)], round(mean(a)-mean(b), 4))


def profiles():
    old, current = data("details", BASE), data("details")
    assert set(current) == {"AK", "BK", "CK"}
    masks = [r for r in table("routes", BASE) if r["run"] in current]
    assert table("routes") == masks
    keys = ("inputs rows text video audio ref nfe ring_bytes weight_transfer_bytes weight_bytes arena_bytes scratch_bytes "
            "pinned_bytes spark_hits spark_misses refiner_status audio_scale video_sha256 raw_audio_sha256 audio_sha256 "
            "sha256 observer_host_bytes").split()
    blocks = table("blocks")
    assert len(blocks) == len(masks) == 1200
    launches = {(r["run"], r["step"], r["block"], r["route"]): r for r in table("launches")}
    assert len(launches) == 1200
    for r in blocks:
        t = launches.pop((r["run"], r["step"], r["block"], r["route"]))
        us = [float(t[k + "_us"]) for k in ("peaks", "scale", "pack")]
        assert min(us) > 0 and abs(sum(us)/1000 - float(r["scale_v_ms"])) < 1e-8
    baseline = table("blocks", BASE)
    attention = ("dense_full dense_mixed dense_semantic visibility transform scale_qk scale_v check_restore "
                 "project_partition map routing make_summary fused_exact_summary selected apply_summary").split()
    for g, s in current.items():
        assert all(s[k] == old[g][k] for k in keys), g
        latents = [r for r in table("latents") if r["run"] == g]
        assert [int(r["step"]) for r in latents] == list(range(8))
        assert all(int(r["bytes_compared"]) == 11672320 and not int(r["different_bytes"]) for r in latents)
        for k in ("video_sha256", "raw_audio_sha256"):
            assert latents[-1][k] == s[k]
        decoder = [r for r in table("decoder") if r["run"] == g]
        assert [(r["phase"], int(r["serial"]), int(r["tiled"])) for r in decoder] == [
            ("4D.4", 1440, 0), ("4E", 0, 1440)]
        assert all(0 < float(r["values_ms"]) < float(r["attention_ms"]) for r in decoder)
        assert s["pins"]["peak_bytes"] == old[g]["pins"]["peak_bytes"]
        pin = 0
        for change, n in s["pins"]["registration_bytes"]:
            pin += change
            assert pin == n >= 0
        assert pin == 0
        timeline = [r for r in table("steps") if r["run"] == g]
        assert [int(r["step"]) for r in timeline] == list(range(8))
        assert all(int(r["status"]) == 0 for r in timeline)
        phase = [r for r in table("vram") if r["run"] == g]
        assert len(phase) == 9 and all(int(r["samples"]) > 0 and 0 < float(r["process_MiB"]) <= float(r["board_MiB"]) for r in phase)
        for dataset in (baseline, blocks):
            chosen = [r for r in dataset if r["run"] == g]
            assert [int(r["step"])*50 + int(r["block"]) for r in chosen] == list(range(400))
            assert [r["route"] for r in chosen] == [r["route"] for r in masks if r["run"] == g]
            assert all(abs(float(r["event_ms"])-float(r["native_ms"])) < 1 for r in chosen)
            for route in ("dense", "miss", "hit", "all"):
                rows = [r for r in chosen if route == "all" or r["route"] == route]
                if not rows:
                    continue
                ms = [sum(float(r[k + "_ms"]) for r in rows) for k in attention]
                assert min(ms) >= 0 and ms[6] > 0
                print(g, "4D.4" if dataset is baseline else "4E", route, len(rows),
                      "V ms/block, V s, attention s", round(ms[6]/len(rows), 4), round(ms[6]/1000, 4), round(sum(ms)/1000, 4))


def regression():
    build, prev = data("identity"), data("identity", BASE)
    assert build["base"] == "1f7cba983cf095a8bcca0a402636d06cc89f8f60"
    for k in ("inputs", "clean_dependencies", "gcc", "cuda", "gpu", "nvprof", "ffmpeg", "short_prompt_sha256", "warmup_sha256"):
        assert build[k] == prev[k], k
    assert sum(build["native_and_monitor"].values()) == 1070
    assert build["binaries"]["bin/tela"] == build["binaries"]["build/tela"] != build["binaries"]["observed/tela"]
    assert "CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=70" in build["build"]
    tests, previous = data("tests"), data("tests", BASE)
    assert tests["cpu"] == previous["cpu"] and len(tests["cpu"]) == 13
    assert set(tests["ctest"]) == set(previous["ctest"]) | {
        "kernels_conv_prepare", "volta_a16", "volta_vision", "volta_text", "volta_video_ops", "volta_encoder_conv", "volta_encoder_shapes"}
    for k in ("dense-memcheck", "dense-initcheck", "dense-synccheck", "dense-racecheck", "spark-memcheck"):
        assert tests[k] == previous[k]
    assert len(tests["final-oracle"]) == 9 and len(tests["trajectory"]) == 2
    assert "dense=1 miss=1 hit=1" in tests["final-quick"]
    assert all(tests[k] == "exit 0" for k in ("pin", "requests", "short", "memory"))
    assert tests["lifecycle"] and tests["switch_mp4"] == previous["switch_mp4"]
    assert [r.split(" rgb=")[1] for r in tests["switch"]] == [r.split(" rgb=")[1] for r in previous["switch"]]
    assert len(tests["switch"]) == 3
    assert data("short") == data("short", BASE)
    assert len(tests["repeat"]) == 2 and all(not r["failures"] and not r["peak_swap_mb"] and
        not r["vram_leak_mb"] and not r["orphan_count"] for r in tests["repeat"])
    assert len(tests["style"]) == 4 and all("0 /" in s for s in tests["style"])
    assert tests["perf"].startswith("perf-lint OK")
    spill = data("spills")
    assert spill["arches"] == ["sm_70"] and spill["hot_spill_count"] == 0 and spill["total_entries"] == 277
    for row in spill["attention"]:
        assert row["regs"] > 0 and not any(row[k] for k in ("stack", "local", "stl", "ldl"))
    for name in ("value_peaks", "value_scale<false>", "value_scale<true>", "pack_v<false>", "pack_v<true>"):
        assert any(name in row["name"] for row in spill["attention"]), name


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    numeric()
    timing()
    if "--numeric" not in sys.argv:
        generation()
        profiles()
        regression()
        records = (HERE / "evidence.sha256").read_text().splitlines()
        for line in records:
            digest, name = line.split("  ")
            assert hashlib.sha256((HERE / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == digest, name
        assert {r.split("  ")[1] for r in records} == {p.name for p in HERE.iterdir() if p.is_file() and p.name != "evidence.sha256"}
        print("Phase 4E evidence OK")
