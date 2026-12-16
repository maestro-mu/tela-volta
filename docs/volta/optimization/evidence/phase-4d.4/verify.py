"""Offline Phase 4D.4 cross-check, Python 3.10+, standard library only."""
from collections import Counter
from pathlib import Path
from statistics import mean, median, stdev
import csv
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parent
C4 = ROOT.parent / "phase-4c.4"
D3 = ROOT.parent / "phase-4d.3/store"
KINDS = ("legacy", "demand", "demand-k")


def read(name, path=ROOT):
    return json.loads((path / name).read_text(encoding="utf-8"))


def table(name, path=ROOT):
    with (path / (name + ".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def numeric():
    columns = "case rows batches heads kv_heads policy admission warnings corrected_heads out_words lse_words".split()
    types = [(v, pair) for v in KINDS for pair in ("eager", "graph", "replay") if v != "legacy" or pair == "replay"]
    total = before = words = 0
    for group, cases in [("focus", 2), ("edges", 30), ("shapes", 4), ("real", 12)]:
        expected = [r for r in table(group, D3) if r["variant"] == "head_k"]
        assert len(expected) == cases * 3
        target = Counter((tuple(r[c] for c in columns), v, pair, int(v == "demand-k") * int(r["packed_mask"]))
                         for r in expected for v, pair in types)
        rows = table(group)
        assert Counter((tuple(r[c] for c in columns), r["variant"], r["pair"], int(r["packed"]))
                       for r in rows) == target
        scratch = {}
        for r in rows:
            key = tuple(r[c] for c in columns)
            assert int(r["scratch_B"]) == scratch.setdefault(key, int(r["scratch_B"])) > 0
            for item in "out lse status scale operand exponent_error pre post".split():
                assert int(r[item + "_diff"]) == 0, (group, r, item)
            n = int(r["pre_words"])
            assert n == (int(r["out_words"]) if r["pair"] == "graph" and not int(r["admission"]) else 0)
            before += n > 0
            words += n
            total += 1
    assert (total, before, words) == (1008, 220, 2863943936)
    print("comparisons", total, "pre-restore pairs", before, "pre-restore words", words)


def timing():
    rows = table("timing")
    assert len(rows) == 216
    for n in (734, 4096, 12288, 24576, 30950):
        for case in ("ordinary", "mixed"):
            values = [r for r in rows if r["case"] == case and int(r["rows"]) == n]
            assert len({r["scratch_B"] for r in values}) == 1
            groups = {k: [] for k in KINDS}
            rounds = 12 if n == 30950 else 6
            assert len(values) == rounds * 3
            for i, r in enumerate(values):
                j, pos = divmod(i, 3)
                assert j == int(r["round"]) and pos == int(r["position"]) and r["variant"] == KINDS[(j+pos) % 3]
                a, b, c, d = (float(r[k+"_ms"]) for k in ("prepare", "attention", "finish", "total"))
                assert min(a, b, c) > 0 and abs(a+b+c-d) < .002
                groups[r["variant"]].append((b, d))
            summary = [[round(median(a), 4) for a in zip(*g)] for g in groups.values()]
            wins = [sum(a[1] < b[1] for a, b in zip(groups[x], groups[y]))
                    for x, y in [("demand", "legacy"), ("demand-k", "legacy"), ("demand-k", "demand")]]
            print(case, n, "attention/total ms", summary, "wins D:L K:L K:D", wins)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    numeric()
    timing()
    if "--numeric" in sys.argv:
        return
    generation()
    gates()
    records = (ROOT / "evidence.sha256").read_text().splitlines()
    for line in records:
        sha, name = line.split("  ")
        assert hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == sha, name
    assert {r.split("  ")[1] for r in records} == {p.name for p in ROOT.iterdir() if p.is_file() and p.name != "evidence.sha256"}
    print("Phase 4D.4 evidence OK")


def generation():
    samples, media = read("normal.json"), read("media.json")
    old, clips = read("details.json", C4), read("media.json", C4)["clips"]
    original = read("normal.json", C4)
    groups = {"AL": 3, "AD": 3, "AK": 3, "BL": 1, "BK": 1, "CL": 3, "CK": 3}
    labels = {g+str(i+1) for g, n in groups.items() for i in range(n)}
    assert len(samples) == len(labels) and set(media) == labels == {r["process"]["label"] for r in samples}
    assert [s["process"]["label"] for s in samples] == (
        "AL1 AD1 AK1 CL1 CK1 BL1 BK1 AK2 AD2 AL2 CK2 CL2 AD3 AL3 AK3 CL3 CK3".split())
    for s in samples:
        p = s["process"]
        label = p["label"]
        ref = clips[label[0]+"1"]
        assert p["seed"] == 703033 and p["status"] == "OK" and p["exit_code"] == 0 and not p["failures"]
        assert not any(p[k] for k in ("peak_swap_mb", "orphan_count", "vram_leak_mb", "oom_killed", "timed_out"))
        assert p["peak_vram_mb"] == max(r["process"]["peak_vram_mb"] for r in original
                                        if r["process"]["label"][0] == label[0])
        assert p["peak_gpu_delta_mb"] == p["peak_vram_mb"] <= p["peak_gpu_total_mb"]
        assert p["wall_s"] > s["stages"]["denoise_ms"]/1000 > 0
        assert p["sha256"] == ref["file_sha256"]
        for k in ("file_sha256", "rgb24_sha256", "pcm_f32le_sha256"):
            assert media[label][k] == ref[k]
        for k, n in (("rgb24", 640*1152*141*3), ("pcm_f32le", 4*ref["pcm_floats"])):
            assert media[label][k+"_bytes"] == n and not media[label][k+"_different_bytes"]
        assert (s["dense"], s["miss"], s["hit"]) == {"A": (400,0,0), "B": (100,300,0), "C": (100,150,150)}[label[0]]
    for g in groups:
        runs = [s for s in samples if s["process"]["label"].startswith(g)]
        wall = [s["process"]["wall_s"] for s in runs]
        ref = mean(s["process"]["wall_s"] for s in original if s["process"]["label"][0] == g[0])
        denoise = [r["stages"]["denoise_ms"]/1000 for r in runs]
        peaks = [max(s["process"][k] for s in runs) for k in ("peak_vram_mb", "peak_gpu_total_mb")]
        print(g, "n / mean / median / SD / vs 4C.4 / denoise / peaks", len(wall), round(mean(wall), 4),
              median(wall), round(stdev(wall), 4) if len(wall)>1 else "-", round(mean(wall)-ref, 4),
              round(mean(denoise), 4), peaks)
    details = read("details.json")
    assert set(details) == set(groups)
    steps, blocks, vram, masks = (table(k) for k in ("steps", "blocks", "vram", "routes"))
    prior_masks = {(r["run"], r["step"], r["block"]):r for r in table("routes", C4)}
    assert all(set(r["run"] for r in t) == set(details) for t in (steps, blocks, vram, masks))
    for g, s in sorted(details.items()):
        for k in ("inputs", "rows", "text", "video", "audio", "ref", "nfe", "ring_bytes", "weight_transfer_bytes",
                  "weight_bytes", "arena_bytes", "scratch_bytes", "pinned_bytes", "spark_hits", "spark_misses",
                  "refiner_status", "audio_scale", "video_sha256", "raw_audio_sha256", "audio_sha256", "sha256"):
            assert s[k] == old[g[0]][k], (g, k)
        assert s["pins"]["peak_bytes"] == old[g[0]]["pins"]["peak_bytes"]
        assert s["observer_host_bytes"] == old[g[0]]["observer_host_bytes"]
        registered = peak = 0
        for delta, current in s["pins"]["registration_bytes"]:
            registered += delta
            assert registered == current >= 0
            peak = max(peak, current)
        assert registered == 0 and peak == s["pins"]["peak_bytes"]
        phase = [r for r in vram if r["run"] == g]
        assert [r["stage"] for r in phase] == "text_vision to_sheet sheet pack_load_refiner denoise to_video video_decode to_audio audio_decode".split()
        assert all(int(r["samples"]) > 0 and 0 < float(r["process_MiB"]) <= float(r["board_MiB"]) for r in phase)
        timeline = [r for r in steps if r["run"] == g]
        assert [int(r["step"]) for r in timeline] == list(range(8)) and all(int(r["status"]) == 0 for r in timeline)
        print(g, "steps s", [round(float(r["wall_ms"])/1000, 3) for r in timeline])
        for t in (blocks, masks):
            selected = [r for r in t if r["run"] == g]
            assert [int(r["step"])*50+int(r["block"]) for r in selected] == list(range(400))
            for r in selected:
                prior = prior_masks[g[0], r["step"], r["block"]]
                assert r["route"] == prior["route"]
                if t is masks:
                    assert all(r[k] == prior[k] for k in prior if k != "run"), (g, r["step"], r["block"])
                else:
                    assert abs(float(r["native_ms"])-float(r["event_ms"])) < 1
        attention = ("dense_full dense_mixed dense_semantic visibility transform scale_qk scale_v check_restore "
                     "project_partition map routing make_summary fused_exact_summary selected apply_summary").split()
        for path in ("dense", "miss", "hit"):
            rows = [r for r in blocks if r["run"] == g and r["route"] == path]
            if not rows:
                continue
            avg = [mean(float(r[k+"_ms"]) for r in rows) for k in attention]
            values = sum(avg[:3]), sum(avg[3:7]), avg[7], sum(avg[8:]), sum(avg)
            assert min(avg) >= 0 and (values[0] > 0) == (path == "dense") and (values[3] > 0) == (path != "dense")
            print(g, path, len(rows), "ms/block dense / prepare / finish / spark / sum", [round(x, 4) for x in values],
                  "total s", round(sum(avg)*len(rows)/1000, 4))


def gates():
    info = read("identity.json")
    baseline = read("identity.json", C4)
    for k in ("clean_dependencies", "inputs", "gcc", "cuda", "gpu", "ffmpeg", "nvprof", "warmup_sha256"):
        assert info[k] == baseline[k], k
    assert sum(info["native_and_monitor"].values()) == 1070
    assert info["short_prompt_sha256"] == "b6ea131695fd5a8d35926d607b6a4722c114230acf9c8722e4fd31bbaa3b1990"
    assert "CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=70" in info["build"]
    assert info["binaries"]["bin/tela"] == info["binaries"]["build/tela"] != info["binaries"]["observed/tela"]
    tests = read("tests.json")
    assert len(tests["cpu"]) == 13 and len(tests["ctest"]) == 5
    assert all("0 errors" in tests[k] for k in ("dense-memcheck", "dense-initcheck", "dense-synccheck", "spark-memcheck"))
    assert "0 hazards displayed (0 errors, 0 warnings)" in tests["dense-racecheck"]
    assert len(tests["final-oracle"]) == 6 and len(tests["trajectory"]) == 2
    assert "dense=1 miss=1 hit=1" in tests["final-quick"]
    assert all(tests[k] == "exit 0" for k in ("pin", "requests", "short", "memory"))
    assert len(tests["switch"]) == 3 and tests["lifecycle"]
    for line, frames in zip(tests["switch"], (22, 141, 22)):
        assert line.startswith(f"render frames={frames} ") and "hit=0 blocks=400 previews=8 stages=6" in line
    prior = ROOT.parents[2] / "ref2va/evidence/phase-3b.3-7/switch.log"
    expected = [l.split(" rgb=")[1] for l in prior.read_text(encoding="utf-8").splitlines() if l.startswith("render frames=")]
    assert [l.split(" rgb=")[1] for l in tests["switch"]] == expected
    assert tests["switch_mp4"] == read("details.json", C4)["A"]["sha256"]
    assert len(tests["repeat"]) == 2
    for r in tests["repeat"]:
        assert not r["failures"] and not r["peak_swap_mb"] and not r["vram_leak_mb"] and not r["orphan_count"]
    assert len(tests["style"]) == 4 and all("0 /" in l for l in tests["style"])
    assert tests["perf"].startswith("perf-lint OK")
    short = read("short.json")
    assert short["ref2va"] == short["short-spark"] == short["api"] == info["warmup_sha256"]
    assert short["t2va"] == "f97b7f3ced4a50563c93bc1fd0b4fa6373a9c4b81597c3f9533be41556c53d9e"
    spill = read("spills.json")
    assert spill["arches"] == ["sm_70"] and spill["hot_spill_count"] == 0
    for v in KINDS:
        for name in ("full", "mixed_full"):
            assert any(r["name"] == f"{name}<{v}>" for r in spill["attention"])
    for r in spill["attention"]:
        assert r["regs"] > 0 and not any(r[k] for k in ("stack", "local", "stl", "ldl"))


if __name__ == "__main__":
    main()
