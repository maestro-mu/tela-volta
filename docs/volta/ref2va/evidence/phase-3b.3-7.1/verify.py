"""Cross-check the archived records on a CPU, without weights or access to sweet."""
import hashlib
import json
from pathlib import Path
import re
import struct

root = Path(__file__).resolve().parent
previous = root.parent / "phase-3b.3-7"


def load(name):
    return json.loads((root / name).read_text())


def log(name):
    return (root / (name + ".log")).read_text()


def check():
    baseline = load("../phase-3b.3-7-sampler/comparison.json")
    short = load("steps.json")
    full = load("controls.json")
    media = load("media.json")
    assert set(media["media"]) == set("ABCEF") and set(full["requests"]) == set("ABEF")
    assert baseline["cases"]["B"]["mp4_sha256"] == baseline["cases"]["C"]["mp4_sha256"]
    b, c = full["comfy_B"], full["comfy_C"]
    assert {k for k in b if b[k] != c[k]} == {"case", "scheduler"}
    assert b["actual"] == baseline["schedules"]["Tela"]["sigma"] == baseline["schedules"]["simple"]["sigma"]
    assert b["sampler"] == "res_multistep" and b["steps"] == 8 and b["seed"] == 703033 and b["shift"] == [12, 3]
    assert b["cfg"] == 1
    sigma = hashlib.sha256(struct.pack("<9f", *b["actual"])).hexdigest()
    assert short["inputs"]["sigmas"]["sha256"] == sigma
    assert short["nfe"] == len(short["steps"]) == 8
    assert short["res1"] == short["res2"] == short["short"] != short["lcm"]
    assert short["lcm"] in (previous / "short.log").read_text()
    for i, step in enumerate(short["steps"]):
        assert step["step"] == i and step["sigma"] == b["actual"][i]
        assert step["ref"] == short["inputs"]["cond_video"]["sha256"]
        for part in ("video", "audio"):
            x = step[part]
            assert x["history"] == short["steps"][min(i, 6)][part]["prediction"]
            assert 0 <= x["max_scaled_fp64"] <= 2e-6 and 0 <= x["max_scaled_comfy"] <= 5e-6
            if i == 7:
                assert x["state"] == x["prediction"]
    for k in ("res1", "res2"):
        assert "ref_unchanged=1" in log(k) and "exit 0" in log(k)
        assert re.search(r"raw rgb=.*", log(k)).group() in log("samplers").replace("rgb=", "raw rgb=")
    req = full["requests"]
    for pair, changes in {"AB":["sampler","step_noise_audio","step_noise_video"],
                          "BE":["audio","noise_audio","noise_video","video"],
                          "EF":["cond_video","text"]}.items():
        a, z = [req[k] for k in pair]
        assert a.keys() == z.keys()
        assert sorted(k for k in z if a[k] != z[k]) == full["changes"][pair] == changes
    for k, data in req.items():
        assert data["sigmas"]["sha256"] == sigma
        for i, name in enumerate(("video", "audio")):
            assert data[name] == data["noise_" + name]
            assert data["step_noise_" + name]["bytes"] == data[name]["bytes"] * (7 if k == "A" else 0)
            if k in "EF":
                assert data[name]["sha256"] == b["initial_video_audio"][i]
        if k != "A":
            assert "NFE=8" in log(k) and len(re.findall(r"^wall_ms=", log(k), re.M)) == 8
            assert log(k).count("warnings=0") >= 8 and "exit 0" in log(k)
    for k, entry in media["media"].items():
        assert entry["frame_count"] == 141 and entry["pcm_finite"] and entry["raw"]["finite"]
        if k in "AC":
            old = baseline["cases"]["N" if k == "A" else "B"]
            assert old["mp4_sha256"] == entry["file_sha256"]
            assert old["raw"]["pcm_sha256"] == entry["raw"]["raw_sha256"]
        else:
            for h in ("file_sha256", "audio_sha256", "video_sha256"):
                assert entry[h] in log(k)
            assert entry["raw"]["raw_sha256"] in log(k)
    assert log("res").count(media["media"]["B"]["file_sha256"]) == 2
    regression = load("lcm-compare.json")
    for name, old in (("lcm-full", load("../phase-3b.3-7/media.json")["native"]),
                      ("toy", load("../phase-3b.3-7/toy-media.json"))):
        current = regression[name]
        assert current["file_sha256"] in log(name) and current["matching_frame_hashes"] == 141
        for field in ("file_sha256", "rgb24_sha256", "pcm_f32le_sha256", "pcm_floats", "frame_count"):
            assert current[field] == old[field]
            if name == "lcm-full":
                assert current[field] == media["media"]["A"][field]
    for name, n in (("res", 2), ("lcm-full", 1), ("toy", 1)):
        profile = load(name + "-memory.json")
        assert profile["passed"] and len(profile["runs"]) == n
        for r in profile["runs"]:
            assert r["exit_code"] == r["peak_swap_mb"] == r["vram_leak_mb"] == r["orphan_count"] == 0
            assert r["peak_gpu_total_mb"] >= r["peak_vram_mb"] > 0
            assert r["peak_rss_mb"] > 0 and not r["oom_killed"] and not r["timed_out"]
        if n == 2:
            assert profile["runs"][1]["write_mb"] <= 10
        print(name, "mean wall (s)", sum(x["wall_s"] for x in profile["runs"]) / n)
    for name, n in (("cpu", 13), ("l0", 10)):
        assert f"0 tests failed out of {n}" in log(name) and log(name).count("Passed") == n
    for name in ("memcheck", "initcheck", "synccheck", "leak"):
        assert "ERROR SUMMARY: 0 errors" in log(name)
    assert "LEAK SUMMARY: 0 bytes leaked in 0 allocations" in log("leak")
    for name in ("leak", "lifecycle"):
        before, after = re.search(r"memory_before=(\d+) memory_after=(\d+) pins_before=0 pins_after=0", log(name)).groups()
        assert before == after and "volta_ref2va_request ok" in log(name)
    assert "0 hazards" in log("racecheck") and "**0** hot spill" in log("spills")
    assert "LCM/res_multistep/LCM" in log("samplers")
    assert log("cli-suite").count("saved request video bit-exact") == 2
    assert "volta_contract FAILED" in log("before") and "volta_contract" in log("cpu")
    print("Stored sampler, trajectory, media, regression and memory records agree.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    check()
