"""Offline evidence checks. The byte comparisons themselves run on sweet."""
from pathlib import Path
import json
import re

here = Path(__file__).resolve().parent
early = here.parent / "phase-3b.3-8a"


def read(name):
    return (here / name).read_text()


def load(name):
    return json.loads(read(name + ".json"))


def passed(name):
    lines = read(name + ".log")
    assert "locked /tmp/tela-volta-phase2a.lock " in lines, name
    assert "\nexit 0\nidle " in lines, name
    assert not re.search(r"^exit [^0]", lines, re.M), name
    return lines


def renders(name):
    results = []
    for line in passed(name).splitlines():
        if line.startswith("render frames="):
            fields = dict(term.split("=", 1) for term in line.split()[1:])
            assert (fields["blocks"], fields["previews"], fields["stages"]) == ("400", "8", "6")
            results.append((int(fields["hit"]), tuple(fields[k] for k in ["rgb", "pcm", "video"])))
    return results


def validate_short():
    assert (early / "short.json").read_bytes() == (here / "short.json").read_bytes()
    assert read("inputs.log").count(": OK") == 13
    for line in read("b4.sha256").splitlines()[:2]:
        assert line in read("b5.log")
    assert passed("after").count("\nexit 0\nidle ") == 3
    assert renders("after") == renders("short-api")
    assert "must be refused before sampling: unknown_feature" in read("before.log")
    assert "volta_pipeline ok" in passed("b1")
    comparisons = load("short")
    assert sum(row["matched_files"] for row in comparisons.values()) == 126
    for name, row in comparisons.items():
        assert len(row["steps"]["prediction"]) == len(row["steps"]["latent"]) == 8
        assert row["inputs"]["text"]["dtype"] == "F32"
        assert row["mp4"] in read("short-suite.log")
        for phase in ["b1", "b2", "b3", "first", "b5"]:
            assert f'{row["mp4"]}  run/{phase}/{name}.mp4' in read(phase + ".log")
        line = passed(name)
        passed(name + "-cli")
        assert "trajectory ref_unchanged=1" in line
        assert "raw rgb=" + row["rgb24"] + " pcm=" + row["pcm"] in line
        assert "sha256=" + row["inputs"]["text"]["sha256"] in line
    assert "retry: both latent files bit-exact" in read("saved-suite.log")
    for label in ["lcm", "res1"]:
        passed(label + "-read")
        assert label + " archived request vs direct: video bit-exact" in read("saved-suite.log")
    for label in ["request", "reject", "pipeline", "short-api"]:
        passed(label)


def validate_lifecycle():
    a, = renders("short-api")
    assert renders("audio-api") == [a]
    hits, outputs = zip(*renders("lifecycle"))
    assert hits == (0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0)
    assert all(outputs[i] == a[1] for i in [0, 1, 3, 4, 8, 9, 10, 11, 13])
    assert outputs[5] == outputs[6] != a[1] and outputs[12] == outputs[14] != a[1]
    assert len(set(outputs)) == 5
    assert passed("samplers").count("refused cancelled") == 2
    first, res, res_hit, text, text_hit, last = renders("samplers")
    assert first == last == a and res[0] == text[0] == 0
    assert res_hit == (1, res[1]) and text_hit == (1, text[1])
    for stage in ["vision", "upload", "lm", "vae", "video", "audio"]:
        name = "cancel-" + stage
        log = passed(name)
        assert f"cancel_at={stage} " in log and "refused " in log
        assert renders(name) == [a, (1, a[1])]
        returns = re.findall(r"^boundary return .* pinned_bytes=(\d+)", log, re.M)
        assert returns == ["0"] * 3, (stage, returns)
    for name in ["vae-memcheck", "cancel-memcheck", "leak"]:
        log = passed(name)
        assert "ERROR SUMMARY: 0 errors" in log and "LEAK SUMMARY: 0 bytes leaked in 0 allocations" in log


def validate_full():
    baseline = json.loads((early / "baseline.json").read_text())["full"]
    handoff = load("boundary")
    assert len(handoff) == 7
    for name, item in handoff.items():
        assert item["nfe"] == 8 and item["audio_scale"] == 4
        assert item["audio"] == item["decoder_audio"]
        assert item["stage_bytes"]["dit"]["pinned"] == item["stage_bytes"]["return"]["pinned"] == 0
        assert item["raw_pcm"] in passed(name) and "decoder_audio=" + item["audio"] in passed(name)
        if name in load("short"):
            assert item["raw_pcm"] == load("short")[name]["pcm"]
    for label in ["lcm-full", "res", "toy"]:
        key = "res_multistep" if label == "res" else "lcm"
        family = "t2va" if label == "toy" else "ref2va"
        expected = baseline[family][key]["mp4_sha256"]
        repeats = 1 if label == "toy" else 2
        measured = load(label + "-memory")
        assert measured["passed"] and not measured["failures"] and len(measured["runs"]) == repeats
        decoded = load(label + "-decoded")
        assert len(decoded) == repeats and expected in passed("observed-" + label)
        log = passed(label + "-profile")
        assert log.count("all 141 frames and all PCM bytes match") == repeats
        for row in measured["runs"]:
            assert row["status"] == "OK" and row["gpu_available"]
            assert not any(row[k] for k in ["orphan_count", "peak_swap_mb", "vram_leak_mb", "oom_killed", "exit_code"])
            assert row["run_index"] == 1 or row["write_mb"] <= 10
        for row in decoded.values():
            assert row["file_sha256"] == expected and row["matching_frame_hashes"] == row["frame_count"] == 141
            assert row["pcm_finite"] and row["pcm_floats"] == 376832
            assert max(row["max_pts_error_s"].values()) < 1e-6


def validate_build():
    for name, count in [("cpu", 13), ("l0", 10), ("shapes", 1), ("modern-cpu", 8)]:
        output = passed(name) if name in ("l0", "shapes") else read(name + ".log")
        assert f"100% tests passed, 0 tests failed out of {count}" in output
        assert "Skipped" not in output and "Not Run" not in output
    closure = load("closure-final")
    for build, groups in closure.items():
        files = {file for group in groups.values() for file in group}
        assert "src/engine/registry.cpp" in files and "src/models/h3/pipeline.cpp" in files
        assert all("_dense.cpp" not in f for f in files if "/registry" in f or "/pipeline" in f)
        assert ("src/models/h3/codecs_fp32.cpp" in files) == (build == "build-sm70")
        assert ("src/models/h3/codecs.cpp" in files) == (build == "modern")
    assert read("observe.log") == read("relink.log")
    assert "**0** hot spill(s)" in read("spills.log")
    assert "perf-lint OK" in read("perf.log")
    assert len(re.findall(r": +0 / +[0-9]+ dirty files", read("style.log"))) == 4
    assert "volta_video_encoder ok" in passed("vae")
    assert "pinned_after_bytes=0" in passed("vae")
    assert "undefined reference" in read("contract-red.log")
    assert "build_h3_modes" in read("modern-base.log") and "build_h3_modes" in read("modern-final.log")
    assert read("modern-final.log").count("-O3 -Werror") == 12
    assert read("install-check.log").count("H3Pipeline::render(") == 2
    assert read("sampler-base.log.errors") == read("sampler-final.log.errors")
    assert "stringop-overflow" in read("sampler-final.log.errors")
    assert "ABI 5" in read("install-check.log")
    assert len(re.findall(r"^tela_\w+$", read("install-check.log"), re.M)) == 21
    for name in ["load", "modern-load"]:
        assert not re.search("undefined symbol|not found", read(name + ".log"))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    for check in (validate_short, validate_lifecycle, validate_full, validate_build):
        check()
        print(check.__name__, "OK")
