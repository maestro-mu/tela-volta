"""Check checked-in records independently of the workstation, CUDA and the model files."""
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

if not __debug__:
    raise RuntimeError("run without -O")
here = Path(__file__).resolve().parent
logs = here / "logs"
back = here.parent / "phase-3b.3-8c-back"


def data(name, where=here):
    return json.loads((where / (name + ".json")).read_text())


def log(name, where=logs):
    return (where / (name + ".log")).read_text()


def locked(name):
    text = log(name)
    count = text.count("locked /tmp/tela-volta-phase2a.lock")
    assert count and text.count("\nexit 0\nidle ") == count, name
    return text


for line in (here / "production.sha256").read_text().splitlines():
    digest, path = line.split()
    assert sha256((here.parents[4] / path).read_bytes()).hexdigest() == digest, path
assert not (here.parents[4] / "native/cmake/VoltaPipeline.cmake").exists()
for arch, size in [(70, 103), (86, 185)]:
    before, after = [data(f"{when}-{arch}") for when in ("before", "after")]
    assert len(before["paths"]) == size and before["paths"] == after["paths"]
    assert before["units"] - after["units"] == (arch == 70)
    assert not any(t.startswith("tela_volta") for t in after["targets"])
    assert {t for t in before["targets"] if t.startswith("test_")} == {t for t in after["targets"] if t.startswith("test_")}
    for name in ("tela", "tela-cli", "tela_engine"):
        deps = after["targets"][name]["closure"]
        assert {"tela_h3_pipeline", "tela_engine_core_obj", "tela_gpu", "tela_qwen3vl"} <= set(deps)
        assert ("tela_seedvr2" in deps) == ("tela_relayvsr" in deps) == (arch == 86)
    for name in ("tela", "tela_engine"):
        flags = after["targets"][name]["defines"]
        assert ("TELA_H3_ONLY" in flags) == (arch == 70)
        assert ("TELA_STATIC" in flags) == (name == "tela_engine")
        assert ("TELA_BUILDING_SHARED" in flags) == (name == "tela")
    assert ("TELA_VOLTA_DENSE" in after["targets"]["test_volta_contract"]["defines"]) == (arch == 70)
    builds = data(f"build-{arch}")["builds"]
    on, off = ("build-sm70", "off") if arch == 70 else ("modern", "modern-off")
    assert builds[on]["products"] == builds[off]["products"]
    assert builds[on]["tests"] == "ON" and builds[off]["tests"] == "OFF"
    prefix = "" if arch == 70 else "modern-"
    audit = log("install-audit" if arch == 70 else "modern-audit")
    assert audit.count("ABI 5") >= 2 and len(re.findall(r"^tela_\w+$", audit, re.M)) == 21
    old, new = [set((logs / (prefix + t + "install-files")).read_text().splitlines()) for t in ("old-", "")]
    assert old <= new and new - old == (set() if arch == 70 else {"share/tela/licenses/" + f for f in ("LICENSE", "THIRD_PARTY_NOTICES.txt")})
    objects = data(f"cuda-{arch}")
    key = "sass" if arch == 70 else "object"
    assert len(objects) == (15 if arch == 70 else 65)
    assert all(a[key] == b[key] for a, b in objects.values())
assert sum(row[0]["functions"] for row in data("cuda-70").values()) == 223
spills = data("spills")
assert spills["total_entries"] == 223 and spills["arches"] == ["sm_70"]
assert spills["hot_spill_count"] == 0 and spills["cold_spill_count"] == 2
assert data("modern-spills", logs) == data("old-spills", logs)
assert data("modern-spills", logs)["hot_spill_count"] == 5
assert "perf-lint OK" in log("perf")
assert len(re.findall(r"^  \d_\S+ +: +0 / +\d+ dirty files", log("style"), re.M)) == 4
assert len(re.findall(r"^\S+: ", log("invalid-config"), re.M)) == 13
print("Builds and distribution verified. SM86 strict-hot remains FAIL (5 before and after).")

for name, n in [("cpu", 13), ("l0", 10), ("shapes", 1), ("modern-25", 25), ("modern-debug-25", 25)]:
    assert f"0 tests failed out of {n}\n" in log(name) and not re.search("Skipped|Not Run", log(name))
short = data("short")
assert short == data("short", back) and sum(row["matched_files"] for row in short.values()) == 126
assert log("inputs").count(": OK\n") == 13
backend = "backend=volta_native dit=W8A16 text=W8A16 state=fp32 video_vae=fp16 audio_vae=fp32"
installed = locked("installed-suite")
assert "install/lib/libtela.so" in installed and installed.count(backend) == installed.count(short["lcm"]["mp4"]) == 2
for label, row in short.items():
    assert row["mp4"] in log("short-suite")
    assert backend in locked(label + "-cli")
    direct = data("short-direct")[label]
    assert len(direct["files"]) == row["matched_files"]
    assert sha256(json.dumps(direct["files"], sort_keys=True).encode()).hexdigest() == row["file_list_sha256"]
    audio = data("audio-text", back)["short"][label]
    assert direct["raw_audio"] == audio["packed_audio"] and direct["decoded_pcm"] == audio["aac_f32le"]
    assert "decoder_audio=" + audio["decoder_audio"] in locked(label)
    assert f"run/{label}/request.safetensors steps=8 rows=" in log("modulation")
print("CTest, installed CLI and C API, four short renders and 126 diagnostics verified.")

boundary = data("boundary")
assert boundary == data("boundary", back)
for name, row in boundary.items():
    text = locked(name)
    assert row["nfe"] == 8 and row["weight_transfer_bytes"] == 20206999648
    assert row["audio"] == row["decoder_audio"] and row["audio_scale"] == 4
    assert text.count("\niteration ") == 8 and "\ntrajectory ref_unchanged=1" in text
    raw, = re.findall(r"^raw_dit_audio=([a-f0-9]{64}) reconstructed=\1$", text, re.M)
    assert "raw_dit_audio=" + raw in log(name, back / "logs")
    assert all(row[k] in text for k in ("decoder_audio", "raw_rgb", "raw_pcm", "video", "tags"))
frames = 0
for name in ("lcm-full", "res", "toy"):
    decoded = data(name + "-decoded")
    assert decoded == data(name + "-decoded", back)
    assert locked(name + "-profile").count(backend) == len(decoded)
    for row in decoded.values():
        assert row["matching_frame_hashes"] == 141 and row["pcm_finite"] and row["pcm_floats"] == 376832
        frames += row["matching_frame_hashes"]
        for run in (name + "-profile", "observed-" + name):
            assert row["file_sha256"] in locked(run)
assert frames == 705
results = json.loads(subprocess.check_output([sys.executable, here / "performance.py"]))
assert results == data("performance")
for label, result in results.items():
    assert result["peak_MiB"] == (27454 if label == "toy" else 27494)
    assert max(result[k]["delta_s"] for k in ("8b", "8c")) <= 2
print("Seven boundaries, 705 frames, decoded PCM, MP4 and performance records verified.")

for name in ("l0", "shapes", "vae", "pipeline", "samplers", "lifecycle", "request", "reject", "short-api",
             "transfer-suite", "trajectory-suite", "lcm-x0", "lcm-read", "res1-read"):
    locked(name)
for name in ("vae-memcheck", "cancel-memcheck", "leak", "memcheck", "initcheck", "synccheck", "lm-memcheck"):
    assert "ERROR SUMMARY: 0 errors" in locked(name)
    if "--leak-check full" in log(name):
        assert "LEAK SUMMARY: 0 bytes leaked in 0 allocations" in log(name)
assert "0 hazards displayed" in locked("racecheck")
latents = (logs / "checked-latents.sha256").read_text().splitlines()
for part in ("audio", "video"):
    digest = data("short-direct")["res1"]["files"][f"result/{part}.safetensors"]
    for directory in ("res1/result", "mem/result", "mem/retry"):
        assert f"{digest}  run/{directory}/{part}.safetensors" in latents
assert "LCM/res_multistep/LCM, block 53 cancel/retry, text repeat ok" in log("samplers")
assert "full resident TE exceeds VRAM plan" in log("lifecycle")
assert "retry: both latent files bit-exact" in log("saved-suite")
for stage in ("vision", "upload", "lm", "vae", "video", "audio", "transfer"):
    if stage == "transfer":
        text = locked("transfer-suite")
        assert "injected DiT H2D failure after 39" in text
    else:
        text = locked("cancel-" + stage)
        assert f"cancel_at={stage} " in text and "refused " in text and "cancelled" in text
    assert re.findall(r"hit=(\d) blocks=400", text) == ["0", "1"]
    assert text.count(f"rgb={short['lcm']['rgb24']} pcm={short['lcm']['pcm']}") >= 2
assert "resident/stream/graph/cancel/retry/VRAM/pin gates passed" in log("trajectory-suite")
assert "volta_trajectory_repeat ok" in locked("repeat-suite")
for name in ("modulation", "rows"):
    assert log(name) == log(name, back / "logs")
views = (here.parent / "phase-3b.3-8c-front/views.tsv").read_bytes()
for mode in ("invalid", "resident", "staged"):
    assert f"{sha256(views).hexdigest()}  {mode}.tsv" in log("views")
assert locked("views").count("\nreject ") == 20 and "all 20 rejected" in log("views")
assert (logs / "qwen-after.sha256").read_bytes() == (back / "logs/qwen-after.sha256").read_bytes()
assert "matched_lm_tensors=900 bytes=24394777600" in locked("qwen-after")
print("Cancellation, retry, residency, placement, Qwen and focused sanitizer records verified.")
