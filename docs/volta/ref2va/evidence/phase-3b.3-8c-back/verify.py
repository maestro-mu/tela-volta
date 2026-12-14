"""Verify the recorded data offline from a checkout of the submitted phase."""
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

here = Path(__file__).resolve().parent
front = here.parent / "phase-3b.3-8c-front"
logs = here / "logs"


def data(name, where=here):
    return json.loads((where / (name + ".json")).read_text())


def log(name):
    return (logs / (name + ".log")).read_text()


def locked(name):
    text = log(name)
    count = text.count("locked /tmp/tela-volta-phase2a.lock")
    assert count and text.count("\nexit 0\nidle ") == count, name
    return text


if not __debug__:
    raise RuntimeError("run without -O")
for path in here.glob("*.json"):
    data(path.stem)
for line in (here / "production.sha256").read_text().splitlines():
    digest, path = line.split()
    assert sha256((here.parents[4] / path).read_bytes()).hexdigest() == digest, path

views = (front / "views.tsv").read_bytes()
rows = views.decode().splitlines()
assert len(rows) == 740 and sum(int(row.split()[5]) for row in rows) == 20206999648
for label in ("invalid", "resident", "staged"):
    assert f"{sha256(views).hexdigest()}  {label}.tsv" in log("views")
assert log("views").count("\nreject ") == 20 and "all 20 rejected" in log("views")

audio_text = data("audio-text")
qwen = audio_text["qwen"]
assert qwen["toy"]["states"] == "8992710926bb2ad87c0ce7028633a1c129c2e02f8fe70b14816f0c9d12da7770"
assert qwen["mug"] == "f91d2d42351ab19a9cd4af1f71b79766cf45e33d3612bc942cf47f050a2fac7c"
weights = (logs / "qwen-after.sha256").read_bytes()
assert weights == (logs / "qwen-before.sha256").read_bytes()
files = {name: digest for digest, name in (line.split() for line in weights.decode().splitlines())}
assert len(files) == 92 and files["final.f32"] == qwen["mug"]
for prefix, n in [("lm", 50), ("block", 27), ("ds", 3), ("post", 3)]:
    assert all(f"{prefix}{i}.f32" in files for i in range(n))
for tag in ("before", "after"):
    text = locked("qwen-" + tag)
    assert text.count("\nphase6 ") == 47 and "matched_lm_tensors=900 bytes=24394777600" in text
    assert [dict(re.findall(r"(\w+)=(\w+)", s)) for s in text.splitlines() if s.startswith("stack ")] == qwen["stacks"]
    assert "pinned=0 text=" + qwen["mug"] in text
for stage in ("block", "switch", "upload", "lm"):
    assert "cancel=" + stage in log("qwen-after")
for key in ("bf16", "rope", "text_rows"):
    assert log("rows").count(key + "=" + qwen["stacks"][0][key]) == 2
print("DiT views, Qwen payload checks, embedding rows, Vision and LM traces")

short = data("short")
boundary = data("boundary")
assert short == data("short", front) and sum(r["matched_files"] for r in short.values()) == 126
assert boundary == data("boundary", front)
for label, row in short.items():
    for suite in ("refiner", "c4-suite", "loop", "c5-suite", "adapter", "short-suite"):
        assert row["mp4"] in log(suite), (label, suite)
    assert f"run/{label}/request.safetensors steps=8 rows=" in log("modulation")
    audio = audio_text["short"][label]
    assert audio["pcm"] == row["pcm"] and audio["decoder_audio"] == boundary[label]["decoder_audio"]
    assert audio["scale"] == boundary[label]["audio_scale"] and audio["aac_bytes"] > 0
    for prefix in ("c4/", "c5/", ""):
        current = locked(prefix + label)
        assert "decoder_audio=" + audio["decoder_audio"] in current and "pcm=" + row["pcm"] in current
        if prefix != "c4/":
            assert "raw_dit_audio=" + audio["packed_audio"] in current
    locked(label + "-cli")
for name, row in boundary.items():
    text = locked(name)
    assert row["nfe"] == 8 and row["weight_transfer_bytes"] == 20206999648
    assert row["audio"] == row["decoder_audio"] and row["audio_scale"] == 12 / 3
    assert text.count("\niteration ") == 8 and "\ntrajectory ref_unchanged=1" in text
    assert re.search(r"^raw_dit_audio=([a-f0-9]{64}) reconstructed=\1$", text, re.M)
    for key in ("decoder_audio", "raw_rgb", "raw_pcm", "video", "tags"):
        assert row[key] in text
for name in ("lcm-full", "res", "toy"):
    decoded = data(name + "-decoded")
    assert decoded == data(name + "-decoded", front)
    profile, observer = locked(name + "-profile"), locked("observed-" + name)
    for row in decoded.values():
        assert row["matching_frame_hashes"] == 141 and row["pcm_finite"]
        assert row["file_sha256"] in profile and row["file_sha256"] in observer
assert subprocess.check_output([sys.executable, here / "performance.py"]) == (here / "performance.json").read_bytes()
print("126 short files, 7 boundaries, full frames, PCM, MP4 and timing records")

for name, count in [("cpu", 13), ("l0", 10), ("shapes", 1), ("modern-debug-25", 25), ("modern-25", 25)]:
    text = log(name)
    assert f"0 tests failed out of {count}\n" in text and not re.search("Skipped|Not Run", text), name
for name in ("l0", "shapes", "vae", "pipeline", "samplers", "lifecycle", "request", "reject", "short-api",
             "transfer", "after", "adapter-trajectory", "final-trajectory", "lcm-x0", "text", "lcm-read", "res1-read"):
    locked(name)
for name in ("vae-memcheck", "cancel-memcheck", "leak", "memcheck", "initcheck", "synccheck", "lm-memcheck"):
    assert "ERROR SUMMARY: 0 errors" in locked(name)
assert "0 hazards displayed" in locked("racecheck")
for stage in ("vision", "upload", "lm", "vae", "video", "audio"):
    assert f"cancel_at={stage} " in locked("cancel-" + stage)
assert "injected DiT H2D failure after 39" in log("transfer") and "hit=1 blocks=400" in log("transfer")
assert "resident/stream/graph/cancel/retry/VRAM/pin gates passed" in log("final-trajectory")
assert "**0** hot spill(s)" in log("spills") and "223" in log("spills")
assert "#define TELA_ABI_VERSION 5u" in log("clean-suite")
assert len(re.findall(r"^tela_\w+$", log("clean-suite"), re.M)) == 21
assert "perf-lint OK" in log("perf") and log("relink") == log("observe")
assert "Werror=stringop-overflow" in log("sampler-reproduce") and "sampler-final.o" in log("sampler-reproduce")
errors = (logs / "sampler-start.log.errors").read_text()
assert errors == (logs / "sampler-c5.log.errors").read_text() and errors in log("sampler-reproduce")
assert log("modern-config").count("TELA_WARNINGS_AS_ERRORS:BOOL=ON") == 2
assert log("modern-config").count("CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=86") == 2
for name in ("modern", "modern-debug"):
    for product in ("tela", "libtela.so", "libtela_engine.a"):
        assert f"  {name}/{product}\n" in log("modern-tests")
for name in ("load", "modern-load", "modern-release-load"):
    assert not re.search("undefined symbol|not found", log(name))
print("CPU, SM70 gates, cancellation and retry, focused sanitizers, ABI and SM86 builds")
