"""Recheck approved Phase 3B.3-3 fixtures and outputs offline. No media is copied to Git."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

old = Path.home() / "tela-phase3b3-3"
records = Path("docs/volta/ref2va/evidence/phase-3b.3-3")


def read(name):
    return json.loads((records / (name + ".json")).read_text())


def file_hash(file):
    return sha256(Path(file).read_bytes()).hexdigest()


def payload(file, key):
    with Path(file).open("rb") as src:
        header = json.loads(src.read(int.from_bytes(src.read(8), "little")))
        lo, hi = header[key]["data_offsets"]
        src.seek(lo, 1)
        data = src.read(hi - lo)
        assert len(data) == hi - lo
        return sha256(data).hexdigest()


def media(file, width, height):
    def decoded(options):
        return subprocess.check_output(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(file),
                                        *options, "pipe:1"])
    raw = decoded(["-map", "0:v:0", "-pix_fmt", "rgb24", "-f", "rawvideo"])
    size = width * height * 3
    assert len(raw) % size == 0
    frames = [sha256(raw[i:i + size]).hexdigest() for i in range(0, len(raw), size)]
    pcm = decoded(["-map", "0:a:0", "-f", "f32le"])
    assert len(pcm) > 0
    return dict(file_sha256=file_hash(file), frame_count=len(frames), frame_sha256=frames,
                rgb24_sha256=sha256(raw).hexdigest(), pcm_f32le_sha256=sha256(pcm).hexdigest(),
                pcm_floats=len(pcm) // 4)


def fixtures():
    manifest = read("fixture-manifest")
    checked = {}
    for f in read("full-tensor-comparison")["frozen_fixture_files"]:
        path = Path(f["path"])
        assert path.parent == old / "fixture"
        checked[path.name] = file_hash(path)
        assert checked[path.name] == f["sha256"]
    assert len(checked) == 8
    ref = manifest["conditioning"]["tensors"]["reference_latent"]
    assert payload(old / "fixture/conditioning.safetensors", "reference_latent") == ref["sha256"]
    for size, request in manifest["packed_requests"].items():
        assert payload(request["path"], "cond_video") == packed
        assert len(request["tensors"]["tags"]["values"]) == 180
        assert request["tensors"]["tags"]["values"].count(0) == 62
    return dict(files=checked, latent=ref, cond_video_sha256=packed)


def historical():
    tensors = read("full-tensor-comparison")["repeat"]
    assert len(tensors) == 25
    for pair in tensors.values():
        assert file_hash(pair["a"]["path"]) == file_hash(pair["b"]["path"]) == pair["a"]["sha256"] == pair["b"]["sha256"]
    for case in ("full-one", "reference-native-1", "reference-native-2"):
        path = old / case / "result"
        assert payload(path / "reference.safetensors", "rows") == packed
        for f in ("latent-0.safetensors", "prediction-0.safetensors"):
            assert file_hash(path / f) == tensors[f]["a"]["sha256"]
    result = {}
    for mode in ("t2va", "ref2va"):
        hashes = {}
        for kind in ("video", "audio"):
            if mode == "t2va":
                saved = read("t2va-tensor-comparison")[kind]["b"]
            else:
                saved = tensors[kind + ".safetensors"]["a"]
            hashes[kind] = payload(saved["path"], "latent")
            assert hashes[kind] == saved["tensors"]["latent"]["sha256"]
        samples = []
        for run, expected in enumerate(read(mode + "-media-comparison")["media"], 1):
            f = old / (f"native-repeat-{run}.mp4" if mode == "t2va" else f"reference-native-{run}/native.mp4")
            value = media(f, 640, 1152)
            for key, actual in value.items():
                assert expected[key] == actual, (f, key)
            assert value.pop("frame_count") == len(value.pop("frame_sha256")) == 141
            samples.append(value)
        assert len(samples) == 2 and samples[0] == samples[1]
        result[mode] = dict(saved_payloads=hashes, saved_media=samples[0], saved_runs=2, frames_checked_per_run=141)
    result["saved_ref2va_repeat_files_per_run"] = len(tensors)
    result["saved_ref2va_one_and_eight_step0_match"] = True
    return result


def short():
    result = {}
    for mode, count in (("one", 11), ("eight", 25)):
        path = Path(mode) / "result"
        prior = old / ("byte-check-" + mode) / "result"
        actual = {p.name: file_hash(p) for p in sorted(path.glob("*.safetensors"))}
        assert len(actual) == count and actual == {p.name: file_hash(p) for p in prior.glob("*.safetensors")}
        assert payload(path / "reference.safetensors", "rows") == packed
        result[mode] = actual
    clip = media("short.mp4", 320, 192)
    assert clip == media(old / "short-final.mp4", 320, 192) and clip["frame_count"] == 22
    result["eight_step_native_decode"] = clip
    return result


packed = read("fixture-manifest")["packed_requests"]["short"]["tensors"]["cond_video"]["sha256"]
report = {"fixed_inputs": fixtures()}
if sys.argv[1:] == ["history"]:
    report["historical_recheck_no_render"] = historical()
elif sys.argv[1:] == ["short"]:
    report["candidate_short_vs_saved"] = short()
elif sys.argv[1:] != ["inputs"]:
    raise SystemExit("usage: regression.py inputs|history|short")
print(json.dumps(report, indent=2))
