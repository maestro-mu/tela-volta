"""Assemble public aggregate data from the private working directory on sweet."""
import collections
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess as sp
import sys

import identity
from normal import normal
from numerics import read_pins, routes
from timings import blocks, read_activities

out = Path("public")
prior = Path("source/docs/volta/optimization/evidence/phase-4c.4")
previous = Path.home() / "tela-phase4c4"


def write(name, data):
    (out / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def save(name, data):
    with (out / name).open("w") as f:
        w = csv.DictWriter(f, data[0], lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def load(path):
    return json.loads(path.read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def decode(path, audio):
    args = ["0:a:0", "-f", "f32le", "-acodec", "pcm_f32le"] if audio else ["0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    return sp.check_output(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "1",
                            "-i", path, "-map", *args, "-"])


def media(data):
    baseline = load(prior / "media.json")["clips"]
    result = {}
    for row in data:
        label = row["process"]["label"]
        ref = label[0] + "1"
        dest = Path("run", label + ".mp4")
        old = previous / "run" / (ref + ".mp4")
        assert dest.read_bytes() == old.read_bytes()
        item = dict(file_sha256=identity.sha(dest))
        for audio, key in [(False, "rgb24"), (True, "pcm_f32le")]:
            raw = decode(dest, audio)
            assert raw == decode(old, audio)
            item[key + "_sha256"] = digest(raw)
            item[key + "_bytes"] = len(raw)
            item[key + "_different_bytes"] = 0
        assert all(v == baseline[ref][k] for k, v in item.items() if k.endswith("sha256"))
        result[label] = item
    write("media.json", result)


def stages(label, root):
    with sqlite3.connect(f"file:{root / 'clip.nvvp'}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        _, ks, _, calls, events = read_activities(db)
    info = [c.end for c in calls if c.name == "cudaMemGetInfo"]
    freq = collections.Counter(i for _, i, _ in events)
    loop = [t for t, i, _ in events if freq[i] == 8]
    first, last = loop[0], loop[-1]
    # The VAE encoder and video/audio decoders each call capture_peak at the end.
    encoder = next(k.start for k in ks if "vae::extract_tiles_kernel" in k.name)
    video = next(k.end for k in reversed(ks) if "vae::finalize_frames_kernel" in k.name)
    # Split model teardown / loading from the two decoder execution windows.
    decode = next(k.start for k in ks if "vae::denorm_pack_tiles_kernel" in k.name)
    audio = next(k.start for k in ks if "audio_vae::unnorm_kernel" in k.name)
    before = [t for t in info if t < encoder]

    def following(t):
        return next(u for u in info if u > t)

    def preceding(t):
        return next(u for u in reversed(info) if u < t)

    assert before[-2] < before[-1] < encoder < following(encoder) < first < last < decode < video < audio
    limits = [0, before[-2], before[-1], following(encoder), first, following(last), preceding(decode),
              following(video), preceding(audio), info[-1]]
    assert all(a < b for a, b in zip(limits, limits[1:]))
    names = ["text_vision", "to_sheet", "sheet", "pack_load_refiner", "denoise", "to_video",
             "video_decode", "to_audio", "audio_decode"]
    with (root / "memory.csv").open() as f:
        samples = [(int(t), float(a), float(b)) for t, a, b in list(csv.reader(f))[1:]]
    for name, lo, hi in zip(names, limits, limits[1:]):
        values = [(a, b) for t, a, b in samples if lo <= t < hi and a > 0]
        assert values, (name, lo, hi)
        yield dict(run=label, stage=name, samples=len(values), process_MiB=max(a for a, b in values),
                   board_MiB=max(b for a, b in values))
    dense = [k.name for k in ks if first <= k.start < last and k.name.startswith("attn::compat::full<")]
    assert len(dense) == (400 if label[0] == "A" else 100), set(dense)
    needle = {"L": "H3FMHAKernel<", "D": "H3DemandKernel<false,", "K": "H3DemandKernel<true,"}[label[1]]
    assert all(needle in k for k in dense), set(dense)


def details(labels):
    reference = load(prior / "details.json")
    result, steps, gpu, memory, masks = {}, [], [], [], []
    for label in labels:
        root = Path("profiles", label)
        s = load(root / "stats.json")
        r = reference[label[0]]
        for key in ("inputs", "rows", "text", "video", "audio", "ref", "nfe", "ring_bytes", "weight_transfer_bytes",
                    "weight_bytes", "arena_bytes", "scratch_bytes", "pinned_bytes", "spark_hits", "spark_misses",
                    "refiner_status", "audio_scale", "video_sha256", "raw_audio_sha256", "audio_sha256"):
            assert s[key] == r[key], (label, key)
        gpu.extend(blocks(label, root / "clip.nvvp", s))
        memory.extend(stages(label, root))
        masks.extend(routes(root, label))
        log = Path("logs", label + "p.log").read_text()
        assert log.count("idle [") == 2 and "exit 0\n" in log
        assert "cache prompt=miss sheet=miss guide=miss sound=miss" in log and " hit=0 " in log
        assert "schedule source=explicit --knots steps=8 shift=12/3" in log
        s["pins"] = read_pins(log)
        s.update(load(root / "capture.json"))
        assert s["sha256"] == identity.sha(Path("run", label+"1.mp4"))
        last = (root / "post.f32").read_bytes()
        size = 30240 * 96 * 4
        stride = size + 470 * 32 * 4
        assert len(last) == 8 * stride
        import numpy as np
        audio = np.frombuffer(last[-stride:][size:], "<f4") / np.float32(s["audio_scale"])
        for key, data in (("video", last[-stride:][:size]), ("raw_audio", last[-stride:][size:]), ("audio", audio.tobytes())):
            assert data == (previous / "profiles" / label[0] / (key + ".f32")).read_bytes()
        for i, step in enumerate(s.pop("steps")):
            assert step.pop("status") == [0]*4
            assert len(step.pop("block_ms")) == 50
            steps.append(dict(run=label, step=i, **step, status=0))
        result[label] = s
    write("details.json", result)
    for name, data in [("steps", steps), ("blocks", gpu), ("vram", memory), ("routes", masks)]:
        save(name + ".csv", data)


def main():
    jobs = sorted(Path("logs").glob("[ABC][LDKS][123].json"))
    rows = sorted(map(normal, jobs), key=lambda r: r["process"]["start"])
    for row in rows:
        p = row["process"]
        print(p["label"], p["wall_s"], row["stages"]["denoise_ms"], p["peak_vram_mb"], p["sha256"][:12])
    write("normal.json", rows)
    if "media" in sys.argv:
        media(rows)
    if "details" in sys.argv:
        details(sorted(d.name for d in Path("profiles").iterdir() if (d / "capture.json").exists()))


if __name__ == "__main__":
    main()
