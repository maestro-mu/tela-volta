"""Aggregate private observations. Do not publish raw score tables, indices, latents or tensor data."""
import csv
import hashlib
import json
from pathlib import Path
import re
import struct

import numpy as np

OUT = Path("public")
LABELS = ("A", "B", "C", "Aalt", "Calt")
PAIRS = (("A", "B"), ("A", "C"), ("B", "C"), ("Aalt", "Calt"))
NV, NA = 30240 * 96, 470 * 32


def save(name, rows):
    with (OUT / name).open("w") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def prior_tensors(keys):
    with (Path.home() / "tela-phase4a/run/full/request.safetensors").open("rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        result = {}
        for key in keys:
            a, b = header[key]["data_offsets"]
            f.seek(8+n+a)
            result[key] = hashlib.sha256(f.read(b-a)).hexdigest()
    return result


def read_pins(text):
    live, changes = {}, []
    for op, addr, n, status in re.findall(r"pin (\w+) (0x\w+) (\d+) (\d+)", text):
        if status != "0":
            raise RuntimeError((op, n, status))
        if op == "register":
            assert addr not in live
            live[addr] = int(n)
            size = int(n)
        else:
            size = -live.pop(addr)
        changes.append([size, sum(live.values())])
    assert not live
    return dict(registration_bytes=changes, peak_bytes=max([n for _, n in changes] + [0]))


def bitset(flags):
    return f"{sum(1 << int(i) for i in np.flatnonzero(flags)):014x}"


def routes(root, label):
    flags = np.fromfile(root / "flags.u32", "<u4").reshape(400, 114)
    assert flags.max() <= 1 and (flags[:, :112].max(axis=1) == flags[:, 112]).all()
    spark = label[0] != "A"
    if spark:
        shape = (300, 56, 11)
        scores = np.memmap(root / "scores.f32", "<f4", "r", shape=shape + (472,))
        ids = np.memmap(root / "ids.i32", "<i4", "r", shape=shape + (94,))
        counts = np.memmap(root / "counts.i32", "<i4", "r", shape=(300, 56, 484))
    for i, row in enumerate(flags):
        step, block = divmod(i, 50)
        sparse = spark and step >= 2
        route = ("hit" if label[0] == "C" and step % 2 else "miss") if sparse else "dense"
        data = dict(run=label, step=step, block=block, route=route, q_mask=bitset(row[:56]),
                    k_mask=bitset(row[56:112]), scaled_heads=int(np.sum(row[:56] | row[56:112])),
                    v_scaled_any=int(row[113]))
        fields = "pure_min pure_max sink_min sink_max p0 p01 p50 p99 p100 gap_min gap_p50 ties mismatched_rows"
        data.update(dict.fromkeys(fields.split(), ""))
        if sparse:
            j = i - 100
            pure, sink = counts[j, :, :472], counts[j, :, 472:]
            s, picked = scores[j], ids[j]
            assert np.isfinite(s).all()
            # Stable order breaks ties by ascending tile ID. GPU emits selected IDs in ID order.
            order = np.argsort(-s, axis=2, kind="stable")
            want = np.sort(order[:, :, :94], axis=2)
            mismatch = int(np.any(want != picked, axis=2).sum())
            boundary = np.take_along_axis(s, order[:, :, 93:95], axis=2).astype(np.float64)
            gap = boundary[:, :, 0] - boundary[:, :, 1]
            data.update(pure_min=pure.min(), pure_max=pure.max(), sink_min=sink.min(), sink_max=sink.max(),
                        gap_min=gap.min(), gap_p50=np.median(gap), ties=(gap == 0).sum(), mismatched_rows=mismatch)
            q = np.percentile(s, [0, 1, 50, 99, 100])
            data.update(zip("p0 p01 p50 p99 p100".split(), map(float, q)))
        yield data


def latent(pair, step, name, a, b):
    x, y = a.astype(np.float64), b.astype(np.float64)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    diff = x-y
    return dict(pair=pair, step=step, modality=name, n=x.size, bit_differences=int(np.sum(a.view("<u4") != b.view("<u4"))),
                rel_l2=np.linalg.norm(diff)/nx, cos=np.dot(x, y)/(nx*ny), rms_ratio=ny/nx,
                max_abs=np.max(np.abs(diff)), rmse=np.sqrt(np.mean(diff**2)), rms_ref=nx/np.sqrt(x.size))


def main():
    details, samples, steps, heads, arrays = {}, [], [], [], {}
    for label in LABELS:
        root = Path("profiles", label)
        stats = json.loads((root / "stats.json").read_text())
        capture = json.loads((root / "capture.json").read_text())
        log = Path("logs", "detail-" + label + ".log").read_text()
        assert "exit 0\n" in log and log.count("idle [") == 2
        assert "cache prompt=miss sheet=miss guide=miss sound=miss" in log
        assert "steps=8 shift=12/3" in log and "hit=0" in log
        assert capture.get("same_mp4", True)
        assert (stats["rows"], stats["video"], stats["audio"], stats["ref"], stats["text"]) == (30950, 30240, 470, 60, 180)
        assert stats["ring_bytes"] == 0 and stats["audio_scale"] == 4 and stats["nfe"] == len(stats["steps"]) == 8
        if not details:
            prior = prior_tensors(stats["inputs"])
        if not label.endswith("alt"):
            assert stats["inputs"] == prior
        else:
            if label == "Calt":
                assert stats["inputs"] == details["Aalt"]["inputs"]
            # pack.cpp augments reference rows with seed-dependent noise (visual_aug=0.999).
            for k in ("text", "sigmas"):
                assert stats["inputs"][k] == prior[k]
            for k in ("cond_video", "noise_video", "noise_audio", "step_noise_video", "step_noise_audio"):
                assert stats["inputs"][k] != prior[k]
        for i, step in enumerate(stats.pop("steps")):
            linear, attention, epilogue, warnings = step.pop("status")
            times = step.pop("block_ms")
            assert len(times) == 50
            steps.append(dict(run=label, step=i, **step, linear=linear, attention=attention,
                              epilogue=epilogue, warnings=warnings))
        details[label] = dict(**stats, **capture, pins=read_pins(log))
        heads.extend(routes(root, label))
        arrays[label] = np.memmap(root / "post.f32", "<f4", "r", shape=(8, NV + NA))
        for key, t in (("video", arrays[label][-1, :NV]), ("raw_audio", arrays[label][-1, NV:]),
                       ("audio", arrays[label][-1, NV:]/np.float32(4))):
            assert hashlib.sha256(t).hexdigest() == stats[key + "_sha256"]
            (root / (key + ".f32")).write_bytes(t.tobytes())
        print(label, stats["pinned_bytes"], details[label]["pins"]["peak_bytes"], flush=True)
    for a, b in PAIRS:
        for i, (x, y) in enumerate(zip(arrays[a], arrays[b])):
            samples.append(latent(a+"-"+b, i, "video", x[:NV], y[:NV]))
            samples.append(latent(a+"-"+b, i, "audio_raw", x[NV:], y[NV:]))
            samples.append(latent(a+"-"+b, i, "audio_div4", x[NV:]/np.float32(4), y[NV:]/np.float32(4)))
    save("latents.csv", samples)
    save("routes.csv", heads)
    save("steps.csv", steps)
    (OUT / "details.json").write_text(json.dumps(details, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
