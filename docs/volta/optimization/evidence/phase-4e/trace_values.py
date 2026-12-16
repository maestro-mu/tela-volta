"""Extract V launches from the private nvprof traces after collect.py details."""
from collections import Counter
import csv
import hashlib
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path.cwd()))
from timings import read_activities

out = Path("public")
previous = Path(sys.argv[1])
with (out / "latents.csv").open("w") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["run", "step", "video_sha256", "raw_audio_sha256", "bytes_compared", "different_bytes"])
    video = 30240 * 96 * 4
    stride = video + 470 * 32 * 4
    for run in ("AK", "BK", "CK"):
        actual = (Path("profiles") / run / "post.f32").read_bytes()
        expected = (previous / run / "post.f32").read_bytes()
        assert len(actual) == 8 * stride and actual == expected
        for step in range(8):
            frame = actual[step*stride:(step+1)*stride]
            writer.writerow([run, step, hashlib.sha256(frame[:video]).hexdigest(),
                             hashlib.sha256(frame[video:]).hexdigest(), stride, 0])
for clip in Path("run").glob("[ABC][LDKS][123].mp4"):
    assert clip.read_bytes() == (previous.parent / "run" / (clip.name[0] + "K1.mp4")).read_bytes()

with (out / "blocks.csv").open() as f:
    blocks = list(csv.DictReader(f))

with (out / "launches.csv").open("w") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["run", "step", "block", "route", "peaks_us", "scale_us", "pack_us"])
    for run in ("AK", "BK", "CK"):
        with sqlite3.connect(f"file:profiles/{run}/clip.nvvp?mode=ro", uri=True) as db:
            db.row_factory = sqlite3.Row
            _, kernels, _, _, events = read_activities(db)
        counts = Counter(i for _, i, _ in events)
        loop = [t for t, i, _ in events if counts[i] == 8]
        assert len(loop) == 59 * 8
        names = ("value_peaks", "value_scale", "pack_v")
        values = [k for k in kernels if loop[0] <= k.start < loop[-1]
                  and k.name.startswith("attn::compat::")
                  and k.name.split("<")[0].split("::")[-1] in (*names, "quantize_values")]
        rows = [r for r in blocks if r["run"] == run]
        assert len(values) == 1200 and len(rows) == 400
        for i, r in enumerate(rows):
            dense = r["route"] == "dense"
            grids = [(242, 56, 1), (56, 1, 1), (242, 56, 1)] if dense else [(128, 56, 1), (56, 1, 1), (30950, 56, 1)]
            prefix = "attn::compat::" if dense else "attn::compat::rb::"
            triplet = values[3*i:3*i+3]
            assert len({k.launch[-1] for k in triplet}) == 1
            assert all(a.end <= b.start for a, b in zip(triplet, triplet[1:]))
            offset = int(r["step"])*59 + 2 + int(r["block"])
            for k, name, grid in zip(triplet, names, grids):
                assert loop[offset] <= k.start < k.end <= loop[offset+1]
                assert k.name.split("<")[0] == prefix + name
                assert k.launch[:6] == (*grid, 128, 1, 1)
            elapsed = [(k.end-k.start)/1000 for k in triplet]
            assert abs(sum(elapsed)/1000 - float(r["scale_v_ms"])) < 1e-8
            writer.writerow([run, r["step"], r["block"], r["route"], *elapsed])


def decoder(profile):
    with sqlite3.connect(f"file:{profile}/clip.nvvp?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        _, kernels, _, _, _ = read_activities(db)
    start = next(k.start for k in kernels if "vae::denorm_pack_tiles_kernel" in k.name)
    end = next(k.end for k in reversed(kernels) if "vae::finalize_frames_kernel" in k.name)
    selected = [k for k in kernels if start <= k.start < end and k.name.startswith("attn::compat::")]
    counts, times = Counter(), Counter()
    for k in selected:
        name = k.name.split("<")[0].split("::")[-1]
        counts[name] += 1
        times[name] += k.end - k.start
    assert counts["value_peaks"] == counts["value_scale"] == counts["pack_v"]
    assert counts["quantize_values"] + counts["pack_v"] == counts["finish"] > 0
    ns = sum(times[k] for k in ("quantize_values", "value_peaks", "value_scale", "pack_v"))
    return counts["quantize_values"], counts["pack_v"], ns / 1e6, sum(times.values()) / 1e6


with (out / "decoder.csv").open("w") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["phase", "run", "serial", "tiled", "values_ms", "attention_ms"])
    for run in ("AK", "BK", "CK"):
        for phase, root in (("4D.4", previous), ("4E", Path("profiles"))):
            writer.writerow([phase, run, *decoder(root / run)])
