"""Phase 0B-5. CPU-only comparison of three stored short runs."""
import json
import os
from pathlib import Path
import time

import numpy as np

from analysis import distance, stats
import convert as v
from inputs import public, sha
from oracle import reference
from w4_all import FINAL
from w4_screen import OUT, read_csv, save_csv, save_json
from w4_short import PAST, SHORT, SHAPE, SPLIT

FOLDERS = [*PAST, SHORT]
PAIRS = (("old_w8", 1, 0), ("new_w8", 2, 0), ("new_old", 2, 1))
NAMES = ("w8", "old", "new")


def summary(x, y):
    m = distance(x, y)
    a, b = x.astype(float), y.astype(float)
    return dict(**m, sum_sq=float((a*a).sum()), ref_sq=float((b*b).sum()),
                diff_sq=float(((a-b)**2).sum()), dot=float((a*b).sum()))


def check(row, saved):
    for k in ("rel", "cos", "maximum", "rms_ratio"):
        np.testing.assert_allclose(row[k], float(saved[k]), atol=1e-13, rtol=1e-12)


def latents():
    data = [np.fromfile(f/"post.f32", "<f4").reshape(8, 42688) for f in FOLDERS]
    saved = {(int(r["step"]), r["modality"]): r for r in read_csv(public/"short_boat-latent.csv")}
    rows = []
    for step in range(8):
        for name, sl in SPLIT.items():
            for pair, x, y in PAIRS:
                m = summary(data[x][step, sl], data[y][step, sl])
                if x == 1:
                    check(m, saved[step, name])
                rows.append(dict(pair=pair, step=step, modality=name, **m,
                                 decoded_scale_max=m["maximum"]/(4 if name == "audio" else 1)))
                if step == 7:
                    print(name, pair, m["rel"], m["cos"], m["maximum"], m["rms_ratio"], flush=True)
    save_csv(OUT/"latent.csv", rows)


def hidden():
    states = [np.memmap(f/"hidden.f32", "<f4", "r").reshape(SHAPE) for f in FOLDERS]
    saved = {(int(r["step"]), int(r["block"])): r for r in read_csv(public/"short_boat-hidden.csv")}
    rows = []
    for step in range(8):
        for block in range(50):
            for pair, x, y in PAIRS:
                m = distance(states[x][step, block], states[y][step, block])
                if x == 1:
                    check(m, saved[step, block])
                rows.append(dict(step=step, block=block, pair=pair, **m))
    save_csv(OUT/"hidden.csv", rows)


def segments():
    # 4F.1c layout::regroup, T2VA without conditioning. Verify against the full-row norm.
    sizes = {r[0]: int(r[1]) for r in stats(SHORT)[0]["inputs"]}
    assert (sizes["text"], sizes["audio"], sizes["video"], sizes["cond_video"]) == (91*5120, 74*32, 420*96, 0)
    cuts = dict(text=slice(0, 91), audio=slice(91, 165), video=slice(165, 585))
    states = [np.memmap(f/"hidden.f32", "<f4", "r").reshape(SHAPE) for f in FOLDERS]
    rows = []
    for step in range(8):
        for block in (36, 37, 38, 39, 40, 48, 49):
            for pair, x, y in PAIRS[:2]:
                for name, span in cuts.items():
                    m = summary(states[x][step, block, span], states[y][step, block, span])
                    rows.append(dict(step=step, block=block, pair=pair, segment=name, **m))
    save_csv(OUT/"segments.csv", rows)


def block38():
    # Old runs saved projection INPUT samples, not projected outputs. Decode
    # all columns on each run's own sampled inputs using the independent oracle.
    i = 153
    n, k = v.shapes[i]
    assert v.stems[i] == "blocks.38.attn.out_proj"
    widths = [8*width for _, width in v.shapes]
    start = sum(widths[:i])
    outputs, gates = [np.memmap(SHORT/f"{s}38.f32", "<f4", "r").reshape(8, 585, n)
                      for s in ("out", "gate")]
    assert np.isfinite(outputs).all() and np.isfinite(gates).all()
    rows = []
    for name, folder, model in zip(NAMES, FOLDERS, (v.source, v.packed, FINAL)):
        data = np.memmap(folder/"samples.f32", "<f4", "r").reshape(8, sum(widths))
        x = data[:, start:start+widths[i]].reshape(64, k)
        if name == "w8":
            w, scale, _ = v.arrays(i)
            tensors = (x, w, scale[:, 0], None, None, None, None)
        else:
            tensors = (x, *(v.tensor(model, v.stems[i]+"."+s) for s in v.parts), None)
        y = np.concatenate([reference(tensors, np.arange(64), np.arange(c, min(c+512, n)))[0]
                            for c in range(0, n, 512)], axis=1).reshape(8, 8, n)
        assert np.isfinite(y).all()
        ops = [r for r in read_csv(folder/"ops.csv") if r["block"] == "38" and r["operation"] == "out"]
        assert [int(r["step"]) for r in ops] == list(range(8))
        for step, op in enumerate(ops):
            real = name == "new"
            sampled = outputs[step, 584*np.arange(8)//7] if real else None
            rows.append(dict(step=step, model=name, input_peak=float(op["max_abs"]),
                             sample_fp64_peak=float(abs(y[step]).max()),
                             sample_cuda_peak=float(abs(sampled).max()) if real else None,
                             sample_cuda_oracle_rel=distance(sampled, y[step])["rel"] if real else None,
                             full_cuda_peak=float(abs(outputs[step]).max()) if real else None,
                             post_gate_peak=float(abs(gates[step]).max()) if real else None))
    save_csv(OUT/"block38.csv", rows)


def validate():
    info, ops = zip(*(stats(f) for f in FOLDERS))
    old = json.loads((public/"short_boat-stats.json").read_text())
    assert info[0] == old["w8"] and info[1] == old["w4"]
    assert info[0]["inputs"] == info[1]["inputs"] == info[2]["inputs"]
    for k in ("rows", "weight_bytes", "weight_transfer_bytes", "spark_hits", "spark_misses"):
        assert info[1]["metrics"][k] == info[2]["metrics"][k]
    assert info[2]["metrics"]["audio_scale"] == 4
    assert ops[0].keys() == ops[1].keys() == ops[2].keys()
    flags = []
    for key in ops[0]:
        w8, a, b = (op[key] for op in ops)
        if w8 or a or b:
            step, block, operation, chunk = key
            flags.append(dict(step=step, block=block, operation=operation, chunk=chunk, w8=w8, old=a, new=b,
                              added_old=b & ~a, removed_old=a & ~b, added_w8=b & ~w8))
    save_csv(OUT/"warnings.csv", flags)
    files = {p.name: sha(p) for p in SHORT.glob("*.f32")}
    save_json(OUT/"run.json", dict(request_matches=True, status=info[2]["steps"], metrics=info[2]["metrics"],
                                  files=files, ops=sha(SHORT/"ops.csv"), status_count=len(ops[2])))
    print("added vs old", sum(bool(r["added_old"]) for r in flags), "removed",
          sum(bool(r["removed_old"]) for r in flags), flush=True)


def compare():
    start = time.perf_counter()
    validate()
    latents()
    block38()
    os.environ["REVIEW"] = str(Path.cwd())
    from media import inspect
    data = {name: inspect(folder/"short.mp4", short=True) for name, folder in zip(NAMES, FOLDERS)}
    prior = json.loads((public/"short.json").read_text())
    for name, folder in zip(NAMES, PAST):
        for k in ("sha256", "rgb", "pcm"):
            assert data[name][k] == prior[folder.name][k]
    save_json(OUT/"media.json", data)
    hidden()
    segments()
    print("CPU comparison seconds", time.perf_counter()-start)


if __name__ == "__main__":
    compare()
