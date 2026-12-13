"""Audit every Refiner linear projection against checkpoint-domain FP64 products."""
import csv
import json
from pathlib import Path

import numpy as np

from oracle import linear_data, model, product, read, rotate, stems


def metrics(value, reference):
    x, y = value.astype(float, copy=False), reference.astype(float, copy=False)
    assert x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all()
    error = np.abs(x - y)
    near = np.abs(y) < .001
    xx, yy, ee = np.sum(x*x), np.sum(y*y), np.sum(error*error)
    return dict(max_abs=float(error.max()), rel=float(np.sqrt(ee/yy)) if yy else None,
                rms=float(np.sqrt(ee/x.size)), cosine=float(np.sum(x*y)/np.sqrt(xx*yy)) if xx*yy else None,
                near_count=int(near.sum()), near_max=float(error[near].max(initial=0)),
                p50_p95_p99=np.percentile(error, [50, 95, 99]).tolist(), nonfinite=0)


def pack_input(x, e, coded):
    # Exact FP32 reduction order of convrot.cuh only for identifying lost channels.
    t = np.ldexp(x, -e[:, None])
    assert not np.any((x != 0) & (t == 0))
    if not coded:
        return t
    z = t.reshape(-1, 4, 4, 4, 4)
    for axis in range(1, 5):
        a, b, c, d = np.split(z, 4, axis=axis)
        total = (a+c) + (b+d) if axis == 2 else (a+b) + (c+d)
        z = total - 2 * np.flip(z, axis=axis)
    return z.reshape(t.shape) * np.float32(.0625)


def audit(folder, i, writer):
    name = f"l{i}"
    x, w, s, bias = linear_data(folder, i)
    y = read(folder, name + ".y").reshape(len(x), len(w))
    e = read(folder, name + ".e", "<i4")
    actual = read(folder, name + ".half", "<f2").reshape(x.shape)
    flags = read(folder, name + ".flags", "<u4")
    assert not read(folder, name + ".columns", "<u4").any()
    assert np.array_equal(e, np.frexp(abs(x).max(axis=1))[1]-11)
    t = pack_input(x, e, i != 0)
    assert actual.tobytes() == t.astype("<f2").tobytes() and np.isfinite(actual).all()
    sub = (abs(actual) < 2**-14) & (actual != 0)
    zero = (actual == 0) & (t != 0)
    bad = abs(actual-t) > abs(t)*np.float32(.001)
    assert np.array_equal(flags, 2*bad.any(axis=1))
    restored = np.ldexp(actual.astype(float), e[:, None])
    exact = rotate(x) if i else x.astype(float)
    fp32 = np.ldexp(t.astype(float), e[:, None])
    if not i:
        ew = np.frexp(abs(w).max(axis=1))[1] - 11
        assert np.array_equal(w, np.ldexp(np.ldexp(w, -ew[:, None]).astype("<f2").astype("<f4"), ew[:, None]))
    ref = product(exact, w, s, bias)
    absolute = product(abs(exact), w, s, np.zeros(len(w)), absolute=True)
    limit = .002*absolute + 1e-6*abs(ref)
    error = abs(y-ref)
    fraction = error / np.maximum(limit, 1e-300)
    packed = product(restored, w, s, bias)
    rel = np.linalg.norm(y-ref, axis=1)/np.linalg.norm(ref, axis=1)
    rows = np.flatnonzero(flags)
    events = []
    for r, c in np.argwhere(bad):
        # Remove just this narrowing error from the exact packed product.
        delta = (restored[r, c] - fp32[r, c]) * w[:, c].astype(float) * s
        events.append(dict(row=int(r), channel=int(c), e=int(e[r]), pre_scale=float(fp32[r, c]),
                           before_half=float(t[r, c]), half=float(actual[r, c]), restored=float(restored[r, c]),
                           relative=float(abs(actual[r, c]-t[r, c])/abs(t[r, c])), subnormal=bool(sub[r, c]),
                           delta_max=float(abs(delta).max()), delta_rel=float(np.linalg.norm(delta)/np.linalg.norm(ref[r])),
                           metrics=metrics(y[r], ref[r])))
    for r in range(len(x)):
        tiny = abs(ref[r]) < .001
        writer.writerow([folder.parent.name, name, r, int(flags[r]), int(e[r]), float(2.**-e[r]),
                         np.max(abs(x[r])), abs(x[r][x[r]!=0]).min(), int(sub[r].sum()), int(zero[r].sum()),
                         int(bad[r].sum()), *[f"{v:.10g}" for v in (
                             rel[r], error[r].max(), np.sqrt(np.mean(error[r]**2)),
                             np.sum(y[r]*ref[r]) / (np.linalg.norm(y[r].astype(float))*np.linalg.norm(ref[r])),
                             error[r, tiny].max(initial=0), fraction[r].max())]])
    entry = dict(stem=stems[i], shape=[len(x), len(w), x.shape[1]], weight_dtype=model.header[stems[i]+".weight"]["dtype"],
                 scale_minmax=[float(s.min()), float(s.max())], input_elements=x.size, peak=float(abs(x).max()),
                 min_nonzero=float(abs(x[x != 0]).min()), exponent_minmax=[int(e.min()), int(e.max())],
                 subnormal=int(sub.sum()), rounded_to_zero=int(zero.sum()), overflow=0, weight_flags=0,
                 loss=int(bad.sum()), rate=float(bad.mean()), events=events, max_cell_ratio=float(fraction.max()),
                 cell_failures=int((error > limit).sum()), worst_row_rel=float(rel.max()), worst_row=int(rel.argmax()),
                 row_failures=np.flatnonzero(rel > .004).tolist(), raw=metrics(y, ref),
                 packed_vs_raw=metrics(packed, ref), native_vs_packed=metrics(y, packed))
    entry["pass_local"] = not entry["cell_failures"] and not entry["row_failures"] and entry["raw"]["rel"] <= .002
    if len(rows):
        entry["flagged"] = metrics(y[rows], ref[rows])
        entry["clean"] = metrics(y[flags == 0], ref[flags == 0])
    print(folder, name, entry["loss"], entry["raw"]["rel"], entry["worst_row_rel"], entry["max_cell_ratio"], flush=True)
    return entry


if __name__ == "__main__":
    with Path("linear-rows.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("fixture op row flags e pack_scale peak min_nonzero subnormal zero loss rel max_abs rms cosine near_max cell_ratio".split())
        data = {key: [audit(Path(key, "diagnostic"), i, writer) for i in range(9)] for key in "AB"}
    Path("linear.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
