"""Offline CPU inputs. Keep the entire data directory private on sweet."""
import json
import os
from pathlib import Path

import numpy as np
import oracle as o
from pack import CASES, DATA, D, T, array_hash, open_array, routes, shape
from quality import TARGETS, histogram

PREV = Path(os.environ["PREV"])
OLD = Path(os.environ["E"])/"phase-4c.2b"
FULL = shape("full")[0]
PERF = ["full", "v", "qk", "mixed", "clean"]


def representative_shift(sk):
    peak = abs(sk).max(axis=-1)
    return np.where((peak > 32) | ((peak > 0) & (peak < 2**-10)), np.frexp(peak)[1]-5, 0)


def real(target):
    name = "-".join(map(str, target))
    path = PREV/"private"
    ref = json.loads((OLD/"quality.json").read_text())["heads"][TARGETS.index(target)]
    o.require(tuple(ref[k] for k in ("step", "block", "head")) == target, "capture ID")
    raw = open_array(path/(name+".fp32"), "<f4", (3, FULL, D))
    ex = open_array(path/(name+".i32"), "<i4", (2*FULL+1,))
    rows = np.load(path/(name+".rows.npy"))
    logical, mapped, qe, ke = rows.T
    _, engine, _, _ = o.layout(CASES["full"][1])
    o.require(array_hash(rows) == ref["row_sha256"] and
              np.array_equal(np.sort(mapped), np.arange(FULL)) and
              np.array_equal(engine[logical], mapped), "row map")
    for i, col in enumerate((qe, ke)):
        o.require(np.array_equal(ex[i*FULL+mapped], col), "staged exponent")
    o.require(histogram(qe) == ref["qe"] and histogram(ke) == ref["ke"] and
              ex[-1] == ref["ve"], "exponent distribution")
    for i, x in enumerate(raw):
        o.require(np.array_equal(o.operand(x, i < 2)[1].ravel(), ex[i*FULL:(i+1)*FULL]),
                  "captured exponent")
    return name, raw[:, mapped][None], logical[None]


def boundary():
    raw = np.random.default_rng(703033).uniform(-.125, .125, (8, 3, 129, D)).astype("f")
    # A, B, Q-only, K-only, D, KS-only, threshold neighbours, subnormal V.
    raw[1, 2] *= 1024
    raw[2, 0, ::2] *= 512
    raw[3, 1, ::2] *= 512
    raw[4, :2, ::2] *= 512
    raw[4, :2, 1::2] /= 2**16
    raw[4, 2] /= 2**16
    raw[5, :2] = 0
    raw[5, 0, :, 1] = 1
    raw[5, 1, :, 0] = 1
    raw[5, 1, 1:128:2, 0] = -1 + 2**-14
    for i, value in enumerate((np.float32(32), np.float32(2**-10))):
        for j, x in enumerate((np.nextafter(value, np.float32(0)), value,
                               np.nextafter(value, np.float32(np.inf)))):
            raw[6, 0, 3*i+j] = -0.
            raw[6, 0, 3*i+j, 0] = x
    raw[7, 2] = np.nextafter(np.float32(0), np.float32(1))
    raw[7, 2, :, 1::2] *= -1
    return raw


def generate(name, raw, logical, base, modes):
    h, _, n, _ = raw.shape
    t = (n+T-1)//T
    w = (t+15)//16*16
    root = DATA/name
    root.mkdir(exist_ok=True)
    sparse = o.layout(CASES[base][1])[3]
    np.save(root/"logical.npy", logical)
    fp = np.memmap(root/"fp", "<f4", "w+", shape=(3, n, h, D))
    # Q, K, V, KS. Padding is excluded from all peak reductions.
    ex = np.zeros(2*n*h+h+h*w, "<i4")
    kv = np.full((2, h, w, D), np.nan, "<f8")
    bias = np.full((h, w), np.nan, "<f8")
    masks = {m: np.empty((h, t, t), bool) for m in modes}
    kinds = []
    for head in range(h):
        x = raw[head].copy()
        kind = ["full", "v", "qk", "both"][head%4] if name == "mixed" else name
        if kind in ("v", "both"):
            x[2] *= 32
        if kind in ("qk", "both"):
            x[0] *= 32
            x[1] /= 32
        if kind == "pair":
            x[0] *= 2**14
            x[1] /= 2**14
        if kind in ("clean", "positive"):
            x = np.rint(x*2)/64
            if kind == "positive":
                x[2] += .5
        fp[:, :, head] = x
        q, k, v = x.astype(float)
        eq, ek, ev = [o.operand(y, i != 2)[1].ravel() for i, y in enumerate(x)]
        ex[head:n*h:h] = eq
        ex[n*h+head:2*n*h:h] = ek
        ex[2*n*h+head] = ev.item()
        anchor, scores = o.routing(q, k, sparse)
        sk, sv, b, _ = o.summarize(anchor, k, v)
        es = representative_shift(sk)
        ex[(2*n+1)*h+head*w:][:t] = es
        kv[0, head, :t], kv[1, head, :t], bias[head, :t] = sk, sv, b
        chosen = routes(base, scores, sparse)
        for mode in modes:
            mask = chosen[mode]
            masks[mode][head] = mask
            o.complement(mask)
            if mode.startswith("p"):
                o.require(mask[sparse//T:].all() and mask[:, sparse//T:].all(), "sink")
        kinds.append(dict(q=int(np.count_nonzero(eq)), k=int(np.count_nonzero(ek)),
                          v=int(ev.item()), ks=int(np.count_nonzero(es))))
    if name in CASES and name != "boundary":
        prev = PREV/"data"/name
        for m, mask in masks.items():
            o.require(np.array_equal(mask, open_array(prev/m, "u1", mask.shape)), "old mask")
        o.require(not ex.any(), "unexpected scale in legacy case")
        for f, a, dtype in (("kv", kv, "<f2"), ("bias", bias, "<f4")):
            old = open_array(prev/f, dtype, a.shape)
            sliced = (slice(None), slice(None), slice(t)) if a.ndim == 4 else (slice(None), slice(t))
            o.require(np.array_equal(a[sliced].astype(dtype), old[sliced]), "legacy summary")
    for m, mask in masks.items():
        mask.tofile(root/m)
        np.stack([o.complement_words(x) for x in mask]).tofile(root/(m+".bits"))
    (root/"description").write_text(f"{n} {h} "+" ".join(modes)+"\n")
    ex.tofile(root/"expected")
    kv.tofile(root/"kv64")
    bias.tofile(root/"bias64")
    fp.flush()
    return dict(name=name, base=base, rows=n, heads=h, modes=modes, kinds=kinds)


def build():
    DATA.mkdir(exist_ok=True)
    for name in [*CASES, *PERF[1:]]:
        base = name if name in CASES else "full"
        root = PREV/"data"/base
        n, h, _ = shape(base)
        raw = open_array(root/"raw", "<f4", (h, 3, n, D))
        modes = (root/"description").read_text().split()[2:] if name in CASES else ["p20"]
        yield generate(name, raw, np.load(root/"logical.npy"), base, modes)
    yield generate("boundary", boundary(), np.tile(np.arange(129), (8, 1)), "129", ["single", "all"])
    for target in TARGETS:
        name, raw, logical = real(target)
        yield generate(name, raw, logical, "full", ["p20"])


if __name__ == "__main__":
    records = []
    for r in build():
        print(r["name"], r["modes"], flush=True)
        records.append(r)
    Path("cases.json").write_text(json.dumps(records, indent=2)+"\n")
