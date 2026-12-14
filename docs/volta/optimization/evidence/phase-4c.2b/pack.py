"""Prepare uncentered FP16 representatives and natural FP32 bias for the L0."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import oracle as o
from fixtures import CASES, DATA, D, T, shape, masks

CASES["anchor"] = (1, [("video", 4097)])


def routes(name, scores, sparse):
    if name != "anchor":
        return masks(name, scores, sparse)
    # Controls without sinks. Tile zero dominates; exactly one row in tile 64.
    n = len(scores)
    cols = np.arange(n)
    return {key: np.tile(bits, (n, 1)) for key, bits in
            (("all", cols >= 0), ("first", cols == 0), ("last", cols == n-1),
             ("odd", cols % 2 == 1), ("omit_one", cols != n-1))}


def make_anchor():
    n, h, t = shape("anchor")
    root = DATA / "anchor"
    root.mkdir(exist_ok=True)
    x = np.zeros((3, n, D), np.float32)
    x[0, :, 0] = 8
    x[1, :, 0] = -16
    x[1, :T, 0] = 16
    x[2, :, 0] = 1 + (np.arange(n)//T) % 3
    x[2, :, 1] = np.arange(n)//T / 16
    x.tofile(root/"raw")
    np.pad(x.astype(np.float16), ((0, 0), (0, t*T-n), (0, 0)), constant_values=19).tofile(root/"qkv")
    np.save(root/"logical.npy", np.arange(n, dtype=np.int32)[None])
    control = routes("anchor", np.empty((t, t)), n)
    for key, mask in control.items():
        mask.astype(np.uint8).tofile(root/key)
    (root/"description").write_text(f"{n} {h} " + " ".join(control) + "\n")


def open_array(path, dtype, dims):
    o.require(path.stat().st_size == np.prod(dims) * np.dtype(dtype).itemsize, str(path))
    return np.memmap(path, dtype, "r", shape=dims)


def array_hash(x):
    return hashlib.sha256(memoryview(x)).hexdigest()


def contract(a, k, v, summary, rounded):
    # Independent reference per tile from the original rows, no padding or shared normalizer.
    z = k.astype(float) @ a / np.sqrt(D)
    logmass = np.logaddexp.reduceat(z, np.arange(0, len(z), T))
    p = np.exp(z - np.repeat(logmass, T)[:len(z)])
    value = np.add.reduceat(p[:, None] * v, np.arange(0, len(z), T))
    def error(s):
        sk, sv, bias, _ = s
        delta = sk.astype(float) @ a / np.sqrt(D) + bias - logmass
        return [float(np.max(abs(np.expm1(delta)))), float(np.max(abs(sv-value))),
                float(np.max(abs(np.exp(delta)[:, None] * sv - value)))]
    exact = error(summary)
    o.require(max(exact) < 1e-11, "anchor identity")
    return exact + error(rounded) + [float(np.max(abs(x-y))) for x, y in zip(summary[:3], rounded[:3])]


def generate(name):
    n, h, t = shape(name)
    root = DATA/name
    width = (t+15)//16*16
    raw = open_array(root/"raw", np.float32, (h, 3, n, D))
    gpu = open_array(root/"qkv", np.float16, (3, t*T, h, D))
    logical = np.load(root/"logical.npy")
    modes = (root/"description").read_text().split()[2:]
    _, engine, _, sparse = o.layout(CASES[name][1])
    kv = np.full((2, h, width, D), 19, np.float16)
    bias = np.full((h, width), 100, np.float32)
    maps = {m: open_array(root/m, np.uint8, (h, t, t)) for m in modes}
    bits = {m: np.empty((h, t, (t+31)//32), "<u4") for m in modes}
    errors, cpu_ms = [], 0.
    o.require((gpu[:, n:] == 19).all(), "padding changed")
    for head, (q, k, v) in enumerate(raw):
        o.require(np.array_equal(np.sort(engine[logical[head]]), np.arange(n)), "row map")
        for i, x in enumerate((q, k, v)):
            y, shift, _ = o.operand(x, i != 2)
            o.require(not shift.any() and np.array_equal(y, gpu[i, :n, head]), "unsupported QKV")
        anchor, scores = o.routing(q, k, sparse)
        start = time.perf_counter()
        s = o.summarize(anchor, k, v)
        kv[0, head, :t], kv[1, head, :t], bias[head, :t] = s[:3]
        cpu_ms += (time.perf_counter() - start)*1000
        actual = (*kv[:, head, :t], bias[head, :t], None)
        errors.append(contract(anchor, k, v, s, actual))
        expected = routes(name, scores, sparse)
        o.require(list(expected) == modes, "mode list")
        for mode, mask in expected.items():
            o.require(np.array_equal(mask, maps[mode][head]) and mask.any(1).all(), "mask")
            o.complement(mask)
            bits[mode][head] = o.complement_words(mask)
    kv.tofile(root/"kv")
    bias.tofile(root/"bias")
    for m, words in bits.items():
        words.tofile(root/(m+".bits"))
    labels = "mass64 value64 numerator64 mass16 value16 numerator16 sk_abs sv_abs bias_abs".split()
    return dict(case=name, rows=n, heads=h, tiles=t, width=width, summary_cpu_ms=cpu_ms,
                kv_bytes=kv.nbytes, bias_bytes=bias.nbytes, bitmap_bytes=next(iter(bits.values())).nbytes,
                summary_pad_bytes=h*(width-t)*(4*D+4), bitmap_pad_bits=h*t*(-t % 32),
                kv_sha256=array_hash(kv), bias_sha256=array_hash(bias),
                bitmap_sha256={m: array_hash(a) for m, a in bits.items()},
                maxima=dict(zip(labels, np.max(errors, axis=0).tolist())))


if __name__ == "__main__":
    make_anchor()
    records = []
    for case in CASES:
        records.append(generate(case))
        print(case, records[-1]["summary_cpu_ms"], records[-1]["maxima"], flush=True)
    Path("packed.json").write_text(json.dumps(records, indent=2, allow_nan=False)+"\n")
