"""FP64 local oracles and substitutions on the current upstream activations."""
from pathlib import Path

import numpy as np

from identity import File, checkpoint

model = File(checkpoint)
stems = ["condition_proj"] + [f"token_refiner.blocks.{b}.{name}" for b in range(2)
                              for name in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")]
scale = float(np.float32(1) / np.sqrt(np.float32(128)))
h4 = (1 - 2 * np.fliplr(np.eye(4))) * .5
rotation = np.kron(np.kron(h4, h4), np.kron(h4, h4))


def read(folder, name, dtype="<f4"):
    return np.fromfile(folder / name, dtype)


def linear_data(folder, i):
    stem = stems[i]
    w = model.get(stem + ".weight")
    n, k = w.shape
    x = read(folder, f"l{i}.x").reshape(-1, k)
    if i:
        assert w.dtype == np.int8 and stem + ".bias" not in model.header
        s = model.get(stem + ".weight_scale")
        assert s.shape == (n, 1) and s.dtype == np.float32 and (s > 0).all()
        return x, w, s[:, 0].astype(float), np.zeros(n)
    assert model.header[stem + ".weight"]["dtype"] == "BF16"
    return x, w, np.ones(n), model.get(stem + ".bias").astype(float)


def rotate(x):
    # native/tests/int8_oracle.h::hadamard, applied to unscaled FP32 input in FP64.
    return (x.astype(float).reshape(-1, 256) @ rotation.T).reshape(x.shape)


def product(x, w, s, bias, absolute=False):
    # Use bounded slabs even for the 28672 x 5376 FC1 matrix.
    y = np.empty((len(x), len(w)))
    for first in range(0, len(w), 2048):
        cols = slice(first, first + 2048)
        weight = w[cols].astype(float) * s[cols, None]
        if absolute:
            weight = np.abs(weight)
        y[:, cols] = x @ weight.T + bias[cols]
    return y


def raw(folder, name):
    return [read(folder, name + "." + t).reshape(-1, 56, 128).astype(float).transpose(1, 0, 2)
            for t in "qkv"]


def softmax(score):
    peak = score.max(axis=-1, keepdims=True)
    weights = np.exp(score - peak)
    total = weights.sum(axis=-1, keepdims=True)
    return weights / total, (peak + np.log(total))[..., 0]


def attention(q, k, v):
    score = (q @ k.swapaxes(-1, -2)) * scale
    p, lse = softmax(score)
    return p @ v, lse, score, p


def replace(folder, name):
    arm = folder.name
    key = folder.parent.name
    assert arm in ("first", "linear", "attention", "both")
    if arm == "first" and name != ("l0" if key == "A" else "b0"):
        return "keep"
    base = folder.parent / "diagnostic"
    if name.startswith("l"):
        rows = np.flatnonzero(read(base, name + ".flags", "<u4") & 2)
        if arm == "attention" or not len(rows):
            return "keep"
        i = int(name[1:])
        x, w, s, bias = linear_data(folder, i)
        out = read(folder, name + ".y").reshape(len(x), len(w))
        selected = rotate(x[rows]) if i else x[rows].astype(float)
        out[rows] = product(selected, w, s, bias)
        print("oracle", name, "rows", rows.tolist())
    else:
        if arm == "linear":
            return "keep"
        # All 56 heads in each original diagnostic invocation exceed max |dV| > .001.
        v = raw(base, name)[2]
        hv = read(base, name + ".hv", "<f2").reshape(-1, 56, 128).transpose(1, 0, 2)
        ve = read(base, name + ".ve", "<i4")
        assert np.all(np.abs(v - np.ldexp(hv.astype(float), ve[:, None, None])).max((1, 2)) > .001)
        out = attention(*raw(folder, name))[0].transpose(1, 0, 2).astype("<f4")
        print("oracle", name, "all heads")
    assert np.isfinite(out).all()
    out.tofile(folder / (name + ".replacement"))
    return "load"
