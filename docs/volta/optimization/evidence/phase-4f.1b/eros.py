"""One block only. Use saved, permitted fixtures. Keep source and intermediate weights local."""
import json
import sys
import numpy as np
from oracle import C, H, G, R, bf, real, rotate, decode
from schema import model, packed, stems, parts, tensor
from experiment import invoke


def relative(x, ref):
    delta = x.astype(np.float64) - ref
    return dict(rel=float(np.linalg.norm(delta) / np.linalg.norm(ref)), maximum=float(abs(delta).max()))


def original(stem):
    config = json.loads(tensor(model, stem+".comfy_quant").tobytes())
    assert config == dict(format="int8_tensorwise", convrot=True, convrot_groupsize=256)
    weights = tensor(model, stem+".weight")
    scales = tensor(model, stem+".weight_scale")
    assert scales.shape == (len(weights), 1) and np.all(np.isfinite(scales) & (scales > 0))
    return weights, scales.astype(np.float64)


def convert(i, x):
    stem = stems[i]
    q, sc = original(stem)
    n, k = q.shape
    target = rotate(q * sc, C.T)
    rms = np.sqrt(np.mean(x*x, axis=0))
    ratio = np.maximum(rms, 1.e-8) / np.maximum(abs(target).max(axis=0), 1.e-8)
    smooth = real(bf(np.clip(np.sqrt(ratio / np.median(ratio)), .25, 4.)))
    w = target * smooth
    rng = np.random.default_rng(70410 + i)
    a = w @ rng.standard_normal((k, R+16))
    for _ in range(2):
        a = w @ (w.T @ np.linalg.qr(a, mode="reduced")[0])
    basis = np.linalg.qr(a, mode="reduced")[0]
    u, s, v = np.linalg.svd(basis.T @ w, full_matrices=False)
    up, down = bf((basis @ u[:, :R])*s[:R]), bf(v[:R])
    w -= real(up) @ real(down)
    raw = rotate(w, H).reshape(n, -1, G)
    scale = np.maximum(raw.max(2)/7, -raw.min(2)/8).clip(2.**-24, 65504).astype(np.float16)
    codes = np.rint(raw / scale[:, :, None]).clip(-8, 7).astype(np.int8).reshape(n, k) & 15
    pairs = (codes[:, ::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
    for name, value in zip(parts, (pairs, scale, bf(smooth), down, up)):
        tensor(packed, stem+"."+name, "r+")[:] = value
    reconstructed = (rotate(decode(pairs, scale), H.T) + real(up) @ real(down)) / smooth
    return relative(reconstructed, target)


def layer(i, x, four):
    stem = stems[i]
    if not four:
        q, sc = original(stem)
        return (rotate(x, C) @ q.astype(np.float64).T) * sc.T
    q, scale, sm, d, u = [tensor(packed, stem+"."+suffix) for suffix in parts]
    z = x / real(sm)
    return rotate(z, H) @ decode(q, scale).T + (z @ real(d).T) @ real(u).T


def projection(i, x):
    # Round once for both FP64 references and the production Linear.
    inp = np.ascontiguousarray(x, dtype=np.float32)
    x = inp.astype(np.float64)
    metrics = {"weight": convert(i, x)}
    tensors = [inp] + [tensor(packed, stems[i]+"."+s) for s in parts] + [None]
    ref = layer(i, x, True)
    old = layer(i, x, False)
    metrics["requant"] = relative(ref, old)
    def check(t, y):
        m = relative(y, ref)
        assert np.isfinite(y).all() and m["rel"] < .001, m
        return m
    result = invoke(tensors, 15, check=check)
    metrics.update(implementation=dict(rel=result["rel"], maximum=result["maximum"]),
                   graph=result["graph_bit_exact"], status=result["status"],
                   median_ms=float(np.median(np.array(result["ms"])[:, -1])))
    print(stems[i], metrics, flush=True)
    return metrics


def block(m, four, calibrate=False):
    prefix = str(m) + ("-w4-" if four else "-w8-")
    def load(name, dtype=np.float32):
        return np.fromfile(prefix + name, dtype)
    h = load("input").reshape(m, 5376).astype(np.float64)
    ada = load("ada").reshape(-1, 6, 5376)[load("map", np.int32)].astype(np.float64)
    rope = real(load("rope", np.uint16)).reshape(m, 1, 48, 4)
    def norm(x, name):
        w = real(tensor(model, "blocks.0."+name+".weight"))
        return x / np.sqrt((x*x).mean(-1, keepdims=True) + np.float32(1e-5)) * w
    def ada_norm(i):
        return norm(h, "norm"+str(i+1)) * (1+ada[:, 3*i+1]) + ada[:, 3*i]
    metrics = {}
    def project(i, x):
        if calibrate:
            metrics[stems[i]] = projection(i, x)
        return layer(i, x, four)
    q, k, v = project(0, ada_norm(0)).reshape(m, 3, 56, 128).transpose(1, 0, 2, 3)
    def rotated(x, name):
        x = norm(x, "attn."+name+"_norm")
        a, b = x[..., :48].copy(), x[..., 48:96].copy()
        x[..., :48] = a*rope[..., 0] + b*rope[..., 1]
        x[..., 48:96] = a*rope[..., 2] + b*rope[..., 3]
        return x.transpose(1, 0, 2)
    logits = (rotated(q, "q") @ rotated(k, "k").swapaxes(1,2)) * np.float32(1/np.sqrt(128))
    logits -= logits.max(2, keepdims=True)
    np.exp(logits, out=logits)
    logits /= logits.sum(2, keepdims=True)
    attn = (logits @ v.transpose(1,0,2)).transpose(1,0,2).reshape(m, -1)
    del logits
    h += ada[:, 2] * project(1, attn)
    gate, value = np.split(project(2, ada_norm(1)), 2, axis=1)
    h += ada[:, 5] * project(3, gate / (1+np.exp(-gate)) * value)
    if calibrate:
        with open("projections.json", "w") as f:
            json.dump(metrics, f, indent=2)
    output = load("output").reshape(h.shape)
    err = relative(output, h)
    assert np.isfinite(output).all() and err["rel"] < .005, err
    return output, h, err


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1] == "convert":
        block(102, False, True)
    else:
        summary = {}
        for m in [102, 734]:
            for name in ("map", "input", "rope", "ada"):
                assert open(f"{m}-w4-{name}", "rb").read() == open(f"{m}-w8-{name}", "rb").read()
            old, baseline, err8 = block(m, False)
            actual, ref, err4 = block(m, True)
            summary[m] = dict(w8_implementation=err8, w4_implementation=err4, requant=relative(ref, baseline),
                              combined=relative(actual, old), count=actual.size)
            print(m, summary[m], flush=True)
        with open("blocks.json", "w") as f:
            json.dump(summary, f, indent=2)
