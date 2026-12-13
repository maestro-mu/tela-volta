"""Trace the fixed top ten through both real tile trajectories and their linear projections."""
import json

import numpy as np
import torch
import torch.nn.functional as F

from common import (digest, external, join, mean, metrics, native, normalize, params,
                    refs, save, std, tmp)

target = refs["comfy"].get_tensor
y, x = 2, 6


def pair(a, b):
    return dict(native=float(a), comfy=float(b), delta=float(a) - float(b))


def spatial(a, b):
    d = a.astype(np.float64) - b
    e = d ** 2
    u = e[:, 0, y, x]
    k = int(u.argmax())
    return dict(metrics=metrics(a, b), site_sse_fraction=float(u.sum() / e.sum()),
                site_max_channel=k, site_max=pair(a[k, 0, y, x], b[k, 0, y, x]),
                site_l2=float(np.sqrt(u.sum())))


def norm_site(x0, x1, a, b, key):
    gamma, beta = (t.double().numpy() for t in params(key))
    ch = spatial(a, b)["site_max_channel"]
    width = len(a) // 32
    group = ch // width
    point = (ch, 0, y, x)
    values = []
    for data in (x0, x1):
        v = data[group*width:(group+1)*width].astype(float)
        mu, var = v.mean(), v.var()
        r = 1 / np.sqrt(var + 1e-6)
        t = (float(data[point]) - mu) * r * gamma[ch] + beta[ch]
        values.append(dict(mean=mu, variance=var, rstd=r, affine=t, silu=t/(1+np.exp(-t))))
    return dict(channel=ch, group=group, gamma=gamma[ch], beta=beta[ch], input=pair(x0[point], x1[point]),
                actual_activation=pair(a[point], b[point]), fp64_on_each_input=values,
                fp64_silu_delta=values[0]["silu"] - values[1]["silu"])


def projection(w, a, b, out_a, out_b, skip_a=None, skip_b=None):
    # Split Δoutput into exact FP64 Σ(w·Δinput), skip, and the remainder from both implementations.
    k = spatial(out_a, out_b)["site_max_channel"]
    weight = w[k, :, -1].double().numpy()
    region = np.s_[:, 0, y-1:y+2, x-1:x+2]
    terms = weight * (a[region].astype(float) - b[region])
    p = (k, 0, y, x)
    skip = float(skip_a[p]) - float(skip_b[p]) if skip_a is not None else 0.
    peak = np.unravel_index(abs(terms).argmax(), terms.shape)
    delta = float(out_a[p]) - float(out_b[p])
    return dict(output_channel=k, delta=delta, skip=skip, spatial_sum=terms.sum(axis=0).tolist(),
                total=terms.sum(), center=terms[:, 1, 1].sum(), peak_crs=list(map(int, peak)),
                peak_term=terms[peak], remainder=delta-skip-terms.sum())


@torch.inference_mode()
def propagation():
    stages = {}
    inputs, acts = [], []
    for i in range(5):
        key = f"encoder.down.5.block.{i//2}.conv{i%2+1}" if i < 4 else "encoder.conv_out"
        norm = key.replace("conv", "norm")
        tensors = []
        for name, tag, size in (("input", "x", 0), ("prepared", "act", 1)):
            a = np.fromfile(tmp / (key+"."+name), np.float16)
            a = a.reshape(12+2*size, 16+2*size, -1).transpose(2, 0, 1)[:, None, size:size+12, size:size+16]
            b = np.fromfile(tmp / f"comfy.{45+i}.{tag}", np.float16).reshape(a.shape)
            tensors.append((a, b))
        (n, c), (u, v) = tensors
        assert digest(external(torch.from_numpy(c), norm)[1].numpy()) == digest(v)
        inputs.append((n, c))
        acts.append((u, v))
        stages[key] = dict(input=spatial(n, c), prepared=spatial(u, v),
                           sensitivity=norm_site(n, c, u, v, norm), external_replay_exact=True)
    for i, name in ((0, "down4.block1"), (2, "down5.block0"), (4, "down5.block1")):
        key = "tile1." + name
        assert digest(inputs[i][0]) == digest(native(key)) and digest(inputs[i][1]) == digest(target(key))
    for i, key in enumerate(stages):
        if i < 2:
            continue
        out = inputs[i+1] if i < 4 else (native("tile1.conv_out"), target("tile1.conv_out"))
        skip = inputs[2] if i == 3 else (None, None)
        stages[key]["projection"] = projection(params(key)[0], *acts[i], *out, *skip)
    for name in ("conv_out", "quant_conv"):
        stages[name] = spatial(native("tile1."+name), target("tile1."+name))
    return stages


def top_trace(n, c):
    diff = n.astype(float) - c
    e = diff.ravel() ** 2
    order = e.argsort()[::-1]
    weights, bias = (p.double().numpy() for p in params("quant_conv"))
    weights = weights.reshape(48, 48)
    vectors, records = [], []
    for tile, col in enumerate((10, 6)):
        key = f"tile{tile}.conv_out"
        a, b = (get(key)[:, 0, y, col].astype(float) for get in (native, target))
        vectors.append(dict(tile=tile, y=y, x=col, native=a.tolist(), comfy=b.tolist()))
    for index in order[:10]:
        pt = tuple(map(int, np.unravel_index(index, diff.shape)))
        _, k, t, row, col = pt
        assert t == 0 and row == y and col == 10
        tiles = []
        for i, v in enumerate(vectors):
            a, b = (np.array(v[j]) for j in ("native", "comfy"))
            key = f"tile{i}.quant_conv"
            qn, qc = (get(key)[k, t, row, v["x"]] for get in (native, target))
            terms = (a-b)*weights[k]
            j = int(abs(terms).argmax())
            q = pair(qn, qc)
            tiles.append(dict(tile=i, x=v["x"], weight=0.5, quant_fp16=q,
                              quant_fp64=pair(a @ weights[k]+bias[k], b @ weights[k]+bias[k]),
                              projected_delta=terms.sum(), local_remainder=q["delta"]-terms.sum(),
                              largest_input=j, largest_term=terms[j]))
        before = [sum(0.5*p["quant_fp16"][tag] for p in tiles) for tag in ("native", "comfy")]
        joined = [get("joined")[pt[1:]] for get in (native, target)]
        records.append(dict(index=pt, sse_fraction=e[index]/e.sum(), tiles=tiles,
                            blend_exact=pair(*before), joined_fp16=pair(*joined),
                            mean=float(mean[k].item()), std=float(std[k].item()), latent=pair(n[pt], c[pt]),
                            fp64=float(refs["fp64"].get_tensor("latent")[pt]),
                            trials={s:float(np.fromfile(tmp/f"{s}.latent", np.float32)[index]) for s in "ABCDHSTE"}))
    return dict(fraction={i:e[order[:i]].sum()/e.sum() for i in (1, 10, 100)}, sse=e.sum(),
                site_fraction=(diff[0, :, 0, 2, 10]**2).sum()/e.sum(), conv_out_fp16=vectors, top=records)


def stitch(n, c):
    results = {}
    qn, qc = [(get("tile0.quant_conv"), get("tile1.quant_conv")) for get in (native, target)]
    div = lambda j: ((j[:24].astype(np.float32)-mean)/std)[None]
    for tag, q in (("native", qn), ("comfy", qc), ("native_left", (qn[0],qc[1])), ("native_right", (qc[0],qn[1]))):
        full = join(*q, np.float32)
        j = full.astype(np.float16)
        h = join(*q, np.float16)
        if tag == "comfy":
            assert digest(h) == digest(target("joined")) and digest(div(h)) == digest(c)
        if tag == "native":
            assert digest(j) == digest(native("joined")) and digest(normalize(j)) == digest(n)
        results[tag] = dict(half_join_vs_float_join=metrics(h, j), without_store_vs_store=metrics(full, j),
                            normalization_only=metrics(div(j), normalize(j)),
                            blend_only=metrics(normalize(h), normalize(j)),
                            final_vs_comfy={key: metrics(a, c) for key, a in (
                                ("tela", normalize(j)), ("half_blend", normalize(h)),
                                ("division", div(j)), ("external", div(h)))})
    return results


if __name__ == "__main__":
    n, c = native("latent"), target("latent")
    save("propagation.json", propagation())
    save("points.json", top_trace(n, c))
    save("stitch.json", stitch(n, c))
    print("right five norm replays, both join and normalization reconstructions exact")
