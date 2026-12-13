"""Retain rounding.py traversal and upstream FP64 tap sums. Change only specified boundaries."""
import sys

import numpy as np
import torch

from common import (correlate, digest, external, join, limits, metrics, native, normalize, params,
                    refs, save, tela, tmp, vae)


def simulate(tile, mode, host_math):
    layers = {}
    prefix = f"tile{tile}."

    def tap(name, x):
        key = prefix + name
        a = x.contiguous().numpy()
        assert np.isfinite(a).all() and a.dtype == np.float16
        layers[key] = dict(sha256=digest(a), vs_comfy=metrics(a, refs["comfy"].get_tensor(key)),
                           vs_native=metrics(a, native(key)))
        if name in ("down5.block1", "conv_out", "quant_conv"):
            a.tofile(tmp / (("cpu" if host_math else "") + f"{mode}.{key}"))
        return x

    def conv(key, x, norm=None, residual=None, stride=1):
        if norm:
            if mode == "E":
                x = external(x, norm)[1]
            else:
                stats, _, u, v = tela(x, norm)
                if mode == "T":
                    u = tela(x, norm, stats.half().float())[2]
                if not host_math:
                    u = u.cuda()
                    if mode == "H":
                        u = u.half().float()
                    v = (u / (1 + torch.exp(-u))).cpu()
                elif mode == "H":
                    v = u.half().float()
                    v = v / (1 + torch.exp(-v))
                if mode in ("S", "T"):
                    v = torch.nn.functional.silu(u.half().cuda()).cpu()
                x = v.half()
        w, b = params(key)
        s = correlate(x, w, stride).float()
        if mode in ("B", "D", "H", "S", "T", "E"):
            s = s.half().float()
        s += b.float()[:, None, None, None]
        if residual is not None:
            if mode in ("C", "D", "H", "S", "T", "E"):
                s = s.half().float()
            s += residual.float()
        return s.half()

    x = tap("input", torch.from_numpy(native(prefix + "input")))
    x = tap("conv_in", conv("encoder.conv_in", x))
    for level in range(6):
        key = f"encoder.down.{level}."
        for j in range(2):
            k = key + f"block.{j}."
            h = conv(k + "conv1", x, k + "norm1")
            if k + "nin_shortcut.weight" in vae.keys():
                x = conv(k + "nin_shortcut", x)
            x = tap(f"down{level}.block{j}", conv(k + "conv2", h, k + "norm2", x))
        if level < 4:
            x = tap(f"down{level}.downsample", conv(key + "downsample.conv", x, stride=2))
    x = tap("conv_out", conv("encoder.conv_out", x, "encoder.norm_out"))
    x = tap("quant_conv", conv("quant_conv", x))
    return x.numpy(), layers


@torch.inference_mode()
def trial(name):
    mode, host_math = name[-1], name.startswith("cpu")
    print(name, "start", flush=True)
    parts = [simulate(tile, mode, host_math) for tile in range(2)]
    layers = parts[0][1] | parts[1][1]
    joined = join(parts[0][0], parts[1][0], np.float32).astype(np.float16)
    latent = normalize(joined)
    for key, y in (("joined", joined), ("latent", latent)):
        layers[key] = dict(sha256=digest(y), vs_comfy=metrics(y, refs["comfy"].get_tensor(key)),
                           vs_native=metrics(y, native(key)))
    assert layers.keys() == limits["comparisons"].keys()
    latent.tofile(tmp / f"{name}.latent")
    save(f"{name}.json", layers)
    print(name, layers["latent"], flush=True)


for name in sys.argv[1:]:
    assert name in list("ABCDHSTE") + ["cpu" + x for x in "ABCDH"]
    trial(name)
