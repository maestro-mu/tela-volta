"""Offline diagnostic. No changes to the frozen reference, production code or limits."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors import safe_open

from compare import join, metrics, read

sys.path.insert(0, "source/native/tools/capture")
import vae_references as oracle

torch.set_num_threads(4)
limits = json.load(open("reference/limits.json"))
ref = safe_open("reference/comfy.safetensors", "numpy")
truth = safe_open("reference/fp64.safetensors", "numpy")
path = Path(sys.argv[1])
vae = safe_open(str(oracle.FP16), "pt")
details = {}
for tile in range(2):
    key = f"tile{tile}.conv_in"
    y = truth.get_tensor(key)
    x = read(path, key, y.shape)
    b = vae.get_tensor("encoder.conv_in.bias").double().numpy().reshape(-1,1,1,1)
    single = y.astype(np.float16)
    split = ((y - b).astype(np.float16) + b.astype(np.float16)).astype(np.float16)
    target = ref.get_tensor(key)
    table = {}
    for name, v in (("nearest_half", single), ("round_before_bias", split), ("native", x), ("comfy", target)):
        table[name] = dict(vs_comfy=metrics(v,target), vs_fp64=metrics(v,y),
                           changed_vs_comfy=int((v!=target).sum()), changed_vs_native=int((v!=x).sum()))
    details[key] = table
    print(key, [(k,v["vs_comfy"]["rel_l2"], v["vs_fp64"]["rel_l2"]) for k,v in table.items()], flush=True)

def hp(x):
    return x.half().double()

def params(k):
    return (vae.get_tensor(k + ".weight").double(), vae.get_tensor(k + ".bias").double())

def simulate(tile):
    x = torch.from_numpy(ref.get_tensor(f"tile{tile}.input")).double()
    layers = {}
    def conv(key, t, name, norm=None, residual=None, stride=1):
        w, b = params(key)
        if norm:
            t = hp(oracle.norm_silu(t, *params(norm)))
        pad = (0,1,0,1) if stride == 2 else (1,1,1,1) if w.shape[-1] == 3 else (0,0,0,0)
        # Sum the active plane in double. Cast to float before bias and residual.
        sums = oracle.conv64(t, w[:, :, -1:], torch.zeros_like(b), 1, stride, pad=pad, front=0).float()
        out = sums + b.float()[:,None,None,None]
        if residual is not None:
            out += residual.float()
        value = hp(out)
        k = f"tile{tile}.{name}"
        candidate = read(path, k, list(value.shape))
        layers[k] = dict(vs_native=metrics(candidate, value.numpy()))
        if k in ref.keys():
            layers[k]["vs_comfy"] = metrics(value.numpy(), ref.get_tensor(k))
        return value
    x = conv("encoder.conv_in", x, "conv_in")
    for level in range(6):
        key = f"encoder.down.{level}."
        for j in range(2):
            k = key + f"block.{j}."
            h = conv(k+"conv1",x,k+"conv1",k+"norm1")
            if k+"nin_shortcut.weight" in vae.keys():
                x = conv(k+"nin_shortcut",x,k+"nin_shortcut")
            x = conv(k+"conv2",h,f"down{level}.block{j}", k+"norm2",x)
        if level < 4:
            x = conv(key+"downsample.conv",x,f"down{level}.downsample",stride=2)
    x = conv("encoder.conv_out",x,"conv_out","encoder.norm_out")
    x = conv("quant_conv",x,"quant_conv")
    return x.numpy(), layers

outputs = [simulate(tile) for tile in range(2)]
mean, std = (np.asarray(limits[s],np.float32).reshape(24,1,1,1) for s in ("latents_mean","latents_std"))
joined = join(*(x for x,_ in outputs), np.float32).astype(np.float16)
estimate = ((joined[:24].astype(np.float32)-mean)*(1/std))[None]
actual = read(path,"latent",estimate.shape,np.float32)
target = ref.get_tensor("latent")
diff = actual.astype(np.float64)-target
point = np.unravel_index(np.abs(diff).argmax(),diff.shape)
ordered = np.sort((diff**2).ravel())[::-1]
summary = dict(conv_in=details, rounded_free_run_layers=[v for _,v in outputs],
               rounded_free_run_vs_comfy=metrics(estimate,target), rounded_free_run_vs_native=metrics(estimate,actual),
               worst_index=list(map(int,point)), worst_native=float(actual[point]),worst_comfy=float(target[point]),
               worst_fp64=float(truth.get_tensor("latent")[point]),
               energy_fraction={n:float(ordered[:n].sum()/ordered.sum()) for n in (1,10,100)})
Path(sys.argv[2]).write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
print({k:v for k,v in summary.items() if k not in ("conv_in","rounded_free_run_layers")})
