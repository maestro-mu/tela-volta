"""Compare the unmodified external encoder's Conv3d output with a separate bias addition.
This diagnostic never supplies its control values to an encoder or any scorecard.
"""
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from compare import digest, metrics, read
from compare_reference import capture

root = Path.home() / "ComfyUI"
model = root / "models/vae/minimax_h3_video_vae_fp16.safetensors"
reference = Path("reference")
limits = json.loads((reference/"limits.json").read_text())
rgb = np.fromfile(reference/"rgb.u8",np.uint8).reshape(192,320,3)
pixels = np.fromfile(reference/"model.f16",np.float16).reshape(3,192,320)
torch.set_num_threads(4)
calls = []
sys.path.insert(0, str(root))
import comfy.cli_args
comfy.cli_args.args.use_pytorch_cross_attention = True
comfy.cli_args.args.fp16_vae = True
comfy.cli_args.args.fp16_text_enc = True
import comfy.sd
import comfy.ops

assert comfy.ops.NVIDIA_MEMORY_CONV_BUG_WORKAROUND
op = comfy.ops.disable_weight_init.Conv3d
original = F.conv3d
external = op._conv_forward

def record(kind, w, out, plain, b):
    control = plain + b.view(1, -1, 1, 1, 1)
    calls.append(dict(op=kind, shape=list(w.shape), elements=out.numel(), dtype=str(out.dtype),
                      different=int((out != control).sum().item())))

def observe(module, x, w, b=None, *args, **kwargs):
    out = external(module, x, w, b, *args, **kwargs)
    if b is not None:
        record("comfy.ops.Conv3d", w, out, external(module, x, w, None, *args, **kwargs), b)
    return out

def probe(x, w, b=None, *args, **kwargs):
    out = original(x, w, b, *args, **kwargs)
    if b is not None:
        record("F.conv3d", w, out, original(x, w, None, *args, **kwargs), b)
    return out

with torch.inference_mode(), patch.object(F, "conv3d", probe), patch.object(op, "_conv_forward", observe):
    taps = capture(root, model, rgb, pixels)
for name, value in taps.items():
    assert digest(value) == limits["comparisons"][name]["comfy_sha256"], name
assert len(calls) == 68, len(calls)
# Conditional bound only. Use twice RN unit roundoff and 72 products plus the bias.
# Each product of two finite half operands is exactly representable in binary32.
# For each fp64 sum s, round both endpoints of s +/- gamma * sum_abs to half.
# Even allowing all intermediate half values, the closest reachable value to the
# external tap must have at least the measured distance to this interval.
u = 2.0 ** -23
gamma = 73 * u / (1 - 73 * u)
bounds = {}
with safe_open(str(model), "pt") as f:
    w = f.get_tensor("encoder.conv_in.weight")[:,:,-1].double()
    bias = f.get_tensor("encoder.conv_in.bias").double()
with safe_open(str(reference/"fp64.safetensors"), "numpy") as truth:
    for tile in range(2):
        key = f"tile{tile}.conv_in"
        x = torch.from_numpy(taps[f"tile{tile}.input"]).double()
        padded = F.pad(x[:,0].unsqueeze(0), (1,1,1,1), mode="reflect")
        scale = F.conv2d(padded.abs(), w.abs(), bias.abs())[0].unsqueeze(1).numpy()
        center = truth.get_tensor(key)
        ref = taps[key]
        actual = read(Path("traced/rgb"),key,ref.shape)
        radius = gamma * scale
        lo, hi = ((center + sign * radius).astype(np.float16) for sign in (-1,1))
        bounds[key] = dict(limit=limits["comparisons"][key]["limit"],
                           native_outside=int(((actual < lo) | (actual > hi)).sum()),
                           comfy_outside=int(((ref < lo) | (ref > hi)).sum()),
                           min_relative_l2=metrics(np.clip(ref,lo,hi),ref)["rel_l2"])
result = dict(unmodified_42_taps_match=True, fp16_conv3d_control=calls,
              assumption="FP32 accumulation absolute error <= gamma * (sum of absolute products + abs(bias)). "
                         "Diagnostic, not a universal hardware guarantee or a runtime test.",
              gamma=gamma, bounds=bounds)
Path("logs/bias.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
print("calls",len(calls),"different",sum(x["different"] for x in calls),"bounds",bounds)
