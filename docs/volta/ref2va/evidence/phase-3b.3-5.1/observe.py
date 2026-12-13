"""Check actual ComfyUI dispatch and save norm operands on local disk."""
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.with_name("phase-3b.3-5")))
from compare import digest, sha
from compare_reference import capture

root = Path.home() / "ComfyUI"
sys.path.insert(0, str(root))
import comfy.cli_args
comfy.cli_args.args.use_pytorch_cross_attention = True
comfy.cli_args.args.fp16_vae = True
comfy.cli_args.args.fp16_text_enc = True
import comfy.sd
import comfy.quant_ops
import comfy.ops

ck = comfy.quant_ops.ck
torch.set_num_threads(4)
limits = json.loads(Path("reference/limits.json").read_text())
pixels = np.fromfile("reference/model.f16", np.float16).reshape(3, 192, 320)
rgb = np.fromfile("reference/rgb.u8", np.uint8).reshape(192, 320, 3)
calls = Counter()
original = F.group_norm
silu = F.silu
padded = ck.group_norm_silu_pad3d
layouts = Counter()


def gn(x, groups, weight, bias, eps):
    calls["F.group_norm"] += 1
    assert groups == 32 and eps == 1e-6 and x.dtype == weight.dtype == bias.dtype == torch.half
    layouts["NHWC" if x.is_contiguous(memory_format=torch.channels_last) else "NCHW"] += 1
    return original(x, groups, weight, bias, eps)


def activation(x, *args, **kwargs):
    calls["F.silu"] += 1
    assert x.dtype == torch.half
    return silu(x, *args, **kwargs)


def kitchen(x, weight, bias, groups, eps, pad, **kw):
    y = padded(x, weight, bias, groups, eps, pad, **kw)
    if weight is not None:
        i = calls["kitchen_norm"]
        calls["kitchen_norm"] += 1
        assert kw["silu"] and tuple(pad) == (1, 1, 1, 1, 0)
        for tag, t in (("x", x), ("act", y[..., 1:-1, 1:-1])):
            t[0].contiguous().cpu().numpy().tofile(f"tmp/comfy.{i}.{tag}")
    return y


with torch.inference_mode(), patch.object(ck, "group_norm_silu_pad3d", kitchen), \
        patch.object(F, "group_norm", gn), patch.object(F, "silu", activation):
    taps = capture(root, root / "models/vae/minimax_h3_video_vae_fp16.safetensors", rgb, pixels)
for name, t in taps.items():
    assert digest(t) == limits["comparisons"][name]["comfy_sha256"], name
assert len(taps) == 42 and list(calls.values()) == [50] * 3
backends = {k: v["disabled"] for k, v in ck.list_backends().items() if k in ("cuda", "eager", "triton")}
assert backends == dict(cuda=True, eager=False, triton=True)
result = dict(kitchen=version("comfy-kitchen"), disabled=backends, calls=calls, layouts=layouts,
              matching_taps=len(taps), workaround=comfy.ops.NVIDIA_MEMORY_CONV_BUG_WORKAROUND,
              quant_ops_sha256=sha(root / "comfy/quant_ops.py"),
              eager_sha256=sha(Path(ck.__file__).parent / "backends/eager/group_norm_pad3d.py"))
print(result)
Path("dispatch.json").write_text(json.dumps(result, indent=2) + "\n")
