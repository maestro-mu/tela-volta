"""Fixed mug inputs, independent reductions, and reused Phase 5 metrics."""
import ctypes as ct
import json
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open
import torch
import torch.nn.functional as F

here = Path(__file__).resolve().parent
prior = here.with_name("phase-3b.3-5")
sys.path[:0] = [str(prior), "source/native/tools/capture"]
from compare import digest, join, metrics, read, sha
import vae_references as oracle

torch.set_num_threads(4)
tmp = Path("tmp")
run = Path("traced/rgb")
limits = json.loads((prior / "limits.json").read_text())
mean, std = (np.array(limits["latents_" + k], np.float32).reshape(24, 1, 1, 1) for k in ("mean", "std"))
refs = {k: safe_open(f"reference/{k}.safetensors", "numpy") for k in ("comfy", "fp32", "fp64")}
vae = safe_open(str(oracle.FP16), "pt")
cpu = ct.CDLL(str(tmp / "moments.so"))
cpu.moments.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p]
cpu.activate.argtypes = [ct.c_void_p, ct.c_int, ct.c_int] + [ct.c_void_p] * 5
cpu.activate.restype = None


def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def params(key):
    return tuple(vae.get_tensor(key + "." + k) for k in ("weight", "bias"))


def native(key):
    if key == "latent":
        return read(run, key, (1, 24, 1, 12, 20), np.float32)
    if key == "joined":
        return join(*(native(f"tile{i}.quant_conv") for i in range(2)), np.float32).astype(np.float16)
    return read(run, key, limits["comparisons"][key]["shape"])


def normalize(x):
    return ((x[:24].astype(np.float32) - mean) * (1 / std))[None]


def tela(x, norm, use_stats=None):
    x = x.contiguous().float()
    g, b = (v.float().contiguous() for v in params(norm))
    c, _, h, w = x.shape
    stats = torch.empty(32, 2)
    var = torch.empty(32, dtype=torch.float64)
    args = x.data_ptr(), c, h * w
    if cpu.moments(*args, stats.data_ptr(), var.data_ptr()):
        raise ValueError(x.shape)
    if use_stats is not None:
        stats.copy_(use_stats)
    affine, silu = torch.empty_like(x), torch.empty_like(x)
    cpu.activate(*args, stats.data_ptr(), g.data_ptr(), b.data_ptr(), affine.data_ptr(), silu.data_ptr())
    return stats, var, affine, silu


def external(x, norm):
    g, b = (v.cuda() for v in params(norm))
    y = x[:, 0][None].cuda().contiguous(memory_format=torch.channels_last)
    u = F.group_norm(y, 32, g, b, 1e-6)
    return u[0, :, None].cpu(), F.silu(u)[0, :, None].cpu()


def correlate(x, w, stride=1):
    pad = (0, 1, 0, 1) if stride == 2 else (1, 1, 1, 1) if w.size(-1) == 3 else (0, 0, 0, 0)
    return oracle.conv64(x.double(), w[:, :, -1:].double(), torch.zeros(w.size(0), dtype=torch.float64),
                         1, stride, pad=pad, front=0)


def check_inputs():
    import subprocess
    files = {Path(k): v for k, v in limits["source_sha256"].items()}
    files.update({Path("reference") / k: v for k, v in limits["files"].items()})
    files[Path("reference/limits.json")] = sha(prior / "limits.json")
    files[Path(oracle.__file__)] = limits["oracle_sha256"]
    identity = json.loads((prior / "identity.json").read_text())
    for key in ("libtela_volta_codecs.a", "test_volta_video_encoder"):
        files[Path("build-sm70") / key] = identity["candidate"][key]
    assert oracle.FP16 in files
    for p, v in files.items():
        if sha(p) != v:
            raise ValueError(str(p))
    revision = subprocess.check_output(["git", "-C", str(oracle.COMFY), "rev-parse", "HEAD"], text=True).strip()
    assert revision == limits["comfy_revision"]
    for k, x in (("latents_mean", mean), ("latents_std", std)):
        assert digest(vae.get_tensor(k).float().numpy()) == digest(x)
    rgb, model = [json.loads((prior / f"{k}.json").read_text())["comparisons"] for k in ("rgb", "model")]
    assert rgb == model
    for k, v in limits["comparisons"].items():
        assert digest(refs["comfy"].get_tensor(k)) == v["comfy_sha256"]
        assert digest(native(k)) == rgb[k]["sha256"]
        if k != "joined":
            assert sha(run / (k + (".f32" if k == "latent" else ".f16"))) == sha(
                run.with_name("model") / (k + (".f32" if k == "latent" else ".f16")))
    assert digest(normalize(native("joined"))) == rgb["latent"]["sha256"]
    assert digest(refs["comfy"].get_tensor("latent")) == limits["reference_latent_sha256"]
    save("inputs.json", dict(sha256={str(k): v for k, v in files.items()}, revision=revision,
                             matching_points_per_path=len(rgb), native=rgb["latent"]["sha256"],
                             reference=limits["reference_latent_sha256"]))


if __name__ == "__main__":
    check_inputs()
