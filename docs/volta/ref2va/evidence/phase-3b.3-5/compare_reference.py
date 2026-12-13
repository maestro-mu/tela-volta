"""Freeze two-tile mug limits before any Native runs. Run under the sweet GPU lock in the ComfyUI venv."""

import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from safetensors import safe_open
from safetensors.numpy import save_file

from compare import digest, join, metrics, sha


IMAGE = "fedc5b65b2987e09797a979c5f04020c2bb309cc8a3a96d33583025b16b486fa"
VAE = "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522"
CONDITIONING = "a17cbc8a7e9e4672049374b328579e7ef92a2452c586bcfdb702e97f134fd5b6"
LATENT = "95511bfbee971ace950391a51c192fd9eb70f05842e0210c254e7a4609efbf32"
REVISION = "9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac"


def capture(root, path, rgb, model):
    sys.path.insert(0, str(root))
    sys.argv = [sys.argv[0]]
    import comfy.cli_args
    comfy.cli_args.args.use_pytorch_cross_attention = True
    comfy.cli_args.args.fp16_vae = True
    comfy.cli_args.args.fp16_text_enc = True
    import comfy.sd
    import comfy.utils
    sd, metadata = comfy.utils.load_torch_file(str(path), return_metadata=True)
    vae = comfy.sd.VAE(sd=sd, metadata=metadata, dtype=torch.float16)
    del sd
    v = vae.first_stage_model
    if not v.tiling or v.split_tiles(320) != ([0, 64], [256, 256], [192]) or v.split_tiles(192) != ([0], [192], []):
        raise ValueError("unexpected ComfyUI tile geometry")
    taps, handles = {}, []
    enc = v.encoder

    def array(t):
        return t.detach().to("cpu", copy=True).contiguous().numpy()

    def after(name, module):
        def hook(_module, _args, out):
            key = f"tile{int('tile0.' + name in taps)}.{name}"
            if key in taps or out.shape[:1] != (1,) or out.dtype != torch.float16:
                raise ValueError(f"unexpected hook output {name}")
            taps[key] = array(out[0])
        handles.append(module.register_forward_hook(hook))

    def before(_module, args):
        key = f"tile{int('tile0.input' in taps)}.input"
        if key in taps:
            raise ValueError("unexpected extra encoder call")
        taps[key] = array(args[0][0])

    handles.append(enc.register_forward_pre_hook(before))
    after("conv_in", enc.conv_in)
    for i, level in enumerate(enc.down):
        for j, block in enumerate(level.block):
            after(f"down{i}.block{j}", block)
        if hasattr(level, "downsample"):
            after(f"down{i}.downsample", level.downsample)
    after("conv_out", enc.conv_out)
    after("quant_conv", v.quant_conv)
    normalize, adaptive = v._normalize_pixels, v._adaptive_encode

    def pixels(x):
        if digest(array(x[0])) != digest(model):
            raise ValueError("model input mismatch")
        return normalize(x)

    def canvas(x):
        result = adaptive(x)
        taps["joined"] = array(result[0])
        return result

    image = torch.from_numpy(rgb).float().unsqueeze(0) / 255
    try:
        with patch.object(v, "_normalize_pixels", pixels), patch.object(v, "_adaptive_encode", canvas):
            taps["latent"] = array(vae.encode(image).float())
    finally:
        for handle in handles:
            handle.remove()
    if len(taps) != 42 or digest(taps["latent"]) != LATENT:
        raise ValueError(f"check ComfyUI taps and saved latent, got {len(taps)} / {digest(taps['latent'])}")
    return taps


def oracle(module, path, dtype, inputs, mean, std):
    # Use the existing independent tap-by-tap KCTRS sum, including both zero temporal
    # planes. Keep all intermediate outputs at the selected precision in a free run.
    class Encoder(module.Enc64):
        def __init__(self):
            self.f = safe_open(str(path), framework="pt", device="cpu")

        def p(self, key):
            return tuple(self.f.get_tensor(key + suffix).to(dtype) for suffix in (".weight", ".bias"))

    encoder = Encoder()
    result = {}
    for i, tile in enumerate(inputs):
        x = torch.from_numpy(tile).to(dtype)
        result[f"tile{i}.input"] = x.numpy()
        for name in module.TAPS:
            x = encoder.tap(name, x)
            result[f"tile{i}.{name}"] = x.contiguous().numpy()
    dt = np.float64 if dtype == torch.float64 else np.float32
    result["joined"] = join(result["tile0.quant_conv"], result["tile1.quant_conv"], dt)
    result["latent"] = ((result["joined"][:24] - mean.astype(dt)) / std.astype(dt))[None]
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--fixture", type=Path, default=Path.home() / "tela-phase3b3-3/fixture")
    parser.add_argument("--comfy", type=Path, default=Path.home() / "ComfyUI")
    args = parser.parse_args()
    repo = args.repo or Path(__file__).resolve().parents[5]
    tools = repo / "native/tools/capture"
    sys.path.insert(0, str(tools))
    import vae_references
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("use a fresh output directory")
    torch.set_num_threads(4)
    image = args.fixture / "reference.png"
    fixed = args.fixture / "conditioning.safetensors"
    model_path = args.comfy / "models/vae/minimax_h3_video_vae_fp16.safetensors"
    revision = subprocess.check_output(["git", "-C", str(args.comfy), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"unexpected ComfyUI revision {revision}")
    checks = {image: IMAGE, fixed: CONDITIONING, model_path: VAE,
              args.comfy / "comfy/ldm/minimax/vae.py": "fd32db0e1fd277fac561c6232323afc53957ed6eb48cc50eca18730a0a6bb0d1",
              args.comfy / "comfy/sd.py": "8e35b01c6466ccd9f32d952367fa3f0a94a26bebdc70f383166fd1d6a31ffa8b",
              args.comfy / "comfy/ops.py": "fea8afe85306f4e6d5332ad85854c71a5ac9fd74de1aee3195da8ea176de6e5d"}
    for file, expected in checks.items():
        if sha(file) != expected:
            raise ValueError(f"unexpected contents of {file}")
    with safe_open(str(fixed), framework="numpy") as f:
        latent = f.get_tensor("reference_latent")
        if latent.dtype != np.float32 or latent.shape != (1, 24, 1, 12, 20) or digest(latent) != LATENT:
            raise ValueError("saved latent identity")
    rgb = np.array(Image.open(image).convert("RGB"))
    model = np.ascontiguousarray((rgb.transpose(2, 0, 1).astype(np.float32) / 255 * 2 - 1).astype(np.float16))
    rgb.tofile(out / "rgb.u8")
    model.tofile(out / "model.f16")
    with safe_open(str(model_path), framework="pt") as f:
        mean, std = (f.get_tensor("latents_" + name).float().numpy().reshape(24, 1, 1, 1)
                     for name in ("mean", "std"))
    values = capture(args.comfy, model_path, rgb, model)
    print("ComfyUI 2 x 19 taps, model input and frozen latent verified", flush=True)
    save_file(values, str(out / "comfy.safetensors"))
    import comfy.model_management as mm
    mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache()
    # Compute the pixel transform independently of ComfyUI at its half boundaries.
    pix = (model + np.float16(1)) * np.float16(0.5)
    normalized = (pix - np.array([.485, .456, .406], np.float16)[:, None, None]) / np.array(
        [.229, .224, .225], np.float16)[:, None, None]
    inputs = [np.ascontiguousarray(normalized[:, None, :, x:x+256]) for x in (0, 64)]
    rows = {k: dict(shape=list(t.shape), comfy_sha256=digest(t)) for k, t in values.items()}
    for name, dtype in (("fp32", torch.float32), ("fp64", torch.float64)):
        result = oracle(vae_references, model_path, dtype, inputs, mean, std)
        for key, ref in values.items():
            rows[key][name] = metrics(result[key], ref)
            if rows[key][name]["nonfinite"]:
                raise ValueError(f"nonfinite {name} {key}")
        save_file(result, str(out / (name + ".safetensors")))
        print(name, rows["latent"][name], flush=True)
        del result
    for k, row in rows.items():
        row["limit"] = 0.002 if k == "latent" else max(row[p]["rel_l2"] for p in ("fp32", "fp64"))
    report = dict(comfy_revision=revision, torch=torch.__version__, cuda=torch.version.cuda,
                  device=torch.cuda.get_device_name(), cudnn=torch.backends.cudnn.version(),
                  cpu_threads=torch.get_num_threads(), source_sha256={str(path): h for path, h in checks.items()},
                  oracle_sha256=sha(tools / "vae_references.py"), reference_latent_sha256=LATENT,
                  formula="L2(test-ComfyUI)/L2(ComfyUI), absolute L2 at zero. Max of FP32 and FP64 CPU free runs at each intermediate. Fixed saved FP32 final limit 0.002.",
                  latents_mean=mean.ravel().tolist(), latents_std=std.ravel().tolist(),
                  files={p.name: sha(p) for p in sorted(out.iterdir())}, comparisons=rows)
    (out / "limits.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
