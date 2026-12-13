import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

work = Path(sys.argv[1]).resolve()
comfy_root = Path('/home/mune/ComfyUI')
models = comfy_root / 'models'
work.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(comfy_root))
sys.argv = [sys.argv[0]]
import torch
from PIL import Image
import numpy as np
from safetensors.torch import save_file
import comfy.cli_args
comfy.cli_args.args.use_pytorch_cross_attention = True
comfy.cli_args.args.fp16_vae = True
comfy.cli_args.args.fp16_text_enc = True
import comfy.sd
import comfy.utils
import comfy.model_management as mm

started = time.monotonic()
image_path = work / 'reference.png'
image = torch.from_numpy(np.array(Image.open(image_path).convert('RGB')).copy()).float().unsqueeze(0) / 255
prompt = (work / 'prompt.txt').read_text()
vae_path = models / 'vae/minimax_h3_video_vae_fp16.safetensors'
sd, metadata = comfy.utils.load_torch_file(str(vae_path), return_metadata=True)
vae = comfy.sd.VAE(sd=sd, metadata=metadata, dtype=torch.float16)
del sd
with torch.inference_mode():
    latent = vae.encode(image).float().cpu().contiguous()
print('reference latent', latent.shape, latent.dtype, flush=True)
mm.unload_all_models()
del vae
gc.collect()
mm.soft_empty_cache()
encoder_path = models / 'text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors'
clip = comfy.sd.load_clip([str(encoder_path)], clip_type=comfy.sd.CLIPType.MINIMAX,
                          model_options={'dtype': torch.float16}, disable_dynamic=True)
tokens = clip.tokenize(prompt, minimax_ref_items=[{'type': 'image', 'data': image}])
with torch.inference_mode():
    encoded = clip.encode_from_tokens(tokens, return_dict=True)
text = encoded['cond'].squeeze(0).detach().cpu().contiguous()
tags = encoded['minimax_token_tags'].detach().cpu().to(torch.int64).contiguous()
print('reference text', text.shape, text.dtype, 'vision tags', (tags == 0).sum().item(), flush=True)
if not torch.isfinite(latent).all() or not torch.isfinite(text).all() or not (tags == 0).any():
    raise RuntimeError('invalid fixed conditioning')
save_file({'text': text, 'tags': tags, 'reference_latent': latent}, str(work / 'conditioning.safetensors'))
record = {'source': 'dedicated direct ComfyUI encoders; no server API/history/input/output access',
          'comfy_revision': subprocess.check_output(['git', '-C', str(comfy_root), 'rev-parse', 'HEAD'], text=True).strip(),
          'text_encoder': str(encoder_path), 'vae': str(vae_path), 'torch': torch.__version__,
          'text_dtype': str(text.dtype), 'text_shape': list(text.shape), 'vision_rows': (tags == 0).sum().item(),
          'latent_dtype': str(latent.dtype), 'latent_shape': list(latent.shape),
          'seconds': time.monotonic() - started,
          'files': {p.name: {'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                    for p in [image_path, work / 'prompt.txt', work / 'conditioning.safetensors']}}
(work / 'conditioning.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record, indent=2), flush=True)
