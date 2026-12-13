import hashlib
import json
from pathlib import Path
import subprocess
import torch
from safetensors import safe_open

work=Path('/home/mune/tela-phase3b3-3')
root=Path('/home/mune/ComfyUI')
fixture=work/'fixture'
files={}
for path in [fixture/'reference.png', fixture/'prompt.txt', fixture/'conditioning.safetensors',
             fixture/'reference-encode.py', fixture/'reference-image.py']:
    files[str(path)]={'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
with safe_open(str(fixture/'conditioning.safetensors'),framework='pt',device='cpu') as file:
    tensors={key:file.get_tensor(key) for key in file.keys()}
text=tensors['text']
record={'phase':'3B.3-3','start_commit':'d8f6a881d3737e7121e4ec2030d1df9315ce708f',
        'seed':703033,'sampler':'LCM','steps':8,'cfg':1,'lora':'none','graph':False,
        'checkpoint':'10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors',
        'checkpoint_sha256':'267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2',
        'fixed_runs':[{'name':'short','width':320,'height':192,'frames':22},
                      {'name':'full','width':640,'height':1152,'frames':141}],
        'image':{'width':320,'height':192,'source':'maestro-mu/sweet tracked scripts/validation/create-h3-test-input.py; dedicated procedural mug; no personal input'},
        'text':{'source':'dedicated ComfyUI Qwen3-VL INT8 convrot with Vision and DeepStack',
                'dtype':str(text.dtype),'shape':list(text.shape),
                'non_bf16_values':int((text!=text.bfloat16().float()).sum()),
                'vision_tags':int((tensors['tags']==0).sum()),
                'contract':'ComfyUI FP32 input embeddings and residual states, mixed_precision_ops(full_precision_mm=True); not Native FP32 Vision Encoder proof'},
        'reference_latent':{'source':'existing ComfyUI Video VAE FP16 encoder, normalized FP32 returned latent',
                            'shape':list(tensors['reference_latent'].shape),'dtype':str(tensors['reference_latent'].dtype)},
        'files':files,'comfy_revision':subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
        'initial_encoder_script_sha256':'35ee9ed0ab6a101e5a8500aa320391cf49310d5689e9b833645fd7eb925e263c',
        'initial_metadata_error':'Encoder completed and safetensors saved; final git revision lookup failed because comfy Path name was shadowed by imported module. This CPU manifest recovers metadata without regenerating tensors.'}
record['source_files']={}
for name in ['comfy/sd.py','comfy/sd1_clip.py','comfy/ops.py','comfy/text_encoders/minimax.py',
             'comfy/text_encoders/llama.py','comfy/ldm/minimax/vae.py']:
    path=root/name
    record['source_files'][name]=hashlib.sha256(path.read_bytes()).hexdigest()
for key,value in tensors.items():
    if value.dtype.is_floating_point and not torch.isfinite(value).all():
        raise RuntimeError('nonfinite '+key)
(fixture/'manifest.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))
