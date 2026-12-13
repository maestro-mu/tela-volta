"""Run directly in the existing venv, isolated from server state."""
import hashlib
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from safetensors.torch import load_file, save_file
import torch

fixture = Path.home() / "tela-phase3b3-3/fixture"
sys.path.insert(0,str(Path.home() / "ComfyUI"))
import comfy.cli_args
comfy.cli_args.args.use_pytorch_cross_attention = True
comfy.cli_args.args.fp16_text_enc = True
comfy.cli_args.args.fp16_vae = True
import comfy.sd
from comfy.text_encoders.minimax import MiniMaxQwen3VL

image = torch.from_numpy(np.array(Image.open(fixture / "reference.png").convert("RGB"))).float()[None]/255
checkpoint = Path.home() / "ComfyUI/models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
clip = comfy.sd.load_clip([str(checkpoint)], clip_type=comfy.sd.CLIPType.MINIMAX,
                          model_options={"dtype":torch.float16}, disable_dynamic=True)
tokens = clip.tokenize((fixture / "prompt.txt").read_text(),minimax_ref_items=[{"type":"image","data":image}])
ids = []
for t in tokens["qwen3vl_32b"][0]:
    ids.extend([0]*60 if isinstance(t[0],dict) else [t[0]])
data = {"ids":torch.tensor(ids,dtype=torch.int32)}
def record(name,x):
    if isinstance(x,tuple):
        x = x[0]
    data[name] = x.detach().cpu().contiguous().clone()
    print(name, list(x.shape), x.dtype, flush=True)
def watch(module, name, pre=None):
    if pre:
        module.register_forward_pre_hook(lambda m,args,kw:record(pre,args[0] if args else kw["x"]), with_kwargs=True)
    module.register_forward_hook(lambda m,args,x:record(name,x))
te, = [m for m in clip.cond_stage_model.modules() if isinstance(m,MiniMaxQwen3VL)]
watch(te.visual.patch_embed,"patch","pixels")
for i in (0,8,16,24,26):
    watch(te.visual.blocks[i],f"block{i}","positioned" if i==0 else None)
for i in range(3):
    watch(te.visual.deepstack_merger_list[i],f"ds{i}")
watch(te.visual.merger,"merged")
for i in (0,1,2,3,24,49):
    watch(te.model.layers[i],f"lm{i}","initial" if i==0 else f"post{i-1}" if i<4 else None)
def position_hook(module,args,kwargs):
    record("positions",kwargs["position_ids"])
te.model.register_forward_pre_hook(position_hook,with_kwargs=True)
with torch.inference_mode():
    result = clip.encode_from_tokens(tokens,return_dict=True)
record("final",result["cond"].squeeze(0))
record("tags",result["minimax_token_tags"])
save_file(data,"comfy.safetensors")
for k in ("ids","final"):
    print(k,hashlib.sha256(data[k].numpy().tobytes()).hexdigest())
old = load_file(fixture/"conditioning.safetensors")
assert torch.equal(old["text"],data["final"]) and torch.equal(old["tags"],data["tags"])
