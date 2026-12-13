"""Independent double-precision CPU math. Read-only checkpoint and saved activations."""
import hashlib
import json
import math
from pathlib import Path
import sys
import torch
import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file
from PIL import Image

torch.set_num_threads(4)
torch.set_default_dtype(torch.float64)
here = Path(__file__).resolve().parent
limits = json.loads((here / "limits.json").read_text())
bars = limits["oracle"]
home = Path.home()
old = home / "tela-phase3b3-3/fixture"
ckpt = home / "ComfyUI/models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
model = safe_open(ckpt, framework="pt", device="cpu")
comfy = load_file("comfy.safetensors")
out = {"local":{}, "cumulative":{}, "external":{}, "effects":{}, "hash":{}}
fail = []
def sha(v):
    return hashlib.sha256(v.numpy().tobytes()).hexdigest()

def read(name,dim=5120):
    a = torch.from_numpy(np.fromfile("run/"+name+".f32", "<f4")).reshape(-1,dim)
    assert a.isfinite().all()
    out["hash"][name] = sha(a)
    return a

def metric(a,b):
    assert a.shape == b.shape and a.isfinite().all() and b.isfinite().all()
    a,b = a.double(),b.double()
    norm = torch.linalg.vector_norm
    diff = a-b
    n = norm(b,dim=1)
    row = norm(diff,dim=1)/torch.where(n==0,1.,n)
    return dict(relative=float(norm(diff)/norm(b)), cosine=float((a*b).sum()/norm(a)/norm(b)),
                max_abs=float(diff.abs().max()), max_row=float(row.max()), row=int(row.argmax()))

def compare(name,a,b,limit=None):
    stats = metric(a,b)
    out["local"][name] = stats
    if limit and stats["relative"] > bars[limit]:
        fail.append(name)

assert sha(comfy["ids"])==limits["tokens"]["ids_i32"]
assert sha(comfy["positions"])==limits["tokens"]["positions_f32"]
assert sha(comfy["tags"].byte())==limits["tokens"]["tags_u8"]
assert sha(comfy["final"])=="d1f96b324d4aecb90daef8244369ca0848174384b17af6a9686c25765e8ceece"
toy = load_file("toy.safetensors")["states"]
assert sha(toy)=="8992710926bb2ad87c0ce7028633a1c129c2e02f8fe70b14816f0c9d12da7770"
out["hash"]["toy"] = sha(toy)
for key,value in comfy.items():
    if key not in ("positions","ids","tags"):
        out["external"][key] = metric(read(key,value.size(-1)),value.squeeze(0))
final = read("final")
out["groups"] = {k:metric(final[s],comfy["final"][s]) for k,s in (
    ("label",slice(0,6)),("brackets",[6,67]),("features",slice(7,67)),("prompt",slice(68,180)))}
out["non_bf16"] = int((final!=final.bfloat16().float()).sum())
assert out["non_bf16"]>0 and torch.equal(final,read("lm49"))
for key in ("plain","no_merged","no_stack","mirror","tiles"):
    a = read(key)
    assert a.size(0)==(112 if key=="plain" else 180)
    out["effects"][key] = metric(a[-112:],final[-112:])
    assert out["effects"][key]["relative"]>0

def tensor(key):
    return model.get_tensor(key).double()

def affine(x,stem):
    w = tensor("visual."+stem+".weight")
    return x @ w.flatten(1).T + tensor("visual."+stem+".bias")

def norm(x,stem):
    center = x-x.mean(-1,keepdim=True)
    y = center/(center.square().mean(-1,keepdim=True)+1e-6).sqrt()
    return y*tensor("visual."+stem+".weight")+tensor("visual."+stem+".bias")

def rotate(x,angle):
    a,b=x.chunk(2,dim=-1)
    c,s=angle.cos()[:,None],angle.sin()[:,None]
    return torch.cat((a*c-b*s,b*c+a*s),dim=-1)

def attention(q,k,v,causal=False):
    scores = torch.einsum("thd,shd->hts",q,k)/math.sqrt(q.size(-1))
    if causal:
        scores.masked_fill_(torch.ones_like(scores,dtype=torch.bool).triu(1),-math.inf)
    return torch.einsum("hts,shd->thd",torch.softmax(scores,-1),v).flatten(1)

def block(x,i):
    p=f"blocks.{i}."
    qkv=affine(norm(x,p+"norm1"),p+"attn.qkv")
    q,k,v=qkv.reshape(240,3,16,72).unbind(1)
    y=attention(rotate(q,angles),rotate(k,angles),v)
    x=x+affine(y,p+"attn.proj")
    z=affine(norm(x,p+"norm2"),p+"mlp.linear_fc1")
    z=0.5*z*(1+torch.tanh(math.sqrt(2/math.pi)*(z+0.044715*z**3)))
    return x+affine(z,p+"mlp.linear_fc2")

def merger(x,index):
    prefix="merger." if index==3 else f"deepstack_merger_list.{index}."
    y=norm(x if index==3 else x.reshape(60,4608),prefix+"norm")
    h=affine(y.reshape(60,4608),prefix+"linear_fc1")
    return affine(h*.5*(1+torch.erf(h/math.sqrt(2))),prefix+"linear_fc2")

image = torch.from_numpy(np.array(Image.open(old / "reference.png").convert("RGB"))).double()/127.5-1
coords = [(y+dy,x+dx) for y in range(0,12,2) for x in range(0,20,2) for dy in range(2) for dx in range(2)]
pixels = torch.stack([image[y*16:y*16+16,x*16:x*16+16].permute(2,0,1) for y,x in coords])
pixels = pixels.unsqueeze(2).expand(-1,-1,2,-1,-1).reshape(240,-1)
angles = (torch.tensor(coords)[:,:,None]/(10000.**(torch.arange(18)/18.))).reshape(240,36)
actual = read("pixels",1536)
compare("rgb",actual,pixels)
assert out["local"]["rgb"]["max_abs"]<=bars["rgb_exact_size_max_abs"]
patch = read("patch",1152).double()
compare("patch",patch,affine(actual.double(),"patch_embed.proj"),"vision_w16_rel_l2")
if out["local"]["patch"]["max_row"]>bars["vision_w16_max_row_rel_l2"]:
    fail.append("patch row")
table=tensor("visual.pos_embed.weight").T.reshape(1,1152,48,48)
grid=torch.nn.functional.interpolate(table,size=(12,20),mode="bilinear",align_corners=True)[0]
position=torch.stack([grid[:,y,x] for y,x in coords])
x=read("positioned",1152).double()
compare("positioned",x,patch+position)
assert out["local"]["positioned"]["max_abs"]<=bars["position_add_max_abs_per_max_operand_or_one"]*max(1,patch.abs().max(),position.abs().max())
y=affine(pixels,"patch_embed.proj")+position
delta=comfy["positioned"].double()-comfy["patch"].double()
out["external"]["comfy_position_delta_vs_fp64"]=metric(delta,position)
# Diagnostic only. Isolate rounding of the four products and their running sum.
diagnosis=out["position_diagnostic"]={}
for dtype in (torch.float32, torch.float16, torch.bfloat16):
    yy,xx=torch.tensor(coords).T
    yy=torch.linspace(0,47,12,dtype=torch.float32)[yy]
    xx=torch.linspace(0,47,20,dtype=torch.float32)[xx]
    parts=[]
    for j,k in ((0,0),(0,1),(1,0),(1,1)):
        dy=yy-yy.floor()
        dx=xx-xx.floor()
        weights=(dy if j else 1-dy)*(dx if k else 1-dx)
        corner=table[0,:,torch.clamp(yy.long()+j,max=47),torch.clamp(xx.long()+k,max=47)].T
        parts.append(weights[:,None].to(dtype)*corner.to(dtype))
    estimate=comfy["patch"]+sum(parts).float()
    diagnosis[str(dtype)]=metric(estimate,comfy["positioned"])
    diagnosis[str(dtype)]["different_values"]=int((estimate!=comfy["positioned"]).sum())
replay=y-position+delta
qkv=read("qkv",3456).double()
q,k,v=qkv.reshape(240,3,16,72).unbind(1)
compare("qkv0",qkv,affine(norm(x,"blocks.0.norm1"),"blocks.0.attn.qkv"),"vision_w16_rel_l2")
if out["local"]["qkv0"]["max_row"]>bars["vision_w16_max_row_rel_l2"]:
    fail.append("qkv0 row")
compare("attention0",read("attended",1152),attention(rotate(q,angles),rotate(k,angles),v))
for i in range(27):
    key=f"block{i}"
    local=block(x,i)
    y=block(y,i)
    replay=block(replay,i)
    x=read(key,1152).double()
    compare(key,x,local,"vision_block_same_input_rel_l2")
    out["cumulative"][key]=metric(x,y)
    if i in (8,16,24,26):
        j=(8,16,24,26).index(i)
        name="merged" if j==3 else f"ds{j}"
        feature=read(name)
        compare(name,feature,merger(x,j),"merger_same_input_rel_l2")
        ref=merger(y,j)
        out["cumulative"][name]=metric(feature,ref)
        out["cumulative"]["comfy_"+name]=metric(comfy[name],ref)
        diagnosis[name+"_delta_only_vs_fp64"]=metric(merger(replay,j),ref)
        diagnosis[name+"_delta_only_vs_comfy"]=metric(merger(replay,j),comfy[name])
diagnosis["comfy_last_two_same_input"]=metric(comfy["block26"],block(block(comfy["block24"].double(),25),26))
diagnosis["comfy_merger_same_input"]=metric(comfy["merged"],merger(comfy["block26"].double(),3))

initial=model.get_tensor("model.embed_tokens.weight")[comfy["ids"].long()].float()
initial[7:67]=read("merged")
assert sha(initial)==sha(read("initial"))
for i in range(3):
    expected=read(f"lm{i}")
    expected[7:67]+=read(f"ds{i}")
    assert sha(expected)==sha(read(f"post{i}"))
out["scatter_exact"]=True
h4=.5-torch.eye(4).flip(1)
rot=torch.kron(torch.kron(h4,h4),torch.kron(h4,h4))
idx=torch.arange(64)
axis=torch.where(idx<60,idx%3,0)
mrope=comfy["positions"].double()[axis].T/5e6**(idx/64.)
def lm_layer(x,i):
    p=f"model.layers.{i}."
    def rms(x,k):
        return x*tensor(p+k+".weight")/(x.square().mean(-1,keepdim=True)+1e-6).sqrt()
    def linear(x,k):
        r=(x.reshape(-1,256)@rot.T).reshape_as(x)
        w=model.get_tensor(p+k+".weight")
        s=tensor(p+k+".weight_scale")
        return torch.cat([r @ (w[j:j+2048].double()*s[j:j+2048]).T for j in range(0,len(w),2048)],dim=1)
    z=rms(x,"input_layernorm")
    q,k,v=[linear(z,"self_attn."+a+"_proj").reshape(180,-1,128) for a in "qkv"]
    q=rotate(rms(q,"self_attn.q_norm"),mrope)
    k=rotate(rms(k,"self_attn.k_norm"),mrope)
    y=attention(q,k.repeat_interleave(8,dim=1),v.repeat_interleave(8,dim=1),True)
    x=x+linear(y,"self_attn.o_proj")
    z=rms(x,"post_attention_layernorm")
    a=linear(z,"mlp.gate_proj")
    return x+linear(a*torch.sigmoid(a)*linear(z,"mlp.up_proj"),"mlp.down_proj")
for i in range(3):
    a=read(f"post{i-1}") if i else initial
    compare(f"lm{i}",read(f"lm{i}"),lm_layer(a.double(),i))
out["failed_local_gates"]=fail
print(json.dumps(out,indent=2,allow_nan=False))
sys.exit(bool(fail))
