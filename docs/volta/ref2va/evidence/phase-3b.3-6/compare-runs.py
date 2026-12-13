"""Four-way Request, DiT, video and audio comparison. Use the existing -5 reader."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from safetensors.numpy import load_file

old = Path(__file__).resolve().parents[1] / "phase-3b.3-5"
sys.path.insert(0,str(old))
spec = importlib.util.spec_from_file_location("request_compare",old/"request-compare.py")
tools = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tools)
from compare import digest, sha

root = Path.home()/"tela-phase3b3-5/connection/run"
new = Path("run")
past = json.loads((old/"request-comparison.json").read_text())
names = dict(A=(root,"fixed"),B=(new,"B"),C=(root,"native"),D=(new,"D"))
report = {"short":{}, "difference":{}}
traces, media, inputs = {}, {}, {}
for label,(folder,name) in names.items():
    path = folder/(name+"-request.safetensors" if folder==root else name+".safetensors")
    data = inputs[label] = load_file(path)
    if folder==root:
        assert sha(path)==past["request"][name+"_sha256"]
    else:
        assert digest(data["text"])==sha(new/"final.f32")
    result = report["short"][label] = dict(request=sha(path),text=digest(data["text"]),
                  reference=digest(data["cond_video"]),tags=digest(data["tags"]))
    assert data["text"].shape==(180,5120) and np.count_nonzero(data["tags"]==0)==62
    for mode in ("one","eight"):
        fields = past["trajectory"][mode]["native_file_sha256"]
        hashes,tensors = tools.trace(folder,name+"-"+mode,fields,data["cond_video"])
        result[mode] = hashes
        traces[label,mode] = tensors
        if label=="C":
            assert hashes==fields
    for k,x in traces[label,"one"].items():
        if k not in ("audio","video"):
            y = traces[label,"eight"][k]
            if k in ("head-inputs","head-values","block-samples","attention-scales"):
                y=y[:1]
            assert x.shape==y.shape and digest(x)==digest(y),k
    m,rgb,pcm=tools.decode(folder/(name+".mp4"))
    if folder==root:
        assert m==past["media"][name]
    result["media"]=m
    media[label]=(rgb,pcm)
    frames = rgb[[0,5,10,16,21]]
    for what,pixels in (("strip",np.hstack(frames)),("crop",rgb[10,16:176,80:240])):
        tile = new/(label+"-"+what+".png")
        Image.fromarray(pixels).save(tile)
        result[what+"_sha256"]=sha(tile)

for x,y in ("AB","AC","BD","CD","AD"):
    a,b=inputs[x],inputs[y]
    assert a.keys()==b.keys()
    changed=sorted(k for k in a if digest(a[k])!=digest(b[k]))
    assert changed=={"AB":["text"],"CD":["text"],"AC":["cond_video"],"BD":["cond_video"],
                     "AD":["cond_video","text"]}[x+y],changed
    comp=report["difference"][y+"_vs_"+x]={"changed_request_fields":changed}
    for mode in ("one","eight"):
        left,right=traces[x,mode],traces[y,mode]
        assert (digest(left["refined"])==digest(right["refined"]))==("text" not in changed)
        comp[mode]={k:tools.difference(right[k],left[k]) for k in ("refined","video","audio")}
    rgb,pcm=media[x]
    frames,samples=media[y]
    video=tools.difference(frames,rgb)
    video["psnr_db"]=float(20*np.log10(255/video["rms"])) if video["rms"] else None
    video["changed_frames"]=int(np.any(frames!=rgb,axis=(1,2,3)).sum())
    comp.update(rgb24=video,pcm=tools.difference(samples,pcm))
report["layout"]={k:inputs["A"][k].tolist() for k in ("segments","sigmas")}
report["first_step_and_reference_exact"]=True
print(json.dumps(report,indent=2,allow_nan=False))
