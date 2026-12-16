"""Reconcile local and cumulative status, compare matched latents and short hidden states."""
import csv
from collections import Counter
import json
import sys

import numpy as np
from inputs import private, public, sha


def distance(x,y):
    x,y = x.astype(np.float64),y.astype(np.float64)
    d = x-y
    def norm(z):
        return np.sqrt((z*z).sum())
    a,b = norm(x),norm(y)
    assert np.isfinite(a+b) and min(a,b)>0
    return dict(rel=float(norm(d)/b), cos=float((x*y).sum()/(a*b)),
                maximum=float(np.max(abs(d))), rms_ratio=float(a/b))


def save(name, rows):
    with (public/name).open("w", newline="") as f:
        w=csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def stats(folder):
    rows = [r.split() for r in (folder/"stats.txt").read_text().splitlines()]
    scalar = {r[0]:float(r[1]) for r in rows if len(r)==2}
    assert scalar["forwards"]==8 and scalar["ring_bytes"]==0
    inputs = [r for r in rows if len(r)==3]
    assert len(inputs)==21
    steps = [list(map(int,r[1:])) for r in rows if r[0]=="step"]
    assert len(steps)==8
    ops = list(csv.DictReader((folder/"ops.csv").open()))
    cum = 0
    seen = Counter()
    indexed = {}
    for step in range(-1,8):
        for op in ops:
            if int(op["step"]) != step:
                continue
            b, name = int(op["block"]), op["operation"]
            assert int(op["fatal"])==0
            warning=int(op["warning"])
            k=(step,b,name)
            indexed[(*k,seen[k])]=warning
            seen[k]+=1
            cum |= warning
        if step==-1:
            assert cum==scalar["refiner"]
        else:
            assert steps[step]==[step,0,0,0,cum]
            for block in range(50):
                for name in ("qkv","attention","out","fc1","fc2"):
                    n=(int(scalar["rows"])+4095)//4096 if name in ("fc1","fc2") else 1
                    assert seen[step,block,name]==n
    assert len(indexed)==len(ops)
    return dict(inputs=inputs, steps=steps, metrics=scalar, post=sha(folder/"post.f32")), indexed


def compare(tag, folders, hidden):
    info, ops = zip(*(stats(d) for d in folders))
    assert info[0]["inputs"]==info[1]["inputs"] and ops[0].keys()==ops[1].keys()
    (public/(tag+"-stats.json")).write_text(json.dumps(dict(zip(("w8","w4"),info)),indent=2))
    sizes = {r[0]:int(r[1]) for r in info[0]["inputs"]}
    nv,na = sizes["video"],sizes["audio"]
    data = [np.fromfile(d/"post.f32", "<f4").reshape(8,nv+na) for d in folders]
    latent=[]
    for step in range(8):
        for modality,span in (("video",slice(None,nv)), ("audio",slice(nv,None))):
            y,x=[v[step,span] for v in data]
            m=distance(x,y)
            latent.append(dict(pair=tag, step=step, modality=modality, **m,
                               decoded_scale_max=m["maximum"]/(4 if modality=="audio" else 1)))
    save(tag+"-latent.csv", latent)
    flags = []
    for (s,b,op,chunk),a in ops[0].items():
        c = ops[1][s,b,op,chunk]
        if a or c:
            flags.append(dict(step=s,block=b,operation=op,chunk=chunk,w8=a,w4=c,added=c & ~a,removed=a & ~c))
    save(tag+"-warnings.csv", flags)
    print(tag, "warnings", Counter((r["operation"],r["w8"],r["w4"]) for r in flags),flush=True)
    if hidden:
        rows=int(info[0]["metrics"]["rows"])
        old,new=[np.memmap(d/"hidden.f32","<f4","r",shape=(8,50,rows,5376)) for d in folders]
        blocks=[]
        for s in range(8):
            for b in range(50):
                blocks.append(dict(step=s,block=b,**distance(new[s,b],old[s,b])))
        save(tag+"-hidden.csv",blocks)
        for d in folders:
            (public/(d.name+"-ops.csv")).write_bytes((d/"ops.csv").read_bytes())
        before=private/"before"/folders[1].name
        if not before.exists():
            return
        initial=list(csv.DictReader((before/"ops.csv").open()))
        assert len(initial)==261
        bad=next(int(r["block"]) for r in initial if int(r["fatal"]))
        prev=np.memmap(before/"hidden.f32","<f4","r",shape=(50,rows,5376))
        assert np.array_equal(prev[:bad],new[0,:bad])
        (public/(tag+"-failed.csv")).write_bytes((before/"ops.csv").read_bytes())
        print("first fatal",bad,"prefix identical",flush=True)


if __name__=="__main__":
    if sys.argv[1]=="short":
        for scene in ("mug","boat"):
            tag="short_"+scene
            compare(tag,[private/f"{tag}_w{bits}" for bits in (8,4)],True)
    else:
        from run import titles
        for scene in sys.argv[1:]:
            for i,name in ((0,"dense"),(2,"spark_cache")):
                compare(scene+"_"+name,[private/(scene+"_observed_"+t) for t in titles[i:i+2]],False)
