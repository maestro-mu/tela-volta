"""Run strict Linear on fixed evaluation rows. Independent CPU FP64 for both stored formats."""
import ctypes as ct
import csv
import json
import sys
import numpy as np
from analysis import distance, save
from convert import arrays, check, digest, shapes, stems
from inputs import packed, private, public, sha
from oracle import reference, real
from schema import tensor, parts

ledger = json.loads((public/"ledger.json").read_text())["projections"]
scenes = ("boat","mug")
samples = [np.memmap(private/f"short_{scene}_w8/samples.f32", "<f4", "r").reshape(8, -1) for scene in scenes]
widths = [8*k for n,k in shapes]
offsets = np.cumsum([0]+widths)
assert all(s.shape == (8,offsets[-1]) for s in samples)


def read(i):
    n,k = shapes[i]
    x = np.concatenate([s[:,offsets[i]:offsets[i+1]].reshape(-1,k) for s in samples])
    items = {s:tensor(packed, stems[i]+"."+s) for s in parts}
    a,b,c = arrays(i)
    assert list(map(digest, (a,b,c))) == list(ledger[i]["inputs"].values())
    assert check(i,items) == ledger[i]["outputs"]
    return [x]+list(items.values())+[None], [x,a,b[:,0],None,None,None,None]


def run(i, extra=False):
    from experiment import invoke, probe
    new,old=read(i)
    n,k=shapes[i]
    rows=np.arange(128)
    cols=np.arange(n) if extra else np.unique(np.r_[0,1,7,8,31,32,255,256,np.linspace(0,n-1,64,dtype=int)])
    out=[]
    def audit(t,y):
        assert np.all(np.isfinite(y))
        for start in range(0,len(cols),512):
            c=cols[start:start+512]
            a,mag=reference(t,rows,c)
            b,_=reference(old,rows,c)
            v=y[:,c].astype(float)
            out.append((v,a,b,mag))
        return {}
    try:
        invoke(new,check=audit)
        strict=0
    except AssertionError as ex:
        # Record a Strict rejection as such. Diagnostic still enforces all fatal checks.
        if ex.args!=((128,n,k,2),):
            raise
        strict=2
        import experiment
        diagnostic=ct.CDLL("./diagnostic.so").probe
        diagnostic.argtypes=probe.argtypes
        diagnostic.restype=probe.restype
        experiment.probe=diagnostic
        try:
            invoke(new,check=audit)
        finally:
            experiment.probe=probe
    actual,ref,base,mag=[np.concatenate(v,axis=1) for v in zip(*out)]
    err=abs(actual-ref)
    bound=err/(.002*mag+1.e-6*abs(ref)+1.e-40)
    data=[]
    for j,scope in enumerate(["both",*scenes]):
        sl=slice(None) if not j else slice(64*(j-1),64*j)
        m=distance(actual[sl],ref[sl])
        q=distance(ref[sl],base[sl])
        f=float(bound[sl].max())
        scale=max(1.,float(abs(ref[sl]).max()))
        row,col=np.unravel_index(abs(ref[sl]-base[sl]).argmax(),base[sl].shape)
        data.append(dict(index=i,stem=stems[i],scope=scope,cols=len(cols),strict_batch=strict,
                         impl_rel=m["rel"],impl_cos=m["cos"],impl_abs=m["maximum"],
                         impl_abs_scaled=m["maximum"]/scale,bound_fraction=f,
                         requant_rel=q["rel"],requant_cos=q["cos"],requant_abs=q["maximum"],
                         max_sample=int(row),max_column=int(cols[col]),
                         pass_impl=int(f<=1 and m["rel"]<.001 and m["cos"]>=.99999 and m["maximum"]<=.01*scale)))
    return data


def floors():
    # Reconstruct old vs new lower bounds from logged nonzero minima (6 significant digits).
    rows=[]
    for scene in scenes:
        folder=private/f"short_{scene}_w4"
        ops=list(csv.DictReader((folder/"ops.csv").open()))
        for b in range(50):
            i=4*b+3
            sm,d=[real(tensor(packed,stems[i]+"."+s)).astype("f") for s in ("smooth_scale","lora_down")]
            d=abs(d/sm)
            floor=np.ldexp(np.where(d>0,d,np.inf).min(1),1-np.frexp(d.max(1))[1])
            for op in ops:
                if op["operation"]!="fc2" or int(op["block"])!=b or int(op["step"])<0:
                    continue
                x=float(op["min_nonzero"])
                prod=x*floor.astype(float)
                shifts=np.where(prod<2.**-126,-124-np.frexp(x)[1]-np.frexp(floor)[1],0)
                rows.append(dict(scene=scene,step=int(op["step"]),block=b,x_min=x,old=float(min(prod)),
                                 shifted=int((shifts>0).sum()),max_shift=int(shifts.max()),
                                 balanced=float(np.ldexp(prod,shifts).min()),fatal=int(op["fatal"])))
    save("fc2-floors.csv",rows)


if __name__=="__main__":
    if sys.argv[1]=="floors":
        floors()
    else:
        assert sha(packed)==json.loads((public/"ledger.json").read_text())["checkpoint"]
        data=[]
        for i in range(200):
            data.extend(run(i))
            if i%10==9:
                print("fixed",i,flush=True)
        save("projections.csv",data)
        indices=set()
        for family in range(4):
            ids=range(family,200,4)
            for metric in ("impl_rel","impl_abs","requant_rel","requant_abs"):
                indices.add(max(ids,key=lambda j:data[3*j][metric]))
            for metric in ("rel","max_abs"):
                indices.add(max(ids,key=lambda j:ledger[j]["weight"][metric]))
        extra=[]
        for i in sorted(indices):
            print("all columns",i,flush=True)
            extra.extend(run(i,True))
        save("outliers.csv",extra)
        print("implementation misses",sum(not r["pass_impl"] for r in data+extra),flush=True)
