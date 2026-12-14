"""Follow-up to the observed edge/head 2 failure. Preserve the original fixture."""
import csv
import sys

import numpy as np
import oracle as o
from compare import grouped,measure
from compare_scaled import bits,read_gpu
from fixtures import DATA


def prepare():
    fp = np.fromfile(DATA/"edge/fp","f4").reshape(3,129,4,128)[:,:,2].copy()
    jobs = []
    for name,value in [("tiny",0),("unit",1)]:
        root = DATA/name
        root.mkdir(exist_ok=True)
        fp[2,0,0] = value
        fp.tofile(root/"fp")
        (root/"description").write_text("129 1 129\n")
        q,k,v = fp.astype(float)
        a,s = o.routing(q,k,129)
        mask = o.select(s,2,1)
        sk,sv,b,_ = o.summarize(a,k,v)
        np.pad(np.stack([sk,sv]),((0,0),(0,13),(0,0))).tofile(root/"kv64")
        np.pad(b,(0,13)).tofile(root/"bias64")
        mask.tofile(root/"p20")
        o.complement_words(mask).tofile(root/"p20.bits")
        for policy in ("normal","diagnostic","strict"):
            for path,mode in [("A","p20"),("D","p20"),("D","all")]:
                jobs.append(f"{name} {mode} {policy} check {path} 1")
    with open("limits.jobs","w") as f:
        print(*jobs,sep="\n",file=f)


def compare():
    with open("limits.csv") as f:
        rows = list(csv.DictReader(f))
    with open("limits-check.csv","w",newline="") as f:
        write = csv.writer(f,lineterminator="\n").writerow
        write("case mode path ref_peak fp32_peak output_peak rel cos absolute lse status".split())
        for name in ("tiny","unit"):
            root = DATA/name
            q,k,v = np.fromfile(root/"fp","f4").reshape(3,129,128).astype(float)
            a,s = o.routing(q,k,129)
            sk,sv,b,_ = o.summarize(a,k,v)
            # All components are exact binary16 after scaling. D's dumped bytes on
            # the original 4-head input are independently verified by compare_gpu.
            for x in (q,k,v,sk,sv):
                o.require(np.array_equal(x,x.astype("f2").astype(float)),"rounding")
            for path,mode in [("A","p20"),("D","p20"),("D","all")]:
                mask = o.select(s,2,1 if mode=="p20" else 2)
                ref = grouped(q,k,v,np.arange(129),mask,o.spark,~mask,(sk,sv,b.astype("f4"),None))
                y,lse = read_gpu(root,path+"."+mode,129,1,3)
                if name=="tiny" and mode=="p20":
                    original = read_gpu(DATA/"edge","D.p20",129,4,3)
                    bits(y[:,0],original[0][:,2])
                    bits(lse[0],original[1][2])
                for r in rows:
                    if (r["case"],r["path"],r["mode"])!=(name,path,mode):
                        continue
                    yp,lp = read_gpu(root,path+"."+mode,129,1,3,r["policy"])
                    if int(r["admission"]):
                        o.require(np.isnan(yp).all() and np.isnan(lp).all(),"invalid strict")
                    else:
                        bits(yp,y)
                        bits(lp,lse)
                rel,cos,err,peak,ls,ok = measure(y[:,0],ref[0],lse[0],ref[1])
                write([name,mode,path,peak,float(np.float32(peak)),abs(y).max(),rel,cos,err,ls,
                       "pass" if ok else "fail"])


if __name__=="__main__":
    prepare() if sys.argv[1]=="prepare" else compare()
