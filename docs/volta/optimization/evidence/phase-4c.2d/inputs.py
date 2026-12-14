"""Only run on sweet. Never export data/, old/ or the raw profiler logs."""
import json
import os
from pathlib import Path
import shutil

import numpy as np
import oracle as o
from fixtures_scaled import CASES, DATA, TARGETS, real

C = Path(os.environ["C"])
policies = ["normal", "diagnostic", "strict"]
records = []
jobs = {k: [] for k in "smoke numeric real legacy invalid repeat bench sanitize dense".split()}


def job(group, name, mode="p20", action="check", path="D", policy="normal", repeats=1):
    jobs[group].append(f"{name} {mode} {policy} {action} {path} {repeats}")


def directory(name, n, h, sparse):
    root = DATA/name
    root.mkdir(exist_ok=True)
    (root/"description").write_text(f"{n} {h} {sparse}\n")
    return root


def existing(c):
    name, n, h = c["name"], c["rows"], c["heads"]
    capture = "-" in name
    sparse = o.layout(CASES[c["base"]][1])[3]
    root = directory(name,n,h,sparse)
    src = C/DATA/name
    for item in ["fp", "logical.npy", "kv64", "bias64", *c["modes"], *(m+".bits" for m in c["modes"])]:
        if (src/item).exists():
            shutil.copyfile(src/item,root/item)
    if capture:
        _, raw, logical = real(tuple(map(int,name.split("-"))))
        o.require(np.array_equal(raw[0],np.fromfile(root/"fp","f4").reshape(3,n,128)), "captured FP32")
        o.require(np.array_equal(logical,np.load(root/"logical.npy")), "fixed permutation")
        jobs["dense"].append(name)
        for policy in policies:
            for path in "AD":
                job("real",name,path=path,policy=policy,
                    action="dump" if policy == "normal" and path == "D" else "check")
            job("real",name,"all",policy=policy)
        for path in "BC":
            job("real",name,path=path)
        for mode in ["p10","p50"]:
            job("real",name,mode,"rank")
    else:
        mode = "p20" if sparse >= 128 else "all"
        job("numeric",name,mode,"dump")
        if name in CASES or name in ("mixed","pair","qk","v","boundary","ks_only","dominance"):
            for old in c["modes"]:
                job("legacy",name,old,path="A")
        if name in ("full","forced","short"):
            for other in ("p10","p50","all"):
                job("numeric",name,other,"rank")
    records.append(dict(name=name,n=n,h=h,sparse=sparse,base=c["base"]))


def special(name, x, stats=False, invalid=False):
    _,n,h,_ = x.shape
    root = directory(name,n,h,n)
    x.tofile(root/"fp")
    if invalid:
        for p in policies:
            job("invalid",name,policy=p)
        return
    np.save(root/"logical.npy",np.tile(np.arange(n),(h,1)))
    records.append(dict(name=name,n=n,h=h,sparse=n,base=None,stats=stats))
    job("numeric",name,action="stats" if stats else "dump")


def custom():
    x = np.zeros((3,129,4,128),"f4")
    q,k,v = x[...,0]
    q[:] = 1
    k[:] = 1
    k[64,0] = np.nextafter(np.float32(1),np.float32(2))
    v[:] = (np.arange(129)//64)[:,None]
    q[:,1],k[:,1] = 2.**124,2.**-124
    q[:,2],k[:,2],k[0,2] = 32,-32,32
    k[:,3] = 0
    special("edge",x)
    x = np.zeros((3,1089,3,128),"f4")
    x[0,:,:,0] = 1
    x[1,:,:,0] = -2
    x[1,:64,1,0] = -1
    x[1,:,2,0] = -1-np.arange(1089)//64
    x[2,:,:,1] = (np.arange(1089)//64)[:,None]/16
    special("negative",x)
    x = np.ones((3,129,1,128),"f4")
    x[:2] *= 2.**32
    special("cancellation",x,stats=True)
    x[:2] *= 2.**40
    special("range",x,invalid=True)
    for i,y in enumerate((np.nan,np.inf,-np.inf)):
        a = np.zeros_like(x)
        a[i,0,0,0] = y
        special(f"nonfinite{i}",a,invalid=True)
    for i in range(1,6):
        name = f"bad{i}"
        shutil.copytree(DATA/"129",DATA/name,dirs_exist_ok=True)
        for policy in policies:
            job("invalid",name,action="fault"+str(i),policy=policy)
    for name in ["129","forced","negative","edge","boundary","ks_only","full"]:
        job("repeat",name,action="dump")
    for name in ["full","v","qk","pair","mixed"]:
        job("bench",name,action="time",repeats=11)
    job("bench","mixed",action="time",policy="diagnostic",repeats=11)
    for group in ["sanitize","smoke"]:
        job(group,"boundary",policy="diagnostic")
        job(group,"65","all",action="dump")
        job(group,"negative")
        job(group,"bad3",action="fault3")
        job(group,"nonfinite0")
        job(group,"range")
    job("smoke","forced",action="dump")


if __name__ == "__main__":
    for source in ("cases","controls","pair"):
        for case in json.loads((C/(source+".json")).read_text()):
            existing(case)
    custom()
    Path("manifest.json").write_text(json.dumps(records,indent=2)+"\n")
    for group,lines in jobs.items():
        Path(group+".jobs").write_text("\n".join(lines)+"\n")
        print(group,len(lines))
    for path in (C/DATA).glob("test_*"):
        shutil.copytree(path,Path("old/data")/path.name,dirs_exist_ok=True)
    print("verified",len(TARGETS),"captures")
