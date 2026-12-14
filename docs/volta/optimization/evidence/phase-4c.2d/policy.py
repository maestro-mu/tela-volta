"""Separate diagnostic status from FP64 reconstructions of P16 error on the normal path."""
import csv
import os
from pathlib import Path

import numpy as np
import oracle as o
from compare import grouped
from compare_scaled import OLD_REAL,read_gpu,rounding
from fixtures_scaled import DATA,TARGETS,open_array


def compare(target):
    name = "-".join(map(str,target))
    root = DATA/name
    n,h,sparse = map(int,(root/"description").read_text().split())
    t = (n+63)//64
    width = (t+15)//16*16
    ids = np.array(OLD_REAL[TARGETS.index(target)]["sample"])
    prefix = "D.p20.normal."
    ex = np.fromfile(root/(prefix+"shifts"),"i4")
    half = open_array(root/(prefix+"actual"),"f2",(3,t*64,128))
    q,k,v = [np.ldexp(half[i,:n].astype(float),ex[i*n:(i+1)*n,None]) for i in range(3)]
    old = Path(os.environ["C"])/root
    cpu = open_array(root/"p20","?",(t,t))
    gpu = o.select(open_array(root/(prefix+"scores"),"f4",(t,t)),sparse//64,94)
    full = np.ones_like(cpu)
    exact = o.dense(q[ids],k,v)[::3]
    semantic = ex[:2*n].any()

    def representatives(folder,key):
        kv = open_array(folder/(key+"kv"),"f2",(2,width,128))[:,:t].astype(float)
        ks = np.fromfile(folder/(key+"ks"),"i4")[:t]
        bias = np.fromfile(folder/(key+"bias"),"f4")[:t]
        return np.ldexp(kv[0],ks[:,None]),np.ldexp(kv[1],ex[-1]),bias.astype(float),None

    cpu_summary = representatives(old,"")
    gpu_summary = representatives(root,prefix)
    for path,mask,summary in (("Dense",full,None),("all",full,None),("A",cpu,cpu_summary),("D",gpu,gpu_summary)):
        if summary is None:
            # K128 Dense fast, K64 Dense semantic and all Spark. Exact normalized error
            # after replaying running maxima, holding dot, exp and denominator in FP64.
            tile = 128 if path=="Dense" and not semantic else 64
            z = q[ids] @ k.T/np.sqrt(128)
            peak = np.maximum.accumulate(np.maximum.reduceat(z,np.arange(0,n,tile),axis=1),axis=1)
            peak = np.repeat(peak,tile,axis=1)[:,:n]
            p = np.exp(z-peak)
            delta = ((p.astype("f2").astype(float)-p)*np.exp(peak-exact[1][:,None])) @ v
            pe = np.linalg.norm(delta)/np.linalg.norm(exact[0])
            yield [name,path,tile,pe,0,pe]
        else:
            ref = grouped(q,k,v,ids,mask,o.spark,~mask,summary)
            y,lse = read_gpu(root,path+".p20",n,h,t)
            parts = rounding(q,k,v,summary,mask,ids,ref,(y[ids,0],lse[0,ids]))
            yield [name,path,64,*np.sqrt(np.array(parts[1:4])/parts[0])]


with open("probability.csv","w",newline="") as f:
    writer = csv.writer(f,lineterminator="\n")
    writer.writerow("case path tile exact summary both".split())
    for target in TARGETS:
        writer.writerows(compare(target))
