"""Supplement stratification with every affected query in each real capture."""
import csv

import numpy as np
import oracle as o
from compare import grouped,measure
from compare_scaled import read_gpu
from fixtures import DATA
from fixtures_scaled import open_array


def inspect(row):
    name,mode = row["case"],row["mode"]
    root = DATA/name
    n,h,sparse = map(int,(root/"description").read_text().split())
    t = (n+63)//64
    q,k,v = open_array(root/"fp","f4",(3,n,128)).astype(float)
    a,scores = o.routing(q,k,sparse)
    raw = o.summarize(a,k,v)
    score = open_array(root/("D."+mode+".normal.scores"),"f4",(t,t))
    keep = int(row["keep"])
    ref,mask = [o.select(x,sparse//64,keep) for x in (scores,score)]
    changed = (ref!=mask).any(1)
    ids = np.flatnonzero(np.repeat(changed,64)[:n])
    o.require(changed.sum()==int(row["changed"]) and h==1,"changed")
    dense = o.dense(q[ids],k,v)[::3]
    mass = []
    result = []
    for m in (ref,mask):
        selected = grouped(q,k,v,ids,m,o.masked)
        mass.append(np.exp(selected[1]-dense[1]))
        result.append(grouped(q,k,v,ids,m,o.spark,~m,raw))
    diff = mass[1]-mass[0]
    route = measure(result[1][0],result[0][0],result[1][1],result[0][1])
    errors = [measure(y[0],dense[0])[0] for y in result]
    extra = [None]*7
    if mode=="p20":
        def read(path):
            out,ls = read_gpu(root,path+"."+mode,n,h,t)
            return out[ids,0],ls[0,ids]
        original,got = read("A"),read("D")
        prefix = "D.p20.normal."
        ex = np.fromfile(root/(prefix+"shifts"),"i4")
        w = (t+15)//16*16
        actual = open_array(root/(prefix+"actual"),"f2",(3,t*64,128))
        restored = [np.ldexp(actual[i,:n].astype(float),ex[i*n:(i+1)*n,None]) for i in range(3)]
        kv = open_array(root/(prefix+"kv"),"f2",(2,w,128))[:,:t].astype(float)
        ks = np.fromfile(root/(prefix+"ks"),"i4")[:t]
        bias = np.fromfile(root/(prefix+"bias"),"f4")[:t].astype(float)
        operand = (np.ldexp(kv[0],ks[:,None]),np.ldexp(kv[1],ex[-1]),bias,None)
        target = grouped(*restored,ids,mask,o.spark,~mask,operand)
        extra = [measure(got[0],original[0])[0],*measure(got[0],target[0],got[1],target[1])]
    return [name,mode,len(ids),mass[0].mean(),mass[1].mean(),diff.mean(),abs(diff).max(),
            route[0],route[4],*errors,*extra]


with open("changed.csv","w",newline="") as f,open("real-selection.csv") as src:
    write = csv.writer(f,lineterminator="\n").writerow
    write("case mode rows cpu_mass gpu_mass delta max_delta route_rel route_lse cpu_dense gpu_dense "
          "D_A D_rel D_cos D_abs D_peak D_lse passed".split())
    for row in csv.DictReader(src):
        if int(row["changed"]):
            write(inspect(row))
