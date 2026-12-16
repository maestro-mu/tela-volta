"""Locate strict range rejections in the fixed rows, including the W8 control."""
import csv
import numpy as np

from analysis import save
from experiment import invoke
from inputs import public
from projections import read, run


def strict_status(tensors, begin, end):
    t=[tensors[0][begin:end],*tensors[1:]]
    try:
        invoke(t,check=lambda t,y:{})
    except AssertionError as error:
        if error.args!=((end-begin,len(t[1]),t[0].shape[1],2),):
            raise
        return 2
    return 0


def isolate(tensors, begin, end):
    if not strict_status(tensors,begin,end):
        return []
    if end-begin==1:
        return [begin]
    mid=(begin+end)//2
    return isolate(tensors,begin,mid)+isolate(tensors,mid,end)


if __name__=="__main__":
    fixed=list(csv.DictReader((public/"projections.csv").open()))
    wide=list(csv.DictReader((public/"outliers.csv").open()))
    rows=[]
    for row in fixed:
        if row["scope"]!="both" or not int(row["strict_batch"]):
            continue
        index=int(row["index"])
        w4,w8=read(index)
        for name,t in (("W8",w8),("W4",w4)):
            for j in isolate(t,0,128):
                scene="mug" if j>=64 else "boat"
                rows.append(dict(index=index,stem=row["stem"],format=name,scene=scene,
                                 step=(j%64)//8,sample=j%8,row=((734 if scene=="mug" else 585)-1)*(j%8)//7,status=2))
        if not any(int(x["index"])==index for x in wide):
            wide.extend(run(index,True))
    save("outliers.csv",wide)
    if rows:
        save("strict.csv",rows)
    print(rows)
