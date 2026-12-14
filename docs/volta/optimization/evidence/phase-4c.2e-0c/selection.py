"""Compare read-only screens. Ground truth is available only on the tested rows."""
import csv
import json
from collections import Counter
from pathlib import Path
import os

import numpy as np
from tests import D, DATA, OUT, operands, write
from real import conditional


def score(group, name, eligible, sample, bad):
    flag = eligible[sample]
    assert len(flag) == len(bad)
    return dict(group=group, method=name, population=len(eligible), flagged=int(eligible.sum()), tested=len(bad),
                tp=int((flag & bad).sum()), fp=int((flag & ~bad).sum()),
                tn=int((~flag & ~bad).sum()), fn=int((~flag & bad).sum()))


def model(c, mode):
    name, n, sparse = (c[key] for key in ('name','n','sparse'))
    root = DATA/name
    pre = f"D.{mode}.normal."
    keep = sparse//64 if mode=='all' else round(.2*(sparse//64))
    (_, _, v), _, (_, sv, _, _) = operands(root, mode, n, 1, 0, keep, sparse)
    y = np.fromfile(root/(mode+".fast"),"f4").reshape(-1,128)[:n]
    ls = np.fromfile(root/(pre+"lse"),"f4")
    err, den = np.fromfile(root/(pre+"observed"),"f8").reshape(-1,6).T[-2:]
    peak = np.maximum(abs(v).max(axis=0),abs(sv).max(axis=0))
    gap = (err/den)[:,None]*peak[None]
    length = np.linalg.norm(y.astype(float), axis=1)
    p = np.linalg.norm(gap,axis=1) > .002/1.002*length
    p |= gap.max(axis=1) > .01*np.maximum(1., abs(y).max(axis=1))
    detail = (gap > .002/1.002*abs(y)).any(axis=1)
    row = np.fromfile(root/(mode+".mark"),"u1").astype(bool)
    candidates = dict(row=row, head=np.full(n, row.any()), tile=np.repeat(np.logical_or.reduceat(
        row, np.arange(0,n,64)),64)[:n], cast=p, component=detail, union=row | p)
    with np.load(root/(mode+".checks.npz")) as db:
        ids = db["rows"]
        failed = np.array([conditional(y[i],ls[i],r,l) for i,r,l in zip(ids,db["y"],db["l"],strict=True)])
    return [score(mode,key,x,ids,failed) for key,x in candidates.items()]


def sweep():
    with (OUT/"wide.csv").open() as f:
        a = [x for x in csv.DictReader(f) if x["variant"]=="k15"][:334]
    with (Path(os.environ["B"])/"export"/"sweep.csv").open() as f:
        by = {(x["name"], x["row"]):x for x in csv.DictReader(f) if x["variant"]=="k15"}
    with (OUT/"oracle.csv").open() as f:
        lookup = {(x["name"], x["row"]): x for x in csv.DictReader(f)}
    samples = np.arange(334)
    bad = np.array([x["new"]=="fail" for x in a])
    tests = dict(row=[], cast=[], condition=[], exponent=[], union=[])
    for x in a:
        key = x["name"]
        group = [by[key,r] for r in ("0","64","128")]
        b = np.array([float(t["bound"]) for t in group])
        y = np.array([abs(float(x["y"+t["row"]])) for t in group])
        norm = lambda t: np.linalg.norm(t*[8,8,1])
        # Retrospective component cancellation uses the high-precision oracle.
        cond = any(float(lookup[key,t["row"]]["indicator"]) > 4 for t in group)
        cast = norm(b) > .002/1.002*norm(y) or max(b) > .01*max(1.,max(y))
        extreme = float(group[0]["gap"]) >= 100
        for k,v in zip(tests,[int(x["marked"])>0,cast,cond,extreme,cast or cond or extreme],strict=True):
            tests[k].append(v)
    return [score("wide", k, np.array(v), samples, bad) for k,v in tests.items()]


if __name__ == "__main__":
    aggregate = {}
    for c in json.loads((D/"manifest.json").read_text()):
        if "-" in c["name"]:
            for m in ("p20", "all"):
                for item in model(c,m):
                    k = item.pop("method")
                    item.pop("group")
                    aggregate.setdefault((m,k),Counter()).update(item)
    write(OUT/"screen.csv", sweep()+[dict(group=m,method=k,**d) for (m,k),d in aggregate.items()])
