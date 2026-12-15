"""Offline Phase 4C.3 evaluation. Run in a fresh private work directory under gpu.sh."""
from pathlib import Path
import csv
import json
import os
import subprocess
import sys
import numpy as np
import tests as t

D, R, F, HP = (Path(os.environ[k]) for k in ("D", "R", "F", "HP"))
suite = sys.argv[1] if __name__ == "__main__" else None
metrics = Path("metrics")
manifest = json.loads((D/"manifest.json").read_text())


def records(file):
    with file.open() as stream:
        return list(csv.DictReader(stream))


def save(name, rows):
    with (metrics/(name+".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def replay(jobs):
    data = "".join(f"{p} {kind} {pol} tmp/{case}\n" for p, kind, pol, case in jobs)
    proc = subprocess.run(["build/test_volta_spark", "--replay"], text=True, input=data,
                          stdout=subprocess.PIPE, check=True)
    result = {}
    for line in proc.stdout.splitlines():
        dst, admission, warnings = line.split(",")
        result[Path(dst).name] = (int(admission), int(warnings))
    assert len(result) == len(jobs)
    return result


def read(key, n, h):
    return (np.memmap(f"tmp/{key}.out", "f4", "r", shape=(n,h,128)),
            np.memmap(f"tmp/{key}.lse", "f4", "r", shape=(h,n)))


def compare(group):
    project = group == "project"
    expected = {(x["case"],x["mode"],x["policy"]): (int(x["admission"]),int(x["warnings"]))
                for x in records(F/"public/corpus-policy.csv")}
    report, decisions = [], []
    for c in manifest:
        name, n, h, sparse, base = (c[k] for k in ("name","n","h","sparse","base"))
        real = "-" in name
        if c.get("stats") or (project and not real and name != "full"):
            continue
        path = R/"data"/("rb_"+name if real else "bench") if project else D/"data"/name
        sink = sparse//64
        modes = ("p20","all") if real and not project else ("p20" if sink >= 2 else "all",)
        policies = ("normal","diagnostic","strict") if h < 56 else ("normal",)
        results = replay([(path, "project" if project else m, pol, f"{name}-{m}-{pol}")
                          for m in modes for pol in policies])
        logical = np.load(D/"data"/name/"logical.npy")
        tags = t.o.layout(t.CASES[base][1])[0] if base else np.repeat("video", n)
        for m in modes:
            key = name+"-"+m+"-"
            y, ls = read(key+"normal", n, h)
            assert results[key+"normal"] == (0,0)
            if project:
                perm = np.fromfile("tmp/"+key+"normal.perm","i4").reshape(h,sparse)
                assert np.array_equal(perm, np.fromfile(path/"perm","i4").reshape(h,sparse)), name
                table = np.fromfile(path/"table","i4")
                mapping = np.tile(table,(h,1))
                mapping[:,:sparse] = table[perm]
                assert np.array_equal(mapping,np.fromfile(path/"map","i4").reshape(h,n))
                if name == "full":
                    for arr, file in ((y,"engine_y"),(ls,"engine_lse")):
                        t.bits(arr, np.memmap(path/file,"f4","r",shape=arr.shape))
                    print("bench: permutation, map, O, LSE all bits identical",flush=True)
                    continue
                prev = t.read_gpu(path, "D.p20",n,h,(n+63)//64)
                t.bits(y[mapping[0]],prev[0])
                t.bits(ls[:,mapping[0]],prev[1])
            for pol in policies[1:]:
                status = results[key+pol]
                if project:
                    if pol=="diagnostic":
                        assert status==(0,80)
                    else:
                        assert status[0] and not status[1]
                else:
                    assert status==expected[name,m,pol], (name,m,pol,status,expected[name,m,pol])
                got = read(key+pol,n,h)
                if status[0]:
                    assert all(np.isnan(x).all() for x in got)
                else:
                    t.bits(got[0],y)
                    t.bits(got[1],ls)
                decisions.append(dict(case=name,mode=m,policy=pol,admission=status[0],warnings=status[1],
                                      result="invalidated" if status[0] else "bit_exact"))
            for head in range(h):
                stream = tags[logical[head]]
                ids = t.sample_rows(base, stream, sparse)
                groups = {tag: stream[ids]==tag for tag in np.unique(stream[ids])}
                step = "all_oracle" if m=="all" and real else "D_oracle"
                if real:
                    groups["pure_video"] = groups["video"] & (ids < sink*64)
                    groups["mixed_video"] = groups["video"] & (ids >= sink*64)
                for tag, mask in groups.items():
                    idx = ids[mask]
                    ref = t.reference(f"{name}.{head}.{tag}.{step}")
                    if project:
                        idx = mapping[head,idx]
                    stats = t.evaluate(y[idx,head],ls[head,idx],ref)
                    assert stats["new"] == "pass", (name,head,tag,stats)
                    report.append(dict(case=name,head=head,tag=tag,step=step,rows=len(idx),**stats))
        print(name,len(report),flush=True)
    assert len(report)==(216 if project else 1628+432)
    assert len(decisions)==(72 if project else 176)
    save(group,report)
    save(group+"-policy",decisions)


def wide():
    from precision import fill
    prior = records(F/"public/wide.csv")
    oracle = records(HP/"export/oracle.csv")
    jobs = []
    for row in prior:
        name = row["name"]
        root = F/"data"/name
        m, = [p.name.split(".")[1] for p in root.glob("D.*.normal.out")]
        jobs.append((root,m,"normal",name))
    status = replay(jobs)
    result = []
    for old,(root,m,_,name) in zip(prior,jobs):
        assert status[name] == (0,0)
        y, ls = read(name,129,1)
        prev = t.read_gpu(root, "D."+m,129,1,3)
        t.bits(y,prev[0])
        t.bits(ls,prev[1])
        rows = sorted((r for r in oracle if r["name"]==name),key=lambda r:int(r["row"]))
        def ref(a,l):
            return fill([float(r[a]) for r in rows]),np.repeat([float(r[l]) for r in rows],[64,64,1])
        current = t.evaluate(y[:,0],ls[0],ref("reference","lse"))["new"]
        fixed = t.evaluate(y[:,0],ls[0],ref("fixed","fixed_lse"))["new"]
        assert (old["current"],old["fixed"]) == (current,fixed)
        result.append(dict(name=name,current=current,fixed=fixed,bit_exact=1))
    assert len(result)==334
    save("wide",result)
    extra = []
    for row in records(F/"public/extra.csv"):
        name = row["case"]
        root = F/"data"/name
        if "summary" in name or "bridge" in name:
            extra.append(dict(case=name,scope="fixed-mask-only",result=row["new"]))
            continue
        n = int((root/"description").read_text().split()[0])
        assert replay([(root,"all","normal",name)])[name]==(0,0)
        for x,y in zip(read(name,n,1),t.read_gpu(root,"D.all",n,1,(n+63)//64)):
            t.bits(x,y)
        extra.append(dict(case=name,scope="product-bits",result=row["new"]))
    save("extra",extra)


if __name__ == "__main__":
    if suite == "wide":
        wide()
    else:
        compare(suite)
