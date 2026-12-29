"""Compare the full trajectories and combine stage markers with the NVML trace."""
import csv
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from i16e_full_inputs import CASES, OUT, DATA, REF, check_run, old_paths, read, records, save, sha
from i16e_full import PLAN, tag
from i16e_short import norms


def write(path, rows, fields=None):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fields or list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def quality(case):
    folder = OUT/case
    folder.mkdir(exist_ok=True)
    name = case+"_I16E_observed"
    current = read(OUT/(name+".json"))
    assert current["sha256"] == sha(Path(current["path"]))
    inputs = read(OUT/"inputs.json")["controls"][case]
    runs, flags, values = {}, {}, {}
    for m in ("W8","A","I16E"):
        d = DATA/name if m=="I16E" else old_paths(case,m)[1]
        st, ops, y = check_run(d,case)
        if m=="I16E":
            assert st==current["stats"] and sha(d/"ops.csv")==current["files"]["ops.csv"]
        else:
            assert st["post"]==inputs[m]["post"] and sha(d/"ops.csv")==inputs[m]["ops"]
        runs[m], flags[m], values[m] = st, ops, y
    assert runs["W8"]["inputs"]==runs["A"]["inputs"]==runs["I16E"]["inputs"]
    assert list(flags["W8"])==list(flags["A"])==list(flags["I16E"])
    old = {(int(r["step"]),r["modality"]):r for r in records(REF/(case+"-latent.csv"))}
    rows = []
    for s in range(8):
        for kind, cols in (("video",slice(2903040)),("audio",slice(2903040,None))):
            ref = values["W8"][s,cols]
            a = norms(values["A"][s,cols], ref)
            for k in ("cos","maximum","rms_ratio","rel"):
                np.testing.assert_allclose(a[k],float(old[s,kind][k]),rtol=2e-12,atol=1e-14)
            for m in ("A","I16E"):
                q = a if m=="A" else norms(values[m][s,cols],ref)
                rows.append(dict(case=case,method=m,step=s,modality=kind,**q,
                                 decoded_scale_max=q["maximum"]/(4 if kind=="audio" else 1),
                                 improvement_pct=100*(1-q["rel"]/a["rel"])))
    write(folder/"latent.csv", rows)
    prior = {(int(r["step"]),int(r["block"]),r["operation"],int(r["chunk"])):r
             for r in records(REF/(case+"-warnings.csv"))}
    warnings = []
    for key,w in flags["W8"].items():
        s,b,op,ch = key
        a,i = flags["A"][key],flags["I16E"][key]
        if w or a:
            r = prior.pop(key)
            assert (int(r["w8"]),int(r["w4"])) == (w,a)
        warnings.append(dict(step=s,block=b,operation=op,chunk=ch,fatal=0,W8=w,A=a,I16E=i,
                             added_W8=i & ~w,removed_W8=w & ~i,added_A=i & ~a,removed_A=a & ~i))
    assert not prior
    write(folder/"warnings.csv", warnings)
    counts = {}
    for m, codes in flags.items():
        total = 0
        for v in codes.values():
            total |= v
        counts[m] = dict(mask=total, occurrences=sum(bool(v) for v in codes.values()),
            by_operation=dict(Counter(k[2] for k,v in codes.items() if v)),
            bit_counts={str(bit):sum(bool(v&bit) for v in codes.values()) for bit in (1,2,4,8,16,32,64,128)},
            fc2_main=[[s,b,c] for (s,b,k,c),v in codes.items() if s>=0 and k=="fc2" and v&2],
            fc2_watch={str(b):[codes[0,b,"fc2",i] for i in range(8)] for b in (13,36)})
    changes = {}
    for m in ("W8","A"):
        for kind in ("added","removed"):
            key = kind+"_"+m
            changes[key] = dict(Counter(r["operation"] for r in warnings if r[key]))
    summary = {}
    for r in rows[-4:]:
        if r["method"]=="I16E":
            score = dict(relative=r["rel"]<=.05, cosine=r["cos"]>=.998, rms=.98<=r["rms_ratio"]<=1.02,
                         no_new_warning=not changes["added_W8"])
            summary[r["modality"]] = dict(**r, gates=score, passed=all(score.values()))
    doc = dict(controls=runs, warnings=counts, changes=changes, final=summary)
    save(folder/"metrics.json", doc)
    for kind,r in summary.items():
        print(case,kind,r["rel"],r["improvement_pct"],r["gates"])
    print(changes,counts["I16E"]["fc2_watch"])


def resources(item):
    n = tag(item)
    d = DATA/n
    run = read(OUT/(n+".json"))
    assert run == read(d/"confirmed.json")
    assert all(sha(d/file)==digest for file,digest in run["files"].items())
    wall = run["wall"]
    trace = np.loadtxt(d/"nvml.csv", delimiter=",")
    assert (trace[1:,0] > trace[:-1,0]).all() and wall["begin_ns"] <= trace[0,0] <= trace[-1,0] <= wall["end_ns"]
    keys = ("device_mib","process_mib","rss_kib","swap_kib")
    assert all(wall[k]==v for k,v in zip(keys,trace[:,1:].max(0),strict=True))
    gaps = np.diff(trace[:,0])*1e-6
    result = dict(name=n, wall=wall, samples=len(trace), median_ms=float(np.median(gaps)), max_ms=float(max(gaps)),
                  idle_mib=float(run["started"]["idle"].split(",")[0]), peak_stage=None, stages=[])
    if item[2]=="observed":
        stages = [(int(t),stage) for t,stage in csv.reader((d/"stages.csv").open())]
        assert all(a[0]<=b[0] for a,b in zip(stages,stages[1:]))
        assert wall["begin_ns"]<=stages[0][0] and stages[-1][0]<wall["end_ns"]
        stages = [(wall["begin_ns"],"startup")]+stages+[(wall["end_ns"],"exit")]
        for (t,stage),(end,_) in zip(stages,stages[1:]):
            samples = trace[(trace[:,0]>=t)&(trace[:,0]<end)]
            peak = dict(zip(keys,samples[:,1:].max(0).tolist() if len(samples) else [None]*4))
            result["stages"].append(dict(stage=stage, start_ns=t, end_ns=end, samples=len(samples),**peak))
            if t <= trace[trace[:,2].argmax(),0]<end:
                result["peak_stage"]=stage
        assert sum(s["samples"] for s in result["stages"])==len(trace)
    return result


def performance():
    runs = [resources(item) for item in PLAN]
    w,i = [r["wall"] for r in runs[-2:]]
    result = dict(runs=runs, wall_ratio=i["wall_s"]/w["wall_s"],
                  denoise_ratio=i["perf"]["denoise_ms"]/w["perf"]["denoise_ms"],
                  process_saving_mib=w["process_mib"]-i["process_mib"], device_saving_mib=w["device_mib"]-i["device_mib"],
                  weights_saving_bytes=20208156672-12067012608)
    save(OUT/"resources.json",result)
    print([(r["name"],r["peak_stage"],r["wall"]["wall_s"],r["wall"]["process_mib"]) for r in runs])


if __name__=="__main__":
    if sys.argv[1]=="performance":
        performance()
    else:
        quality(sys.argv[1])
