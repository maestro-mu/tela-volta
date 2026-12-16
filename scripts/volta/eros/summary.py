"""Reconcile release/observer, compute stage peaks and full-pipeline gates from individual runs."""
import csv
import json
import statistics
import sys

import numpy as np

from analysis import save
from inputs import private, public, old
from run import titles


def runs():
    return {f.stem:json.loads(f.read_text()) for f in sorted(public.glob("*_w[48].json"))}


def stage_report():
    rows=[]
    for tag,doc in runs().items():
        assert doc["exit"]==0 and not doc["leak_mib"] and not doc["swap_kib"]
        if doc["group"]!="observed":
            continue
        folder=private/tag
        stats = (folder/"stats.txt").read_text().splitlines()
        assert "audio_scale 4" in stats and "forwards 8" in stats
        marks = [(doc["begin_ns"],"startup")]
        marks += [(int(t),stage) for t,stage in csv.reader((folder/"stages.csv").open())]
        marks += [(doc["end_ns"],"end")]
        data = np.loadtxt(folder/"nvml.csv",delimiter=",")
        assert data[:,2].max()==doc["process_mib"]
        for (t,label),(end,_) in zip(marks,marks[1:]):
            assert end>=t
            samples=data[(data[:,0]>=t)&(data[:,0]<end)]
            rows.append(dict(tag=tag,stage=label,ms=(end-t)*1e-6,samples=len(samples),
                             process_mib=max(samples[:,2],default=""),device_mib=max(samples[:,1],default=""),
                             rss_kib=max(samples[:,3],default="")))
    assert rows
    save("stages.csv",rows)


def report():
    records = runs()
    complete={}
    for i,title in enumerate(titles):
        def get(group):
            return records[f"mug_{group}_{title}"]
        a = [get(g) for g in ("first","second","third")]
        assert len({d["binary"] for d in a})==1
        assert len({d["sha256"] for d in [*a,get("observed")]})==1
        if i in (0,2):
            label=("AK1" if i==0 else "CK1")
            assert a[0]["sha256"]==json.loads((old/"media.json").read_text())[label]["file_sha256"]
        complete[title]={}
        for key in ("wall_s","process_mib","device_mib","rss_kib","prompt_ms","sheet_ms","pack_ms",
                    "dit_load_ms","dit_upload_ms","denoise_ms","video_decode_ms","audio_decode_ms"):
            values=[(d if key in d else d["perf"])[key] for d in a]
            complete[title][key]=dict(samples=values,mean=statistics.mean(values),median=statistics.median(values),
                                      minimum=min(values),maximum=max(values))
    for index,key in ((0,"dense"),(2,"spark_cache")):
        a,b=[complete[t] for t in titles[index:index+2]]
        stats=json.loads((public/("mug_"+key+"-stats.json")).read_text())
        x,y=[stats[k]["metrics"] for k in ("w8","w4")]
        stored=(x["weight_bytes"]-y["weight_bytes"])/2**30
        peak=(a["process_mib"]["maximum"]-b["process_mib"]["maximum"])/1024
        cost=100*(b["wall_s"]["mean"]/a["wall_s"]["mean"]-1)
        complete[key]=dict(resident_saved_gib=stored,process_saved_gib=peak,wall_change_pct=cost,
                           weight_ok=stored>=8,process_ok=peak>=3,wall_ok=cost<=10)
    (public/"performance.json").write_text(json.dumps(complete,indent=2))
    print({k:v for k,v in complete.items() if k in ("dense","spark_cache")})


if __name__=="__main__":
    stage_report()
    if "stages" not in sys.argv:
        report()
