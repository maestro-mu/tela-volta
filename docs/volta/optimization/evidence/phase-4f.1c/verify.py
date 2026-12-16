"""Verify exported measurements with the Python standard library. No media or checkpoints needed."""
import csv
import hashlib
import json
from pathlib import Path
import statistics

if not __debug__:
    raise RuntimeError("run without -O")

here=Path(__file__).resolve().parent
root=here.parents[4]


def load(file):
    return json.loads((here/file).read_text())


def rows(file):
    return list(csv.DictReader((here/file).open()))


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


for line in (here/"scripts.sha256").read_text().splitlines():
    key,name=line.split()
    assert digest(root/name)==key,name

known=(here/"../phase-4f.1b/inputs.sha256").read_text().splitlines()
checks=(here/"integrity.log").read_text().splitlines()
assert [r.split() for r in checks]==[[s,*r.split(),"OK"] for s in ("before","after") for r in known]

for name in ("small.json","exhaustive.json"):
    assert load(name)==load("../phase-4f.1b/"+name)
for name in ("cpu","gpu"):
    log=(here/(name+".log")).read_text()
    assert "0 tests failed out of 13" in log and "Skipped" not in log and "Not Run" not in log
assert "0** hot spill" in (here/"spills.log").read_text()
for test in ("memcheck","initcheck","synccheck","racecheck","block"):
    log=(here/(test+".log")).read_text()
    assert "0 errors" in log and "exit 0" in log
ledger=load("ledger.json")
expected=load("verified.json")["files"]
split=load("split.json")
for key,value in {**split["expected_4e"],**split["inputs"]}.items():
    assert expected[key]==value
assert ledger["source"]==known[0].split()[0]
assert ledger["source"]==expected["10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors"]
assert ledger["checkpoint"]==expected["eros-v1-orthfix-w4-r32.safetensors"]
assert len(ledger["unchanged"])==348
projections=ledger["projections"]
script_hash=digest(root/"scripts/volta/eros/convert.py")
split_hash=digest(here/"split.json")
assert len(projections)==len({p["outputs"]["q_weight"] for p in projections})==200
for i,p in enumerate(projections):
    assert p["index"]==i and p["script"]==script_hash and p["split"]==split_hash
    assert p["recipe"]==projections[0]["recipe"] and (p["recipe"]["rank"],p["recipe"]["group"])==(32,256)
    suffix=("attn.qkv_proj","attn.out_proj","mlp.fc1","mlp.fc2")[i%4]
    assert p["stem"]==f"blocks.{i//4}.{suffix}" and p["seed"]==70410+i
    assert len(p["inputs"])==3 and len(p["outputs"])==5 and p["source"]==ledger["source"]
    assert p["rows"]==10416 and 0<p["weight"]["scale_min"]<=p["weight"]["scale_max"]
    assert p["recipe"]["convrot_inverse"]==1 and p["weight"]["rel"]>0
for name in ("cal_t","cal_r"):
    assert len([x for x in rows(name+".csv") if x["rms"]])==1600
for name in ("projections","outliers"):
    data=rows(name+".csv")
    if name=="projections":
        assert len(data)==600 and len({(d["index"],d["scope"]) for d in data})==600
        rejected={d["index"] for d in data if d["strict_batch"]!="0"}
        assert rejected=={r["index"] for r in rows("strict.csv") if r["format"]=="W4"}=={"55"}
    else:
        assert len(data)==54 and rejected<={r["index"] for r in data}
    for d in data:
        i=int(d["index"])
        assert d["stem"]==projections[i]["stem"]
        if name=="outliers":
            assert int(d["cols"])==projections[i]["shape"][0]
        ok=(float(d["impl_rel"])<.001 and float(d["impl_cos"])>=.99999 and
            float(d["bound_fraction"])<=1 and float(d["impl_abs_scaled"])<=.01)
        assert int(ok)==int(d["pass_impl"])
    print(name,len(data),"local misses",sum(d["pass_impl"]=="0" for d in data),
          "strict rejected batches",sum(d["scope"]=="both" and d["strict_batch"]!="0" for d in data))
assert len(rows("fc2-floors.csv"))==800
for d in rows("fc2-floors.csv"):
    assert int(d["fatal"])==0 and float(d["balanced"])>=2.**-126
titles=("01_dense_w8","02_dense_w4","03_spark_cache_w8","04_spark_cache_w4")
perf=load("performance.json")
for i,title in enumerate(titles):
    runs=[load(f"mug_{g}_{title}.json") for g in ("first","second","third")]
    assert len({d["binary"] for d in runs})==len({d["sha256"] for d in runs})==1
    assert load(f"mug_observed_{title}.json")["sha256"]==runs[0]["sha256"]
    for field in ("wall_s","process_mib","device_mib"):
        v=[d[field] for d in runs]
        assert perf[title][field]["samples"]==v and perf[title][field]["mean"]==statistics.mean(v)
for i,attn in enumerate(("dense","spark_cache")):
    a,b=[perf[t] for t in titles[i*2:i*2+2]]
    gate=perf[attn]
    assert gate["process_saved_gib"]==(a["process_mib"]["maximum"]-b["process_mib"]["maximum"])/1024
    assert gate["wall_change_pct"]==100*(b["wall_s"]["mean"]/a["wall_s"]["mean"]-1)
    st=load(f"mug_{attn}-stats.json")
    assert gate["resident_saved_gib"]==(st["w8"]["metrics"]["weight_bytes"]-st["w4"]["metrics"]["weight_bytes"])/2**30
    assert gate["weight_ok"]==(gate["resident_saved_gib"]>=8)
    assert gate["process_ok"]==(gate["process_saved_gib"]>=3)
    assert gate["wall_ok"]==(gate["wall_change_pct"]<=10)
    print(attn,gate)
assert len(list(here.glob("*-stats.json")))==8
for f in sorted(here.glob("*-stats.json")):
    tag=f.name.removesuffix("-stats.json")
    info=load(f.name)
    assert info["w8"]["inputs"]==info["w4"]["inputs"]
    assert all(r[1:4]==[0,0,0] for v in info.values() for r in v["steps"])
    trajectory=rows(tag+"-latent.csv")
    assert [(int(r["step"]),r["modality"]) for r in trajectory]==[
        (j,modality) for j in range(8) for modality in ("video","audio")]
    warnings=rows(tag+"-warnings.csv")
    for w in warnings:
        a,b=int(w["w8"]),int(w["w4"])
        assert int(w["added"])==b & ~a and int(w["removed"])==a & ~b
    if not tag.startswith("short"):
        media=load(tag+"-media.json")["movies"]
        left,right,pair=media.values()
        assert left["pcm"]==pair["pcm"]
        assert all(m["frames"]==141 and m["fps"]==24 and m["clips"]==m["silent_blocks"]==0 and min(m["rms"])>0
                   and abs(m["skew_ms"])<1000/24 for m in media.values())
    print(tag,[(r["modality"],round(float(r["rel"]),5)) for r in rows(tag+"-latent.csv")[-2:]])
movies=rows("movies.csv")
assert len({r["path"] for r in movies})==len(movies)
decoded=load("decoded.json")
by_path={m["path"]:m["sha256"] for m in movies}
for r in movies:
    if r["path"].startswith("short_"):
        assert load("short.json")[r["path"].split("/")[0]]["sha256"]==r["sha256"]
    else:
        assert decoded[r["sha256"]]["sha256"]==r["sha256"]
for f in here.glob("*_w[48].json"):
    run=load(f.name)
    assert not (run["exit"] or run["swap_kib"] or run["leak_mib"])
    assert by_path[run["path"]]==run["sha256"]
for g in (4,6,8):
    p=load(f"reserve{g}.json")
    assert p["written"]==g<<30 and p["cuda_initial"]-p["cuda_held"]>=p["written"]
    assert p["cuda_released"]>=p["cuda_initial"] and p["released_mib"]>=p["idle_mib"]
    margin=min(p["cuda_held"]/2**20,p["nvml_held_mib"])-perf[titles[1]]["process_mib"]["maximum"]
    assert p["projected_margin_mib"]==margin and p["safety_mib"]==512
    group=f"mug/reserve{g}/02_dense_w4.mp4"
    if margin>=512:
        assert p["result"]=="complete" and by_path[group]==by_path["02_dense_w4.mp4"]
    else:
        assert p["result"]=="safety_stop_before_cli" and group not in by_path
    print(g,"GiB",p["result"],margin,"MiB projected margin")
for group,file in (("retry","02_dense_w4.mp4"),("rollback","01_dense_w8.mp4")):
    assert by_path[f"mug/{group}/{file}"]==by_path[file]
print(len(movies),"movie entries checked")
