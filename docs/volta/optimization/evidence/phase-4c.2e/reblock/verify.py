"""Offline, Python standard library only. No GPU, model, network or private tensors."""
from hashlib import sha256
from pathlib import Path
from statistics import median, fmean
import csv
import json
import math
import subprocess
import sys

root = Path(__file__).resolve().parent
hp = root.parents[1]/"phase-4c.2e-0c"


def rows(name, directory=root):
    with (directory/(name+".csv")).open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_metrics(group, count):
    require(len(group) == count, ("groups",len(group),count))
    for r in group:
        ok = (float(r["lse"]) <= .01 and float(r["absolute"]) <= .01*max(1,float(r["peak"])))
        if r["kind"] == "A":
            ok &= float(r["rel"]) <= .002 and float(r["cos"]) >= .99999
        else:
            ok &= r["kind"] in ("B","C") and int(r["out_nz"]) == int(r["rn_nz"]) == 0
        require(ok and r["new"] == "pass",r)


def timing():
    end = {}
    all_times = rows("timing")
    require(len(all_times) == 121,"timing")
    for name in ("off64","off32","fixed64","direct64","stage64"):
        x = [r for r in all_times if r["mode"]+r["precision"] == name]
        y = rows(name)
        cached = name.startswith(("direct","stage"))
        require(len(x) == len(y) == (44 if cached else 11),name)
        for i,(a,b) in enumerate(zip(x,y)):
            require(int(a["rep"]) == int(b["rep"]) == i and int(a["block"]) == i%2,name)
            require(int(a["hit"]) == int(cached and i%4 >= 2) and b["admission"] == b["warnings"] == "0",name)
            require(b["fast"] == "56" and b["semantic"] == "0",name)
            a.update({k: b[k] for k in ("body_ms","total_ms","route_ms","summary_ms")})
            for field in ("landmarks","scores","partition"):
                a[field] = sum(float(a[f"{field}_{j}"]) for j in range(9))
            require(abs(float(a["connected"])-sum(float(a[k]) for k in
                        ("reblock","inverse","gather","scatter","total_ms"))) < .15, a)
        for hit in range(2 if cached else 1):
            runs = [a for a in x if int(a["hit"]) == hit]
            med = {k:median(float(a[k]) for a in runs) for k in x[0]
                   if k not in ("mode","precision","rep","block","hit")}
            require(all(math.isfinite(v) and v >= 0 for v in med.values()),name)
            end[name+("_hit" if hit else "")] = dict(n=len(runs),**med)
        if cached:
            end[name+"_mean"] = {k:fmean(float(r[k]) for r in x) for k in ("reblock","connected")}
    return end


def cache():
    values = rows("cache")
    require(len(values)==612,"cache")
    result = {}
    for variant,n in (("direct",50),("stage",50),("fallback",2)):
        records = [r for r in values if r["mode"]==variant]
        require(len(records) == 6*n,variant)
        saved = [-1]*n
        for i,r in enumerate(records):
            b,step = i%n,2+i//n
            hit = saved[b] == step-1
            require((int(r["block"]),int(r["step"]),int(r["hit"])) == (b,step,int(hit)),r)
            if not hit:
                saved[b] = step
            require(int(r["pinned"]) == (338690048 if n==50 else 4096),r)
        if n == 50:
            # Omit the first store/load cycle in the isolated transfer summaries.
            result[variant] = {k:median(float(r["ms"]) for r in records[2*n:] if int(r["hit"])==v)
                               for k,v in (("store",0),("load",1))}
    pair = rows("pair")
    require({r["mode"] for r in pair}=={"direct","stage"} and len(pair)==2,"pair")
    require(all([r[k] for k in ("hits","fields","mismatches","output_changed")]==["2","18","0","1"]
                for r in pair),"hit replay")
    return result


def quality():
    expected = {f"rb_{step}-{block}-{head}" for step in (2,7) for block in (0,24,40,45,48,49)
                for head in (0,27,55)}
    check_metrics(rows("compare-groups"),24)
    check_metrics(rows("dense"),216)
    check_metrics(rows("real-groups"),432)
    full = rows("full")
    require(sorted(int(r["head"]) for r in full)==list(range(56)),"full heads")
    require(all(r["structure_errors"]=="0" and int(r["rows"])==30950 and float(r["residual"])<1.e-11
                for r in full),"full")
    summary = {}
    for precision in ("32","64"):
        synthetic = [r for r in rows("compare-structure") if r["precision"]==precision]
        real = [r for r in rows("real-structure") if r["precision"]==precision]
        require(len(synthetic)==12 and len(real)==36 and {r["case"] for r in real}==expected,"coverage")
        for r in synthetic+real:
            require(r["structure_errors"]=="0" and int(r["samples"])==int(r["sparse"])//64,r)
            require(float(r["min_diagonal"])>0 and float(r["ridge"])>=1.e-6,r)
            require(all(float(r[k])<1.e-11 for k in ("residual","gram_relative","ridge_relative","symmetry")),r)
            if precision=="64":
                require(int(r["position_changes"])==int(r["tile_changes"])==0,r)
        if precision=="64":
            require(all(r["strict_accepted"]=="0" and r["diagnostic_warning"]=="80" for r in real),"policy")
        group = [r for r in rows("real-groups") if r["precision"]==precision]
        require(all(r["changed_keys"]=="0" and r["cpu_dense"]==r["gpu_dense"] for r in group),"routing")
        stats = {}
        for tag,n in dict(video=9,pure_video=7,mixed_video=2,text=5,sheet=5,audio=5).items():
            sub = [r for r in group if r["tag"]==tag]
            require(len(sub)==36 and {r["case"] for r in sub}==expected and all(int(r["rows"])==n for r in sub),tag)
            stats[tag] = {k:median(float(r[k]) for r in sub)
                          for k in ("stats_dense","cpu_dense","gpu_dense","cpu_mass","gpu_mass")}
        require(round(stats["pure_video"]["stats_dense"],6)==.019385,"historical stratum")
        summary[precision] = dict(strata=stats,max_rel=max(float(r["rel"]) for r in group),
                                  max_lse=max(float(r["lse"]) for r in group),
                                  min_cos=min(float(r["cos"]) for r in group),
                                  max_projection=max(float(r["projection_relative"]) for r in real),
                                  max_residual=max(float(r["residual"]) for r in real))
    return summary


def fixed():
    previous = [r for r in rows("corpus",hp) if r["variant"]=="k15"]
    corpus = rows("corpus")
    require(corpus == previous,"fixed corpus drift")
    check_metrics([r for r in corpus if "-" not in r["case"]],1628)
    for step in ("D_oracle","all_oracle"):
        check_metrics([r for r in corpus if "-" in r["case"] and r["step"]==step],216)
    check_metrics([r for r in rows("attention") if r["variant"]=="k15"],12)
    check_metrics(rows("limits"),6)
    old = {r["name"]:r for r in rows("wide",hp) if r["variant"]=="k15"}
    wide = rows("wide")
    require(len(wide)==334 and {r["name"] for r in wide}=={f"sweep_{i}" for i in range(334)},"sweep IDs")
    for r in wide:
        b = old[r["name"]]
        require(r["current"]==r["previous"]==b["new"] and r["bit_exact"]=="1",r)
        require(all(r[k]==b[k] for k in ("fixed","floor","fixed_floor")) and r["classification"]==b["codes"],r)
    require(sum(r["current"]=="fail" for r in wide)==123,"known failures")
    require(sum(r["fixed"]=="fail" for r in wide)==124,"fixed logit")
    require([r["name"] for r in wide if r["fixed_floor"]=="fail"]==["sweep_218"],"FP32")
    extra = rows("extra")
    prior = {"extra_"+r["case"]+"_"+r["exp"]:r for r in rows("challenge",hp) if r["method"]=="k15"}
    require(len(extra)==14 and set(prior)=={r["case"] for r in extra},"challenge")
    for r in extra:
        require(all(r[k]==prior[r["case"]][k] for k in ("floor","new","kind","rel","cos","absolute","lse")),r)


def tools():
    san = (root/"sanitizer.log").read_text()
    require(san.count("ERROR SUMMARY: 0 errors")==9 and san.count("0 hazards displayed (0 errors, 0 warnings)")==3,
            "sanitizer")
    for app in ("rb","cache_test"):
        audit = json.loads((root/(app+".spills.json")).read_text())
        require(audit["arches"]==["sm_70"] and audit["total_entries"]>0 and
                audit["hot_spill_count"]==audit["cold_spill_count"]==0, app)
        require(all("LDL/STL 0 " in line for line in (root/(app+".sass.log")).read_text().splitlines()),app)
    require("out of 13" in (root/"cpu.log").read_text() and "volta_component" in (root/"checks.log").read_text(),"tests")
    allocations = json.loads((root/"allocation.json").read_text())
    for variant, a in allocations.items():
        require(a["projection"]==56*30240*128*(4 if variant=="off32" else 8), variant)
        require(a["requested"]>a["attention_scratch"]>a["routing"]+a["summary"], variant)
        require(a["reblock_scratch"]>a["projection"], variant)
        require(a["pinned"]==(13549568 if variant in ("stage64","direct64") else 0), variant)
    counters = rows("counters")
    require(len(counters)==120 and all(r["cc"]=="7.0" and math.isfinite(float(r["value"])) for r in counters),"ncu")
    require(all(float(r["value"])==0 for r in counters if "op_local" in r["metric"]), "dynamic local")
    require({r["kernel"] for r in counters if "hmma" in r["metric"] and float(r["value"])>0}
            == {"fast","merge_scaled"},"Tensor Core")
    for mode,runs in json.loads((root/"memory.json").read_text()).items():
        require(len(runs)==2 and all(r["status"]=="OK" and not r["failures"] and
                r["vram_leak_mb"]==r["peak_swap_mb"]==r["orphan_count"]==0 for r in runs),mode)
    require((root/"gpu.log").read_text().count("no experiment process")==20,"GPU cleanup")


if __name__ == "__main__":
    subprocess.run([sys.executable,"-B",str(hp/"verify.py")],check=True)
    fixed()
    tools()
    result = dict(quality=quality(),time_ms=timing(),transfers_ms=cache())
    seal = root/"evidence.sha256"
    summary = root/"summary.json"
    if sys.argv[1:]==["--seal"]:
        require(not seal.exists(),"already sealed")
        summary.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    require(result==json.loads(summary.read_text()),"summary")
    files = sorted((x for x in root.iterdir() if x.name not in ("audit.log",seal.name)),key=lambda x:x.name)
    require(all(x.is_file() and not x.is_symlink() and x.stat().st_size<1000000 for x in files),"file scope")
    digest = "".join(sha256(x.read_bytes().replace(b"\r\n",b"\n")).hexdigest()+"  "+x.name+"\n" for x in files)
    if sys.argv[1:]==["--seal"]:
        seal.write_text(digest)
    require(digest==seal.read_text(),"manifest")
    print("Reblock integrity PASS",len(files),"files. Local k15 PASS, structural errors 0.")
    print("Known wide failures 123/334, new failures 0. Supplemental k15 failures 14/14.")
    print("The 12 ms target is advisory. No product approval.")
