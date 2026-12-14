"""Standard library audit of the exported tables. Does not need CUDA or captures."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import sys


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def read(name):
    with open(name+".csv",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load(name):
    return json.loads(Path(name+".json").read_text(encoding="utf-8"))


def numbers(rows, key):
    values = [float(r[key]) for r in rows if r[key]]
    check(all(map(math.isfinite,values)),key)
    return values


def total(rows, key):
    return sum(int(r[key]) for r in rows)


def by(rows, key, value):
    return [r for r in rows if r[key]==value]


def table(rows, fields):
    return {k:statistics.median(numbers(rows,k)) for k in fields}


def verify_files():
    for line in Path("evidence.sha256").read_text().splitlines():
        digest,path = line.split("  ")
        check(Path(path).name==path and hashlib.sha256(Path(path).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==digest,path)
    for name,count in [("spills",28),("id-spills",1)]:
        r = load(name)
        check(r["arches"]==["sm_70"] and not r["spills"] and r["total_entries"]==count,name)
    code = Path("sass.log").read_text().splitlines()
    check(len(code)==28 and all("LDL/STL 0" in x for x in code) and
          sum("HMMA.884.F32" in x for x in code)==6,"SASS")
    log = Path("sanitize.log").read_text()
    check(log.count("ERROR SUMMARY: 0 errors")==3 and
          log.count("RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)")==1,"sanitizer")
    markers = {"oracle":"Ran 8 tests","summary":"Ran 4 tests","cpu":"100% tests passed, 0 tests failed out of 13",
               "focused":"100% tests passed, 0 tests failed out of 1","check":"output checks 423",
               "guard":"bad action or shape","old":"policy comparisons 75 missing set() mismatch []",
               "inputs":"verified 36 captures","lint":"perf-lint OK","final":"no experiment process"}
    for name,marker in markers.items():
        check(marker in Path(name+".log").read_text(encoding="utf-8"),name)
    check(Path("repeat-check.log").read_text().splitlines()==
          [name+" 18" for name in ("129","forced","negative","edge","boundary","ks_only","full")],"repeat")
    counters = read("counters")
    kernels = ["means","pool","anchor","scores","select_keys","complement","summarize","convert"]
    check(len(counters)==120,"replay")
    for name in kernels:
        values = {r["metric"]:float(r["value"]) for r in by(counters,"kernel",name)}
        check(len(values)==15 and values["sm__sass_inst_executed_op_local.sum"]==0 and
              values["sm__inst_executed_pipe_tensor_op_hmma.sum"]==0,name)
    binary,filename = Path("provenance.log").read_text().splitlines()[0].split()
    check(filename=="l0" and binary+"  l0" in Path("build.log").read_text(),"profiled executable")
    print("SM70 build, 28+1 kernels, 120 counters, guards, 4 sanitizers, CPU and V100 tests verified")


def policy():
    prior = read("policy")
    def status(r):
        return tuple(r[k] for k in ("case","policy","rep","admission","warnings"))
    check(len(prior)==75 and sorted(map(status,prior))==sorted(map(status,read("../phase-4c.2c/policy"))),"legacy policy")
    check(len(read("faults"))==9 and read("faults")==read("../phase-4c.2c/faults"),"legacy faults")
    bad = read("invalid")
    check(len(bad)==27,"negative controls")
    for r in bad:
        case = r["case"]
        wanted = 4 if case.startswith("nonfinite") else 1 if case in ("bad3","bad4","bad5") else 32
        check(int(r["admission"]) & ~64 == wanted,r)
    legacy = read("regression")
    check(len(legacy)==47 and all(r["rows"]==r["bit_exact"] for r in legacy),"legacy bytes")
    targets = {"-".join(map(str,t)) for t in itertools.product([2,7],[0,24,40,45,48,49],[0,27,55])}
    real,dense = read("real"),read("dense")
    check(len(real)==468 and len(dense)==108,"jobs")
    for r in real:
        combined = 0
        for field in list(r)[9:22]:
            combined |= int(r[field])
        check(combined==int(r["admission"])|int(r["warnings"]),r)
        check(not any(int(r[f]) for f in ("input","statistics","selection","summary","result")),r)
    summary = {}
    for path,records in [("Dense",dense),("all",by(real,"mode","all")),
                         ("A",by(real,"path","A")),("D",by(by(real,"path","D"),"mode","p20"))]:
        summary[path] = {}
        for p,a,w in [("normal",0,0),("diagnostic",0,80),("strict",80,0)]:
            sub = by(records,"policy",p)
            check(len(sub)==36 and {r["case"] for r in sub}==targets and
                  all((int(r["admission"]),int(r["warnings"]))==(a,w) for r in sub),(path,p))
            summary[path][p] = dict(accepted=sum(r["admission"]=="0" for r in sub),admission=a,warnings=w)
        if path!="Dense":
            diag = by(records,"policy","diagnostic")
            summary[path]["contributors"] = {k:sum(bool(int(r[k])&b) for r in diag)
                for k,b in [("v",80),("qk_budget",64),("conversion",16),("ks_budget",64),("exact",64),("merge",64)]}
    check(all(r["admission"]=="0" for r in by(real,"policy","normal")),"normal")
    check(len(read("probability"))==144 and len(read("real-loss"))==36,"rounding")
    print("legacy bit-exact rows",total(legacy,"rows"),"policy controls",len(prior)+9,"new faults",len(bad))
    return summary


def numerical(batch):
    group = [r for r in load("manifest") if ("-" in r["name"])==(batch=="real")]
    cases = {c["name"]:c for c in group if not c.get("stats")}
    cover = read(batch+"-coverage")
    check(len(cover)==len(cases) and {r["case"] for r in cover}==cases.keys(),"coverage")
    for r in cover:
        c = cases[r["case"]]
        check(int(r["checked"])==c["n"]*c["h"] and int(r["fast"])+int(r["semantic"])==c["h"],r)
    sel = read(batch+"-selection")
    wanted = set()
    for c in cases.values():
        modes = ["p20" if c["sparse"]>=128 else "all"]
        if batch=="real" or c["name"] in ("short","forced","full"):
            modes.extend(["p10","p50"])
        if c["name"] in ("short","forced","full"):
            modes.append("all")
        wanted.update((c["name"],h,m) for h in range(c["h"]) for m in modes)
    for r in sel:
        wanted.remove((r["case"],int(r["head"]),r["mode"]))
        c = cases[r["case"]]
        n,s = (c["n"]+63)//64,c["sparse"]//64
        keep = int(r["keep"])
        check(int(r["queries"])==n and int(r["sparse"])==s and
              int(r["selected"])==s*(keep+n-s)+(n-s)*n and not int(r["structural"]),r)
        if n==484 and r["mode"]=="p20":
            check((s,keep)==(472,94),r)
    check(not wanted,wanted)
    data = read(batch+"-attention")
    gate = [r for r in data if r["step"].endswith("_oracle")]
    check({(r["case"],int(r["head"])) for r in by(gate,"step","D_oracle")}==
          {(c["name"],i) for c in cases.values() for i in range(c["h"])},"head gate")
    for r in gate:
        absolute,peak,lse = map(float,(r["absolute"],r["peak"],r["lse"]))
        ok = float(r["rel"])<=.002 and float(r["cos"])>=.99999 if peak else absolute==0
        passed = ok and absolute<=.01*max(1,peak) and lse<=.01
        check(r["status"]==("pass" if passed else "fail"),r)
    failures = by(gate,"status","fail")
    for r in failures:
        print("NUMERICAL FAILURE",r)
    gates = {}
    for stage in sorted({r["step"] for r in gate}):
        sub = by(gate,"step",stage)
        check(batch!="real" or len(sub)==216,stage)
        gates[stage] = dict(groups=len(sub),failed=len(by(sub,"status","fail")),
                            undefined_cos=sum(not r["cos"] for r in sub),
                            max_rel=max(numbers(sub,"rel")),min_cos=min(numbers(sub,"cos")),
                            max_lse=max(numbers(sub,"lse")),max_abs=max(numbers(sub,"absolute")))
    stats = read(batch+"-stats")
    a = read(batch+"-anchor")
    check(len(a)==sum(c["h"] for c in group),"summary")
    if batch=="synth":
        check(by(a,"case","cancellation")[0]["gpu_stable"]=="0.0" and
              float(by(a,"case","cancellation")[0]["direct_stable"])>4,"cancellation")
        check(total(by(sel,"case","edge"),"swaps")>0,"rounding control")
    metrics = {}
    for item in sorted({r["item"] for r in stats}):
        sub = by(stats,"item",item)
        metrics[item] = dict(max_rel=max(numbers(sub,"rel"),default=None),max_abs=max(numbers(sub,"absolute")),
                             peak=max(numbers(sub,"peak")))
    out = dict(attention=gates,failures=failures,finite_rows=total(cover,"checked"),padding=total(cover,"padding"),
               score_rows=total(sel,"queries"),selected=total(sel,"selected"),mismatch=total(sel,"structural"),
               stats=metrics,anchor={k:max(numbers(a,k)) for k in list(a[0])[2:12] if k!="bias_min"},
               ks_diff=total([r for r in a if r["ks_diff"]],"ks_diff"))
    print(batch,out["finite_rows"],"valid,",out["score_rows"],"score rows,",out["selected"],"IDs",gates)
    return out


def capture():
    sel = read("real-selection")
    ranks = {}
    for m in ("p10","p20","p50"):
        rows = by(sel,"mode",m)
        count = total(rows,"sparse")
        ranks[m] = dict(queries=count,exactly_matched=count-total(rows,"changed"),swaps=total(rows,"swaps"),
                        jaccard=statistics.mean(numbers(rows,"jaccard")),min_gap=min(numbers(rows,"min_gap")),
                        float_swaps=total(rows,"float_swaps"))
    changed = read("changed")
    check(total(changed,"rows")==64*total(sel,"changed"),"changed rows")
    for r in by(changed,"mode","p20"):
        check(r["passed"]=="True" and float(r["D_rel"])<=.002 and float(r["D_cos"])>=.99999 and
              float(r["D_abs"])<=.01*max(1,float(r["D_peak"])) and float(r["D_lse"])<=.01,r)
    quality = read("real-quality")
    check(len(quality)==216 and len(by(quality,"tag","pure_video"))==36,"quality")
    medians = {tag:table(by(quality,"tag",tag),list(quality[0])[3:]) for tag in sorted({r["tag"] for r in quality})}
    return dict(ranks=ranks,medians=medians)


def performance():
    rows = read("bench")
    check(len(rows)==66,"bench")
    times = {}
    for label in dict.fromkeys(r["case"]+"_"+r["policy"] for r in rows):
        group = [r for r in rows if r["case"]+"_"+r["policy"]==label]
        check([int(r["rep"]) for r in group]==list(range(11)),label)
        for r in group:
            check(int(r["fast"])+int(r["semantic"])==56 and r["admission"]=="0",label)
            for field,lo,hi in [("route_ms",23,29),("generate_ms",23,30),("body_ms",32,34),("total_ms",22,37)]:
                check(abs(float(r[field])-sum(float(r[k]) for k in list(r)[lo:hi]))<.01,field)
            r["outside_body_ms"] = float(r["total_ms"])-float(r["body_ms"])
            r["generation_and_conversion_ms"] = float(r["generate_ms"])+float(r["convert_ms"])
        times[label] = table(group,[k for k in group[0] if k.endswith("_ms")])
    print("full normal, ms",times["full_normal"])
    check(len(read("ids"))==11,"ID expansion")
    return dict(conditions=times,expand_ms=statistics.median(numbers(read("ids"),"expand_ms")))


def memory():
    n,h,t,w = 30950,56,484,496
    size = h*t*64*128
    tile = t*h
    cells = h*w
    parts = dict(centroid=tile*128*8,pool=tile*128*8,anchor=h*128*8,score_or_id=tile*t*4,
                 count=tile*4,length=t*4,bitmap=tile*16*4,raw_kv=cells*128*16,bias64=cells*8,
                 half_kv=cells*128*4,bias32=cells*4,ks=cells*4,half_qkv=6*size,
                 exponent=(2*n*h+h)*4,flags=(2*h+2)*4,owners=h*8,stage=4*size)
    accounting = []
    for line in Path("bench.memory").read_text().splitlines():
        name,_,policy,*values = line.split()
        row = {k:int(v) for k,v in (x.split("=") for x in values)}
        check(sum(parts.values())+row["diagnostics"]==row["scratch"],row)
        check(row["scratch"]+3*n*h*128*4+4*size+4*n*h+112+4==row["requested"],row)
        accounting.append(dict(case=name,policy=policy,allocated=row["requested"],scratch=row["scratch"],
                               diagnostics=row["diagnostics"],observed=row["free_before"]-row["free_during"]))
    check(len(accounting)==6,"memory")
    return dict(bytes=parts,cases=accounting)


if __name__=="__main__":
    verify_files()
    limits = read("limits-check")
    check(len(limits)==6 and len(read("limits"))==18,"limits")
    for r in limits:
        passed = (float(r["rel"])<=.002 and float(r["cos"])>=.99999 and
                  float(r["absolute"])<=.01*max(1,float(r["ref_peak"])) and float(r["lse"])<=.01)
        check(r["status"]==("pass" if passed else "fail"),r)
    print("Supplementary representability controls",len(by(limits,"status","fail")),"failures of",len(limits))
    report = dict(policy=policy(),real=numerical("real"),synth=numerical("synth"),quality=capture(),limits=limits)
    for name,values in [("results",report),("performance",performance()),("memory",memory())]:
        if "--write" in sys.argv:
            Path(name+".json").write_text(json.dumps(values,indent=2,allow_nan=False)+"\n")
        check(load(name)==values,name)
    print("Evidence integrity verified")
    failures = len(report["synth"]["failures"])+len(report["real"]["failures"])
    print("Attention numerical gate", "FAIL" if failures else "PASS", "failed groups", failures)
    if "--require-pass" in sys.argv and (failures or by(limits,"status","fail")):
        sys.exit(1)
