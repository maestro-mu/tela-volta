"""Python 3.10+, standard library only. Audit the portable evidence, never read model data."""
import ast
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import median
import sys

WRITE = "--write" in sys.argv
BATCH = ("synth", "controls", "pair", "real")
REAL = {"-".join(map(str,key)) for key in itertools.product((2,7),(0,24,40,45,48,49),(0,27,55))}
POLICIES = ["normal","diagnostic","strict"]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    with open(path,encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def report(path, value):
    if WRITE:
        Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    else:
        require(load(path) == value,path)
    print(path,json.dumps(value,allow_nan=False))


def status(row):
    return int(row["admission"]),int(row["warnings"])


def quality_bits(code,policy):
    return (code if policy=="strict" else 0,code if policy=="diagnostic" else 0)


def policies():
    tree = ast.parse(Path("jobs.py").read_text(encoding="utf-8"))
    expected, = [ast.literal_eval(x.value) for x in tree.body if isinstance(x,ast.Assign)
                 and x.targets[0].id=="EXPECT"]
    need = {(name,p,i) for name in expected for p in POLICIES for i in range(1+(name=="retry"))}
    for r in read("policy.csv"):
        key,p,i = r["case"][5:],r["policy"],int(r["rep"])
        need.remove((key,p,i))
        fatal,q = expected[key] if not i else (0,0)
        a,w = quality_bits(q,p)
        if fatal == 32:
            a = 0  # Overflow bound is fatal in strict.
        require(status(r)==(fatal|a,w) and r["fallback"]=="0",r)
    require(not need and len(read("policy.csv"))==75,"policy coverage")
    require("mismatch []" in Path("policy-check.log").read_text(),"policy check")


def performance():
    rows = read("bench.csv")+read("accepted.csv")+read("timed.csv")
    names = ["full","v","qk","pair","mixed","clean","positive"]
    table = []
    for name in names:
        for p in POLICIES if name in ("mixed","clean","positive") else ["normal"]:
            group = [r for r in rows if (r["case"],r["policy"])==(name,p)]
            require([int(r["rep"]) for r in group]==list(range(11)),(name,p))
            sem = {"pair":56,"qk":56,"mixed":28}.get(name,0)
            code = {"mixed":80,"clean":16}.get(name,0)
            for r in group:
                require(status(r)==quality_bits(code,p) and r["mode"]=="p20",r)
                require([int(r[k]) for k in ("fast","semantic","fallback")]==[56-sem,sem,0],r)
                times = [float(r[k]) for k in r if k.endswith("_ms")]
                require(all(math.isfinite(t) and t>=0 for t in times) and
                        abs(sum(times[:6])-times[-1])<.03 and abs(sum(times[1:3])-times[-2])<.03,r)
                require((float(r["restore_ms"])>0)==(name in ("v","mixed")),r)
                require(int(r["kernels"])==10+2*(p!="normal")+(sem>0 or p!="normal")+
                        (name in ("v","mixed")),r)
            medians = {k:median(float(r[k]) for r in group) for k in group[0] if k.endswith("_ms")}
            table.append(dict(case=name,policy=p,**{k:int(group[0][k]) for k in
                                  ("admission","warnings","fast","semantic","kernels")},**medians,
                              min_ms=min(float(r["total_ms"]) for r in group),
                              max_ms=max(float(r["total_ms"]) for r in group)))
    require(len(rows)==len(table)*11,"extra event")
    if WRITE:
        with open("performance.csv","w",newline="") as f:
            w = csv.DictWriter(f,list(table[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(table)
    require(read("performance.csv")==[{k:str(v) for k,v in r.items()} for r in table],"performance")
    print("event rows",len(rows),"groups",len(table))


def numerical():
    cases = {r["name"]:r for name in ("cases","controls","pair") for r in load(name+".json")}
    require({name for name in cases if "-" in name}==REAL,"targets")
    need = set()
    for name,c in cases.items():
        for mode in c["modes"]:
            for p in POLICIES if name in REAL or name in ("boundary","positive","ks_only","dominance") else ["normal"]:
                need.add((name,mode,p))
    for f in ("numeric","controls","pair"):
        for r in read(f+".csv"):
            name,p = r["case"],r["policy"]
            need.remove((name,r["mode"],p))
            c = cases[name]
            sem = sum(bool(x["q"] or x["k"]) for x in c["kinds"])
            require([int(r[k]) for k in ("fast","semantic","fallback")]==[c["heads"]-sem,sem,0],r)
            code = 80 if name in REAL or name=="boundary" else 64 if name=="dominance" else 0
            require(status(r)==quality_bits(code,p),r)
            if r["mode"]=="all":
                require(float(r["summary_ms"])==0,r)
    require(not need,"execution coverage")
    covered = set()
    count = exact = padding = 0
    err = []
    for batch in BATCH:
        for r in read(batch+"-coverage.csv"):
            name = r["case"]
            require(name not in covered,name)
            covered.add(name)
            c = cases[name]
            n = c["rows"]*c["heads"]*len(c["modes"])
            require(int(r["checked"])==n and int(r["padding"])==(-c["rows"]%64)*c["heads"]*len(c["modes"]),r)
            legacy = name in "hand 63 64 65 127 128 129 zero forced short full anchor".split()
            require(int(r["bit_equal"])==(n if legacy else 0),r)
            count += n
            exact += int(r["bit_equal"])
            padding += int(r["padding"])
        err.extend(read(batch+"-error.csv"))
    require(covered==set(cases),"coverage")
    tests = [r for r in err if r["step"]=="GPU_vs_C" or
             (r["step"]=="GPU_strata" and r["tag"] in ("pure_video","mixed_video"))]
    expected = {(name,h,m) for name,c in cases.items() for h in range(c["heads"]) for m in c["modes"]}
    seen = {}
    failures = []
    for r in tests:
        key = r["case"],int(r["head"]),r["mode"]
        tags = seen.setdefault(key,set())
        require(r["tag"] not in tags,r)
        tags.add(r["tag"])
        if r["kind"]=="zero":
            passed = not r["rel"] and not r["cos"] and float(r["abs"])==0.
        else:
            passed = (float(r["rel"])<=.002 and float(r["cos"])>=.99999 and
                      float(r["abs"])<=.01*max(1.,float(r["peak"])))
        passed &= float(r["lse"])<=.01
        require((r["status"]=="pass")==passed,r)
        if not passed:
            failures.append([*key,r["tag"],r["kind"]])
    require(set(seen)==expected,"missing comparisons")
    for (name,h,m),tags in seen.items():
        ref = {"video"}
        if cases[name]["base"] in ("short","full"):
            ref |= {"text","sheet","audio"}
        if name=="forced":
            ref |= {"text","guide","audio"}
        if name in REAL:
            ref |= {"pure_video","mixed_video"}
        require(tags==ref,(name,h,m,tags))
    def stats(group):
        def field(k,fn):
            return fn((float(r[k]) for r in group if r[k]),default=None)
        return dict(groups=len(group),max_rel=field("rel",max),min_cos=field("cos",min),
                    max_abs=field("abs",max),max_lse=field("lse",max))
    groups = {k:stats([r for r in tests if r["kind"]==k]) for k in ("synthetic","zero","subnormal","real")}
    groups["real_original"] = stats([r for r in tests if r["kind"]=="real" and r["step"]=="GPU_vs_C"])
    for name in ("full","v","qk","pair","mixed","positive"):
        groups[name] = stats([r for r in tests if r["case"]==name and r["mode"]=="p20"])
    report("numeric.json",dict(groups=groups,checked=count,bit_equal=exact,padding=padding,failures=failures))
    require(not [f for f in failures if f[-1]!="subnormal"],"local gate")


def model():
    rows = read("real-quality.csv")
    previous = Path("../phase-4c.2b")
    if not previous.is_dir():
        previous = Path("source/docs/volta/optimization/evidence/phase-4c.2b")
    old = read(previous/"quality.csv")
    def key(r):
        return "-".join(r[k] for k in ("step","block","head"))
    prior = {key(r):r for r in old if r["mode"]=="p20" and r["modality"]=="video"}
    result = {}
    for tag,n in dict(video=9,pure_video=7,mixed_video=2,text=5,sheet=5,audio=5).items():
        group = [r for r in rows if r["tag"]==tag]
        require(len(group)==36 and {key(r) for r in group}==REAL and all(int(r["rows"])==n for r in group),tag)
        if tag=="video":
            for r in group:
                for field in ("mask_rel","spark_rel","mask_cos","spark_cos","selected"):
                    require(abs(float(r[field])-float(prior[key(r)][field]))<1e-10,(r,field))
        summary = {k:median(float(r[k]) for r in group)
                   for k in ("mask_rel","spark_rel","mask_cos","spark_cos","selected")}
        summary["max_spark_rel"] = max(float(r["spark_rel"]) for r in group)
        summary["improved"] = sum(float(r["mask_rel"])>float(r["spark_rel"]) for r in group)
        result[tag] = summary
    diag = [r for r in read("diagnostics.csv") if r["case"] in REAL]
    require(len(diag)==36 and {r["case"] for r in diag}==REAL,"V audit")
    require(all(int(r["v_loss"]) and float(r["v_max"])>.001 for r in diag),"strict cause")
    for r in diag:
        sem = bool(int(r["q_rows"]) or int(r["k_rows"]))
        require([int(r["fast_ctas"]),int(r["semantic_ctas"])]==([0,484] if sem else [484,0]),r)
    result["routes"] = dict(semantic=sum(int(r["semantic_ctas"])>0 for r in diag),
                            v_only=sum(int(r["fast_ctas"])>0 and int(r["ve"])!=0 for r in diag),
                            unscaled=sum(int(r["ve"])==0 for r in diag),
                            scaled_ks=sum(int(r["ks_rows"])>0 for r in diag))
    require(list(result["routes"].values())==[5,25,6,2],"model routes")
    for group in ["real","synth","pair","controls"]:
        data = read(group+"-rounding.csv")
        if group=="real":
            require(len(data)==36 and {r["case"] for r in data}==REAL,"rounding")
        for name in (["real"] if group=="real" else sorted({r["case"] for r in data})):
            sample = [r for r in data if group=="real" or name==r["case"]]
            def total(field):
                return math.fsum(float(r[field]) for r in sample)
            result[name+"_relative"] = {k:round(math.sqrt(total(k)/total("ref")),14)
                                         for k in ("exact","summary","both","gpu","residual")}
    report("quality.json",result)


def tools():
    wanted = {(p,k) for p in POLICIES for k in ("denominator","PV","retry")}
    for r in read("faults.csv"):
        wanted.remove((r["policy"],r["fault"]))
        require(int(r["merge_status"])==(32 if r["fault"]=="denominator" else 0) and
                int(r["final_status"])==(0 if r["fault"]=="retry" else 32) and r["warnings"]=="0",r)
    require(not wanted and "ERROR SUMMARY: 0 errors" in Path("faults.log").read_text(),"faults")
    spills = load("spills.json")
    require(spills["arches"]==["sm_70"] and spills["total_entries"]==20 and not spills["spills"],"spill")
    sass = Path("sass.log").read_text().splitlines()
    require(len(sass)==20 and all("LDL/STL 0" in line for line in sass) and
            sum("HMMA.884.F32" in line for line in sass)==6,"SASS")
    san = Path("sanitize.log").read_text()
    require(san.count("ERROR SUMMARY: 0 errors")==3 and
            san.count("RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)")==1,"sanitizer")
    for log,marker in [("focused","100% tests passed, 0 tests failed out of 1"),
                       ("cpu","100% tests passed, 0 tests failed out of 13"),("oracle","Ran 8 tests"),
                       ("summary","Ran 4 tests"),("final","no experiment process")]:
        require(marker in Path(log+".log").read_text(encoding="utf-8"),log)
    counters = read("counters.csv")
    require(len(counters)==72,"counters")
    from extract import TARGETS
    for name,kernel,n in TARGETS:
        fields = {r["metric"]:float(r["value"]) for r in counters if r["case"]==name and r["kernel"]==kernel}
        require(len(fields)==12 and fields["sm__ctas_launched.sum"]==n*56 and
                fields["sm__sass_inst_executed_op_local.sum"]==0 and
                (fields["sm__inst_executed_pipe_tensor_op_hmma.sum"]>0)==(kernel!="restore_values"),kernel)
    for line in Path("sources.sha256").read_text().splitlines():
        digest,name = line.split()
        require(hashlib.sha256(Path(name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==digest,name)


if __name__ == "__main__":
    policies()
    performance()
    model()
    numerical()
    tools()
    print("offline audit passed")
