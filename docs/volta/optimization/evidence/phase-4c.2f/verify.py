"""Recompute from the public scalar samples, without GPU, Python packages or private arrays."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median
import sys

here = Path(__file__).resolve().parent
prev = here.parent/"phase-4c.2e"/"reblock"


def rows(name, root=here):
    with (root/(name+".csv")).open(encoding="utf8", newline="") as fp:
        return list(csv.DictReader(fp))


def load(name):
    return json.loads((here/(name+".json")).read_text())


def numeric():
    for name in ("corpus corpus-policy policy attention limits wide extra pair "
                 "compare-structure compare-groups").split():
        assert rows(name) == rows(name,prev), name
    corpus = rows("corpus")
    synthetic = [r for r in corpus if "-" not in r["case"]]
    assert len(synthetic)==1628 and len(corpus)==2060
    for family in ("D_oracle","all_oracle"):
        assert sum(r["step"]==family and "-" in r["case"] for r in corpus)==216
    assert all(r["new"]=="pass" for r in corpus+rows("limits")+rows("compare-groups"))
    control = [r for r in rows("attention") if r["variant"]=="k15"]
    assert len(control)==12 and all(r["new"]=="pass" for r in control)
    wide, extra = rows("wide"), rows("extra")
    assert len(wide)==334 and len(extra)==14
    assert sum(r["current"]=="fail" for r in wide)==123
    assert sum(r["fixed"]=="fail" for r in wide)==124
    assert all(r["previous"]==r["current"] and r["bit_exact"]=="1" for r in wide)
    assert all(r["new"]==r["previous"]=="fail" for r in extra)
    full, real, groups = rows("full"), rows("real-structure"), rows("real-groups")
    assert len(full)==56 and len(real)==72 and len(groups)==432 and len(rows("dense"))==216
    assert all(r[k]=="0" for r in real+full for k in ("position_changes","tile_changes","structure_errors"))
    assert all(r["new"]=="pass" for r in groups+rows("dense"))
    for precision in ("32","64"):
        subset = [r for r in groups if r["precision"]==precision]
        assert len(subset)==216 and len(set(r["case"] for r in subset))==36
        assert all(r[k]=="0" for r in subset for k in ("changed_queries","changed_keys","sparse_to_mixed","mixed_to_sparse"))
        for r in subset:
            assert float(r["cos"])>=.99999 and float(r["rel"])<=.002
            assert float(r["lse"])<=.01 and float(r["absolute"])<=.01*max(1,float(r["peak"]))
    assert sum(r["strict_accepted"]=="0" and r["diagnostic_warning"]=="80" for r in real)==36
    ties = [(r["precision"],r["case"],r["position_changes"],r["tile_changes"]) for r in rows("compare-structure") if int(r["position_changes"])]
    assert ties==[("32","tie_rb","68","8")]
    for mode in ("direct","stage"):
        seq = [r for r in rows("cache") if r["mode"]==mode]
        assert len(seq)==300 and len(set((r["step"],r["block"]) for r in seq))==300
        assert all(int(r["hit"])==int(r["step"])%2 for r in seq)
    assert all(r["mismatches"]=="0" and r["output_changed"]=="1" for r in rows("pair"))
    print("k15 PASS 1628 + 216 + 216, controls 12, Reblock 2 x 216, Dense 216")
    print("Known failures retained: wide 123/334, fixed logit 124/334, extra 14/14, real strict 0/36 accepted")


def hardware():
    for name,count in (("rb",64),("cache_test",3)):
        report = load(name+".spills")
        assert report["arches"]==["sm_70"] and report["total_entries"]==count==len(report["all"])
        assert report["hot_spill_count"]==report["cold_spill_count"]==0
        assert all(r["stack"]==r["local"]==0 for r in report["all"])
    san = (here/"sanitizer.log").read_text()
    assert san.count("ERROR SUMMARY: 0 errors")==12 and san.count("0 hazards displayed (0 errors, 0 warnings)")==4
    for mode, seq in load("memory").items():
        assert len(seq)==2 and all(r["status"]=="OK" and r["gpu_available"] and not r["failures"]
                                   and r["vram_leak_mb"]==r["orphan_count"]==r["peak_swap_mb"]==0 for r in seq)
    counters = rows("counters")
    assert len(counters)==90
    values = {(r["kernel"],r["metric"]):float(r["value"]) for r in counters}
    assert len(values)==90 and len({k for k,m in values})==9
    assert all(v==0 for (k,m),v in values.items() if m=="sm__sass_inst_executed_op_local.sum")
    hmma = "sm__inst_executed_pipe_tensor_op_hmma.sum"
    prior = sum(float(r["value"]) for r in rows("counters",prev) if r["metric"]==hmma and r["kernel"] in ("fast","merge_scaled"))
    assert values["fused",hmma]==prior==13647413248
    checks = (here/"checks.log").read_text()
    assert checks.count(" identical")==23
    assert "invalid input before repeat" in checks and "all rejected and invalidated" in checks
    assert "volta_component" in checks and "13 tests" in (here/"cpu.log").read_text()
    parity = load("full-parity")
    assert len(parity)==27 and parity["engine_y"]==30950*56*128*4 and parity["engine_lse"]==30950*56*4
    locality = load("neighbors")
    assert locality["natural"]["pairs"]==locality["overlap"]["pairs"]==56*471
    assert locality["natural"]["mean"]<locality["overlap"]["mean"]
    print("PASS SM70 resource, sanitizer, counter, parity and memory checks")


def stats(data, field):
    a = [float(r[field]) for r in data]
    assert all(map(math.isfinite,a))
    return {k:round(f(a),6) for k,f in (("median",median),("mean",fmean),("min",min),("max",max))}


def performance():
    samples = rows("samples")
    alloc = load("allocation")
    blocks = [r for r in rows("full-blocks",here.parent/"phase-4a") if int(r["step"])>=3]
    assert len(blocks)==300
    replaced = sum(float(r[k+"_ms"]) for r in blocks for k in ("scale_qk","scale_v","check","restore"))
    flop = 4*128*56*((472*106+12*484)*64*64+472*64*496)
    assert flop==13647413248*512
    def aggregate(data):
        info = {k:stats(data,k) for k in ("reblock inverse gather scatter exact_ms merge_ms body_ms total_ms connected "
                                           "status_ms overhead_ms route_ms summary_ms qkv_ms convert_ms scores landmarks").split()}
        body = info["body_ms"]["mean"]
        h = info["overhead_ms"]["mean"]
        info.update(n=len(data),P_TFLOPs=round(flop/(body*1.e9),6),gross_s=round(.3*h,6),
                    H_s=round((300*h-replaced)/1000,6))
        return info

    for row in samples:
        assert int(row["fast"])+int(row["semantic"])==56 and row["admission"]=="0"
        assert int(row["warnings"])==(80 if row["policy"]=="diagnostic" else 0)
        row["overhead_ms"] = float(row["connected"])-float(row["body_ms"])
        for name in ("scores","landmarks"):
            row[name] = sum(float(row[name+"_"+str(i)]) for i in range(9))
    out = dict(padded_flop=flop, dense_replaced_ms=round(replaced,6),variants={})
    assert len(alloc)==25 and {r["variant"] for r in samples}==set(alloc)
    direct = []
    for name,entry in alloc.items():
        batch = [r for r in samples if r["variant"]==name]
        cache = batch[0]["cache"]=="direct"
        arm = batch[0]["build"]!="guard"
        assert len(batch)==(44 if cache else 22 if arm else 11)
        if cache:
            direct += batch
        for i,r in enumerate(batch):
            assert i==int(r["rep"]) and int(r["hit"])==int(cache and i%4>=2)
            assert int(r["block"])==i%2
            if arm:
                assert r["arm"]=="AB"[i%2]
        info = dict(requested_MiB=round(entry["allocated"]/2**20,3),free_delta_MiB=entry["free_delta"]/2**20)
        for a in sorted(set(r["arm"] for r in batch)):
            info[a] = aggregate([r for r in batch if r["arm"]==a])
        if arm:
            info["saving_ms"] = round(info["A"]["connected"]["median"]-info["B"]["connected"]["median"],6)
        if cache:
            info["combined"] = aggregate(batch)
        out["variants"][name] = info
    assert len(direct)==132
    out["direct_pooled"] = aggregate(direct)
    return out

def manifest():
    ignored = {"audit.log","evidence.sha256"}
    files = sorted((p for p in here.iterdir() if p.is_file() and p.name not in ignored), key=lambda p: p.name)
    return "".join(hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()+"  "+p.name+"\n" for p in files)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    numeric()
    hardware()
    report = json.dumps(performance(),indent=2,allow_nan=False)+"\n"
    if sys.argv[1:]==["--seal"]:
        with (here/"summary.json").open("x",encoding="utf8",newline="\n") as fp:
            fp.write(report)
        with (here/"evidence.sha256").open("x",encoding="utf8",newline="\n") as fp:
            fp.write(manifest())
    assert (here/"summary.json").read_text()==report
    assert (here/"evidence.sha256").read_text()==manifest()
    print("PASS sample counts, cache order, summaries and LF-normalized SHA-256")
