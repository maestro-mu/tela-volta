"""Python stdlib only. Evidence integrity is independent of numerical acceptance."""
import argparse
from collections import Counter
import csv
from decimal import Decimal as D, localcontext
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
B = ROOT.parent/"phase-4c.2e-0b"
METHODS = ("k0", "k15", "fp32", "retry32", "repair")
BASE = "22bf250feb86da33b555c1da47dfc0f0b9a8a1c0"


def require(ok, context):
    if not ok:
        raise ValueError(context)


def table(name, root=ROOT):
    with (root/(name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def index(rows, fields):
    answer = {tuple(r[k] for k in fields.split()): r for r in rows}
    require(len(answer) == len(rows), fields)
    return answer


def check_metric(x):
    category = x.get("category", x["kind"])
    nz = [int(x[f+"_nz"]) for f in ("ref", "rn", "out")]
    require(category == ("B" if not nz[0] else "C" if not nz[1] else "A" if nz[2] else "D"), x)
    ok = float(x["lse"]) <= .01 and float(x["absolute"]) <= .01*max(1, float(x["peak"]))
    if category == "A":
        ok &= float(x["rel"]) <= .002 and float(x["cos"]) >= .99999
    elif category in ("B", "C"):
        ok &= nz[2] == 0
    else:
        ok = False
    require(x["new"] == ("pass" if ok else "fail"), x)


def nearest(x):
    # Independent check: choose the closest of adjacent binary32 bit patterns.
    bits = struct.unpack("<I", struct.pack("<f", abs(float(x))))[0]
    def val(n):
        return D(struct.unpack("<f", struct.pack("<I", n))[0])
    best = min(range(max(0, bits-1), bits+2), key=lambda n: (abs(val(n)-abs(x)), n % 2))
    return val(best).copy_sign(x)


def wide():
    refs = index(table("oracle"), "name row")
    records = index(table("wide"), "name variant")
    old = index(table("sweep", B), "name variant row")
    decisions = index(table("wide-policy"), "case variant policy")
    require((len(refs), len(records), len(decisions)) == (1038, 1730, 3460), "sweep coverage")
    result = {}
    with localcontext() as ctx:
        ctx.prec = 220
        for i in range(346):
            name = f"sweep_{i}"
            den = num = 0
            for j, n in ((0, 64), (64, 64), (128, 1)):
                x = refs[name, str(j)]
                original = old[name, "k15", str(j)]
                require(all(x[k] == original[k] for k in ("kind", "mode", "target")), name)
                a = D(x["reference"])
                rn = nearest(a)
                require(rn == D(float(x["rn32"])) and nearest(D(x["fixed"])) == D(float(x["fixed_rn"])), name)
                num += n*(rn-a)**2
                den += n*a*a
            for v in METHODS:
                row = records[name, v]
                check_metric(row)
                if den:
                    require(abs(float((num/den).sqrt())-float(row["reference_error"])) < 1.e-14, row)
                if v in METHODS[:3]:
                    require(row["matrix"] == old[name, v, "0"]["new"], name)
                    for j in (0,64,128):
                        require(struct.pack("f", float(row[f"y{j}"])) ==
                                struct.pack("f", float(old[name, v, str(j)]["y"])), (name,v,j))
                if v == "repair" and i < 334:
                    require(all(float(row[f"y{j}"]) == float(refs[name,str(j)]["rn32"]) for j in (0,64,128)), name)
                require((row["new"] == "fail") == bool(row["codes"]), name)
    for v in METHODS:
        a = [records[f"sweep_{i}", v] for i in range(334)]
        failed = [x for x in a if x["new"] == "fail"]
        result[v] = dict(fail=len(failed), matrix_fail=sum(x["matrix"] == "fail" for x in a),
                         fixed_fail=sum(x["fixed"] == "fail" for x in a),
                         strict_admitted_fail=sum(decisions[x["name"],v,"strict"]["admission"] == "0" for x in failed),
                         exact=sum(int(x["exact"]) for x in a), floor_fail=sum(x["floor"] == "fail" for x in a),
                         fixed_floor_fail=sum(x["fixed_floor"] == "fail" for x in a),
                         causes=Counter(z for x in failed for z in x["codes"].split("|")),
                         combinations=Counter(x["codes"] for x in failed))
    require([result[v]["fail"] for v in METHODS] == [208,123,14,14,0], result)
    require(result["repair"]["fixed_floor_fail"] == 1 and not result["repair"]["floor_fail"], result)
    base = [records[f"sweep_{i}", "k15"] for i in range(334)]
    require(all(x["marked"] == "129" for x in base), "uniform activation")
    local = table("ablation")
    require(len(index(local, "name method")) == 692, "tile ablation")
    for x in local:
        check_metric(x)
    result["ablation_fail"] = Counter(x["method"] for x in local if int(x["name"][6:]) < 334 and x["new"] == "fail")
    result["detector_groups"] = dict(tp=123, fp=211, fn=0, tn=0)
    return result


def groups():
    main, controls, limits = map(table, ("corpus", "attention", "limits"))
    prior = index([x for x in table("corpus", B) if x["variant"] == "k0"], "case head tag step")
    require(len(main) == 10300 and len(prior) == 2060, "corpus")
    for x in main+controls+limits+table("challenge"):
        check_metric(x)
    result = {}
    for v in METHODS:
        new = index([x for x in main if x["variant"] == v], "case head tag step")
        require(new.keys() == prior.keys(), v)
        for key, row in new.items():
            require(row["rows"] == prior[key]["rows"], key)
            if v == "k0":
                require(all(row[f] == prior[key][f] for f in ("rel","cos","absolute","lse","new")), key)
        subset = [x for x in controls if x["variant"] == v]
        tiny = [x for x in limits if x["variant"] == v]
        require(len(subset) == 12 and len(tiny) == 6, v)
        result[v] = dict(controls=sum(x["new"] == "pass" for x in subset),
                         tiny_unit=sum(x["new"] == "pass" for x in tiny))
        for key in ("synthetic", "D_oracle", "all_oracle"):
            group = [x for x in new.values() if ("synthetic" if "-" not in x["case"] else x["step"]) == key]
            require(len(group) == (1628 if key == "synthetic" else 216), key)
            result[v][key] = dict(total=len(group), failed=sum(x["new"]=="fail" for x in group),
                                  max_rel_A=max(float(x["rel"]) for x in group if x["kind"]=="A"),
                                  max_lse=max(float(x["lse"]) for x in group))
    return result


def policies():
    for name, count in (("policy",468), ("corpus-policy",880), ("wide-policy",3460),
                        ("invalid",135), ("large",6)):
        rows = table(name)
        require(len(rows) == count, (name,len(rows)))
        d = index(rows, "variant action case path mode policy")
        for (v, *args), row in d.items():
            require(row["result"] == ("invalidated" if int(row["admission"]) else "bit_exact"), row)
            if v in ("repair","retry32"):
                base = d[("k15", *args)]
                for k in "admission warnings fast semantic qk_budget conversion ks_budget exact merge".split():
                    require(row[k] == base[k], (name,k,row,base))
            if name == "corpus-policy" and "-" in row["case"]:
                require(int(row["warnings" if row["policy"] == "diagnostic" else "admission"]) == 80, row)
    a = [x for x in table("policy") if x["variant"]=="repair" and x["policy"]=="strict"]
    return {key: sum(x["admission"]=="0" for x in a if x["action"]==key) for key in ("dump","check")}


def real():
    data = index(table("real"), "case mode")
    expected = {f"{s}-{b}-{h}" for s in (2,7) for b in (0,24,40,45,48,49) for h in (0,27,55)}
    require(len(data)==72 and {k[0] for k in data} == expected, "real fixtures")
    result = {}
    for mode in ("p20","all"):
        rows = [data[name, mode] for name in sorted(expected)]
        for row in rows:
            require(row["actual"] == row["rows"] and int(row["channels"]) == 128*int(row["rows"]), row)
            require(sum(int(row[k]) for k in ("tp","tn","fp","fn")) == int(row["tested"]), row)
            require(int(row["tp"])+int(row["fp"]) == int(row["rows"]), row)
            require(int(row["before_fail"]) == int(row["tp"])+int(row["fn"]), row)
            require(int(row["tested"]) <= int(row["strata"])+int(row["rows"]), row)
        aggregate = {k: sum(int(row[k]) for row in rows) for k in
                     ("queries heads tiles rows channels actual sink_rows merged_rows cast_zero exp_zero rescale_zero "
                      "changed changed_rows strata tested tp tn fp fn before_fail after_fail new_fail "
                      "risk_terms condition_gt_1k bound_candidates component_candidates").split()}
        aggregate.update({k:max(float(row[k]) for row in rows) for k in
                          "max_E max_gap max_before max_after row_condition max_component_condition peak_mass".split()})
        aggregate.update({k: math.fsum(float(row[k]) for row in rows) for k in
                          "zero_mass replay_ms install_ms peak_ms detect_ms compact_ms".split()})
        require(aggregate["queries"] == 1114200, mode)
        result[mode] = aggregate
    return result


def hardware():
    timing = {}
    for v in ("k0","k15","fp32","r0","r1","r10","r50","r100","r1000"):
        rows = table(v)
        require(len(rows) == 11 and [int(x["rep"]) for x in rows] == list(range(11)), v)
        require(all(x["admission"] == x["warnings"] == "0" and x["fast"] == "56" for x in rows), v)
        keys = "body_ms total_ms peak_ms detect_ms compact_ms empty_ms restore_only_ms replay_ms install_ms validate_ms"
        timing[v] = {k:statistics.median(float(x[k]) for x in rows) for k in keys.split() if k in rows[0]}
        mem = dict(x.split("=") for x in (ROOT/(v+".memory")).read_text().split()[3:])
        timing[v].update(scratch=int(mem["scratch"]), requested=int(mem["requested"]),
                         device_delta=int(mem["free_before"])-int(mem["free_during"]))
        if v.startswith("r"):
            n = round(int(v[1:])*1733200/1000)
            require(all(int(x["targets"]) == n for x in rows), v)
            require(timing[v]["scratch"] - timing["k15"]["scratch"] == 8666228, mem)
            timing[v]["rows"] = n
    for v in ("repair","observe"):
        info = json.loads((ROOT/(v+".spills.json")).read_text())
        require(info["arches"] == ["sm_70"] and not info["spills"] and info["all"], v)
        require(all(not any(r[k] for k in ("stack","local","ldl","stl")) for r in info["all"]), v)
        sass = (ROOT/(v+".sass.log")).read_text()
        require("HMMA.884 384" in sass and all("LDL/STL 0" in s for s in sass.splitlines()), v)
    san = (ROOT/"sanitizer.log").read_text()
    require(san.count("ERROR SUMMARY: 0 errors")==9 and san.count("0 hazards displayed")==3, "sanitizer")
    require("volta_component" in (ROOT/"checks.log").read_text(), "GPU CTest")
    cpu = (ROOT/"cpu.log").read_text()
    require(all(k in cpu for k in ("45 boundaries identical","Ran 8 tests","Ran 4 tests","out of 13")), "CPU tests")
    counters = index(table("counters"), "kernel metric")
    require(len(counters)==70, "counter coverage")
    for k in "fast merge_scaled head_peak detect compact replay install_rows".split():
        require(float(counters[k,"sm__sass_inst_executed_op_local.sum"]["value"]) == 0, k)
    runs = json.loads((ROOT/"memory.json").read_text())
    require(len(runs) == 2 and all(r["status"]=="OK" and r["peak_vram_mb"]>0 and not r["failures"]
                                   and r["vram_leak_mb"]==r["orphan_count"]==0 for r in runs), runs)
    require((ROOT/"gpu.log").read_text().count("no experiment process")==22, "release")
    return timing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seal", action="store_true")
    parser.add_argument("--require-pass", action="store_true")
    args = parser.parse_args()
    old = subprocess.check_output([sys.executable, "-B", "verify.py"], cwd=B, text=True)
    require("Integrity PASS" in old and "Numerical gate FAIL" in old, "0B")
    summary = dict(base=BASE, wide=wide(), groups=groups(), admitted=policies(), model=real(), medians=hardware())
    challenge = [x for x in table("challenge") if x["method"]=="repair"]
    screens = index(table("screen"), "group method")
    require(len(screens)==17, "screens")
    for (group, key), row in screens.items():
        require(int(row["tested"]) == sum(int(row[x]) for x in ("tp","fp","tn","fn")), row)
        if key == "row":
            expected = summary["wide"]["detector_groups"] if group == "wide" else summary["model"][group]
            require(all(int(row[k]) == expected[k] for k in ("tp","fp","tn","fn")), row)
    counts = index([x for x in table("corpus-counts") if "-" in x["case"]], "variant case mode")
    for row in table("real"):
        for variant in ("retry32","repair"):
            require(counts[variant,row["case"],row["mode"]]["targets"] == row["actual"], row)
    trials = index(table("challenge"), "case exp method")
    require(len(trials)==84, "challenge")
    for x in challenge:
        forced = trials[x["case"],x["exp"],"forced64"]
        if x["case"]=="floor":
            require(x["exact"]=="1" and x["floor"]=="fail" and float(x["reference_error"])==1/3, x)
        else:
            require(forced["new"]=="pass", forced)
    summary["supplemental_failures"] = [f"{x['case']}_{x['exp']}" for x in challenge if x["new"]=="fail"]
    require(len(challenge)==14 and len(table("extreme"))==9 and len(table("cancellation"))==504, "controls")
    target = ROOT/"summary.json"
    seal = ROOT/"evidence.sha256"
    if args.seal:
        require(not seal.exists(), "already sealed")
        target.write_text(json.dumps(summary, allow_nan=False, indent=2)+"\n")
    require(summary == json.loads(target.read_text()), "summary")
    files = sorted(x for x in ROOT.iterdir() if x.name not in (seal.name,"audit.log"))
    require(all(x.is_file() and not x.is_symlink() and x.stat().st_size < 5_000_000 for x in files), "unexpected file")
    hashes = "".join(sha256(x.read_bytes().replace(b"\r\n", b"\n")).hexdigest()+"  "+x.name+"\n" for x in files)
    if args.seal:
        seal.write_text(hashes)
    require(hashes == seal.read_text(), "manifest")
    print("0B failures preserved. Integrity PASS", len(files), "files")
    print("Wide failures k0 / k15 / FP32 / retry32 / repair", [summary["wide"][v]["fail"] for v in METHODS])
    print("Supplemental failures", summary["supplemental_failures"])
    print("Model tested rows", {k:v["tested"] for k,v in summary["model"].items()})
    failed = bool(summary["supplemental_failures"] or summary["wide"]["repair"]["fail"]
                  or any(x["after_fail"] for x in summary["model"].values())
                  or any(x["failed"] for x in summary["groups"]["repair"].values() if isinstance(x,dict)))
    print("Numerical gate", "FAIL" if failed else "PASS")
    return int(args.require_pass and failed)


if __name__ == "__main__":
    sys.exit(main())
