"""Standard-library audit of the published aggregates. Never change historic assessments."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent/"phase-4c.2e"/"acceptance"
ALL = ("k0", "k8", "k12", "k14", "k15", "fp32")
MAIN = ("k0", "k14", "k15", "fp32")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def table(name, root=ROOT):
    with open(root/(name+".csv"), newline="") as f:
        return list(csv.DictReader(f))


def unique(rows, keys):
    fields = keys.split()
    out = {tuple(r[k] for k in fields): r for r in rows}
    require(len(out) == len(rows), "duplicate "+keys)
    return out


def numeric(r):
    # A/B/C/D are the original FP32 representability cases. E is never admitted.
    category = r.get("category", r["kind"])
    if "ref_nz" in r:
        ref, rn, out = (int(r[c]) for c in ("ref_nz", "rn_nz", "out_nz"))
        require(category == ("B" if not ref else "C" if not rn else "A" if out else "D"), r)
    if category == "A":
        ok = (float(r["rel"]) <= .002 and float(r["cos"]) >= .99999
              and float(r["absolute"]) <= .01*max(1., float(r.get("peak", abs(float(r.get("ref", 0)))))))
    elif category == "B":
        ok = float(r["absolute"]) == 0
    elif category == "C":
        ok = int(r.get("out_nz", float(r.get("y", 0)) != 0)) == 0 and float(r["absolute"]) <= .01
    else:
        require(category == "D", r)
        ok = False
    ok = ok and float(r["lse"]) <= .01
    require(ok == (r["new"] == "pass"), r)
    return ok


def old_metrics(row, prior):
    for k in "kind ref_nz rn_nz out_nz peak rn_peak out_peak rel cos absolute lse new".split():
        require(row[k] == prior[k], (row["case"], k, row[k], prior[k]))


def groups():
    baseline = unique(table("attention", OLD), "case mode")
    hist = unique(table("reassessment", OLD), "case head tag step")
    hist = {k: v for k, v in hist.items() if k[-1] != "dense_oracle"}
    attention, corpus, limits = map(table, ("attention", "corpus", "limits"))
    require((len(attention), len(corpus), len(limits)) == (78, 8240, 36), "group coverage")
    require(all(numeric(r) for r in limits+corpus), "regression")
    unique(limits, "variant case path mode")
    require(Counter(r["variant"] for r in limits) == {v: 6 for v in ALL}, "limits")
    old = unique(table("limits", OLD), "case path mode")
    for r in limits:
        if r["variant"] == "k0":
            old_metrics(r, old[r["case"], r["path"], r["mode"]])
    results = {}
    for v, target in zip(("dense", *ALL), (2, 4, 4, 4, 12, 12, 12)):
        rows = unique([r for r in attention if r["variant"] == v], "case mode")
        require(set(rows) == {k for k in baseline if v != "dense" or k[1] == "all"}, "controls")
        n = sum(numeric(r) for r in rows.values())
        require(n == target, (v, n))
        if v == "k0":
            for k, row in rows.items():
                old_metrics(row, baseline[k])
        results[v] = dict(pass_count=n, tested=len(rows), max_rel=max(float(r["rel"]) for r in rows.values()))
    for v in MAIN:
        rows = unique([r for r in corpus if r["variant"] == v], "case head tag step")
        require(rows.keys() == hist.keys(), "missing reference")
        for key, r in rows.items():
            require(r["lse"] == hist[key]["lse"] and r["rows"] == hist[key]["rows"], key)
            if v == "k0":
                require(r["all_bits"] == "1" and r["changed"] == "0", key)
                old_metrics(r, hist[key])
        for group, count in (("synthetic", 1628), ("p20", 216), ("all", 216)):
            keys = [k for k in rows if group == ("synthetic" if "-" not in k[0]
                                                else "p20" if k[-1] == "D_oracle" else "all")]
            require(len(keys) == count, group)
            valid = [k for k in keys if rows[k]["kind"] == "A"]
            drift = [float(rows[k]["rel"])-float(hist[k]["rel"]) for k in valid]
            results[v][group] = dict(groups=count, max_rel=max(float(rows[k]["rel"]) for k in valid),
                                     min_cos=min(float(rows[k]["cos"]) for k in valid),
                                     max_abs=max(float(rows[k]["absolute"]) for k in keys),
                                     max_lse=max(float(rows[k]["lse"]) for k in keys),
                                     worsened=sum(d > 0 for d in drift), improved=sum(d < 0 for d in drift),
                                     max_delta=max(drift))
    return results


def policies():
    controls = table("policy")
    require(len(controls) == 558, "control policies")
    prior = unique(table("policy", OLD), "action case mode policy")
    for r in controls:
        if r["variant"] == "k0" and r["action"] != "limit":
            p = prior[r["action"], r["case"], r["mode"], r["policy"]]
            require(all(r[k] == p[k] for k in "admission warnings exact merge conversion ks_budget".split()), p)
    for name, size in (("policy", 558), ("corpus-policy", 704), ("invalid", 108), ("large", 84)):
        rows = table(name)
        require(len(rows) == size, name)
        unique(rows, "variant action case path mode policy")
        for r in rows:
            require(r["result"] == ("invalidated" if int(r["admission"]) else "bit_exact"), r)
            if name == "invalid":
                require(int(r["admission"]), r)
            if name == "corpus-policy" and "-" in r["case"]:
                require(int(r["admission"] if r["policy"] == "strict" else r["warnings"]) != 0, r)
    for row in table("large"):
        diag = row["policy"] != "normal"
        require(int(row["scratch"]) == (2478946328 if diag else 2415662128), row)
        require(int(row["requested"]) == (6036218316 if diag else 5972934116), row)
        require(int(row["free_before"])-int(row["free_during"]) >= int(row["requested"]), row)
    return {v: {a: sum(r["admission"] == "0" for r in controls if r["variant"] == v and
                       r["action"] == a and r["policy"] == "strict") for a in (("check",) if v == "dense" else ("check", "dump"))}
            for v in ("dense", *ALL)}


def sweep():
    rows = table("sweep")
    require(len(unique(rows, "variant name row")) == 6*346*3, "sweep")
    require(len(unique(table("alternatives"), "name row")) == 346*3, "analytical controls")
    decisions = unique(table("sweep-policy"), "variant name policy")
    require(len(decisions) == 3*346*2, "sweep policy")
    compensated = unique(table("cancellation"), "variant name")
    require(len(compensated) == 13*14, "compensation")
    for r in compensated.values():
        numeric(r)
        require(float(r["fsum_ref"]) > 0, r)
    for r in rows:
        require(float(r["mass"]) >= 0 and float(r["bound"]) >= abs(float(r["delta"]))*(1-1e-12), r)
        if r["variant"] == "fp32":
            require(int(r["cast_zero"]) == 0 and float(r["bound"]) == 0, r)
    t = table("tiles")
    require(len(unique(t, "method name")) == 7*346, "tiles")
    times = table("tiles-time")
    require(len(unique(times, "method rep")) == 77, "tile measurements")
    result = {}
    for v in [*ALL, *sorted({x["method"] for x in t})]:
        group = [x for x in (rows if v in ALL else t) if x.get("variant", x.get("method")) == v
                 and x.get("row", "0") == "0" and int(x["name"][6:]) < 334]
        require(len(group) == 334, v)
        bad, corrected = [], []
        for r in group:
            if not numeric(r):
                bad.append(r)
            a = compensated.get((v, r["name"]), r)
            require(a.get("matrix_result", r["new"]) == r["new"], r)
            if a["new"] == "fail":
                corrected.append(r)
        result[v] = dict(groups=len(group), failed=len(bad), with_fsum=len(corrected))
        if v in ("k0", "k15", "fp32"):
            result[v]["strict_accepted_failures"] = sum(
                decisions[v, r["name"], "strict"]["admission"] == "0" for r in corrected)
        if v not in ALL:
            samples = [r for r in times if r["method"] == v]
            require(len(samples) == 11, v)
            result[v].update(us=statistics.median(float(r["us"]) for r in samples),
                             extra=sum(int(r["extra"]) for r in group), regs=int(samples[0]["regs"]))
    require([result[v]["failed"] for v in ALL] == [206, 160, 142, 127, 121, 12], result)
    require(result["k15"]["with_fsum"] == 123 and result["fp32"]["with_fsum"] == 14, result)
    return result


def hardware():
    rows = table("micro")
    require(len(rows) == 46, "micro")
    for r in rows:
        x, b, c, cast, y = (float(r[k]) for k in ("p", "b", "c", "cast", "hmma"))
        half = struct.unpack("<e", struct.pack("<e", math.ldexp(x, int(r["k"]))))[0]
        require(half == cast, r)
        if not c:
            require(cast*b == y, r)
    for v in (*ALL, "tiles", "micro"):
        info = json.loads((ROOT/(v+".spills.json")).read_text())
        require(info["arches"] == ["sm_70"] and not info["spills"] and info["all"], v)
        require(all(not any(r[k] for k in ("stack", "local", "ldl", "stl")) for r in info["all"]), v)
        sass = (ROOT/(v+".sass.log")).read_text()
        require("HMMA.884.F32.F32" in sass and all("LDL/STL 0" in s for s in sass.splitlines()), v)
    san = (ROOT/"sanitizer.log").read_text()
    require(san.count("ERROR SUMMARY: 0 errors") == 9 and san.count("0 hazards displayed") == 3, "sanitizer")
    cpu = (ROOT/"cpu.log").read_text()
    require(all(s in cpu for s in ("45 boundaries identical", "Ran 8 tests", "Ran 4 tests",
                                   "0 tests failed out of 13")), "CPU")
    require("volta_component" in (ROOT/"checks.log").read_text(), "GPU regression")
    gpu = (ROOT/"gpu.log").read_text()
    require(gpu.count("no experiment process") == 22 and "580.196.07" in gpu, "GPU lock log")
    counters = unique(table("counters"), "variant kernel metric")
    require(len(counters) == 36, "counters")
    for k, row in counters.items():
        if k[2] == "sm__sass_inst_executed_op_local.sum":
            require(int(row["value"]) == 0, row)
    for kernel in ("fast", "selected", "merge_scaled"):
        key = "sm__inst_executed_pipe_tensor_op_hmma.sum"
        counts = [int(counters[v, kernel, key]["value"]) for v in ("k0", "k15", "fp32")]
        require(counts[0] == counts[1] == 2*counts[2] > 0, counts)
    result = {}
    for v in MAIN:
        rows = table(v+".bench")
        require(len(unique(rows, "case rep")) == 44, v)
        result[v] = {}
        for name, heads in (("full", 56), ("v", 56), ("qk", 0), ("mixed", 28)):
            z = [x for x in rows if x["case"] == name]
            require(len(z) == 11 and all(int(x["fast"]) == heads and int(x["semantic"]) == 56-heads
                                         and x["admission"] == x["warnings"] == "0" for x in z), name)
            result[v][name] = {k: statistics.median(float(x[k]) for x in z)
                               for k in ("exact_ms", "merge_ms", "body_ms", "total_ms")}
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seal", action="store_true")
    p.add_argument("--require-pass", action="store_true")
    args = p.parse_args()
    old = subprocess.check_output([sys.executable, "-B", "verify.py"], cwd=OLD, text=True)
    require("Evidence integrity PASS" in old and "failed groups 8" in old, "old evidence")
    summary = dict(controls=groups(), strict=policies(), sweep=sweep(), medians_ms=hardware())
    target = ROOT/"summary.json"
    seal = ROOT/"evidence.sha256"
    if args.seal:
        require(not seal.exists(), "manifest already exists")
        target.write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2)+"\n")
    require(json.loads(target.read_text()) == summary, "summary mismatch")
    files = sorted(x for x in ROOT.iterdir() if x.is_file() and x.name not in ("audit.log", seal.name))
    hashes = "".join(sha256(x.read_bytes().replace(b"\r\n", b"\n")).hexdigest()+"  "+x.name+"\n" for x in files)
    if args.seal:
        seal.write_text(hashes)
    require(hashes == seal.read_text(), "manifest mismatch")
    print("Old evidence verified with 8 failures preserved. Boundaries 45, CPU 8+4+13, GPU component passed.")
    print("Controls k0/k8/k12/k14/k15/FP32", [summary["controls"][v]["pass_count"] for v in ALL])
    print("Four paths each passed 1628 synthetic + 216 real p20 + 216 real all. Limits 36 passed.")
    print("HMMA, zero spills, 12 sanitizer runs, 176 full shape samples checked.")
    print("Integrity PASS", len(files), "files. Broad sweep failures including compensated controls")
    print({k: v["with_fsum"] for k, v in summary["sweep"].items()})
    failed = any(v["with_fsum"] for v in summary["sweep"].values())
    print("Numerical gate", "FAIL" if failed else "PASS")
    return int(failed and args.require_pass)


if __name__ == "__main__":
    sys.exit(main())
