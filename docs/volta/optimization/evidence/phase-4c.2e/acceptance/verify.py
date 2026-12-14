"""Offline evidence audit with Python's standard library. Numerical success is separate."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import subprocess
import sys

from boundaries import as_float, cases, rn_bits


OLD = Path("../../phase-4c.2d")
FILES = """acceptance.py boundaries.py controls.py reassess.py verify.py replay.sh run-gpu.sh
attention.csv limits.csv policy.csv reassessment.csv references.json boundaries.json
cpu.log gpu.log replay.log repeat.log""".split()


def check(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def provenance():
    check(digest(OLD/"audit.log") == "10c85f09ea2f5103ba23519cd1a754cdf32e4cb2f71c584164e8354b6d48ca00",
          "historical audit")
    check(digest(OLD/"evidence.sha256") == "09d23d21d0df0e36885091a3f72a23d05443fd2a85fae883bcfdc7fe45885719",
          "historical manifest")
    log = subprocess.check_output([sys.executable, "-B", "-X", "utf8", "verify.py"],
                                  cwd=OLD, text=True, encoding="utf-8")
    check(log == (OLD/"audit.log").read_text(encoding="utf-8"), "historical results")
    replay = Path("replay.log").read_text().splitlines()
    check(replay[-3:] == ["synth 5 tables byte-identical", "real 7 tables byte-identical",
                         "limits 1 table byte-identical"], "replay")
    repeat = Path("repeat.log").read_text().splitlines()
    tables = "reassessment.csv references.json limits.csv attention.csv policy.csv boundaries.json".split()
    check(repeat == [f+" identical" for f in tables] +
          ["data 72 files bit-exact", "plain/data 72 files bit-exact"], "repeat")
    gpu = Path("gpu.log").read_text()
    check(gpu.startswith("l0: OK\ngpu.sh: OK\n") and gpu.count("no experiment process") == 6
          and gpu.count("Tesla V100-PCIE-32GB, 580.196.07") == 2, "GPU guard")
    cpu = Path("cpu.log").read_text()
    check("Ran 8 tests" in cpu and "Ran 4 tests" in cpu and cpu.count("\nOK\n") == 2
          and "100% tests passed, 0 tests failed out of 13" in cpu, "CPU tests")
    print("4C.2D historical FAIL preserved, 13 replay tables identical, CPU 8 + 4 + 13, GPU guard verified")
    print("Independent repeat: six tables and 144 O/LSE files bit-exact")


def boundary_tests():
    rows = json.loads(Path("boundaries.json").read_text())
    for r, case in zip(rows, cases(), strict=True):
        name, ref, out, kind, passed, error, valid = case
        check((r["name"], r["kind"], r["new"], r["structure_ok"]) ==
              (name, kind, "pass" if passed else "fail", valid), name)
        check(r["reference_hex"] == [x.hex() for x in ref] and
              r["rn32_bits"] == list(map(rn_bits, ref)), name)
        check(r["output_hex"] == [as_float(rn_bits(x)).hex() for x in out] and
              r["lse_hex"] == as_float(rn_bits(error)).hex(), name)
        if kind == "B":
            check(r["rel"] is None and r["cos"] is None, name)
        if kind in ("C", "D") and not any(out):
            check(r["rel"] == 1 and r["cos"] is None, name)
    negatives = sum(r["new"] == "fail" for r in rows)
    lost = sum(r["kind"] == "D" and r["new"] == "fail" for r in rows)
    check((len(rows), negatives, lost) == (45, 29, 6), "boundary coverage")
    print(f"Boundaries {len(rows)} as specified, {negatives} rejections including {lost} deliberate losses")


def number(row, key):
    x = float(row[key])
    check(math.isfinite(x), key)
    return x


def decision(r, count):
    peak, rn, out, absolute, lse = [number(r, k) for k in ("peak", "rn_peak", "out_peak", "absolute", "lse")]
    nz = [int(r[k]) for k in ("ref_nz", "rn_nz", "out_nz")]
    check(0 <= nz[1] <= nz[0] <= count*128 and 0 <= nz[2] <= count*128, r)
    check(all((n == 0) == (p == 0) and p >= 0 for n, p in zip(nz, (peak, rn, out))), r)
    check(rn == as_float(rn_bits(peak)) and out == as_float(rn_bits(out)), r)
    kind = "B" if not peak else "C" if not rn else "D" if not out else "A"
    check(r["kind"] == kind and 0 <= absolute and 0 <= lse, r)
    ok = absolute <= .01*max(1., peak) and lse <= .01
    if kind == "A":
        ok = ok and 0 <= number(r, "rel") <= .002 and number(r, "cos") >= .99999
    else:
        check(not out and not r["cos"] and absolute == peak, r)
        check(number(r, "rel") == 1 if peak else not r["rel"], r)
        ok = ok and kind in ("B", "C")
    check(r["new"] == ("pass" if ok else "fail"), r)


def matches(r, old):
    check(r["old"] == old["status"], r)
    for key in ("peak", "absolute", "rel", "cos", "lse"):
        other = "ref_peak" if key == "peak" and "ref_peak" in old else key
        check(r[key] == old[other], (key, r, old))


def history(details):
    def key(r):
        return ".".join(r[k] for k in ("case", "head", "tag", "step"))

    original = {key(r): r for batch in ("real", "synth") for r in read(OLD/(batch+"-attention.csv"))
                if r["step"].endswith("_oracle")}
    groups = defaultdict(list)
    for row in read("reassessment.csv"):
        k = key(row)
        old = original.pop(k)
        check(row["rows"] == old["rows"], k)
        matches(row, old)
        decision(row, int(row["rows"]))
        suite = "real" if "-" in row["case"] else "synth"
        groups[suite+"."+row["step"]].append(row)
        if row["kind"] != "A":
            details[k] = row
    check(not original and len(groups) == 4, "historical coverage")
    for name, count in [("synth.D_oracle", 1628), ("real.D_oracle", 216),
                        ("real.all_oracle", 216), ("real.dense_oracle", 216)]:
        rows = groups[name]
        check(len(rows) == count, name)
        summarize(name, rows)
    limits = read("limits.csv")
    for row, old in zip(limits, read(OLD/"limits-check.csv"), strict=True):
        check(all(row[k] == old[k] for k in ("case", "path", "mode")), row)
        matches(row, old)
        decision(row, 129)
        details[".".join(row[k] for k in ("case", "path", "mode"))] = row
    summarize("tiny/unit", limits)
    return [r for rows in groups.values() for r in rows] + limits


def summarize(name, rows):
    before, after = [sum(r[k] == "pass" for r in rows) for k in ("old", "new")]
    print(f"{name} old {before}/{len(rows)} new {after}/{len(rows)}",
          dict(sorted(Counter(r["kind"] for r in rows).items())))


def controls(details):
    rows = read("attention.csv")
    pairs = set(product(("fast_exact", "fast_summary", "scaled_exact", "scaled_summary",
                         "live_exact", "live_summary"), ("p20", "all")))
    jobs = set(product(("check", "dump"), pairs, ("normal", "diagnostic", "strict")))
    for r in rows:
        name, mode = r["case"], r["mode"]
        pairs.remove((name, mode))
        decision(r, 129)
        # sqrt(sum(d²)/sum(r²)) and norm(d)/norm(r) round differently.
        check(r["old"] == r["new"] and
              math.isclose(number(r, "gpu_rel"), float(r["rel"]), rel_tol=1e-14), r)
        check(int(r["rn_nz"]) == 129, r)
        for k in ("exact_p16", "summary_p16", "both_p16", "residual"):
            check(number(r, k) >= 0, k)
        if r["kind"] == "D":
            check(abs(float(r["both_p16"])-1) < 1e-12 and float(r["residual"]) < 1e-12, r)
        details[f"control.{name}.{mode}"] = r
    for r in read("policy.csv"):
        name, mode, action, p = (r[k] for k in ("case", "mode", "action", "policy"))
        jobs.remove((action, (name, mode), p))
        scaled = int(name.startswith("scaled"))
        check((r["path"], r["rep"], int(r["fast"]), int(r["semantic"])) == ("D", "0", 1-scaled, scaled), r)
        code = 16 if (name in ("fast_exact", "scaled_exact") and (mode == "p20" or action == "dump")
                      and p != "normal") else 0
        check(int(r["conversion"]) == code and int(r["admission"]) == (code if p == "strict" else 0)
              and int(r["warnings"]) == (code if p == "diagnostic" else 0), r)
        check(all(int(r[k]) == 0 for k in "input statistics selection summary q k v qk_budget ks_budget exact merge result".split()), r)
        check(r["output"] == ("invalidated" if int(r["admission"]) else "bit_exact"), r)
    check(not pairs and not jobs, "GPU coverage")
    summarize("new Attention", rows)
    print("72 policy runs verified, including check without unused all-mode representatives")
    return rows


def references(details):
    data = json.loads(Path("references.json").read_text())
    check(data.keys() == details.keys(), "detail keys")
    for name, runs in data.items():
        row = details[name]
        check(sum(run["rows"] for run in runs) == int(row.get("rows", 129)), name)
        for run in runs:
            x = float.fromhex(run["reference_hex"])
            check(run["rows"] > 0 and rn_bits(x) == run["rn32_bits"], name)
        check(max(abs(float.fromhex(run["reference_hex"])) for run in runs) == float(row["peak"]), name)
        check(sum(run["rows"] for run in runs if float.fromhex(run["reference_hex"])) == int(row["ref_nz"]), name)
        check(sum(run["rows"] for run in runs if as_float(run["rn32_bits"])) == int(row["rn_nz"]), name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seal", action="store_true", help="create a new evidence manifest once")
    parser.add_argument("--require-pass", action="store_true", help="exit 1 on any numerical miss")
    args = parser.parse_args()
    manifest = Path("evidence.sha256")
    expected = "".join(f"{digest(f)}  {f}\n" for f in sorted(FILES))
    if not args.seal:
        check(manifest.read_text() == expected, "manifest")
    provenance()
    boundary_tests()
    details = {}
    all_rows = history(details) + controls(details)
    references(details)
    if args.seal:
        with manifest.open("x", newline="\n") as f:
            f.write(expected)
    print("Evidence integrity PASS")
    failures = sum(r["new"] != "pass" for r in all_rows)
    print("4C.2E-0 numerical gate", "FAIL" if failures else "PASS", "failed groups", failures)
    if failures and args.require_pass:
        sys.exit(1)
