"""Run the retained acceptance harness in a fresh private directory."""
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import tests as t
import sweep

B = Path(os.environ["B"])
BASE = ("k0", "k15", "fp32")
t.MAIN = t.ALL = BASE + ("retry32", "repair")
probe = []
original = t.invoke


def invoke(variant, jobs):
    if variant == "retry32":
        os.environ["NARROW"] = "1"
    try:
        rows = original("repair" if variant == "retry32" else variant, jobs)
    finally:
        os.environ.pop("NARROW", None)
    for row in rows:
        if row["policy"] != "normal" or variant not in ("repair", "retry32", "k15"):
            continue
        name, m = row["case"], row["mode"]
        if "targets" in row:
            probe.append(dict(variant=variant, **{k: row[k] for k in
                "case mode targets peak_ms detect_ms compact_ms replay_ms install_ms".split()}))
        if "-" in name and variant == "k15":
            root = t.DATA/name
            shutil.copyfile(root/f"D.{m}.normal.out", root/(m+".fast"))
    return rows


def wide():
    jobs = []
    for i, (kind, e, v, m) in enumerate(sweep.cases()):
        root = t.DATA/f"sweep_{i}"
        root.mkdir(exist_ok=True)
        (root/"description").write_text("129 1 129\n")
        sweep.fixture(kind, e, v).tofile(root/"fp")
        t.identical(root/"fp", B/root/"fp")
        jobs.append(f"sweep_{i} {m} normal dump D 1")
    policy = []
    for method in (*t.MAIN, "observe"):
        for row in invoke(method, jobs):
            name, m = row["case"], row["mode"]
            root = t.DATA/name
            key = "D."+m
            assert row["admission"] == row["warnings"] == "0"
            prefix = key+".normal."
            for field in "actual shifts owners kv ks bias scores count ids bits lse".split():
                t.identical(root/(prefix+field), B/root/(prefix+field))
            y, lse = t.read_gpu(root, key, 129, 1, 3)
            assert not y[:, :, 1:].any()
            for start in (0, 64, 128):
                assert (y[start:start+64] == y[start]).all()
                assert (lse[0, start:start+64] == lse[0, start]).all()
            if method == "observe":
                t.identical(root/(prefix+"out"), root/"repair.out")
                t.identical(root/(prefix+"mark"), root/"repair.mark")
            else:
                shutil.copyfile(root/(prefix+"out"), root/(method+".out"))
                if method not in BASE:
                    shutil.copyfile(root/(prefix+"mark"), root/(method+".mark"))
            if method == "k15":
                t.identical(root/(prefix+"out"), B/root/"probe.out")
            if method == "fp32":
                t.identical(root/(prefix+"out"), B/root/(prefix+"out"))
        if method != "observe":
            for row in invoke(method, [j.replace("normal dump", p+" check") for j in jobs for p in t.POLICY[1:]]):
                name, m, pol = row["case"], row["mode"], row["policy"]
                root = t.DATA/name
                key = "D."+m
                got = t.read_gpu(root, key, 129, 1, 3, pol)
                normal = t.read_gpu(root, key, 129, 1, 3)
                policy.append(t.policy(method, row, got, normal, "check"))
        print(method, len(jobs), flush=True)
    t.write(t.OUT/"wide-policy.csv", policy)


def real():
    import json
    jobs = []
    for c in json.loads((t.D/"manifest.json").read_text()):
        if "-" in c["name"]:
            jobs.extend(f"{c['name']} {m} normal dump D 1" for m in ("p20", "all"))
    assert len(jobs) == 72
    for job in jobs:
        name, m = job.split()[:2]
        root = t.files(name)
        prefix = f"D.{m}.normal."
        for field in ("out", "lse", "mark"):
            shutil.copyfile(root/(prefix+field), root/(m+"."+field))
        row, = invoke("observe", [job])
        assert row["admission"] == row["warnings"] == "0"
        for field in ("out", "lse", "mark"):
            t.identical(root/(prefix+field), root/(m+"."+field))
        for field in "actual shifts owners".split():
            t.identical(root/(prefix+field), t.D/root/("D.p20.normal."+field))
        print(name, m, row["targets"], flush=True)


if __name__ == '__main__':
    t.invoke = invoke
    stage = sys.argv[1]
    if stage == "extra":
        import csv
        import subprocess
        with (t.D/"invalid.csv").open() as stream:
            prior = list(csv.DictReader(stream))
        for p in prior:
            t.files(p["case"])
        invalid, large = [], []
        for variant in t.MAIN:
            jobs = (t.D/"invalid.jobs").read_text().splitlines()
            for p, row in zip(prior, invoke(variant, jobs), strict=True):
                for key in "case path mode policy admission warnings".split():
                    assert p[key] == row[key]
                root = t.DATA/row["case"]
                n, h, _ = map(int, (root/"description").read_text().split())
                got = t.read_gpu(root, "D.p20", n, h, (n+63)//64, row["policy"])
                invalid.append(t.policy(variant, row, got, None, "invalid"))
        t.write(t.OUT/"invalid.csv", invalid)
        root = t.files("mixed")
        jobs = "".join(f"mixed p20 {p} check D 1\n" for p in t.POLICY)
        for variant in ("k15", "repair"):
            proc = subprocess.run(["./"+variant], input=jobs, text=True, capture_output=True, check=True)
            for row, line in zip(csv.DictReader(proc.stdout.splitlines()), proc.stderr.splitlines(), strict=True):
                normal = t.read_gpu(root, "D.p20", 30950, 56, 484)
                got = t.read_gpu(root, "D.p20", 30950, 56, 484, row["policy"])
                meta = dict(arg.split("=") for arg in line.split()[3:])
                large.append(dict(**t.policy(variant, row, got, normal, "mixed"), **meta))
        t.write(t.OUT/"large.csv", large)
    else:
        dict(numeric=t.controls_and_limits, corpus=t.corpus, wide=wide, real=real)[stage]()
        if probe:
            t.write(t.OUT/(stage+"-counts.csv"), probe)
