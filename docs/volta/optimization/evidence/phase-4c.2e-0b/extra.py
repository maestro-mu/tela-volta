"""Negative fixtures and full-size policy controls under the shared lock."""
import csv
import json
import subprocess

from tests import D, MAIN, OUT, files, invoke, policy, read_gpu, write

with open(D/"invalid.csv") as f:
    old = list(csv.DictReader(f))
jobs = (D/"invalid.jobs").read_text().splitlines()
for row in old:
    files(row["case"])
invalid, large = [], []
for v in MAIN:
    for prev, row in zip(old, invoke(v, jobs), strict=True):
        name, p = row["case"], row["policy"]
        assert row["admission"] != "0"
        for key in ("case", "path", "mode", "policy", "admission", "warnings"):
            assert prev[key] == row[key], (v, key, prev, row)
        root = files(name)
        n, h, _ = map(int, (root/"description").read_text().split())
        got = read_gpu(root, "D.p20", n, h, (n+63)//64, p)
        invalid.append(policy(v, row, got, None, "invalid"))
    for c in json.loads((D/"manifest.json").read_text()):
        if c["h"] != 56:
            continue
        name = c["name"]
        root = files(name)
        n, h, t = c["n"], c["h"], (c["n"]+63)//64
        # Include normal in the same process to verify the diagnostic shadow.
        text = "".join(f"{name} p20 {p} check D 1\n" for p in ("normal", "diagnostic", "strict"))
        proc = subprocess.run(["./"+v], text=True, input=text, check=True, capture_output=True)
        rows = list(csv.DictReader(proc.stdout.splitlines()))
        assert len(rows) == 3
        for row, line in zip(rows, proc.stderr.splitlines(), strict=True):
            got = read_gpu(root, "D.p20", n, h, t, row["policy"])
            normal = read_gpu(root, "D.p20", n, h, t)
            result = policy(v, row, got, normal, "large")
            mem = dict(arg.split("=") for arg in line.split()[3:])
            large.append(dict(**result, **mem))
        print(v, name, flush=True)
    write(OUT/"invalid.csv", invalid)
    write(OUT/"large.csv", large)
