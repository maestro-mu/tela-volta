"""Allowlist of public scalars and tests. Never archive the private execution directory."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import tarfile

out = Path("export")
names = []


def add(name, data=None):
    path = out/name
    assert path.parent == out and not path.is_symlink() and name not in names
    text = data if data is not None else path.read_text()
    text = "\n".join(line.rstrip() for line in text.splitlines()).strip()+"\n"
    assert "/home/" not in text and "127.0.0.1" not in text and "\0" not in text
    assert len(text) < 1000000
    path.write_text(text)
    names.append(name)


def dump(name, data):
    add(name, json.dumps(data, allow_nan=False, indent=2))


for name in ("wide extra attention policy limits corpus corpus-policy compare-structure compare-groups "
             "real-structure real-groups dense full pair cache").split():
    add(name+".csv")
for name in ("rb","cache_test"):
    for ext in ("ptxas.log","sass.log","spills.json"):
        add(name+"."+ext)
build = Path("build.raw").read_text()+Path("inspect.raw").read_text()
# Keep hashes and basenames only.
add("build.log", re.sub(r"/home/[^ \n]*/","",build)+subprocess.check_output(["ncu","--version"],text=True))
add("cpu.log","\n".join(x for x in Path("cpu.raw").read_text().splitlines() if "/home/" not in x))
gpu, sanitizer, checks = [], [], []
for stage in "fixed cache compare bench sanitize memory real full extra profile".split():
    lines = Path(stage+".raw").read_text().splitlines()
    assert "after "+stage in lines and lines.count("no experiment process") == 2, stage
    for x in lines:
        if x.startswith(("2026/","before ","after ","timestamp,","context ","no experiment")):
            gpu.append(x)
        if stage == "sanitize" and (x.startswith("=========") or
                                    x in ("memcheck","initcheck","racecheck","synccheck")):
            sanitizer.append(x)
        if stage == "cache" and x.startswith(("cache sequence","ownership changes","stage allocation",
                                               "reblock_cache disabled","pinned limit")):
            checks.append(x)
        if stage == "fixed" and ("Passed" in x or "tests passed" in x):
            checks.append(x)
        if stage == "compare" and x.endswith("rejected"):
            checks.append(x)
add("gpu.log","\n".join(gpu))
add("sanitizer.log","\n".join(sanitizer))
add("checks.log","\n".join(checks))

keys = ("status wall_s peak_rss_mb peak_swap_mb write_mb orphan_count gpu_available baseline_vram_mb "
        "peak_vram_mb peak_gpu_delta_mb peak_gpu_total_mb vram_leak_mb failures").split()
memory = {}
for mode in ("off","stage"):
    runs = json.loads(Path(f"tmp/memory-{mode}.json").read_text())["runs"]
    memory[mode] = [{k:r[k] for k in keys} for r in runs]
dump("memory.json",memory)

with (out/"counters.csv").open("w",newline="") as f:
    writer = csv.writer(f,lineterminator="\n")
    writer.writerow("kernel skip threads grid cc metric unit value".split())
    launches = [(x,0) for x in "cholesky pack_k norms landmarks row_scores route gather scatter fast merge_scaled".split()]
    for k,skip in launches+[("route",1),("landmarks",8)]:
        with Path(f"tmp/full-{k}-{skip}.log").open() as source:
            rows = list(csv.reader(source))
        assert len(rows) == 10, (k,skip)
        for r in rows:
            assert k in r[4] and r[10] == "7.0" and r[-1] != "n/a", (k,r[-3:])
            writer.writerow([k,skip,r[7],r[8],r[10],r[-3],r[-2],r[-1].replace(",","")])
add("counters.csv")

allocations = {}
with (out/"timing.csv").open("w",newline="") as f:
    writer = csv.writer(f,lineterminator="\n")
    labels = ("mode precision rep block hit reblock inverse gather scatter connected sample gram "
              "cholesky pack projection norm tail").split()
    labels += [f"{what}_{level}" for level in range(9) for what in ("landmarks","scores","partition")]
    writer.writerow(labels)
    for variant in ("off32","off64","fixed64","direct64","stage64"):
        add(variant+".csv")
        lines = Path(f"tmp/{variant}.log").read_text().splitlines()
        allocation = {}
        for prefix, line in zip(("attention", "reblock"), lines[:2]):
            for k,v in re.findall(r"(\w+)=(\d+)",line):
                key = prefix+"_scratch" if k == "scratch" else k
                assert key not in allocation
                allocation[key] = int(v)
        allocations[variant] = allocation
        for x in lines[2:]:
            parts = x.split(",")
            assert parts[0] == "timing" and len(parts) == len(labels)+1
            writer.writerow(parts[1:])
add("timing.csv")
dump("allocation.json",allocations)
with tarfile.open("reblock-public.tgz","w:gz") as archive:
    for name in sorted(names):
        archive.add(out/name,arcname=name,recursive=False)
print(len(names),"files",sha256(Path("reblock-public.tgz").read_bytes()).hexdigest())
