"""Copy only documented text aggregates. Never archive the private working tree."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import tarfile

out = Path("export")
names = []


def add(name, body=None):
    path = out/name
    assert path.parent == out and not path.is_symlink() and name not in names
    text = body if body is not None else path.read_text()
    text = "\n".join(x.rstrip() for x in text.splitlines()).strip()+"\n"
    assert "/home/" not in text and "127.0.0.1" not in text and "\0" not in text
    assert len(text) < 5_000_000
    path.write_text(text)
    names.append(name)


for f in ("attention policy limits wide wide-policy wide-counts oracle ablation challenge "
          "corpus corpus-policy corpus-counts real screen extreme cancellation sums-time "
          "numeric-counts invalid large").split():
    add(f+".csv")
for v in ("k0","k15","fp32","r0","r1","r10","r50","r100","r1000"):
    add(v+".csv")
    add(v+".memory")
for v in ("repair","observe"):
    for suffix in ("ptxas.log","sass.log","spills.json"):
        add(v+"."+suffix)
build = ("Timing build\n"+Path("build.raw").read_text()+"Validation and profiler build\n"+
         Path("rebuild.raw").read_text()+Path("inspect.raw").read_text()+
         subprocess.check_output(["ncu","--version"],text=True))
add("build.log",build)
cpu = [x for x in Path("cpu.raw").read_text().splitlines() if "/home/" not in x]
add("cpu.log","\n".join(cpu))
gpu, san, checks = [], [], []
for stage in "bench wide numeric corpus regression real challenge sanitize memory profile extra".split():
    lines = Path(stage+".raw").read_text().splitlines()
    assert "after "+stage in lines and lines.count("no experiment process")==2, stage
    for x in lines:
        if x.startswith(("2026/", "before ", "after ", "timestamp,", "context ", "no experiment")):
            gpu.append(x)
        if stage == "sanitize" and (x.startswith("=========") or
                re.fullmatch(r"(memcheck|initcheck|racecheck|synccheck) (repair|narrow|observe)", x)):
            san.append(x)
        if stage == "regression" and ("Passed" in x or "tests passed" in x):
            checks.append(x)
        if stage in ("numeric","wide","corpus") and re.match(r"^(k0|k15|fp32|retry32|repair|observe) ", x):
            checks.append(x)
checks += [x for x in Path("lint.raw").read_text().splitlines()
           if x.startswith(("perf-lint OK","verify_seppia_sync OK","PASS  C18","Summary:"))]
add("gpu.log","\n".join(gpu))
add("sanitizer.log","\n".join(san))
add("checks.log","\n".join(checks))
keys = ("status wall_s peak_rss_mb peak_swap_mb write_mb orphan_count gpu_available "
        "baseline_vram_mb peak_vram_mb peak_gpu_delta_mb peak_gpu_total_mb vram_leak_mb failures").split()
runs = [{k:x[k] for k in keys} for x in json.loads(Path("tmp/memory.json").read_text())["runs"]]
assert len(runs)==2
add("memory.json",json.dumps(runs,indent=2))
with (out/"counters.csv").open("w",newline="") as f:
    writer = csv.writer(f,lineterminator="\n")
    writer.writerow("kernel threads grid cc metric unit value".split())
    for k in "head_peak detect compact replay install_rows fast merge_scaled".split():
        with Path(f"tmp/full-{k}-0.log").open() as source:
            rows = list(csv.reader(source))
        assert len(rows)==10, k
        for r in rows:
            assert r[4].removeprefix("void ").startswith(k) and r[10]=="7.0" and r[-1]!="n/a", (k,r[-3:])
            writer.writerow([k,r[7],r[8],r[10],r[-3],r[-2],r[-1].replace(",","")])
add("counters.csv")
with tarfile.open("public.tar.gz","w:gz") as archive:
    for name in sorted(names):
        archive.add(out/name,arcname=name,recursive=False)
print(len(names), "files", sha256(Path("public.tar.gz").read_bytes()).hexdigest())
