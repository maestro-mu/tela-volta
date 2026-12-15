"""Release only scalar evidence. Run in the private 4C.2F work directory."""
from pathlib import Path
from hashlib import sha256
import csv
import json
import os
import re
import subprocess

tmp, public, results = map(Path, ("tmp", "public", "export"))
r = Path(os.environ["R"])


def add(name, text):
    assert "/" not in name and "/home/" not in text and "\x00" not in text
    assert len(text) < 1000000 and not (public/name).is_symlink()
    (public/name).write_text("\n".join(line.rstrip() for line in text.splitlines()).strip()+"\n")


def table(name, rows):
    with (public/name).open("w",newline="") as fp:
        writer = csv.DictWriter(fp, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    add(name, (public/name).read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def dump(name, value):
    add(name,json.dumps(value,indent=2,allow_nan=False))


groups = {
    "placement": "overlap sinks striped compact limited",
    "attention": "bench-ids bench-fuse bench-reuse bench-shadow f_mixed-tile f_few-tile f_scaled-tile",
    "movement": "test-fuse test-dual test-balance test-values test-mapped test-scatter",
    "guard": "off64 off32 direct64 plain64 mixed64 repeat2 repeat3"
}
labels = ("mode precision rep block hit reblock inverse gather scatter connected sample gram "
          "cholesky pack projection norm tail").split()
labels += [f"{what}_{level}" for level in range(9) for what in ("landmarks","scores","partition")]
samples, allocations = [], {}
for build, variants in groups.items():
    for name in variants.split():
        log = (tmp/(name+".log")).read_text().splitlines()
        info = {}
        for prefix, line in zip(["attention","rb"],log[:2]):
            for k,v in re.findall(r"(\w+)=(\d+)",line):
                info[prefix+"_"+k if k=="scratch" else k] = int(v)
        info["options"] = log[2].split("opt=")[1]
        info["shared_bytes"] = int(log[2].split()[0].split("=")[1])
        info["free_delta"] = info["free_before"]-info["free"]
        total = info["requested"]+info["rb_scratch"]+info["map"]+info["engine_io"]+info.get("arena",0)
        if info.get("borrowed"):
            total -= info["borrowed"]+info["projection"]+30950*56*128*4
        info["allocated"] = total
        allocations[name] = info
        raw = list(csv.DictReader((tmp/(name+".csv")).read_text().splitlines()))
        assert len(raw)==len(log)-3
        for row, line in zip(raw,log[3:]):
            fields = line.split(",")
            assert fields[0]=="timing" and len(fields)==len(labels)+1
            t = dict(zip(labels,fields[1:]))
            assert t["rep"]==row["rep"] and row["admission"]=="0"
            arm = ("hit" if t["hit"]=="1" else "miss") if build=="guard" else ("B" if int(t["rep"])%2 else "A")
            samples.append(dict(build=build,variant=name,arm=arm,**{**row,**{"cache" if k=="mode" else k:v for k,v in t.items()}}))
table("samples.csv",samples)
dump("allocation.json",allocations)

for file, exe in [("trial.build","trial"),("variant.build","tmp/middle-bin"),("downstream.build","tmp/connected-bin"),
                  ("rb.build","rb")]:
    lines = Path(file).read_text().splitlines()
    keep = [digest(Path(exe))+" "+Path(exe).name]
    for i,line in enumerate(lines):
        if "Compiling entry" in line and any(x in line for x in ["4fast","selected","5fused","5apply","landmarks","4dual"]):
            keep += [line,lines[i+2],lines[i+3]]
    add(file+".log","\n".join(keep))
for file in ("rb","cache_test"):
    for ext in ("ptxas.log","sass.log","spills.json"):
        name = file+"."+ext
        add(name,(results/name).read_text())
text = "\n".join(Path(n).read_text() for n in ["before.raw","build.raw","inspect.raw"])
text += subprocess.check_output(["ncu","--version"],text=True)
text += "\n"+digest(Path("tmp/before-guard"))+" before-guard\n"
text += "\n".join(digest(Path(n))+" "+n for n in "connected.cu shared.inc fixed.inc scaled.cuh merge.cuh fmha.h runner.cuh generate.cuh partition.cuh project.cuh".split())
add("build.log",re.sub(r"/home/[^ \n]*/","",text))
add("cpu.log","\n".join(x for x in Path("cpu.raw").read_text().splitlines() if "/home/" not in x))

keys = ("status wall_s peak_rss_mb peak_swap_mb write_mb orphan_count gpu_available baseline_vram_mb "
        "peak_vram_mb peak_gpu_delta_mb peak_gpu_total_mb vram_leak_mb failures").split()
memory = {}
for mode in ("base","plain","shared"):
    record = json.loads((tmp/f"memory-{mode}.json").read_text())
    assert record["passed"]
    memory[mode] = [{k:row[k] for k in keys} for row in record["runs"]]
dump("memory.json",memory)

gpu, sanitizer, checks = [], [], []
for stage in ("local middle downstream regress negative post finaltests sanitize memory profile real full repeat").split():
    lines = Path(stage+".raw").read_text().splitlines()
    assert "after "+stage in lines and lines.count("no experiment process")==2, stage
    for line in lines:
        if line.startswith(("2026/","before ","after ","context ","no experiment","timestamp,")):
            gpu.append(line)
        if stage=="sanitize" and (line.startswith("=========") or
                                  line in ("memcheck","initcheck","racecheck","synccheck")):
            sanitizer.append(line)
        if (line.endswith((" identical"," rejected"," done"," PASS")) or
                line.startswith(("v_nan,D","invalid input before","all rejected","cache sequence",
                                 "ownership changes","stage allocation","pinned limit")) or
                "tests passed" in line or "volta_component " in line):
            checks.append(stage+" "+line)
add("gpu.log","\n".join(gpu))
add("sanitizer.log","\n".join(sanitizer))
add("checks.log","\n".join(checks))
metrics = []
for kernel in "cluster fused apply dual reuse_scores pack_values quantize_rows restore_scatter landmarks".split():
    skip = 8 if kernel=="landmarks" else 0
    lines = list(csv.reader((tmp/f"full-{kernel}-{skip}.log").read_text().splitlines()))
    assert len(lines)==10
    for row in lines:
        assert kernel in row[4] and row[10]=="7.0" and row[-1]!="n/a"
        metrics.append(dict(kernel=kernel,skip=skip,threads=row[7],grid=row[8],cc=row[10],
                            metric=row[-3],unit=row[-2],value=row[-1].replace(",","")))
table("counters.csv",metrics)
names = ("wide extra attention policy limits corpus corpus-policy compare-structure compare-groups "
         "real-structure real-groups dense full pair cache").split()
for name in names:
    add(name+".csv",(results/(name+".csv")).read_text())
