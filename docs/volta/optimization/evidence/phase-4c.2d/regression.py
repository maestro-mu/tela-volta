import csv
import filecmp
import shutil
import json
import os
import sys
from pathlib import Path

import numpy as np
from oracle import require
from compare_scaled import read_gpu,bits

C = Path(os.environ["C"])
data = Path("data")
records = json.loads(Path("manifest.json").read_text())


def rows(key):
    with open(key+".csv") as f:
        yield from csv.DictReader(f)


def repeat():
    for line in Path("repeat.jobs").read_text().splitlines():
        name,mode = line.split()[:2]
        path = data/name
        paths = list(path.glob(f"D.{mode}.normal.*"))
        require(len(paths)==18, (name,len(paths)))
        for file in paths:
            ref = path/("baseline."+file.name)
            if sys.argv[1]=="before":
                if not ref.exists():
                    shutil.copyfile(file,ref)
            else:
                require(filecmp.cmp(file,ref,shallow=False),file.name)
        print(name,len(paths))


def check():
    with open("regression.csv","w",newline="") as f:
        write = csv.writer(f,lineterminator="\n").writerow
        write(["case","mode","rows","bit_exact"])
        for r in rows("legacy"):
            name,m = r["case"],r["mode"]
            root = data/name
            n,h,_ = map(int,(root/"description").read_text().split())
            for ext in ("out","lse"):
                require(filecmp.cmp(root/f"A.{m}.normal.{ext}",C/root/f"{m}.normal.{ext}",shallow=False),
                        f"{name} {m} {ext}")
            write([name,m,n*h,n*h])

    checks = 0
    for r in [*rows("invalid"),*rows("real")]:
        name,m,policy,path = [r[key] for key in ("case","mode","policy","path")]
        if m in ("p10","p50"):
            continue
        root = data/name
        n,h,_ = map(int,(root/"description").read_text().split())
        tag = path+"."+m
        output = read_gpu(root,tag,n,h,(n+63)//64,policy)
        for y in output:
            require((np.isnan(y) if int(r["admission"]) else np.isfinite(y)).all(),"invalid output")
        if "-" in name:
            if policy == "diagnostic":
                for x,y in zip(output,read_gpu(root,tag,n,h,(n+63)//64)):
                    bits(x,y)
            if path=="A":
                for x,y in zip(output,read_gpu(C/root,m,n,h,(n+63)//64,policy)):
                    bits(x,y)
        checks += 1
    print("output checks",checks)
    for r in rows("old/faults"):
        require(int(r["merge_status"]) == (32 if r["fault"]=="denominator" else 0) and
                int(r["final_status"]) == (0 if r["fault"]=="retry" else 32) and not int(r["warnings"]),r)
    print("legacy controls checked")


if __name__ == "__main__":
    repeat() if sys.argv[1] in ("before","after") else check()
