"""Read-only cross-check of captures on sweet. Never call the renderer or replace a confirmation."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess as sp
import sys

import numpy
import PIL
import scipy

from i16e_full import PLAN, tag
from i16e_full_inputs import (CASES, OUT, LAB, REVIEW, DATA, RED, arguments, sanitized,
                              check_run, old_paths, read, save, sha)
from i16e_full_tables import resources
from i16e_full_regions import window_stats


def locked(name):
    log = Path("log")/name
    lines = log.read_text().splitlines()
    assert lines[0].startswith("idle ") and lines[-1].startswith("idle ")
    assert lines[1].startswith("locked /tmp/tela-volta-phase2a.lock ")
    assert lines[-2] == "exit 0"
    return dict(before=lines[0], after=lines[-1], command=lines[1], sha256=sha(log))


def check_capture(index):
    item = PLAN[index]
    case, method, mode = item
    name = tag(item)
    d = DATA/name
    movie = REVIEW/(name+".mp4")
    record = read(d/"confirmed.json")
    assert record == read(OUT/(name+".json"))
    assert record["path"]==str(movie) and record["sha256"]==record["media"]["sha256"]==sha(movie)
    assert record["files"] == {p.name:sha(p) for p in d.iterdir() if p.name!="confirmed.json"}
    start = record["started"]
    assert start==read(d/"started.json") and start["tag"]==name
    assert start["driver_sha"]==sha(LAB/"i16e_full.py")
    binary = "observed/tela" if mode=="observed" else "build/tela"
    cmd = [binary, *arguments(case,method), str(movie)]
    assert start["command"]==sanitized(cmd) and start["binary"]==sha(Path(binary))
    assert start["argv_sha"]==hashlib.sha256("\0".join(cmd).encode()).hexdigest()
    assert start["capture"]==(str(d) if mode=="observed" else None)
    if mode=="observed":
        assert check_run(d,case)[0]==record["stats"]
    else:
        assert not any((d/k).exists() for k in ("post.f32","stats.txt","ops.csv","stages.csv"))
    ended = read(d/"ended.json")
    assert ended["exit"]==0 and ended["bytes"]==movie.stat().st_size
    assert record["wall"]==read(d/"wall.json")
    lock = locked("run"+str(index))
    assert lock["command"].endswith(f"/i16e_full.py launch {index}")
    return dict(tag=name, ended=ended, lock=lock, confirmed_sha=sha(d/"confirmed.json"))


def check_review(case, controls):
    path = REVIEW/case
    doc = read(OUT/case/"review.json")
    assert doc["files"]=={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in path.iterdir()}
    direct = read(path/"compare_silent.json")
    assert direct["sha256"]==sha(path/"compare_silent.mp4")
    profiles = {}
    for m, movie in doc["inputs"].items():
        assert direct["inputs"][m]==dict(path=movie,sha256=sha(Path(movie)))
        # Profile the strongest full-frame candidate by height, also outside the preset windows.
        grid = numpy.load(DATA/(case+"_"+m)/"frame.npy")
        profiles[m] = window_stats(grid,movie,0,640)
    for m, info in controls.items():
        movie, folder = old_paths(case,m)
        assert info["movie"]==str(movie) and info["sha256"]==sha(movie)
        if m=="B":
            assert info["command_sha"]==sha(RED/"command.json")
            assert info["summary_sha"]==sha(RED/"run-summary.json")
        else:
            assert info["ops"]==sha(folder/"ops.csv") and info["post"]==sha(folder/"post.f32")
    return profiles


def main():
    doc = read(OUT/"inputs.json")
    for group in ("models","inputs"):
        for line in Path("log",group+".sha256").read_text().splitlines():
            digest,p = line.split("  ",1)
            assert digest==doc["assets"][Path(p).name]==sha(Path(p))
    for p,digest in read(OUT/"build.json")["hashes"].items():
        assert sha(Path(p))==digest
    checks = [check_capture(i) for i in range(len(PLAN))]
    assert read(OUT/"resources.json")["runs"]==[resources(item) for item in PLAN]
    profiles = {case:check_review(case,doc["controls"][case]) for case in CASES}
    scripts = [*LAB.glob("i16e_full*.py"), LAB/"i16e_stripes.py"]
    versions = dict(python=sys.version, numpy=numpy.__version__, scipy=scipy.__version__, pillow=PIL.__version__)
    for cmd in ("ffmpeg -version", "ffprobe -version", "g++-14 --version", "nvcc --version", "cmake --version"):
        result = sp.check_output(cmd.split(),text=True).splitlines()
        versions[cmd.split()[0]] = result[-2] if cmd.startswith("nvcc") else result[0]
    audit = dict(job=str(Path.cwd()), runs=checks, smoke=locked("smoke"), versions=versions, profiles=profiles,
                 scripts={p.name:sha(p) for p in sorted(scripts)},
                 evidence={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob("*"))
                           if p.is_file() and p.name!="verification.json"})
    out = OUT/"verification.json"
    if out.exists():
        assert read(out)==json.loads(json.dumps(audit,allow_nan=False))
    else:
        save(out,audit)
    print("Verified inputs, captures, stages, originals and review files. Free bytes:", shutil.disk_usage(".").free)


if __name__=="__main__":
    assert __debug__
    main()
