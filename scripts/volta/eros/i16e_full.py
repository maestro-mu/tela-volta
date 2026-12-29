"""Run one full-length case under locked.py. Inspect completed artifacts without rendering."""
from datetime import datetime
import hashlib
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys

from i16e_full_inputs import (OUT, LAB, REVIEW, DATA, CASES, WEIGHTS, arguments, sanitized,
                              check_run, read, save, sha)
from media import inspect
from run import monitor

PLAN = [(c, "I16E", "observed") for c in CASES]+[(CASES[1], m, "normal") for m in ("W8","I16E")]


def tag(item):
    return "_".join(item)


def now():
    return datetime.now().astimezone().isoformat()


def validate(index):
    item = PLAN[index]
    case, method, mode = item
    name = tag(item)
    d = DATA/name
    started = read(d/"started.json")
    wall = read(d/"wall.json")
    assert wall["exit"] == wall["swap_kib"] == wall["leak_mib"] == 0
    movie = REVIEW/(name+".mp4")
    cli = (d/"cli.log").read_text()
    assert "steps=8 shift=12/3" in cli and f"dit=W{8 if method=='W8' else 4}A16" in cli
    assert "text=W8A16 state=fp32 video_vae=fp16 audio_vae=fp32" in cli
    assert "hit=0 encode_ms=" in cli and str(movie) in cli and "fallback" not in cli.lower()
    if case == CASES[1]:
        assert "spark=eager reason=active rows=30950" in cli and "warmup=2 topk=0.2 reblock_reuse=true" in cli
        assert "spark_misses=150 spark_hits=150" in cli and "ring=0" in cli and "completed_steps=8" in cli
        assert "weights="+str(20208156672 if method=="W8" else 12067012608) in cli
    else:
        assert "spark=eager" not in cli and "spark_misses=" not in cli
    meta = dict(started=started, wall=wall, checked=now(), path=str(movie), sha256=sha(movie))
    if mode == "observed":
        assert not any((d/k).exists() for k in ("hidden.f32","samples.f32","sums.f64"))
        st, _, _ = check_run(d,case)
        assert st["metrics"]["weight_bytes"] == 12067012608
        meta.update(stats=st)
    meta["files"] = {f.name:sha(f) for f in sorted(d.iterdir()) if f.is_file() and f.name != "confirmed.json"}
    meta["cli"] = [l for l in cli.splitlines() if l.startswith(("[tela:", "cache ", "schedule ", "clip "))]
    meta["media"] = inspect(movie)
    save(d/"confirmed.json", meta)
    save(OUT/(name+".json"), meta)
    print(now(), "confirmed", name, meta["sha256"], wall, flush=True)


def launch(index):
    item = PLAN[index]
    case, method, mode = item
    name = tag(item)
    movie = REVIEW/(name+".mp4")
    d = DATA/name
    assert not d.exists() and not movie.exists()
    assert all((DATA/tag(p)/"confirmed.json").exists() for p in PLAN[:index])
    assert not any(k in os.environ for k in ("CAPTURE","DETAIL","CALIBRATION"))
    doc = read(OUT/"inputs.json")
    assert len(read(OUT/"old_decode.json"))==3
    assert read(OUT/"detector.json")["detector_sha256"] == sha(LAB/"i16e_stripes.py")
    p = WEIGHTS[method]
    assert (p.stat().st_size,p.stat().st_mtime_ns) == tuple(doc["models"][method][k] for k in ("size","mtime_ns"))
    args = arguments(case, method)
    assert sanitized(args) == doc["commands"][case][method]
    binary = "observed/tela" if mode == "observed" else "build/tela"
    build = read(OUT/"build.json")
    assert sha(Path(binary)) == build["hashes"][binary] and build["smoke"]["exit"] == 0
    # Each unfinished observed run needs 93,378,560 B plus logs and an MP4.
    free = shutil.disk_usage(DATA).free
    required = max(0,3-index)*93378560+(5-index)*32000000+700000000+536870912
    if free < required:
        raise OSError(f"need {required} B, short {required-free} B")
    d.mkdir(mode=0o700)
    if mode == "observed":
        os.environ["CAPTURE"] = str(d)
    cmd = [binary,*args,str(movie)]
    gpu = sp.check_output(["nvidia-smi","--query-gpu=memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True)
    save(d/"started.json",dict(start=now(),tag=name,free=free,required=required, idle=gpu.strip(),
        binary=build["hashes"][binary], command=sanitized(cmd), argv_sha=hashlib.sha256("\0".join(cmd).encode()).hexdigest(),
        capture=os.getenv("CAPTURE"), driver_sha=sha(Path(__file__))))
    print(now(), "start", name, free, flush=True)
    try:
        monitor(cmd,d)
    finally:
        if (d/"wall.json").exists():
            save(d/"ended.json",dict(end=now(),exit=read(d/"wall.json")["exit"],bytes=movie.stat().st_size if movie.exists() else 0))
    validate(index)


if __name__ == "__main__":
    assert __debug__ and len(sys.argv)==3
    {"launch":launch, "validate":validate}[sys.argv[1]](int(sys.argv[2]))
