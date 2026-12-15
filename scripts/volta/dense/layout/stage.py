"""Materialize the independent L0 without editing the archived 4D.2 harness."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

here = Path(__file__).resolve().parent
dense = here.parent


def read(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def stage(mode, work):
    work.mkdir(mode=0o700)  # Must be fresh, outside a working tree.
    sources = [dense / name for name in ("bench.cpp", "build.sh", "collect.py", "generate.py",
                                         "gpu.sh", "occupancy.h", "profile.sh", "route.cpp")]
    sources.extend(dense.parent / "cta" / name for name in ("l0.cpp", "compare.cu"))
    sources.extend(here / name for name in ("pack.cu", "pack.h", "layout_bench.h", "observer.py", "observer.sh",
                                           "before_restore.py", "before_restore.sh", "transactions.py", "residency.py"))
    if mode == "store":
        sources.append(here / "store_layout.py")
    for src in sources:
        (work / src.name).write_bytes(read(src))
    for patch in (["harness"] if mode == "packed" else ["harness", "store"]):
        subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--no-index", "--whitespace=error"],
                       input=read(here / (patch + ".patch")), cwd=work, check=True)
    for line in read(here / (mode + ".sha256")).decode().splitlines():
        expected, name = line.split()
        if hashlib.sha256((work / name).read_bytes()).hexdigest() != expected:
            raise ValueError(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("packed", "store", "check"))
    parser.add_argument("directory", nargs="?", type=Path)
    args = parser.parse_args()
    if args.mode == "check":
        with tempfile.TemporaryDirectory() as temp:
            for series in ("packed", "store"):
                stage(series, Path(temp) / series)
        print("Both L0 source sets match")
    elif args.directory:
        stage(args.mode, args.directory)
    else:
        parser.error("specify a new directory")
