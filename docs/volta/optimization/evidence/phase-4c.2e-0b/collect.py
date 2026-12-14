"""Private workspace -> allowlisted, path-free text evidence."""
import csv
import hashlib
from pathlib import Path
import re
import subprocess
import tarfile

base = Path("export")
allowed = []


def register(name, content=None):
    path = base/name
    assert not path.is_symlink()
    if content is None:
        content = path.read_text()
    content = "\n".join(s.rstrip() for s in content.splitlines()).strip()+"\n"
    assert "/home/" not in content and "127.0.0.1" not in content
    path.write_text(content)
    allowed.append(name)


for name in ("attention limits policy corpus corpus-policy sweep sweep-policy alternatives "
             "tiles tiles-time micro invalid large cancellation").split():
    register(name+".csv")
for variant in ("k0", "k14", "k15", "fp32"):
    register(variant+".bench.csv")
    register(variant+".memory")
for variant in ("k0", "k8", "k12", "k14", "k15", "fp32", "tiles", "micro"):
    for ext in ("sass.log", "spills.json", "ptxas.log"):
        register(variant+"."+ext)

src = Path("build.raw").read_text().splitlines()
build = [x for x in src if not x.startswith(("\t", " /"))]
# Preserve only basenames for hashes of retained dependencies.
build = [re.sub(r"^([0-9a-f]{64})  .*/", r"\1  ", x) for x in build]
build += Path("inspect.raw").read_text().splitlines()
build += subprocess.check_output(["ncu", "--version"], text=True).splitlines()
register("build.log", "\n".join(build))
register("cpu.log", "\n".join(x for x in Path("cpu.raw").read_text().splitlines() if "/home/" not in x))
gpu, san, checks = [], [], []
for stage in ("bench", "numeric", "corpus", "micro", "regression", "sanitize", "sweep", "counters", "tiles", "tilecheck", "extra"):
    lines = Path(stage+".raw").read_text().splitlines()
    assert "after "+stage in lines and lines.count("no experiment process") == 2
    for x in lines:
        if x.startswith(("2026/", "before ", "after ", "timestamp,", "context ", "no experiment")):
            gpu.append(x)
        if stage in ("sanitize", "tilecheck") and (x.startswith("=========") or
                re.fullmatch(r"(k15|fp32|tiles) (memcheck|initcheck|racecheck|synccheck)", x)):
            san.append(x)
        if stage == "regression" and "/home/" not in x and ("Passed" in x or "tests passed" in x):
            checks.append(x)
        if stage in ("numeric", "corpus", "sweep", "extra") and re.match(r"^(k\d+|fp32|sweep) ", x):
            checks.append(x)
register("gpu.log", "\n".join(gpu))
register("sanitizer.log", "\n".join(san))
register("checks.log", "\n".join(checks))
with open(base/"counters.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow("variant fixture kernel threads grid cc metric unit value".split())
    for v in ("k0", "k15", "fp32"):
        for fixture, kernel in (("full", "fast"), ("full", "merge_scaled"), ("qk", "selected")):
            path = base/f"{v}.{fixture}.full-{kernel}-0.log"
            rows = list(csv.reader(path.read_text().splitlines()))
            assert len(rows) == 4
            for r in rows:
                assert r[4].removeprefix("void ").startswith(kernel) and r[10] == "7.0" and r[-1] != "n/a"
                w.writerow([v, fixture, kernel, r[7], r[8], r[10], r[-3], r[-2], r[-1].replace(",", "")])
register("counters.csv")
with tarfile.open("public.tar.gz", "w:gz") as out:
    for name in sorted(allowed):
        assert Path(name).name == name
        out.add(base/name, arcname=name, recursive=False)
print(len(allowed), "aggregate files", hashlib.sha256(Path("public.tar.gz").read_bytes()).hexdigest())
