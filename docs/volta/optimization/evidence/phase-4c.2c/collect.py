"""Copy only portable statistics to a fresh directory on sweet. No raw arrays or binaries."""
from pathlib import Path
import re
import shutil

dest = Path("export")
dest.mkdir(mode=0o700, exist_ok=True)
batches = ["real","synth","controls","pair"]
events = ["numeric","policy","bench","controls","accepted","pair","timed","counters","faults"]
logs = events + ["build","faults-build","provenance","cpu","oracle","summary","perf","style","sanitize","focused",
                 "final","sass","policy-check","controls-compare","pair-compare","synth","real"]
files = ["sources.sha256","synthetic.sha256","bench.memory","timed.memory","accepted.memory",
         "diagnostics.csv","performance.csv","real-quality.csv","sanitize.jobs"]
files += [x+".json" for x in ("quality","numeric","cases","controls","pair","spills")]
files += [x+".csv" for x in events]
files += [f"{x}-{y}.csv" for x in batches for y in ("error","coverage","rounding")]
for name in files:
    src = Path(name)
    if src.is_symlink() or not 0 < src.stat().st_size < 2_000_000:
        raise ValueError(name)
    shutil.copyfile(src,dest/name)
for name in logs:
    lines = []
    for line in Path(name+".log").read_text().splitlines():
        if re.match(r"^\d+ \S+ \d+ MiB",line):
            continue
        line = re.sub(r"/home/[^/ ]+/tela-phase4c2[bc]\.[^/ ]+", "<work>",line)
        line = re.sub(r"\(0x[0-9a-f]{10,}\)", "(address)",line)
        lines.append(line.rstrip())
    (dest/(name+".log")).write_text("\n".join(lines).rstrip()+"\n")
print(len(files)+len(logs), "portable files")
