"""Two cold/warm process runs per layout, separate from the timing rotation."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

data = (Path(os.environ["SRC"]) / "scripts/profile_mem.py").read_text().encode()
if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != "a20e0c076ddd57bd02b5aa82705f8ca9faa0d8ba":
    raise ValueError("unexpected profile_mem.py")

job = """
  residency)
    for variant in "${variants[@]}"; do
      python3 -B "$SRC/scripts/profile_mem.py" --repeat 2 --poll-ms 20 --quiet-cmd --keep-orphans \
        --forbid-nonzero --forbid-orphans --forbid-oom --json "tmp/mem-$variant.json" \
        -- ./l0 profile 30950 ordinary "$variant"
    done ;;
"""
guard = Path("gpu.sh").read_text()
marker = '  profile) bash profile.sh ;;'
if guard.count(marker) != 1:
    raise ValueError("unexpected gpu.sh")
with Path("residency.log").open("w") as log:
    subprocess.run(["bash", "-s", "--", "residency"], input=guard.replace(marker, job),
                   text=True, stdout=log, stderr=subprocess.STDOUT, check=True)
fields = ("label wall_s peak_rss_mb peak_swap_mb write_mb baseline_vram_mb peak_vram_mb "
          "peak_gpu_delta_mb peak_gpu_total_mb vram_leak_mb orphan_count exit_code").split()
with Path("public/residency.csv").open("x", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["variant", *fields])
    for v in Path("variants").read_text().split():
        result = json.loads(Path(f"tmp/mem-{v}.json").read_text())
        if not result["passed"] or not result["gpu_available"]:
            raise ValueError(v)
        for r in result["runs"]:
            w.writerow([v, *(r[k] for k in fields)])
with Path("public/residency.log").open("x") as f:
    for line in Path("residency.log").read_text().splitlines():
        if line.startswith(("before ", "after ", "2026/", "SwapFree:")):
            print(line, file=f)
