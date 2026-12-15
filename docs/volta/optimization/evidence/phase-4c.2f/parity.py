"""Bit comparison of full-shape dumps on sweet. Only filenames and counts are exported."""
import filecmp
from pathlib import Path
import os
import json

root = Path("data/bench")
prior = Path(os.environ["R"])/root
fields = "perm sample map inverse gram ridge factor projected norm score gathered engine_y engine_lse".split()
fields += ["D.p20.normal."+f for f in (
    "actual shifts owners kv ks bias scores count ids bits raw offset out lse").split()]
results = {}
for f in fields:
    assert filecmp.cmp(root/f,prior/f,shallow=False), f
    results[f] = (root/f).stat().st_size
Path("public/full-parity.json").write_text(json.dumps(results,indent=2)+"\n")
