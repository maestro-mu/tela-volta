"""Replay a newly acquired synthetic step with the previous step's GPU permutation."""
import csv
import os
import subprocess
from pathlib import Path
import numpy as np
from inputs_rb import save
from tests import write

rng = np.random.default_rng(4102)
shape = (3, 1140, 3, 128)
first = rng.standard_normal(shape, dtype="f")
second = rng.standard_normal(shape, dtype="f")
second[0, :, 1] *= 32
second[1, :, 1] /= 32
second[2, :, 2] *= 512
order = rng.permutation(shape[1])
a = save("sequence", first, 1121, order)
second.tofile(a/"next")
b = save("control_rb", second, 1121, order)


def run(root, mode, count):
    result = subprocess.run(["./rb"], input=f"{root.name} p20 normal dump D {count}\n",
                            text=True, capture_output=True, env=dict(os.environ, CACHE=mode), check=True)
    rows = list(csv.DictReader(result.stdout.splitlines()))
    assert len(rows) == count and all(r["admission"] == "0" for r in rows)
    timeline = [r.split(",") for r in result.stderr.splitlines() if r.startswith("timing,")]
    assert [int(r[5]) for r in timeline] == [0,0,1,1][:count]
    prefix = "D.p20.normal."
    fields = "actual shifts owners kv ks bias scores count ids bits out lse".split()
    keys = ["map","inverse","perm","engine_y","engine_lse","gathered"] + [prefix+x for x in fields]
    return {key:(root/key).read_bytes() for key in keys}


prior = run(a,"off",1)
fresh = run(b,"off",1)
assert prior["perm"] != fresh["perm"]
(b/"fixed").write_bytes(prior["perm"])
expected = run(b,"fixed",1)
results = []
for mode in ("direct","stage"):
    for count in (3,4):
        hit = run(a,mode,count)
        assert expected == hit and hit["gathered"] != prior["gathered"]
    results.append(dict(mode=mode, hits=2, fields=len(expected), mismatches=0,
                        output_changed=int(hit["engine_y"] != fresh["engine_y"])))
write(Path("export/pair.csv"), results)
