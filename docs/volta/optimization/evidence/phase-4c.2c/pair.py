"""All Q and all K rows scaled by opposite powers of two, with the same route and values."""
import json
from pathlib import Path
import numpy as np
import oracle as o
from fixtures_scaled import PREV, DATA, D, generate, shape, open_array

n,h,t = shape("full")
base = PREV/"data/full"
record = generate("pair",open_array(base/"raw","<f4",(h,3,n,D)),
                  np.load(base/"logical.npy"),"full",["p20"])
o.require(all(r["q"] == n and r["k"] == n and r["ks"] == t and r["v"] == 0
              for r in record["kinds"]), "all-row correction")
o.require((DATA/"pair/p20").read_bytes() == (base/"p20").read_bytes(), "mask change")
Path("pair.json").write_text(json.dumps([record],indent=2)+"\n")
Path("pair.jobs").write_text("pair p20 normal dump 1\n")
Path("timed.jobs").write_text("pair p20 normal time 11\n")
