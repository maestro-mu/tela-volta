"""Additional sensitivity and strict-admission controls. Preserve the first runs."""
import json
from pathlib import Path

import numpy as np
from fixtures_scaled import PREV, D, generate, open_array, shape

raw = np.zeros((1,3,129,D), "<f4")
q,k,v = raw[0]
q[:64,0], q[64:128,0] = 32, -32  # zero anchor, nonzero dot for each full tile
k[:,0], k[1::2,0] = 1, -1+2**-10
v[:,0], v[64:128,0] = 1, -2
logical = np.arange(129)[None]
records = [generate("ks_only",raw,logical,"129",["single","all"])]
q[:,0], k[:,0], k[64:128,0] = 64, -64, 64
v *= 128
records.append(generate("dominance",raw,logical,"129",["single","all"]))
n,h,t = shape("full")
base = PREV/"data/full"
records.append(generate("positive",open_array(base/"raw","<f4",(h,3,n,D)),
                        np.load(base/"logical.npy"),"full",["p20"]))
Path("controls.json").write_text(json.dumps(records,indent=2)+"\n")
with open("controls.jobs","w") as f:
    for r in records:
        for mode in r["modes"]:
            for p in ("normal","diagnostic","strict"):
                print(r["name"], mode, p, "dump" if p == "normal" and mode != "all" else "check", 1, file=f)
with open("accepted.jobs","w") as f:
    for p in ("normal","diagnostic","strict"):
        print("positive p20",p,"time 11",file=f)
