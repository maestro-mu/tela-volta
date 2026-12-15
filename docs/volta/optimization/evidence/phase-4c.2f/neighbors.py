"""Offline description of adjacent CTA requests. Never feeds the timed loop."""
from pathlib import Path
import json
import os
import numpy as np

def measure(root):
    common = root/"data"/"bench"/"D.p20.normal."
    bits = np.fromfile(str(common)+"bits", "u4").reshape(56,484,16)
    mask = np.unpackbits(bits.view("u1"),axis=-1,bitorder="little") == 0
    assert (mask[:,:472,:472].sum(2)==94).all()
    assert mask[:,:,472:].all() and mask[:,472:].all()
    sums = {k:[] for k in ("natural","overlap")}
    for head in mask[:,:472]:
        anchors = head[np.arange(16)*472//16]
        match = np.logical_and(head[:,None],anchors).sum(2).astype(int)
        code = (match.argmax(1)*512+511-match.max(1))*512+np.arange(472)
        for key,index in (("natural",np.arange(472)),("overlap",code.argsort())):
            pick = head[index,:472]
            sums[key].extend((pick[1:] & pick[:-1]).sum(1))
    return {k:dict(pairs=len(v),minimum=int(min(v)),mean=float(np.mean(v)),
                   median=float(np.median(v)),maximum=int(max(v))) for k,v in sums.items()}


if __name__ == "__main__":
    old = measure(Path(os.environ["R"]))
    assert old == measure(Path("."))
    Path("public/neighbors.json").write_text(json.dumps(old,indent=2)+"\n")
