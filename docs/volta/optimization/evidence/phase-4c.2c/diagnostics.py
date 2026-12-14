"""Independent conversion checks in original units. Export only counts and maxima."""
import csv
import json
import numpy as np
import oracle as o
from fixtures_scaled import DATA, D, TARGETS, open_array


def errors(x, y):
    delta = abs(x-y)
    loss = (x != 0) & (delta > abs(x)*2**-10)
    return [loss.sum(), ((x != 0) & (y == 0)).sum(), delta.max()]


def inspect(c):
    n,h = c["rows"],c["heads"]
    name = c["name"]
    root = DATA/name
    tiles = (n+63)//64
    w = (tiles+15)//16*16
    fp = open_array(root/"fp", "f4", (3,n,h,D))
    half = open_array(root/"actual","f2",(3,tiles*64,h,D))
    shifts = np.fromfile(root/"shifts", "<i4")
    skv = open_array(root/"kv64","f8",(2,h,w,D))
    kv = open_array(root/"kv","f2",(2,h,w,D))
    ks = np.fromfile(root/"ks","i4").reshape(h,w)
    owners = np.fromfile(root/"owners","u4").reshape(2,h)
    for j in range(h):
        # These are sufficient causes, not a reconstruction of all GPU OR contributors.
        v = fp[2,:,j].astype(float)
        ev = shifts[2*n*h+j]
        dv = errors(v,np.ldexp(half[2,:n,j].astype(float),ev))
        ds = errors(skv[1,j,:tiles],np.ldexp(kv[1,j,:tiles].astype(float),ev))
        q, k = [shifts[i*n*h+j:(i+1)*n*h:h] for i in range(2)]
        for x,key in zip((q,k,ks[j]),("q","k","ks")):
            o.require(np.count_nonzero(x) == c["kinds"][j][key],"scale count")
        o.require(ev == c["kinds"][j]["v"], "V scale")
        o.require(owners[int(q.any() or k.any()),j] == tiles and owners[:,j].sum() == tiles, "owner")
        yield [name,j,np.count_nonzero(q),np.count_nonzero(k),ev,np.count_nonzero(ks[j]),
               *owners[:,j],*dv,*ds]


if __name__ == "__main__":
    from pathlib import Path
    with open("diagnostics.csv","w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow("case head q_rows k_rows ve ks_rows fast_ctas semantic_ctas v_loss v_zero v_max "
                   "sv_loss sv_zero sv_max".split())
        for group in ["cases","controls"]:
            for c in json.loads(Path(group+".json").read_text()):
                if "-" in c["name"] or c["name"] in ("clean","positive","boundary","ks_only","dominance"):
                    w.writerows(inspect(c))
