"""Supplement (never overwrite) the unchanged FP64 matrix-product oracle."""
import csv
import math

import numpy as np

from tests import DATA, OUT, evaluate, operands, write


def load(name):
    with open(OUT/name) as stream:
        return list(csv.DictReader(stream))


rows = [x for x in load("sweep.csv") if x["kind"] == "cancel_order" and x["row"] == "0"]
templates = {x["name"]: x for x in rows}
with open("tmp/tile.csv") as f:
    for x in csv.DictReader(f):
        i, r = divmod(int(x["id"]), 3)
        name = f"sweep_{i}"
        if name in templates and not r:
            rows.append(dict(templates[name], variant=x["method"], y=x["y"], ln=x["ln"]))
by_method = {(x["method"], x["name"]): x["new"] for x in load("tiles.csv")}
result = []
for x in rows:
    data, mask, reps = operands(DATA/x["name"], "all", 129, 1, 0, 2, 129)
    q, k, v = data
    assert mask.all() and np.all(q == q[0]) and np.array_equal(k[0], k[2])
    assert v[0, 0] == v[1, 0] == 1 and v[2, 0] == -1 and np.count_nonzero(v) == 3
    z = k @ q[0]/math.sqrt(128)
    top = max(z)
    p = [math.exp(a-top) for a in z]
    den = math.fsum(p)
    y = math.fsum(a*b for a, b in zip(p, v[:, 0]))/den
    assert y == p[1]/den
    ref = np.zeros((129,128))
    ref[:, 0] = y
    actual = np.zeros_like(ref, dtype="f4")
    actual[:, 0] = float(x["y"])
    ln = np.full(129, float(x["ln"]), "f4")
    metrics = evaluate(actual, ln, (ref, np.full(129, top+math.log(den))))
    result.append(dict(variant=x["variant"], name=x["name"], target=x["target"], y=x["y"],
                       matrix_ref=x["ref"], matrix_result=by_method.get((x["variant"], x["name"]), x["new"]), fsum_ref=y, **metrics))
write(OUT/"cancellation.csv", result)
