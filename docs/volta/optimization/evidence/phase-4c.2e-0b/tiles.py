"""Prepare the 16x16 isolated control and score it on the same synthetic groups."""
import csv
import math
import sys

import numpy as np
from sweep import cases
from tests import DATA, OUT, evaluate, grouped, o, operands, write


def examples():
    for i, (kind, _, _, mode) in enumerate(cases()):
        name = "sweep_"+str(i)
        data, mask, reps = operands(DATA/name, mode, 129, 1, 0, 1 if mode == "p20" else 2, 129)
        q, k, v = data
        assert np.array_equal(q, np.broadcast_to(q[0], q.shape))
        sk, sv, bias, _ = reps
        z = k @ q[0]/math.sqrt(128)
        shift = int(o.operand(v, False)[1].item())
        ref = grouped(*data, np.arange(129), mask, o.spark, o.complement(mask), reps)
        batch = []
        for r in range(3):
            a = np.full((3, 64), -np.inf, "<f4")
            b = np.zeros((3, 64), "<f4")
            for t in range(3):
                if mask[r, t]:
                    sl = slice(64*t, min(64*t+64, 129))
                    a[t, :len(z[sl])] = z[sl]
                    b[t, :len(z[sl])] = v[sl, 0]
                else:
                    a[t, 0] = sk[t] @ q[0]/math.sqrt(128)+bias[t]
                    b[t, 0] = sv[t, 0]
            b = np.ldexp(b, -shift)
            assert np.array_equal(b, b.astype("f2").astype("f4"))
            batch.append(np.r_[a.ravel(), b.ravel(), shift].astype("<f4"))
        yield name, kind, ref, batch


if sys.argv[1] == "generate":
    with open("examples.bin", "wb") as f:
        for _, _, _, batch in examples():
            np.array(batch).tofile(f)
elif sys.argv[1] == "check":
    with open("tmp/tile.csv") as f:
        rows = list(csv.DictReader(f))
    meta = list(examples())
    out = []
    for method in sorted({x["method"] for x in rows}):
        results = [x for x in rows if x["method"] == method]
        assert [int(x["id"]) for x in results] == list(range(len(meta)*3))
        for i, (name, kind, ref, _) in enumerate(meta):
            got = results[3*i:3*i+3]
            y = np.zeros((129,128), "f4")
            y[:, 0] = np.repeat([float(x["y"]) for x in got], [64,64,1])
            ls = np.repeat(np.array([x["ln"] for x in got], "f4"), [64,64,1])
            out.append(dict(method=method, name=name, fixture=kind,
                            extra=sum(int(x["extra"]) for x in got), y0=y[0, 0], y128=y[-1, 0],
                            **evaluate(y, ls, ref)))
    write(OUT/"tiles.csv", out)
else:
    raise ValueError(sys.argv)
