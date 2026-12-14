"""Supplemental adversarial tests, disjoint from the 334. Never feed raw model data."""
from decimal import Decimal as D, localcontext
import math
import os
import numpy as np

from precision import rn32
from tests import DATA, OUT, evaluate, invoke, read_gpu, write, o


def fixture(kind, exp):
    n = dict(floor=4, hidden=2).get(kind, 257)
    name = f"extra_{kind}_{exp}"
    root = DATA/name
    root.mkdir(exist_ok=True)
    x = np.zeros((3, n, 128), 'f4')
    q, k, v = x
    path, m = 'D', 'all'
    ref = np.zeros((n, 128))
    if kind == "floor":
        v[:3, 0] = 2.**-148
        ref[:, 0] = 3*2.**-150
        lse = math.log(4)
    elif kind == "hidden":
        q[:, 0] = 1
        k[1, 0] = float(np.float16(-.0026))
        v[:, 0] = .25
        v[0, 1:], v[1, 1:] = 1, -1
        w = (D(float(k[1, 0]))/D(128).sqrt()).exp()
        ref[:, 0] = .25
        ref[:, 1:] = float((1-w)/(1+w))
        lse = float((1+w).ln())
    else:
        q[:, :2] = (16., 1.)
        dot = -exp*math.log(2)*math.sqrt(128)
        hi = float(np.float16(dot/16))
        lo = float(np.float16(dot-16*hi))
        w = ((16*D(hi)+D(lo))/D(128).sqrt()).exp()
        den = D(n-1)+w
        if kind in ('exact', 'tiles'):
            small, last = (1, 2) if kind == 'exact' else (64, 128)
            v[0, 0], v[small, 0], v[last, 0] = 1, 1, -1
            k[small, :2] = hi, lo
        else:
            # Path A takes a fixed mask and supplied representatives.
            # First and last tile exact. The other three are single items.
            path, m = 'A', 'p20'
            mask = np.tile([1, 0, 0, 0, 1], (5, 1)).astype(bool)
            mask.tofile(root/m)
            o.complement_words(mask).tofile(root/(m+".bits"))
            kv = np.zeros((2, 16, 128), 'f8')
            if kind == 'summary':
                kv[1, 1:4, 0] = 1, 1, -1
                kv[0, 2, :2] = hi, lo
            else:
                v[:2, 0] = 1
                k[1, :2] = hi, lo
                kv[1, 3, 0] = -1
            kv.tofile(root/"kv64")
            np.zeros(16, 'f8').tofile(root/"bias64")
            den = 67+w
        ref[:, 0] = float(w/den)
        lse = float(den.ln())
    x.tofile(root/"fp")
    (root/"description").write_text(f"{n} 1 {n}\n")
    return root, m, path, ref, np.full(n, lse)


def run():
    records = []
    for kind in ('floor', 'hidden', 'exact', 'tiles', 'summary', 'bridge'):
        for exp in ((0,) if kind in ('floor','hidden') else (24, 60, 126)):
            root, mode, path, ref, ln = fixture(kind, exp)
            jobs = [f"{root.name} {mode} {p} check {path} 1" for p in ("normal", "diagnostic", "strict")]
            ideal = ref.astype('f4')
            assert float(ideal[0, 0]) == rn32(D(float(ref[0, 0])))
            floor = evaluate(ideal, ln.astype('f4'), (ref, ln))
            for method in ('k0','k15','fp32','retry32','repair','forced64'):
                if method == 'forced64':
                    os.environ['PERMILLE'] = '1000'
                if method == 'retry32':
                    os.environ['NARROW'] = '1'
                rows = invoke('repair' if method in ('forced64','retry32') else method, jobs)
                os.environ.pop('NARROW', None)
                os.environ.pop('PERMILLE', None)
                y, l = read_gpu(root, path+"."+mode, len(ref), 1, (len(ref)+63)//64)
                for row in rows[1:]:
                    out, log = read_gpu(root, path+"."+mode, len(ref), 1, (len(ref)+63)//64, row['policy'])
                    if int(row['admission']):
                        assert np.isnan(out).all() and np.isnan(log).all()
                    else:
                        assert np.array_equal(out, y) and np.array_equal(log,l)
                assert rows[0]['admission'] == "0"
                result = evaluate(y[:, 0], l[0], (ref, ln))
                records.append(dict(case=kind, exp=exp, method=method, rows=len(ref), targets=rows[0].get('targets',''),
                                    strict=rows[2]['admission'], warnings=rows[1]['warnings'],
                                    reference=ref[0, 0], reference1=ref[0, 1], rn32=float(ideal[0, 0]),
                                    floor=floor['new'], reference_error=floor['rel'], y=float(y[0,0,0]),
                                    y1=float(y[0,0,1]), exact=int(np.array_equal(ideal,y[:,0])), **result))
    write(OUT/"challenge.csv", records)


if __name__ == "__main__":
    with localcontext() as ctx:
        ctx.prec = 150
        run()
