"""Small constant-Q, single-channel fixtures. No NumPy matrix products in Decimal oracle."""
import csv
from collections import Counter
from decimal import Decimal as D, localcontext
from functools import lru_cache
import itertools
import math
import os
from pathlib import Path

import numpy as np
import sweep
from tests import DATA, OUT, evaluate, grouped, o, operands, read_gpu, write

PRIOR = Path(os.environ["B"])


def rn32(x):
    # Round the rational value of a Decimal directly, including subnormal ties.
    a, b = abs(x).as_integer_ratio()
    if not a:
        return 0.
    k = a.bit_length() - b.bit_length()
    k -= (a << max(0, -k)) < (b << max(0, k))
    scale = max(k-23, -149)
    b <<= max(0, scale)
    n, r = divmod(a << max(0, -scale), b)
    n += 2*r > b or (2*r == b and n % 2)
    return math.copysign(math.ldexp(n, scale), -1 if x < 0 else 1)


@lru_cache(None)
def exact_dot(a, b):
    return sum((D(x)*D(y) for x, y in zip(a, b) if x and y), D(0))


def oracle(rows, precision):
    with localcontext() as ctx:
        ctx.prec = precision
        unit, ln2 = D(128).sqrt(), D(2).ln()
        full, fixed, values = [], [], []
        for (q, k, bias, v, observed, base2), count in rows.items():
            full.append(exact_dot(q, k)/unit+D(bias))
            fixed.append(D(observed)*ln2 if base2 else D(observed))
            values.append((D(v), count))

        def solve(z):
            top = max(z)
            w = [(x-top).exp()*n for x, (_, n) in zip(z, values)]
            den = sum(w)
            terms = [p*v for p, (v, _) in zip(w, values)]
            return sum(terms)/den, top+den.ln(), sum(map(abs, terms))/den

        return *solve(full), *solve(fixed), max(abs(a-b) for a, b in zip(full, fixed))


def row_set(data, mask, reps, r, trace, fast):
    q, k, v = data
    sk, sv, bias, _ = reps
    q0 = tuple(q[0].tolist())
    result = Counter()
    for t in range(3):
        if mask[r, t]:
            for j in range(64*t, min(64*t+64, 129)):
                result[q0, tuple(k[j].tolist()), 0., float(v[j, 0]), float(trace[j]), fast] += 1
        else:
            result[q0, tuple(sk[t].tolist()), float(bias[t]), float(sv[t, 0]), float(trace[129+t]), False] += 1
    return result


def ratio(a, b):
    return abs(a/b) if b else ("inf" if a else 0.)


def simulate(items, k):
    # Use the actual online alpha, final denominator and merge weights from 0B.
    # Local replacement changes a tile numerator, never the common denominator.
    low = drop = under = hits = 0
    terms, unc, local, residual = [], [], [], []
    for p, v, a, _ in items:
        h = sweep.rounded(p, k)
        low += int(np.count_nonzero((h > 0) & (h < 2.**(-14-k)) & (h != p) & (v != 0))) if k is not None else 0
        drop += int(np.count_nonzero((h == 0) & (p > 0) & (v != 0)))
        under += int(np.count_nonzero((p == 0) & (v != 0)))
        terms.extend((h*v*a).tolist())
        unc.extend((p*v*a).tolist())
        residual.extend(((p-h)*v*a).tolist())
        tile = np.sum((h*v).astype('f4'), dtype='f4')
        hit = abs(p-h) @ abs(v) > .001*abs(float(tile))
        hits += int(hit)
        if hit:
            tile = np.sum((p*v).astype('f4'), dtype='f4')
        local.append(float(tile)*a)
    return dict(cast_drop=drop, half_sub=low, exp_zero=under, cast=math.fsum(terms),
                uncast=math.fsum(unc), local=math.fsum(local), tiles=hits, residual=math.fsum(residual))


def classify(kind, method, outcome, matrix, floor, rows):
    labels = set()
    if outcome == 'fail':
        if matrix == "pass" and kind == "cancel_order":
            labels.add("O1")
        if floor:
            labels.add("R1")
        if kind in ("near_cancel", "cancel_order"):
            labels.add("A3")
        if kind == "summary":
            labels.add("S1")
        if method in ("k0", "k15"):
            if any(t["cast_drop"] for t in rows):
                labels.add("P1")
            if any(t["half_sub"] for t in rows):
                labels.add("P2")
            if kind == "near_cancel":
                labels.add("P-normal")
            if kind == "cancel_order" and any(t["cast"] and not t["out"] for t in rows):
                labels.add("A1")
        if method in ("fp32", "retry32") and kind == "cancel_order":
            labels.add("A2")
        if method != "repair" and any(t["exp_zero"] for t in rows):
            labels.add("E1")
            if kind == "range":
                labels.add("E2")
        if not labels or kind == "same" and method in ("fp32", "retry32"):
            labels.add("QK-exp")
    return "|".join(sorted(labels))


def fill(a, dtype=float):
    y = np.zeros((129, 128), dtype)
    y[:, 0] = np.repeat(a, [64, 64, 1])
    return y


def run():
    table, results, controls = [], [], []
    for i, (kind, target, v, mode) in enumerate(sweep.cases()):
        name = "sweep_"+str(i)
        root = DATA/name
        key = f"D.{mode}.normal."
        data, mask, reps = operands(root, mode, 129, 1, 0, 1 if mode == "p20" else 2, 129)
        q, k, value = data
        assert (q == q[0]).all() and not value[:, 1:].any() and not reps[1][:, 1:].any()
        fast = np.fromfile(root/(key+"owners"), 'u4')[0] == 3
        trace = np.fromfile(root/(key+"logits"), 'f4').reshape(3, 132)
        weights = np.fromfile(PRIOR/root/(key+"trace"), 'f4').reshape(3, 138).astype(float)
        legacy = grouped(*data, np.arange(129), mask, o.spark, o.complement(mask), reps)
        ls = read_gpu(root, "D."+mode, 129, 1, 3)[1][0]
        values, denom, fixed, ln, cases, rounded = [], [], [], [], [], []
        for r in range(3):
            rows = row_set(data, mask, reps, r, trace[r], fast)
            y, lse, mag, frozen, lf, _, dz = oracle(rows, 150)
            check = oracle(rows, 100)
            assert (rn32(y), rn32(frozen)) == (rn32(check[0]), rn32(check[3]))
            assert float(y) == float(check[0]) and float(frozen) == float(check[3])
            values.append(float(y))
            rounded.append(rn32(y))
            denom.append(float(lse))
            fixed.append(float(frozen))
            ln.append(float(lf))
            items = sweep.row_data(weights, data, mask, reps, r)
            cases.append(items)
            if kind == "cancel_order":
                assert np.array_equal(k[0], k[2])
                gap = exact_dot(tuple(q[0].tolist()), tuple(k[0].tolist())) / D(128).sqrt()
                w = float((-gap).exp())
                assert math.isclose(float(y), w/(2+127*w), rel_tol=3e-15)
            table.append(dict(name=name, kind=kind, mode=mode, target=target, row=r*64,
                              reference=str(y), rn32=rn32(y), lse=str(lse), fixed=str(frozen),
                              fixed_rn=rn32(frozen), fixed_lse=str(lf), max_dz=float(dz),
                              matrix=legacy[0][r*64, 0], indicator=ratio(float(mag), float(y))))
        ref, expect = fill(values), np.repeat(denom, [64, 64, 1])
        fixed_ref = (fill(fixed), np.repeat(ln, [64, 64, 1]))
        rn = fill(rounded, 'f4')
        assert np.array_equal(ref.astype('f4'), rn)
        floor = evaluate(rn, expect.astype("f4"), (ref, expect))
        fixed_rn = fill([row["fixed_rn"] for row in table[-3:]], 'f4')
        assert np.array_equal(fixed_ref[0].astype('f4'), fixed_rn)
        fixed_floor = evaluate(fixed_rn, fixed_ref[1].astype('f4'), fixed_ref)
        mark = np.fromfile(root/"repair.mark", 'u1')
        assert np.array_equal(mark, np.fromfile(root/"retry32.mark", 'u1'))
        for variant in ("k0", "k15", "fp32", "retry32", "repair"):
            out = np.fromfile(root/(variant+".out"), 'f4').reshape(-1, 128)[:129]
            d = evaluate(out, ls, (ref, expect))
            frozen = evaluate(out, ls, fixed_ref)
            matrix = evaluate(out, ls, legacy)
            k = dict(k0=0, k15=15).get(variant)
            rows = [dict(**simulate(items, k), out=float(out[r*64, 0])) for r, items in enumerate(cases)]
            if variant == 'k15':
                for suffix, samples in (("local", [a['local'] for a in rows]),
                                        ("residual", [a['out']+a['residual'] for a in rows])):
                    controls.append(dict(name=name, method=suffix, tiles=sum(a["tiles"] for a in rows),
                                         **evaluate(fill(samples, "f4"), ls, (ref, expect))))
            labels = classify(kind, variant, d['new'], matrix['new'], floor['new'] == 'fail', rows)
            rel = np.linalg.norm(ref)
            results.append(dict(name=name, kind=kind, variant=variant, mode=mode, marked=int(mark.sum()),
                                y0=rows[0]["out"], y64=rows[1]["out"], y128=rows[2]["out"],
                                l0=float(ls[0]), l64=float(ls[64]), l128=float(ls[128]),
                                matrix=matrix["new"], fixed=frozen["new"], fixed_rel=frozen["rel"],
                                fixed_abs=frozen["absolute"], fixed_cos=frozen["cos"], fixed_lse=frozen["lse"],
                                fixed_floor=fixed_floor["new"], fixed_error=fixed_floor["rel"],
                                fixed_exact=int(np.array_equal(out, fixed_rn)),
                                reference_error=floor["rel"], floor=floor["new"], exact=int(np.array_equal(out,rn)),
                                additional=ratio(np.linalg.norm(out.astype(float)-rn), rel),
                                exp_rel=ratio(np.linalg.norm(fill([x["uncast"] for x in rows])-fixed_ref[0]), rel),
                                cast_rel=ratio(np.linalg.norm(fill([x["cast"]-x["uncast"] for x in rows])), rel),
                                codes=labels, category=d.pop("kind"), **d))
    write(OUT/"oracle.csv", table)
    write(OUT/"wide.csv", results)
    write(OUT/"ablation.csv", controls)
    for method in ("k0", "k15", "fp32", "retry32", "repair"):
        part = [x for x in results[:334*5] if x['variant'] == method]
        print(method, Counter(x['codes'] for x in part if x['new'] == "fail"),
              sum(x["floor"] == "fail" for x in part), sum(x["exact"] for x in part))


if __name__ == "__main__":
    with localcontext() as context:
        context.prec = 200
        u = D(2)**-150
        assert rn32(u) == 0 and rn32(3*u) == rn32(5*u) == 2.**-148
        assert rn32(1+D(2)**-24) == 1
        for e in (-126, -50, 0, 24, 64, 126):
            assert rn32((1+D(2)**-24)*D(2)**e) == 2.**e
            assert rn32((1+3*D(2)**-24)*D(2)**e) == (1+2.**-22)*2.**e
        run()
