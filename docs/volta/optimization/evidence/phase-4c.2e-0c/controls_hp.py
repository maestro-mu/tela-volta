"""Isolated CPU controls. Terms are already formed. Arithmetic is not a GPU time estimate."""
from collections import defaultdict
from decimal import Decimal
import itertools
import math
import statistics
import timeit

import numpy as np
from precision import rn32
from tests import OUT, DATA, operands, write


def pair(a):
    if len(a) == 1:
        return np.float32(a[0])
    half = len(a)//2
    return pair(a[:half])+pair(a[half:])


def neumaier(a, dtype):
    y = carry = dtype(0)
    for v in a:
        x = dtype(v)
        z = y+x
        carry += (y-z)+x if abs(y) >= abs(x) else (x-z)+y
        y = z
    return y+carry


def binned(a):
    bins = defaultdict(int)
    for x in a:
        n, d = float(x).as_integer_ratio()
        bins[d.bit_length()-1] += n
    scale = max(bins)
    return sum(n << (scale-e) for e, n in bins.items())/(1 << scale)


def seq(a, dtype):
    z = dtype(0)
    for v in a:
        z += dtype(v)
    return z


def cancellation():
    methods = {"sequential32": lambda a: seq(a, np.float32), "pair32": pair,
               "compensated32": lambda a: neumaier(a, np.float32),
               "sequential64": lambda a: seq(a, float),
               "compensated64": lambda a: neumaier(a, float),
               "binned": binned, "fsum": math.fsum}
    rows, bench = [], []
    for method, fun in methods.items():
        example = (1., 2.**-60, -1.)
        for rep, seconds in enumerate(timeit.repeat(lambda: fun(example), number=10000, repeat=11)):
            bench.append(dict(method=method, rep=rep, ns=seconds*1.e5))
        for exponent in (24, 60, 126):
            correct = 2.**-exponent
            for order in itertools.permutations("Psm"):
                a = tuple(dict(P=1., s=correct, m=-1.)[x] for x in order)
                # Unnormalized numerators, unit common scale. Deliberately
                # collapse each partition first to expose lost compensation.
                for where, cut in (("exact", 0), ("summary", 0), ("tiles", 1), ("exact_summary", 2)):
                    y = fun((fun(a[:cut]), fun(a[cut:]))) if cut else fun(a)
                    rows.append(dict(method=method, exponent=exponent, order="".join(order), where=where,
                                     numerator=float(y), correct=correct, ok=int(y == correct),
                                     carry_across_ok=int(fun(a) == correct)))
    write(OUT/"cancellation.csv", rows)
    write(OUT/"sums-time.csv", bench)


def extreme():
    rows = []
    for i in (309, 312, 319):
        mode = "p20" if i == 309 else "all"
        root = DATA/f"sweep_{i}"
        (q, k, v), mask, (sk, sv, bias, _) = operands(root, mode, 129, 1, 0, 1 if mode == "p20" else 2, 129)
        e = int(np.fromfile(root/f"D.{mode}.normal.shifts", "i4")[-1])
        for r in (0, 1, 2):
            live = mask[r]
            keys = np.repeat(live, 64)[:129]
            a = np.r_[k[keys] @ q[0]/math.sqrt(128), sk[~live] @ q[0]/math.sqrt(128)+bias[~live]]
            vh = np.ldexp(np.r_[v[keys, 0], sv[~live, 0]], -e)
            gap = a-max(a)
            prob = np.exp(gap)
            den = math.fsum(prob)
            # Small fixture controls. The shifted exponent is evaluated only
            # here where all arguments fit binary64.
            assert np.max(gap+e*math.log(2)) < 700
            with np.errstate(under="ignore"):
                f = np.exp(gap.astype('f4'))
                scaled = np.float32(f @ vh.astype('f4')/np.float32(den))
                folded = np.exp(gap.astype('f4') + np.float32(e*math.log(2)))
                power = np.floor(gap/math.log(2)).astype(int)
                fraction = np.exp(gap-power*math.log(2))
                split = math.fsum(math.ldexp(x*y, int(t)+e) for x, y, t in zip(fraction, vh, power))
                partial = []
                for j in range(0, len(a), 64):
                    block = gap[j:j+64]
                    peak = max(block)
                    part = np.exp((block-peak).astype('f4')) @ vh[j:j+64].astype('f4')
                    partial.append(math.exp(peak+e*math.log(2))*float(part))
                full = math.ldexp(math.fsum(prob*vh)/den, e)
                rows.append(dict(name=f"sweep_{i}", row=64*r,
                                 scaled32=float(np.ldexp(scaled, e)), folded32=float(np.float32(folded @ vh/den)),
                                 folded64=float(np.float32(math.fsum(np.exp(gap+e*math.log(2))*vh)/den)),
                                 split=float(np.float32(split/den)), partial=float(np.float32(math.fsum(partial)/den)),
                                 fp64=full, once=rn32(Decimal(full))))
    write(OUT/"extreme.csv", rows)


if __name__ == "__main__":
    cancellation()
    extreme()
