"""Synthetic GPU sweeps, measured pre-cast masses and independent small controls."""
import math

import numpy as np

from tests import (ALL, DATA, OUT, POLICY, bits, controls, evaluate, grouped, identical,
                   invoke, o, operands, read_gpu, write)


def cases():
    # Exponents denote -log2(P), not dynamic-range metadata.
    grid = sorted(set([i/4 for i in range(193)] +
                      [b+d for b in (25, 33, 37, 39, 40) for d in (-.01, -.001, 0, .001, .01)] +
                      [60, 100, 126, 140, 149, 150, 151, 160, 200]))
    for e in grid:
        yield "same", e, 1., "all"
    for e in (16, 24.99, 25.01, 32.64, 38.99, 39.01, 39.99, 40.01, 44, 60, 126, 149, 151, 160):
        for kind in ("across", "late", "scaled", "summary", "cancel_order"):
            yield kind, e, 1., "p20" if kind == "summary" else "all"
        for v in (2.**-80, 2.**100):
            yield "range", e, v, "all"
    for e in (0, .0001, .001, .01, .1, .5, 1):
        yield "near_cancel", e, 1., "all"
        yield "large_p", e, 2.**-120, "all"
    for name, (q, k, _) in controls.CASES.items():
        for m in controls.MODES:
            yield name, (q*k/math.sqrt(128))/math.log(2), 1., m


def fixture(kind, e, v):
    if kind in controls.CASES:
        return controls.fixture(kind)
    x = np.zeros((3, 129, 128), "<f4")
    q, k, val = x
    factor = 4 if kind == "scaled" else 1
    q[:, :2] = (16*factor, factor)
    dot = e*math.log(2)*math.sqrt(128)/factor
    a = float(np.float16(dot/16))
    peak = 128 if kind == "late" else 0
    k[peak, :2] = (a, float(np.float16(dot-16*a)))
    if kind == "summary":
        val[64:128, 0] = v
    elif kind == "across":
        val[64, 0] = v
    elif kind == "near_cancel":
        val[0, 0], val[1, 0] = 1, -1
    elif kind == "cancel_order":
        k[2] = k[0]
        val[:3, 0] = [1, 1, -1]
    else:
        val[1, 0] = v
    return x


def row_data(trace, data, mask, reps, r):
    # Row 0 of each query tile was captured before HMMA. Convert each item's
    # coefficient to the final normalized coordinate with measured rescalings.
    q, k, v = data
    t = trace[r]
    assert (t[:129] >= 0).all() and (t[:129] <= 1).all() and t[132] >= 1
    assert (t[133:136] >= 0).all() and (t[133:136] <= 1).all()
    w, inv = t[136:] if not mask[r].all() else (1., 1.)
    f = w*inv/t[132]
    items = []
    for j in reversed(np.flatnonzero(mask[r])):
        sl = slice(64*j, min(129,64*(j+1)))
        items.append((t[sl], v[sl, 0], f, k[sl] @ q[64*r]/math.sqrt(128)))
        f *= t[129+j]
    if not mask[r].all():
        sk, sv, bias, _ = reps
        live = ~mask[r]
        items.append((t[133:136][live], sv[live, 0], inv,
                      sk[live] @ q[64*r]/math.sqrt(128)+bias[live]))
    assert abs(sum(p.sum()*a for p, _, a, _ in items)-1) < 2.e-5
    return items


def rounded(p, k):
    if k is None:
        return p
    return np.ldexp(np.ldexp(p, k).astype("f2").astype(float), -k)


def loss(items, variant):
    k = None if variant == "fp32" else int(variant[1:])
    count, mass, lost, bound, delta = 0, 0., 0., 0., 0.
    for p, v, a, _ in items:
        dp = rounded(p, k)-p
        zero = (p > 0) & (dp == -p)
        count += int(zero.sum())
        mass += p[zero].sum()*a
        lost += p[zero] @ v[zero]*a
        bound += abs(dp) @ abs(v)*a
        delta += dp @ v*a
    return count, mass, lost, bound, delta


def alternatives(items):
    # Analytical controls. FP64 dot products isolate representation from
    # accumulation. Only p and residual are quantized. Same final denominator.
    den = sum(np.exp(z-max(max(t[3]) for t in items)).sum() for _, _, _, z in items)
    m = max(max(t[3]) for t in items)
    local = local15 = corr = selective = rerun = simt = base = uncast = 0.
    hit = neg = 0
    for p, v, a, z in items:
        tile = np.exp(z-z.max()).astype("f4").astype(float)
        scale = math.exp(z.max()-m)/den
        local += rounded(tile, 0) @ v*scale
        local15 += rounded(tile, 15) @ v*scale
        p0 = rounded(p, 15)
        residual = p-p0
        peak = max(abs(residual))
        # Choose one dyadic factor per row/tile so |T R| <= 32768.
        shift = 15-math.ceil(math.log2(peak)) if peak else 0
        p1 = rounded(residual, shift)
        neg += int((p1 < 0).sum())
        y = p0 @ v*a
        b = abs(residual) @ abs(v)*a
        # Screening heuristic only. No change to the oracle or strict policy.
        use = b > .001*abs(y)
        hit += int(use)
        base += y
        uncast += p @ v*a
        corr += y+p1 @ v*a
        simt += y+float(residual.astype("f4").astype(float) @ v)*a
        selective += y+(p1 @ v*a if use else 0.)
        rerun += p @ v*a if use else y
    return dict(local=local, local15=local15, base=base, uncast=uncast, residual=corr,
                selective=selective, simt_residual=simt, recompute=rerun, flagged=hit,
                tiles=len(items), negative=neg)


def run():
    records, models, policy = [], [], []
    jobs, specs = [], {}
    for i, (kind, e, v, mode) in enumerate(cases()):
        name = "sweep_"+str(i)
        root = DATA/name
        root.mkdir(exist_ok=True)
        (root/"description").write_text("129 1 129\n")
        fixture(kind, e, v).tofile(root/"fp")
        jobs.append(f"{name} {mode} normal dump D 1")
        specs[name] = kind, e, v, mode
    for variant in ("probe", "k15", "k0", "k8", "k12", "k14", "fp32"):
        for row in invoke(variant, jobs):
            assert row["admission"] == "0"
            name = row["case"]
            root = DATA/name
            kind, e, v, mode = specs[name]
            prefix = f"D.{mode}.normal."
            if variant == "probe":
                for field in "lse out shifts actual kv ks bias count ids bits".split():
                    (root/(prefix+field)).replace(root/("probe."+field))
                continue
            for field in "lse shifts actual kv ks bias count ids bits".split():
                identical(root/(prefix+field), root/("probe."+field))
            if variant == "k15":
                identical(root/(prefix+"out"), root/"probe.out")
            data, mask, reps = operands(root, mode, 129, 1, 0, 1 if mode == "p20" else 2, 129)
            trace = np.fromfile(root/(prefix+"trace"), "<f4").reshape(3, 138).astype(float)
            y, ls = read_gpu(root, "D."+mode, 129, 1, 3)
            ref = grouped(*data, np.arange(129), mask, o.spark, o.complement(mask), reps)
            metrics = evaluate(y[:, 0], ls[0], ref)
            z = data[1] @ data[0][0]/math.sqrt(128)
            for r in range(3):
                start = 64*r
                it = row_data(trace, data, mask, reps, r)
                count, mass, lost, bound, delta = loss(it, variant)
                meta = dict(name=name, kind=kind, mode=mode, target=e, gap=z.max()-z.min(),
                            p=math.exp(z.min()-z.max()), v=v, row=start, ref=ref[0][start, 0])
                if variant == "k15":
                    models.append(dict(**meta, **alternatives(it)))
                records.append(dict(variant=variant, **meta, y=y[start, 0, 0], ln=ls[0, start],
                                    cast_zero=count, mass=mass, lost_y=lost, bound=bound, delta=delta,
                                    **{k: metrics[k] for k in ("rel", "cos", "absolute", "lse", "new")},
                                    category=metrics["kind"]))
        print("sweep", variant, len(jobs), flush=True)
        if variant in ("k0", "k15", "fp32"):
            extra = [j.replace("normal dump", p+" check") for j in jobs for p in POLICY[1:]]
            for row in invoke(variant, extra):
                name, mode, pol = (row[k] for k in ("case", "mode", "policy"))
                root = DATA/name
                got = read_gpu(root, "D."+mode, 129, 1, 3, pol)
                if int(row["admission"]):
                    assert all(np.isnan(x).all() for x in got)
                else:
                    for actual, expected in zip(got, read_gpu(root, "D."+mode, 129, 1, 3)):
                        bits(actual, expected)
                policy.append(dict(variant=variant, name=name, policy=pol,
                                   **{k: row[k] for k in ("admission", "warnings", "exact", "merge")}))
    write(OUT/"sweep.csv", records)
    write(OUT/"alternatives.csv", models)
    write(OUT/"sweep-policy.csv", policy)
