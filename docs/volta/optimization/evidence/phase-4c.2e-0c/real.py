"""Additional unique row checks, separate from approval groups. No per-row model data exported."""
import csv
import json
from pathlib import Path

import numpy as np
from tests import D, CASES, DATA, OUT, bits, evaluate, o, operands, read_gpu, sample_rows, write

wide = np.longdouble
assert np.finfo(wide).nmant >= 63


def conditional(y, l, ref, ln):
    return evaluate(y[None], np.array([l], dtype='f4'), (ref[None], np.array([ln])))["new"] == "fail"


def prepare(c, mode):
    # Build private references before the probe, using the retained D dump.
    # Reconstruct the candidate list independently. Require exact membership below.
    name, n, sparse, base = [c[x] for x in ('name', 'n', 'sparse', 'base')]
    root = DATA/name
    t, sink = (n+63)//64, sparse//64
    (q, k, v), mask, (sk, sv, bias, _) = operands(D/root, 'p20', n, 1, 0, round(.2*sink), sparse)
    if mode == 'all':
        mask[...] = True
    logical = np.load(D/root/"logical.npy")[0]
    tags = o.layout(CASES[base][1])[0][logical]
    strata = sample_rows(base, tags, sparse)
    fast = np.fromfile(root/(mode+".fast"), 'f4').reshape(-1, 128)[:n]
    flag = np.linalg.norm(fast.astype(float), axis=1) <= abs(v).max()/8
    ids = np.union1d(strata, np.flatnonzero(flag))
    risk = high_cond = 0
    max_kappa = max_channel = max_zgap = 0.
    e = int(np.fromfile(D/root/"D.p20.normal.shifts", 'i4')[-1])
    checks = []
    for tile in np.unique(ids//64):
        live = mask[tile]
        exact = np.repeat(live, 64)[:n]
        keys = np.concatenate((k[exact], sk[~live])).astype(wide)
        value = np.concatenate((v[exact], sv[~live])).astype(wide)
        additive = np.r_[np.zeros(exact.sum()), bias[~live]]
        magnitude = abs(value)
        vmax = np.max(magnitude, axis=1)
        for i in ids[ids//64 == tile]:
            z = keys @ q[i].astype(wide)/np.sqrt(wide(128))+additive
            gap = z.max()-z
            a = np.exp(-gap)
            mass = a.sum()
            y = np.asarray((a @ value)/mass, float)
            l = float(z.max()+np.log(mass))
            mag = np.asarray((a @ magnitude)/mass, float)
            # A scaled product could vanish while a restored product is representable.
            final = a*vmax/mass
            risk += int(np.count_nonzero((final > 2.**-150) & (np.ldexp(final, -e) <= 2.**-150)))
            max_zgap = max(max_zgap, float(gap.max()))
            kappa = np.linalg.norm(mag)/np.linalg.norm(y)
            max_kappa = max(max_kappa, kappa)
            ratio = np.divide(mag, np.abs(y), out=np.where(mag > 0, np.inf, 0.), where=y != 0)
            max_channel = max(max_channel, float(ratio.max()))
            high_cond += int((ratio > 1.e3).sum())
            checks.append((i, y, l))
    np.savez(root/(mode+".checks.npz"), ids=ids, strata=strata,
             rows=np.array([x[0] for x in checks]), y=np.array([x[1] for x in checks]),
             l=np.array([x[2] for x in checks]), risk=risk, gap=max_zgap, condition=max_kappa,
             channel=max_channel, high=high_cond)
    print(name, mode, len(ids), flush=True)


def observations(c, mode, timings):
    name, n, sparse, base = [c[x] for x in ('name', 'n', 'sparse', 'base')]
    root = DATA/name
    t, sink = (n+63)//64, sparse//64
    keep = sink if mode == 'all' else round(.2*sink)
    prefix = "D."+mode+".normal."
    (q, k, v), mask, (sk, sv, bias, _) = operands(root, mode, n, 1, 0, keep, sparse)
    logical = np.load(D/root/"logical.npy")[0]
    tags = o.layout(CASES[base][1])[0][logical]
    strata = sample_rows(base, tags, sparse)
    flag = np.fromfile(root/(mode+".mark"), 'u1').astype(bool)
    chosen = np.flatnonzero(flag)
    timed = timings[name, mode]
    assert len(chosen) == int(timed["targets"]) and len(flag) == n
    ids = np.union1d(strata, chosen)
    fast = np.fromfile(root/(mode+".fast"), 'f4').reshape(-1, 128)[:n]
    got, ls = read_gpu(root, "D."+mode, n, 1, t)
    got, ls = got[:, 0], ls[0]
    bits(fast[~flag], got[~flag])
    zero, under, alpha, lost, residual, den = np.fromfile(root/(prefix+"observed"), 'f8').reshape(n, 6).T
    assert np.isfinite(den).all() and den.min() > 0
    # Bound using per-channel maxima over the complete operand lists.
    peak = np.maximum(np.abs(v).max(axis=0), np.abs(sv).max(axis=0))
    b = (residual/den)[:, None]*peak[None]
    bound = np.linalg.norm(b, axis=1)
    length = np.linalg.norm(fast.astype(float), axis=1)
    candidates = (bound > .002/(1+.002)*length) | (b.max(axis=1) > .01*np.maximum(1., np.abs(fast).max(axis=1)))
    component = b > .002/(1+.002)*np.abs(fast)
    # Separate diagnostics, never used as ground truth.
    conf = dict(tp=0, tn=0, fp=0, fn=0)
    risk, bad, faults, regressions, high_cond = 0, 0, 0, 0, 0
    max_kappa = max_channel = max_rel = max_repaired = max_zgap = 0.
    with np.load(root/(mode+".checks.npz")) as db:
        assert np.array_equal(ids, db['rows']) and np.array_equal(strata, db['strata'])
        risk, high_cond = int(db['risk']), int(db['high'])
        max_zgap, max_kappa, max_channel = float(db['gap']), float(db['condition']), float(db['channel'])
        for i, y, l in zip(ids, db['y'], db['l'], strict=True):
            failed = conditional(fast[i], ls[i], y, l)
            after = conditional(got[i], ls[i], y, l)
            max_rel = max(max_rel, np.linalg.norm(fast[i]-y)/np.linalg.norm(y))
            max_repaired = max(max_repaired, np.linalg.norm(got[i]-y)/np.linalg.norm(y))
            conf[('t' if failed == flag[i] else 'f')+('p' if flag[i] else 'n')] += 1
            bad += failed
            faults += after
            regressions += after and not failed
    return dict(case=name, mode=mode, queries=n, cast_zero=int(zero.sum()), zero_mass=(lost/den).sum(),
                peak_mass=(lost/den).max(), exp_zero=int(under.sum()), rescale_zero=int(alpha.sum()),
                max_E=bound.max(), bound_candidates=int(candidates.sum()), component_candidates=int(component.sum()),
                heads=int(flag.any()), tiles=len(np.unique(chosen//64)), rows=len(chosen), channels=len(chosen)*128,
                sink_rows=int((chosen >= sink*64).sum()), merged_rows=int((~mask[chosen//64].all(axis=1)).sum()),
                changed_rows=int(np.any(got.view('u4') != fast.view('u4'), axis=1).sum()),
                changed=int((got.view('u4') != fast.view('u4')).sum()), actual=timed['targets'],
                replay_ms=timed['replay_ms'], install_ms=timed['install_ms'], detect_ms=timed['detect_ms'],
                peak_ms=timed['peak_ms'], compact_ms=timed['compact_ms'], strata=len(strata), tested=len(ids),
                max_gap=max_zgap, risk_terms=risk, row_condition=max_kappa, max_component_condition=max_channel,
                condition_gt_1k=high_cond, max_before=max_rel, max_after=max_repaired,
                before_fail=bad, after_fail=faults, new_fail=regressions, **conf)


if __name__ == "__main__":
    import sys
    if "prepare" in sys.argv:
        for c in json.loads((D/"manifest.json").read_text()):
            if "-" in c["name"]:
                for mode in ("p20", "all"):
                    prepare(c, mode)
        sys.exit(0)
    with (OUT/"corpus-counts.csv").open() as stream:
        timings = {(x["case"], x["mode"]): x for x in csv.DictReader(stream) if x["variant"] == "repair"}
    result = []
    for c in json.loads((D/"manifest.json").read_text()):
        if "-" in c["name"]:
            for mode in ("p20", "all"):
                result.append(observations(c, mode, timings))
                print(c["name"], mode, result[-1]["tested"], flush=True)
    write(OUT/"real.csv", result)
