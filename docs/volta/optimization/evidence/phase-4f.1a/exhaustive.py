"""Untimed all-output FP64 check in column slabs, independent of GPU intermediates."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from experiment import invoke
from oracle import C, H, SHAPES, decode, fixture, real, rotate


def every_output(tensors, y):
    x, q, s, smooth, down, up, bias = tensors
    assert bias is None and np.isfinite(y).all()
    four = smooth is not None
    if four:
        z = x / real(smooth)
        low = z @ real(down).T
        low_mag = abs(z) @ abs(real(down)).T
        a = rotate(z, H)
        del z
    else:
        a = rotate(x.astype(np.float64), C)
    abs_a = abs(a)
    err2, norm2, actual2, dot = np.zeros((4, len(y)), np.float64)
    worst = fraction = 0.
    for start in range(0, len(q), 1024):
        cols = slice(start, start + 1024)
        w = decode(q[cols], s[cols]) if four else q[cols] * s[cols, None].astype(np.float64)
        ref = a @ w.T
        mag = abs_a @ abs(w).T
        if four:
            u = real(up[cols])
            ref += low @ u.T
            mag += low_mag @ abs(u).T
        actual = y[:, cols].astype(np.float64)
        diff = abs(actual - ref)
        limit = .002 * mag + 1e-6 * abs(ref) + 1e-40
        assert np.all(diff <= limit)
        worst = max(worst, diff.max())
        fraction = max(fraction, (diff / limit).max())
        err2 += (diff**2).sum(axis=1)
        norm2 += (ref**2).sum(axis=1)
        actual2 += (actual**2).sum(axis=1)
        dot += (actual*ref).sum(axis=1)
    rel = np.sqrt(err2.sum() / norm2.sum())
    row_rel = np.sqrt(err2 / norm2).max()
    row_cos = (dot / np.sqrt(actual2 * norm2)).min()
    assert rel < .001 and row_rel < .001 and row_cos >= .99999 and worst <= .01
    return dict(count=y.size, max_abs=worst, relative_l2=rel, max_bound_fraction=fraction,
                max_row_relative_l2=row_rel, min_row_cosine=row_cos)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    results = []
    for name, (n, k) in SHAPES.items():
        for m in (4096, 2278):
            for bits, t in zip((4, 8), fixture(m, n, k)):
                result = invoke(t, check=every_output)
                digest = sha256()
                for part in t:
                    if part is not None:
                        digest.update(part)
                results.append(dict(name=name, bits=bits, m=m, n=n, k=k, numpy=np.__version__,
                                    input_sha256=digest.hexdigest(),
                                    **{key: v for key, v in result.items() if key not in ('memory', 'ms', 'graph_bit_exact')}))
                print(results[-1], flush=True)
    Path('exhaustive.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
