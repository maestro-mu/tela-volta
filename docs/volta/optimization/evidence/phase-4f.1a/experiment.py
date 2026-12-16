"""Run under the repository GPU lock. No checkpoint I/O."""
import ctypes as ct
import json
from pathlib import Path
import sys

import numpy as np
from oracle import G, R, SHAPES, bf, compare, decode, fixture, requantize

probe = ct.CDLL("./probe.so").probe
probe.argtypes = [ct.c_int] * 5 + [ct.c_void_p] * 6
probe.restype = ct.c_int
MEMORY = "payload aligned scratch io resident_delta allocation_delta warm_delta".split()
STAGES = "weight activation gemm low_rank output total".split()


def invoke(tensors, repeats=0, expected=0, check=compare):
    x, q, scale, smooth, down, up, bias = tensors
    m, k = x.shape
    n, four = len(q), smooth is not None
    assert x.dtype == np.float32 and k % G == 0
    if four:
        assert q.dtype == np.uint8 and q.shape == (n, k//2)
        assert scale.dtype == np.float16 and scale.shape == (n, k//G)
        assert smooth.shape == (k,) and down.shape == (R, k) and up.shape == (n, R)
        assert all(t.dtype == np.uint16 for t in (smooth, down, up))
    else:
        assert q.dtype == np.int8 and q.shape == (n, k)
        assert scale.dtype == np.float32 and scale.shape == (n,)
    assert bias is None or (bias.shape == (n,) and bias.dtype == np.uint16)
    assert all(t is None or t.flags.c_contiguous for t in tensors)
    y = np.empty((m, n), np.float32)
    times, mem = np.empty((repeats, 6), np.float32), np.empty(7, np.int64)
    raw = (ct.c_void_p * 7)(*(t.ctypes.data if t is not None else None for t in tensors))
    expanded, powers = np.empty((n, k) if four and n < 256 else 0, np.float16), np.empty(n, np.int32)
    status = probe(m, n, k, 4 if four else 8, repeats, raw, y.ctypes.data, times.ctypes.data,
                   mem.ctypes.data, expanded.ctypes.data if expanded.size else None, powers.ctypes.data)
    if expected:
        assert status > 0 and (status & expected) == expected, (status, expected)
        return status
    assert status == 0, (m, n, k, status)
    if expanded.size:
        w = np.ldexp(decode(q, scale), -powers[:, None]).astype(np.float16)
        np.testing.assert_array_equal(expanded, w)
    stats = check(tensors, y)
    return dict(**stats, status=status, graph_bit_exact=bool(repeats),
                memory=dict(zip(MEMORY, mem.tolist())), ms=times.tolist())


def small():
    f, base = fixture(17, 31, 512)
    f[1][1] = np.arange(256, dtype=np.uint8)
    good = {}
    bad = {}

    def test(name, t):
        v = invoke(t, 1)
        good[name] = {k: v[k] for k in ('count', 'relative_l2', 'max_abs', 'max_bound_fraction',
                                          'status', 'graph_bit_exact')}
    test('all_bytes', f)
    test('w8', base)
    test('converted', requantize()[0])
    for sign in (-1, 1):
        t = [np.zeros_like(a) for a in f]
        x, q, s, sm, d, u, b = t
        sm.fill(bf([1])[0])
        s.fill(1)
        x[0, 0] = 2.**(sign * 100)
        d[0, 0] = bf([2.**(sign * 100)])[0]
        u[0, 0] = bf([2.**(-sign * 100)])[0]
        test('rank_balance_' + str(sign), t)
        if sign < 0:
            d[0, 1] = bf([1])[0]
            bad['mixed_down_underflow'] = invoke(t, expected=2)
            d[0, 0] = bf([1])[0]
            u[0, 0] = bf([2.**-100])[0]
            bad['mixed_up_underflow'] = invoke(t, expected=2)
    for name, fields in [('main', (4, 5, 6)), ('low', (1, 6)), ('bias', (0,)), ('zero', (0, 6))]:
        t = [a.copy() for a in f]
        for i in fields:
            t[i].fill(0)
        test(name, t)
    for gain in (-90, 90):
        t = [a.copy() for a in f]
        t[0] *= 2.**gain
        t[6].fill(0)
        test('gain_' + str(gain), t)
    for name, s in [('largest', 65504), ('smallest', 2.**-24)]:
        t = [a.copy() for a in f]
        t[2].fill(s)
        for i in (0, 4, 5, 6):
            t[i].fill(0)
        for row, col in enumerate([0, 1, 254, 255, 256, 257, 510, 511]):
            t[0][row, col] = (-1.)**row
        test(name, t)
    for idx, label, code in [(0, 'input', 1), (2, 'scale', 4), (3, 'smooth', 4),
                             (4, 'down', 1), (5, 'up', 1), (6, 'bias', 1)]:
        for value in [np.nan, np.inf, -np.inf] + ([0., -1.] if code == 4 else []):
            t = [a.copy() for a in f]
            t[idx].flat[-1] = bf([value])[0] if idx >= 3 else value
            bad[f'{label}_{value}'] = invoke(t, expected=code)
    for name, code in [('weight_underflow', 2), ('input_underflow', 2), ('output_overflow', 8),
                       ('output_underflow', 2), ('low_overflow', 8), ('divide_overflow', 8)]:
        t = [a.copy() for a in f]
        if name == 'weight_underflow':
            t[2][0] = [65504, 2.**-24]
        if name == 'input_underflow':
            t[0][-1, G:] *= 2.**-100
        if name.startswith('output'):
            t[0].fill(0)
            t[0][0, 0] = 2.**(120 if code == 8 else -140)
            t[2].fill(65504 if code == 8 else 2.**-24)
        if name == 'low_overflow':
            t[4].fill(bf([2.**100])[0])
            t[5].fill(bf([2.**100])[0])
        if name == 'divide_overflow':
            t[0][0, 0] = 2.**100
            t[3][0] = bf([2.**-100])[0]
        bad[name] = invoke(t, expected=code)
    test('retry', f)
    return {'success': good, 'rejected': bad}


def full(mode):
    runs = []
    for name, (n, k) in SHAPES.items():
        for m in (4096, 2278):
            pair = fixture(m, n, k)
            order = (8, 4, 4, 8) if mode == 'bench' else (8, 4)
            for bits in order:
                repeats = {'trace': 0, 'first': 1, 'bench': 15}[mode]
                result = invoke(pair[bits == 8], repeats)
                runs.append(dict(name=name, bits=bits, m=m, n=n, k=k, **result))
                print(name, m, bits, result['relative_l2'], flush=True)
            if mode == 'first':
                return runs
    return runs


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("assertions required")
    mode, = sys.argv[1:]
    result = small() if mode == 'small' else full(mode)
    Path(mode + '.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
