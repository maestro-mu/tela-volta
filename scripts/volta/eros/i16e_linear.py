"""Direct product Linear vs independently decoded packed files and measured 0A coordinates."""
import ctypes as ct
import json
from pathlib import Path
import sys

import numpy as np

from i16e_convert import OUT, FINAL, TEMP, STATE, PARTS, REF, q, pilot, v
from i16e_inputs import B
from w4_screen import read_csv, save_csv, save_json
from oracle import real, rotate, C, H, decode

STAGES = "expand_ms activation_ms gemm_ms aggregate_ms correction_ms total_ms".split()


def weights(i, path):
    if path == v.source:
        w, s, _ = v.arrays(i)
        return [w, s[:, 0], None, None, None, None, None]
    keys = [*v.parts, "bias", "global_scale"]
    return [v.tensor(path, v.stems[i]+"."+s) if s in v.parts or
            (s == "global_scale" and path in (TEMP, FINAL)) else None for s in keys]


def reference(x, params):
    w, s, smooth, down, up, bias, g = params
    x = x.astype(float)
    if smooth is None:
        return (rotate(x, C) @ w.astype(float).T) * s
    z = x / real(smooth)
    rotated = rotate(z, H)
    y = (z @ real(down).T) @ real(up).T
    for lo in range(0, len(w), q.CHUNK):
        sl = slice(lo, lo+q.CHUNK)
        values = (decode(w[sl], s[sl]) if g is None else
                  pilot.independent("I16E", w[sl], s[sl], g))
        y[:, sl] += rotated @ values.T
    return y if bias is None else y + real(bias)


def call(x, params, repeats=0, binary="probe", expanded=None):
    probe = ct.CDLL("./" + binary + ".so").probe
    probe.argtypes = [ct.c_int]*5 + [ct.c_void_p]*6
    probe.restype = ct.c_int
    x = np.ascontiguousarray(x, np.float32)
    m, k = x.shape
    n = len(params[0])
    bits = 16 if params[-1] is not None else 4 if params[2] is not None else 8
    assert k % 256 == 0 and (binary == "probe" or bits != 16)
    raw = (ct.c_void_p * 8)(*(None if a is None else a.ctypes.data for a in [x, *params]))
    assert all(a is None or a.flags.c_contiguous for a in params)
    out = np.empty((m, n), "<f4")
    ms = np.empty((repeats, 6), "<f4")
    mem = np.zeros(8, "<i8")
    powers = np.empty(n, "<i4")
    status = probe(m, n, k, bits, repeats, raw, out.ctypes.data, ms.ctypes.data, mem.ctypes.data,
                   None if expanded is None else expanded.ctypes.data, powers.ctypes.data)
    assert status >= 0
    info = dict(fatal=status, warning=int(mem[7]), payload=int(mem[0]), aligned=int(mem[1]),
                scratch=int(mem[2]), io=int(mem[3]), arena_delta=int(mem[4]))
    if repeats:
        info.update(dict(zip(STAGES, np.median(ms.astype(float), 0).tolist())))
    return out, info


def exhaustive():
    from oracle import bf
    n, k = 127, 256
    s = np.repeat(np.arange(n, dtype="u1")[:, None], k//16, axis=1)
    codes = np.tile(np.arange(0, 16, 2, dtype="u1")*17+16, (n, k//16))
    params = [codes, s, bf(np.ones(k)), bf(np.zeros((32, k))), bf(np.zeros((n, 32))),
              None, np.ones(1, "<f4")]
    x = np.ones((1, k), "<f4")
    expanded = np.empty((n, k), "<f2")
    expected = pilot.independent("I16E", codes, s, params[-1])
    np.testing.assert_array_equal(expected, pilot.decode("I16E", codes, s, params[-1]))
    # Observe even the rejected zero-scale/nonzero-code combinations before checking the canonical file.
    for invalid in (True, False):
        if not invalid:
            codes[0] = 0
        _, status = call(x, params, expanded=expanded)
        assert status["fatal"] == (4 if invalid else 0)
        np.testing.assert_array_equal(expanded.astype(float), expected)
    return dict(pairs=127*16, max_abs=float(abs(expanded-expected).max()), invalid_status=4, canonical_status=0)


def baseline(i, x):
    rows = []
    for name, path in (("W8", v.source), ("A", v.packed), ("B", B)):
        params = weights(i, path)
        old, a = call(x, params, binary="baseprobe")
        new, b = call(x, params, binary="strictprobe")
        assert a["fatal"] == b["fatal"]
        if not a["fatal"]:
            np.testing.assert_array_equal(old, new)
        rows.append(dict(index=i, method=name, strict_status=a["fatal"],
                         output=v.digest(new) if not a["fatal"] else None))
    return rows


def compare_saved(i, x, params):
    w, scales, _ = v.arrays(i)
    fixed = q.fixed_columns(len(w))
    shared = dict(zip(v.parts[2:], params[2:5]))
    result, _, _ = pilot.evaluate(x, w, scales, shared, {"I16E": params[:2]},
                                  {"I16E": params[-1]}, fixed, i == 153)
    y, w8 = result["I16E"], result["W8"]
    ref = reference(x, params)
    np.testing.assert_allclose(ref, y, rtol=1e-11, atol=1e-9)
    records = []
    for table in ("results", "steps", "column2320"):
        for r in read_csv(REF / (table+".csv")):
            if int(r["index"]) != i or r["method"] != "I16E":
                continue
            scene = r["scene"]
            offset = 8*int(r.get("step", 0))
            start = (64 if scene == "mug" else 0)+offset
            sl = slice(start, start+int(r["rows"]))
            cols = fixed if r.get("scope") == "fixed" else np.arange(len(w))
            stats = pilot.nv.output_stats(y[sl][:, cols], w8[sl][:, cols], scene, cols, offset)
            if table == "column2320":
                c = [pilot.COL]
                s = pilot.nv.output_stats(y[sl][:, c], w8[sl][:, c], scene, c, offset)
                stats = dict(abs_l2=s["abs_l2"], ref_l2=s["ref_l2"], rmse=s["abs_l2"]/8**.5,
                             max_abs=s["max_abs"], peak_row=s["peak_row"], all_max_abs=stats["max_abs"],
                             all_peak_col=stats["peak_col"], all_peak_row=stats["peak_row"])
            for key, val in stats.items():
                if key == "peak_scene":
                    assert val == r[key]
                else:
                    np.testing.assert_allclose(val, float(r[key]), rtol=1e-12, atol=1e-12)
            records.append(dict(table=table, scene=scene, step=r.get("step"), scope=r.get("scope"), **stats))
    gpu, info = call(x, params)
    implementation = q.metrics(gpu.astype(np.float64), ref)
    assert abs(implementation["cosine"]) <= 1 + 1e-12
    assert not info["fatal"] and implementation["rel_l2"] < .001
    return dict(index=i, **info, implementation=implementation, requant=q.metrics(ref, w8), saved=records)


def pilots():
    checks = exhaustive()
    print("all E4M3 x signed INT4 pairs verified", flush=True)
    data, legacy = [], []
    for i in q.INDICES:
        x = q.samples(i, v.private, v.shapes)
        params = weights(i, TEMP)
        assert {key: v.digest(a) for key, a in zip(v.parts, params)} | {"global_scale": v.digest(params[-1])} == (
            next(p for p in json.loads(STATE.read_text())["records"] if p["index"] == i)["hashes"])
        data.append(compare_saved(i, x, params))
        legacy.extend(baseline(i, x))
        print(i, data[-1]["implementation"]["rel_l2"], data[-1]["warning"], flush=True)
    assert sum(len(r["saved"]) for r in data) == 192
    save_json(OUT/"pilots.json", dict(verified=list(q.INDICES), header=json.loads(STATE.read_text())["config"]["header_sha256"],
                                       exhaustive=checks, comparisons=data, legacy=legacy))


def bench():
    rows = []
    for i in q.INDICES[:4]:
        x = q.samples(i, v.private, v.shapes)[:64].astype("<f4")
        methods = {"W8": weights(i, v.source), "B": weights(i, B), "I16E": weights(i, FINAL)}
        for m in (585, 4096, 2278, 17, 1):
            inp = np.tile(x, ((m+63)//64, 1))[:m]
            for name, params in methods.items():
                y, info = call(inp, params, 15)
                assert not info["fatal"] and np.isfinite(y).all()
                rows.append(dict(index=i, method=name, m=m, n=len(params[0]), k=x.shape[1],
                                 warmup=5, repeats=15, graph_exact=True, **info))
                print(i, m, name, info["total_ms"], info["warning"], flush=True)
    save_csv(OUT/"bench.csv", rows)


if __name__ == "__main__":
    {"pilots": pilots, "bench": bench}[sys.argv[1]]()
