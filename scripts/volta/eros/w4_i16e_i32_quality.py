"""Phase 0A. Evaluate I16E and I32 against four frozen encodings on eight W8 projections."""
import argparse
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

from oracle import C, H, real, reference, rotate
import w4_nvfp4_quality as nv
import w4_quality as q
from w4_screen import read_csv, save_csv, save_json

BASE = "83738a109caa0fc004c8676a01ba9e8b0e0dac12"
NEW = {"I16E": 16, "I32": 32}
WIDTH = {**nv.WIDTH, **NEW}
PAIRS = (("I16E", "N16"), ("I32", "N16"), ("I16E", "I32"),
         ("I16E", "I16"), ("I32", "I16"), ("I16E", "B"), ("I32", "B"),
         ("N16", "B"), ("I16", "B"), ("N16", "I16"))
COL = 2320
FLOATS = ("rel_l2", "abs_l2", "ref_l2", "cosine", "max_abs", "output_l2")
ROOT = Path(__file__).resolve().parents[3]
PRIOR = ROOT / "docs/volta/optimization/evidence/phase-0a-nvfp4"


def int_global(raw):
    # max over groups commutes with the two signed extrema. Divide before narrowing.
    if raw.dtype != torch.float64 or raw.ndim != 2 or raw.shape[1] % 16:
        raise ValueError("expected FP64 rows of 16-element groups")
    lo, hi = torch.aminmax(raw)
    bmax = max(hi.item()/7, -lo.item()/8)
    g = max(bmax / 448, 1e-12) if bmax else 1.
    if not np.isfinite(g) or g > float(np.finfo(np.float32).max):
        raise ValueError("invalid projection scale")
    return bmax, np.array([g], dtype="<f4")


def search_i16e(blocks, g):
    if blocks.dtype != torch.float64 or blocks.shape[-1] != 16 or not torch.isfinite(blocks).all():
        raise ValueError("expected finite FP64 groups of 16")
    if g.shape != (1,) or g.dtype != np.float32 or not np.isfinite(g).all() or g[0] <= 0:
        raise ValueError("invalid FP32 projection scale")
    base = torch.maximum(blocks.amax(-1) / blocks.new_tensor([7.]), -blocks.amin(-1) / 8)
    global64 = blocks.new_tensor(g)
    levels = blocks.new_tensor(nv.E4, dtype=torch.float32)
    effective = levels.double() * global64
    best = torch.full_like(base, float("inf"))
    winner = torch.zeros_like(base, dtype=torch.long)
    choice = torch.zeros_like(winner)
    distinct = torch.zeros_like(winner)
    previous = -1

    def digits(code):
        scale = effective[code].unsqueeze(-1)
        safe = torch.where(scale > 0, scale, 1.)
        rounded = torch.where(scale > 0, blocks / safe, 0.).round()
        return rounded.clamp(-8, 7), rounded, scale

    for j, ratio in enumerate(q.RATIOS):
        proposal = ((base * ratio) / global64).float()
        if not torch.isfinite(proposal).all():
            raise ValueError("non-finite I16E proposal")
        code = nv.nearest(proposal, levels)
        # Ratios descend, so duplicates of a rounded scale are contiguous.
        fresh = code != previous
        distinct += fresh.long()
        previous = code
        digit, _, scale = digits(code)
        score = (blocks - digit * scale).square().sum(-1)
        better = fresh & (score < best)
        winner = torch.where(better, code, winner)
        choice = torch.where(better, j, choice)
        best = torch.where(better, score, best)
    if not torch.isfinite(best).all():
        raise ValueError("non-finite I16E objective")
    digit, rounded, scale = digits(winner)
    assert torch.equal(best, (blocks - digit * scale).square().sum(-1))
    zeroed = ((base > 0) & (winner == 0)).sum().item()
    return q.pack(digit), winner.byte(), choice, rounded.ne(digit).sum().item(), distinct, zeroed


def quantize_new(raw, chunk=q.CHUNK):
    n, k = raw.shape
    bmax, g = int_global(raw)
    packed = {m: (np.empty((n, k//2), np.uint8),
                  np.empty((n, k//width), np.uint8 if m == "I16E" else np.float16))
              for m, width in NEW.items()}
    counts = {m: np.zeros(7, dtype=np.int64) for m in NEW}
    distinct = np.zeros(7, dtype=np.int64)
    clipped = dict.fromkeys(NEW, 0)
    zeroed = 0
    for lo in range(0, n, chunk):
        sl = slice(lo, lo + chunk)
        tile = raw[sl]
        code, s, choice, over, kinds, lost = search_i16e(tile.view(len(tile), -1, 16), g)
        packed["I16E"][0][sl], packed["I16E"][1][sl] = code.cpu().numpy(), s.cpu().numpy()
        clipped["I16E"] += over
        zeroed += lost
        counts["I16E"] += np.bincount(choice.cpu().numpy().ravel(), minlength=7)
        distinct += np.bincount(kinds.cpu().numpy().ravel(), minlength=8)[1:]
        for method, code, s, choice, over, _ in q.search(tile.view(len(tile), -1, 32)):
            if method == "B":
                packed["I32"][0][sl], packed["I32"][1][sl] = code.cpu().numpy(), s.cpu().numpy()
                counts["I32"] += np.bincount(choice.cpu().numpy().ravel(), minlength=7)
                clipped["I32"] += over.sum().item()
    stats = {}
    for m in NEW:
        assert counts[m].sum() == n*k//NEW[m]
        stats[m] = dict(ratio_counts=counts[m].tolist(), clipped=clipped[m], clip_rate=clipped[m]/(n*k))
    assert distinct.sum() == n*k//16
    stats["I16E"].update(bmax=bmax, distinct_counts=distinct.tolist(), nonzero_groups_zero_scale=zeroed)
    return packed, g, stats


def decode(method, code, local, g):
    if method in nv.WIDTH:
        return nv.decode(method, code, local, g)
    if method == "I16E":
        eff = nv.local_values(local) * float(g[0])
        return nv.decode("I16", code, eff, None)
    if method != "I32" or local.dtype != np.float16 or not np.all(np.isfinite(local) & (local > 0)):
        raise ValueError("invalid I32 scales")
    d = np.stack((code & 15, code >> 4), axis=-1).reshape(len(code), -1, 32)
    signed = (d ^ 8).astype(float) - 8
    return (signed * local[:, :, None]).reshape(len(code), -1)


def independent(method, code, local, g):
    if method in nv.WIDTH:
        return nv.independent(method, code, local, g)
    # Sign-extend each nibble independently from int8, with no shared decode table.
    d = np.empty((len(code), code.shape[1]*2), dtype=np.int8)
    d[:, ::2] = (code << 4).view(np.int8) >> 4
    d[:, 1::2] = code.view(np.int8) >> 4
    if method == "I16E":
        exponent = local.astype(int) // 8
        mantissa = (local % 8).astype(float) + 8*(exponent != 0)
        eff = np.ldexp(mantissa, np.maximum(exponent, 1) - 10) * float(g[0])
    else:
        eff = local.astype(float)
    return d * np.repeat(eff, NEW[method], axis=1)


def oracle_check(x, w, scales, smooth, down, up, packed, globals_, y, cols):
    z = x / smooth
    rotated = rotate(z, H)
    low = (z @ down.T) @ up[cols].T
    checks = {}
    for m, out in y.items():
        if m == "W8":
            tensors = (x, w, scales[:, 0], None, None, None, None)
            expected = reference(tensors, np.arange(len(x)), cols)[0]
        else:
            code, s = packed[m]
            args = m, code[cols], s[cols], globals_.get(m)
            raw = independent(*args)
            np.testing.assert_array_equal(raw, decode(*args))
            expected = rotated @ raw.T + low
        diff = np.abs(out[:, cols] - expected)
        np.testing.assert_allclose(out[:, cols], expected, atol=1e-9, rtol=1e-11, equal_nan=False)
        checks[m] = dict(max_abs=float(diff.max()), max_fraction=float((diff/(1e-9 + 1e-11*abs(expected))).max()))
    return checks


def evaluate(x, w, scales, items, packed, globals_, fixed, diagnostic):
    """Decode all six methods in a single pass over W8, before input-side checks."""
    smooth, down, up = (real(items[key]) for key in ("smooth_scale", "lora_down", "lora_up"))
    y = {m: np.empty((len(x), len(w))) for m in ("W8", *packed)}
    errors = {m: dict(residual=nv.Errors(), weight=nv.Errors()) for m in packed}
    for lo in range(0, len(w), q.CHUNK):
        sl = slice(lo, lo + q.CHUNK)
        target = rotate(w[sl] * scales[sl].astype(float), C.T)
        y["W8"][:, sl] = x @ target.T
        low = up[sl] @ down
        raw = rotate(target * smooth - low, H)
        for m, (code, s) in packed.items():
            rm = decode(m, code[sl], s[sl], globals_.get(m))
            restored = (rotate(rm, H.T) + low) / smooth
            errors[m]["residual"].update(rm, raw)
            errors[m]["weight"].update(restored, target)
            y[m][:, sl] = x @ restored.T
    args = x, w, scales, smooth, down, up, packed, globals_, y
    checks = {"fixed": oracle_check(*args, fixed)}
    if diagnostic:
        assert COL not in fixed
        checks["column2320"] = oracle_check(*args, np.array([COL]))
    return y, {m: {k: v.stats() for k, v in e.items()} for m, e in errors.items()}, checks


def output_rows(i, stem, k, fixed, y):
    rows, steps, column = [], [], []
    for scope, cols in (("fixed", fixed), ("all", np.arange(y["W8"].shape[1]))):
        for scene, sl in zip((*q.SCENES, "both"), (slice(64), slice(64, 128), slice(None))):
            base = y["W8"][sl][:, cols]
            for m in WIDTH:
                value = y[m][sl][:, cols]
                meta = dict(index=i, block=i//4, stem=stem, group="max" if i in q.MAXIMUM else "middle",
                            scene=scene, method=m, scope=scope, cols=len(cols), k=k)
                rows.append(dict(**meta, rows=len(base), **nv.output_stats(value, base, scene, cols)))
                if scope != "all" or scene == "both":
                    continue
                for j in range(8):
                    part = slice(8*j, 8*j+8)
                    stat = nv.output_stats(value[part], base[part], scene, cols, 8*j)
                    steps.append(dict(**meta, rows=8, step=j, **stat))
                    if i == 153:
                        c = nv.output_stats(value[part, COL:COL+1], base[part, COL:COL+1], scene, [COL], 8*j)
                        column.append(dict(index=i, scene=scene, method=m, step=j, col=COL, rows=8,
                                           abs_l2=c["abs_l2"], ref_l2=c["ref_l2"], rmse=c["abs_l2"]/8**.5,
                                           max_abs=c["max_abs"], peak_row=c["peak_row"],
                                           all_max_abs=stat["max_abs"], all_peak_col=stat["peak_col"],
                                           all_peak_row=stat["peak_row"]))
    return rows, steps, column


def row_key(r):
    return int(r["index"]), r["scene"], r["method"], r["scope"], int(r.get("step", -1))


def regression(rows, old):
    checked, delta = set(), dict.fromkeys(FLOATS, 0.)
    for r in rows:
        if r["method"] in NEW:
            continue
        key = row_key(r)
        assert key not in checked
        ref = old[key]
        assert r.keys() == ref.keys()
        for name, value in r.items():
            if name in FLOATS:
                expected = float(ref[name])
                np.testing.assert_allclose(value, expected, rtol=1e-12, atol=1e-12, err_msg=str((key, name)))
                delta[name] = max(delta[name], abs(value-expected))
            else:
                assert str(value) == ref[name], (key, name, value, ref[name])
        checked.add(key)
    assert checked == {key for key in old if key[0] == rows[0]["index"]}
    return dict(rows=len(checked), max_deltas=delta)


def storage(v, m, code, local, g, common):
    parts = dict(q_weight=code, w_scale=local)
    if g is not None:
        assert g.dtype == np.float32 and g.shape == (1,)
        parts["global_scale"] = g
    if m in nv.WIDTH:
        stats = nv.storage(v, m, code, local, g, common)
    else:
        assert code.dtype == np.uint8 and local.shape == (len(code), code.shape[1]*2//NEW[m])
        if m == "I16E":
            levels = nv.local_values(local)
        else:
            assert local.dtype == np.float16 and np.all(np.isfinite(local) & (local > 0))
            levels = local.astype(float)
        sizes = {k: a.nbytes for k, a in parts.items()}
        hashes = {k: v.digest(a) for k, a in parts.items()}
        stats = dict(bytes=sizes, total_bytes=sum(sizes.values()), hashes=dict(**hashes, **common),
                     scale_percentiles=np.percentile(levels, [0, 25, 50, 75, 100]).tolist(),
                     zero_scales=int((local == 0).sum()))
    stats["dtypes"] = {k: str(a.dtype) for k, a in parts.items()}
    if g is not None:
        stats["global_scale"] = float(g[0])
    return stats


def measure(v, doc, previous, old, rms):
    start = time.perf_counter()
    i, stem = doc["index"], doc["stem"]
    inputs = v.arrays(i)
    info = v.provenance(i, rms, 10416, inputs)
    assert all(doc[k] == val for k, val in info.items())
    items = {s: v.tensor(v.packed, stem + "." + s) for s in v.parts}
    hashes = v.check(i, items)
    assert hashes == doc["outputs"] == previous["methods"]["A"]["hashes"]
    common = {s: hashes[s] for s in v.parts[2:]}
    w, scales, _ = inputs
    n, k = w.shape
    torch.cuda.reset_peak_memory_stats()
    raw = nv.residual(w, scales, items)
    packed, gn, amax, counts = nv.quantize(raw)
    extra, ge, search = quantize_new(raw)
    del raw
    packed.update(extra)
    globals_ = {"N16": gn, "I16E": ge}
    torch.cuda.synchronize()
    peak_bytes = torch.cuda.max_memory_allocated()
    assert counts == previous["ratio_counts"] and float(gn[0]) == previous["global_scale"]
    assert amax == previous["amax"]
    for s, a in zip(("q_weight", "w_scale"), packed["A"]):
        assert a.tobytes() == items[s].tobytes(), (i, s)
    methods = {m: storage(v, m, code, local, globals_.get(m), common) for m, (code, local) in packed.items()}
    for m in nv.WIDTH:
        for field in ("hashes", "bytes", "zero_scales", "scale_percentiles"):
            assert methods[m][field] == previous["methods"][m][field], (i, m, field)
    x, fixed = q.samples(i, v.private, v.shapes), q.fixed_columns(n)
    y, errors, checks = evaluate(x, w, scales, items, packed, globals_, fixed, i == 153)
    for m in WIDTH:
        methods[m].update(errors[m])
        if m in nv.WIDTH:
            for space, metrics in errors[m].items():
                for name, val in metrics.items():
                    np.testing.assert_allclose(val, previous["methods"][m][space][name], rtol=1e-12, atol=1e-12)
    rows, steps, column = output_rows(i, stem, k, fixed, y)
    matches = {name: regression(data, old[name]) for name, data in (("results", rows), ("steps", steps))}
    return rows, steps, column, dict(index=i, stem=stem, shape=[n, k], inputs=info["inputs"], rms_sha=info["rms_sha"],
                                    amax=amax, methods=methods, prior_ratio_counts=counts, search=search, oracle=checks,
                                    regression=matches, a_bytes_verified=methods["A"]["total_bytes"],
                                    peak_allocated=peak_bytes, seconds=time.perf_counter()-start)


def aggregate(records):
    size = sum(n*k for n, k in (r["shape"] for r in records))
    assert size == 770703360
    summary = {}
    for m, width in WIDTH.items():
        stats = [p["methods"][m] for p in records]
        sizes = {name: sum(a["bytes"][name] for a in stats) for name in stats[0]["bytes"]}
        entry = dict(bytes=sizes, total_bytes=sum(sizes.values()), zero_scales=sum(a["zero_scales"] for a in stats))
        for space in ("residual", "weight"):
            e = nv.Errors()
            e.sse = sum(a[space]["abs_l2"]**2 for a in stats)
            e.ref_sq = sum(a[space]["ref_l2"]**2 for a in stats)
            e.count = size
            e.peak = max(a[space]["max_abs"] for a in stats)
            entry[space] = e.stats()
        if m in NEW:
            runs = [r["search"][m] for r in records]
            clipped = sum(r["clipped"] for r in runs)
            entry.update(groups=size//width, clipped=clipped, clip_rate=clipped/size)
            for field in ("ratio_counts", "distinct_counts"):
                if field in runs[0]:
                    entry[field] = list(map(sum, zip(*(r[field] for r in runs))))
            if m == "I16E":
                entry["nonzero_groups_zero_scale"] = sum(r["nonzero_groups_zero_scale"] for r in runs)
        summary[m] = entry
    assert summary["N16"]["total_bytes"] == summary["I16E"]["total_bytes"] == 433520672
    assert summary["I32"]["total_bytes"] == 433520640
    return summary


def comparisons(rows, steps):
    scores = {}
    for field in ("rel_l2", "max_abs"):
        by_scope = {}
        for scope in ("fixed", "all"):
            data = [dict(r, rel_l2=r[field]) for r in rows if r["scope"] == scope]
            by_scope[scope] = {}
            for t, d in PAIRS:
                result = nv.score(data, t, d, scope)
                if not (field == "rel_l2" and d == "B" and t in NEW):
                    if result["status"] in ("pass", "fail"):
                        del result["status"]
                by_scope[scope][t + "_vs_" + d] = result
        values = {(r["index"], r["scene"], r["step"], r["method"]): r[field] for r in steps}
        counts = {}
        for t, d in PAIRS:
            gains = {(i, s, j): q.improvement(values[i, s, j, t], values[i, s, j, d])
                     for i in q.INDICES for s in q.SCENES for j in range(8)}
            valid = {k: val for k, val in gains.items() if val is not None}
            worst = min(valid, key=valid.get) if valid else None
            counts[t + "_vs_" + d] = dict(wins=sum(v > 0 for v in valid.values()),
                                           ties=sum(v == 0 for v in valid.values()),
                                           losses=sum(v < 0 for v in valid.values()), missing=len(gains)-len(valid),
                                           worst=worst, worst_pct=valid.get(worst))
        scores[field] = dict(**by_scope, steps=counts)
    return scores


def snapshot(v, ledger, prior):
    inputs = q.validate_inputs(v, ledger)
    rms, count = v.moments()
    inputs.update(rows=count, split=v.sha(v.public / "split.json"), ledger=v.sha(v.public / "ledger.json"),
                  projections=v.sha(v.public / "projections.csv"))
    assert count == 10416 and inputs == prior["inputs"]
    coefficients = {}
    for i in q.INDICES:
        doc = ledger["projections"][i]
        assert v.digest(rms[i]) == doc["rms_sha"]
        coeff = {s: v.digest(v.tensor(v.packed, doc["stem"] + "." + s)) for s in v.parts[2:]}
        assert all(val == doc["outputs"][s] for s, val in coeff.items())
        coefficients[i] = dict(rms=doc["rms_sha"], **coeff)
    files = [ROOT / name for name in prior["files_sha256"]]
    files.extend(PRIOR / name for name in ("summary.json", "results.csv", "steps.csv", "verify.py"))
    files.extend(Path(__file__).resolve().with_name(name) for name in
                 ("w4_i16e_i32_quality.py", "test_w4_i16e_i32_quality.py", "test_w4_quality.py"))
    hashes = {p.relative_to(ROOT).as_posix(): v.sha(p) for p in files}
    assert all(hashes[name] == digest for name, digest in prior["files_sha256"].items())
    assert all(v.sha(PRIOR / name) == digest for name, digest in prior["csv_sha256"].items())
    return dict(inputs=inputs, coefficients=coefficients, files_sha256=hashes), rms


def run(out):
    import convert as v

    if out.is_relative_to(v.private) or out.is_relative_to(ROOT):
        raise ValueError("use a fresh output directory outside the input assets and repository")
    out.mkdir(mode=0o700)
    assert torch.cuda.get_device_capability() == (7, 0)
    ledger = json.loads((v.public / "ledger.json").read_text())
    prior = json.loads((PRIOR / "summary.json").read_text())
    assert q.INDICES == (153, 191, 36, 134, 104, 85, 22, 103)
    q.selection({(int(r["index"]), r["scope"]): r for r in read_csv(v.public / "projections.csv")})
    old = {}
    for name, count in (("results", 192), ("steps", 512)):
        data = read_csv(PRIOR / (name + ".csv"))
        old[name] = {row_key(r): r for r in data}
        assert len(data) == len(old[name]) == count
    before, rms = snapshot(v, ledger, prior)
    print("verified preflight and 10416 calibration rows", flush=True)
    rows, steps, column, records = [], [], [], []
    start = time.perf_counter()
    for j, i in enumerate(q.INDICES):
        previous, doc = prior["projections"][j], ledger["projections"][i]
        assert previous["index"] == doc["index"] == i
        r, s, c, record = measure(v, doc, previous, old, rms[i])
        rows.extend(r)
        steps.extend(s)
        column.extend(c)
        records.append(record)
        print(i, "prior hashes + rows + independent FP64 passed", record["seconds"], flush=True)
        if j == 1:
            print("Both pilots verified, continuing with remaining six", flush=True)
    elapsed = time.perf_counter() - start
    assert (len(rows), len(steps), len(column)) == (288, 768, 96)
    scores = comparisons(rows, steps)
    totals = aggregate(records)
    for pair in ("N16_vs_B", "I16_vs_B", "N16_vs_I16"):
        np.testing.assert_allclose(scores["rel_l2"]["all"][pair]["median_pct"],
                                   prior["scores"]["all"][pair]["median_pct"], rtol=1e-12, atol=1e-12)
    after, _ = snapshot(v, ledger, prior)
    assert before == after
    hashes = {}
    for name, data in (("results.csv", rows), ("steps.csv", steps), ("column2320.csv", column)):
        save_csv(out / name, data)
        hashes[name] = v.sha(out / name)
    spec = dict(width=WIDTH, ratios=q.RATIOS, chunk=q.CHUNK, walsh=256, rank=32, saved_rows=nv.ROWS,
                scale_i16e="FP32(max(max_v(base(v))/448, 1e-12)), 1 if zero",
                local_i16e="E4M3 RNE(FP32(base*ratio/FP64(g)))", local_i32="FP16 clamped base*ratio",
                code="signed INT4 except N16 E2M1, even K low", diagnostic=[153, COL],
                percentiles=[0, 25, 50, 75, 100], weights=770703360)
    environment = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                       gpu=torch.cuda.get_device_name(), sm=list(torch.cuda.get_device_capability()))
    save_json(out / "summary.json", dict(base=BASE, spec=spec, environment=environment, before=before, after=after,
              projections=records, aggregate=totals, scores=scores, measurement_seconds=elapsed, csv_sha256=hashes))
    for scope in ("fixed", "all"):
        print(scope, {p: s["median_pct"] for p, s in scores["rel_l2"][scope].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new non-public directory outside the repository")
    run(parser.parse_args().out.resolve())
