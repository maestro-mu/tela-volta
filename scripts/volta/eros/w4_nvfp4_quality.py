"""Phase 0A retest. Four packed encodings of one W8 residual, eight projections only."""
import argparse
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

from oracle import C, G, H, real, reference, rotate
import w4_quality as q
from w4_screen import read_csv, save_csv, save_json

BASE = "424c1c11efa6b69fb9286b4a80e12cd26ed6c6eb"
WIDTH = {"A": G, "B": G, "I16": 16, "N16": 16}
PAIRS = (("N16", "B"), ("I16", "B"), ("N16", "I16"), ("B", "A"))
ROWS = {s: [(m-1)*j//7 for j in range(8)] for s, m in zip(q.SCENES, (585, 734))}
E2 = (0., .5, 1., 1.5, 2., 3., 4., 6.)
E4 = tuple(c / 512 if c < 8 else (1 + (c % 8)/8) * 2.**(c//8 - 7) for c in range(127))
SIGNED = np.array(E2 + tuple(-x for x in E2))


def global_scale(amax):
    if not np.isfinite(amax) or not 0 <= amax <= float(np.finfo(np.float32).max):
        raise ValueError("invalid FP32 residual maximum")
    a = np.float32(amax)
    return np.array([max(a / np.float32(2688), np.float32(1e-12)) if a else 1], dtype="<f4")


def nearest(x, levels):
    """Nonnegative, saturated RNE. All midpoints are exactly representable."""
    edges = (levels[1:] + levels[:-1]) * .5
    lo = torch.bucketize(x.contiguous(), edges)
    tie = (lo % 2 == 1) & (x == edges[lo.clamp_max(len(edges)-1)])
    return lo + tie.long()


def encode_fp4(v, eff, levels):
    # Never divide by zero, even in the unselected branch of where.
    x = v / torch.where(eff > 0, eff, 1.)[:, None]
    x = torch.where(eff[:, None] > 0, x, 0.)
    return nearest(x.abs(), levels) | (torch.signbit(x).long() << 3)


def search_fp4(raw, g):
    """FP32 scale proposals, FP64 normalization, rounding and unweighted SSE."""
    if raw.dtype != torch.float64 or raw.shape[-1] != 16 or not torch.isfinite(raw).all():
        raise ValueError("expected finite FP64 groups of 16")
    if g.shape != (1,) or g.dtype != np.float32 or not np.isfinite(g).all() or g[0] <= 0:
        raise ValueError("invalid global scale")
    groups = raw.reshape(-1, 16)
    levels = raw.new_tensor(E2)
    sf = raw.new_tensor(E4, dtype=torch.float32)
    scale = raw.new_tensor(g, dtype=torch.float32)
    effective = sf.double() * scale.double()
    b = groups.abs().amax(1).float()
    if not torch.isfinite(b).all():
        raise ValueError("non-finite FP32 group maximum")
    best = torch.full_like(b, float("inf"), dtype=torch.float64)
    winner = torch.zeros_like(b, dtype=torch.long)
    tried = []

    def attempt(code):
        valid = (code >= 0) & (code < len(sf))
        for earlier in tried:
            valid &= code != earlier
        tried.append(code)
        idx = valid.nonzero().flatten()
        v, c = groups[idx], code[idx]
        eff = effective[c]
        digit = encode_fp4(v, eff, levels)
        delta = levels[digit & 7] * eff[:, None] - v.abs()
        loss = delta.square().sum(1)
        take = loss < best[idx]
        winner[idx] = torch.where(take, c, winner[idx])
        best[idx] = torch.where(take, loss, best[idx])

    for d in (6., 5., 4., 3.5):
        attempt(nearest(b / (d * scale), sf))
    center = winner.clone()
    attempt(center - 1)
    attempt(center + 1)
    if not torch.isfinite(best).all():
        raise ValueError("non-finite NVFP4 objective")
    digit = encode_fp4(groups, effective[winner], levels)
    return q.pack(digit.view_as(raw)), winner.view(raw.shape[:-1]).byte()


def residual(w, scales, items):
    """Preserve the original 512-row FP64 GEMMs. Hold just one projection's R."""
    def gpu(x):
        return torch.tensor(x, dtype=torch.float64, device="cuda")

    n, k = w.shape
    h, inverse = gpu(H), gpu(C.T)
    smooth, down, up = (gpu(real(items[s])) for s in ("smooth_scale", "lora_down", "lora_up"))
    raw = torch.empty((n, k), dtype=torch.float64, device="cuda")
    for lo in range(0, n, q.CHUNK):
        sl = slice(lo, lo + q.CHUNK)
        target = ((gpu(w[sl]) * gpu(scales[sl])).view(-1, G) @ inverse).view(-1, k)
        diff = target * smooth - up[sl] @ down
        raw[sl] = (diff.view(-1, G) @ h).view(-1, k)
    return raw


def quantize(raw, chunk=q.CHUNK):
    n, k = raw.shape
    peak = raw.abs().amax().item()
    g = global_scale(peak)
    packed = {m: (np.empty((n, k//2), np.uint8),
                  np.empty((n, k//width), np.uint8 if m == "N16" else np.float16))
              for m, width in WIDTH.items()}
    counts = {m: np.zeros(len(q.RATIOS), dtype=np.int64) for m in ("A", "B", "I16")}
    for lo in range(0, n, chunk):
        sl = slice(lo, lo + chunk)
        tile = raw[sl]
        short = tile.view(len(tile), -1, 16)
        for blocks in (tile.view(len(tile), -1, G), short):
            width = blocks.shape[-1]
            for name, code, scale, choice, _, _ in q.search(blocks):
                if width == 16 and name == "A":
                    continue
                method = name if width == G else "I16"
                counts[method] += np.bincount(choice.cpu().numpy().ravel(), minlength=len(q.RATIOS))
                dest, local = packed[method]
                dest[sl], local[sl] = code.cpu().numpy(), scale.cpu().numpy()
        code, scale = search_fp4(short, g)
        dest, local = packed["N16"]
        dest[sl], local[sl] = code.cpu().numpy(), scale.cpu().numpy()
    return packed, g, peak, {m: hist.tolist() for m, hist in counts.items()}


def local_values(s):
    if s.dtype != np.uint8 or np.any(s >= 127):
        raise ValueError("invalid nonnegative E4M3")
    return np.asarray(E4)[s]


def decode(method, code, scale, g):
    if method in ("A", "B"):
        return q.decode(code, scale)
    nibble = np.stack((code & 15, code >> 4), axis=-1).reshape(len(code), -1, 16)
    if method == "N16":
        digits, eff = SIGNED[nibble], local_values(scale) * float(g[0])
    else:
        digits = ((nibble ^ 8).astype(np.float64) - 8)
        eff = scale.astype(np.float64)
    return (digits * eff[:, :, None]).reshape(len(code), -1)


def independent(method, code, scale, g):
    """Arithmetic decode on the fixed output columns only, without the lookup tables."""
    d = np.empty((len(code), code.shape[1]*2), dtype=np.int16)
    d[:, ::2], d[:, 1::2] = code % 16, code // 16
    if method == "N16":
        e = scale.astype(int) // 8
        local = np.ldexp((scale % 8).astype(float) + 8*(e != 0), np.maximum(e, 1) - 10)
        eff = local * float(g[0])
        exp = (d % 8) // 2
        mag = np.ldexp((d % 2).astype(float) + 2*(exp != 0), np.maximum(exp, 1) - 2)
        digits = np.where(d >= 8, -mag, mag)
    else:
        eff = scale.astype(float)
        digits = np.where(d >= 8, d-16, d)
    return digits * np.repeat(eff, WIDTH[method], axis=1)


class Errors:
    def __init__(self):
        self.sse = self.ref_sq = self.peak = 0.
        self.count = 0

    def update(self, value, target):
        delta = value - target
        self.sse += float(np.square(delta).sum())
        self.ref_sq += float(np.square(target).sum())
        self.peak = max(self.peak, float(np.abs(delta).max()))
        self.count += delta.size

    def stats(self):
        return dict(rel_l2=(self.sse / self.ref_sq)**.5 if self.ref_sq else None,
                    rmse=(self.sse / self.count)**.5, max_abs=self.peak,
                    abs_l2=self.sse**.5, ref_l2=self.ref_sq**.5)


def evaluate(x, w, scales, items, packed, g, fixed):
    """CPU FP64 original coordinates vs independent fixed-column input rotation."""
    n, k = w.shape
    smooth, down, up = (real(items[s]) for s in ("smooth_scale", "lora_down", "lora_up"))
    y = {m: np.empty((len(x), n)) for m in ("W8", *packed)}
    errors = {m: {"residual": Errors(), "weight": Errors()} for m in packed}
    for lo in range(0, n, q.CHUNK):
        sl = slice(lo, lo + q.CHUNK)
        target = rotate(w[sl] * scales[sl].astype(float), C.T)
        y["W8"][:, sl] = x @ target.T
        low = up[sl] @ down
        raw = rotate(target * smooth - low, H)
        for m, (code, scale) in packed.items():
            decoded = decode(m, code[sl], scale[sl], g)
            restored = (rotate(decoded, H.T) + low) / smooth
            y[m][:, sl] = x @ restored.T
            errors[m]["residual"].update(decoded, raw)
            errors[m]["weight"].update(restored, target)

    checks = {}
    z = x / smooth
    a, correction = rotate(z, H), (z @ down.T) @ up[fixed].T
    for m, output in y.items():
        if m == "W8":
            original = (x, w, scales[:, 0], None, None, None, None)
            expected = reference(original, np.arange(len(x)), fixed)[0]
        else:
            code, scale = packed[m]
            r = independent(m, code[fixed], scale[fixed], g)
            np.testing.assert_array_equal(r, decode(m, code[fixed], scale[fixed], g))
            expected = a @ r.T + correction
        diff = np.abs(output[:, fixed] - expected)
        np.testing.assert_allclose(output[:, fixed], expected, atol=1e-9, rtol=1e-11, equal_nan=False)
        checks[m] = dict(max_abs=float(diff.max()), max_fraction=float((diff / (1e-9 + 1e-11*abs(expected))).max()))
    return y, {m: {key: e.stats() for key, e in pair.items()} for m, pair in errors.items()}, checks


def output_stats(value, base, scene, cols, offset=0):
    stats = q.metrics(value, base)
    row, col = np.unravel_index(np.abs(value - base).argmax(), base.shape)
    part, pos = divmod(int(row) + offset, 64)
    name = q.SCENES[part] if scene == "both" else scene
    step, j = divmod(pos, 8)
    return dict(**stats, output_l2=float(np.linalg.norm(value)), peak_scene=name,
                peak_step=step, peak_row=ROWS[name][j], peak_col=int(cols[col]))


def output_rows(i, stem, k, fixed, y):
    rows, steps = [], []
    for scope, cols in (("fixed", fixed), ("all", np.arange(y["W8"].shape[1]))):
        for scene, sl in zip((*q.SCENES, "both"), (slice(64), slice(64, 128), slice(None))):
            base = y["W8"][sl][:, cols]
            for m in WIDTH:
                value = y[m][sl][:, cols]
                meta = dict(index=i, block=i//4, stem=stem, group="max" if i in q.MAXIMUM else "middle",
                            scene=scene, method=m, scope=scope, cols=len(cols), k=k)
                rows.append(dict(**meta, rows=len(base), **output_stats(value, base, scene, cols)))
                if scope == "all" and scene != "both":
                    for step in range(8):
                        piece = slice(8*step, 8*step + 8)
                        stats = output_stats(value[piece], base[piece], scene, cols, 8*step)
                        steps.append(dict(**meta, rows=8, step=step, **stats))
    return rows, steps


def score(rows, target, denominator, scope):
    subset = [r for r in rows if r["scope"] == scope and r["scene"] in q.SCENES]
    base = {(r["index"], r["scene"]): r["rel_l2"] for r in subset if r["method"] == denominator}
    paired = [dict(r, improvement_pct=q.improvement(r["rel_l2"], base[r["index"], r["scene"]]))
              for r in subset if r["method"] == target]
    assert len(base) == len(paired) == len(q.INDICES)*2
    return q.judge(paired, target, scope)


def storage(v, m, code, scale, g, common):
    n, half = code.shape
    assert code.dtype == np.uint8 and scale.shape == (n, 2*half//WIDTH[m])
    parts = dict(q_weight=code, w_scale=scale)
    if m == "N16":
        parts["global_scale"] = g
        values = local_values(scale)
    else:
        assert scale.dtype == np.float16 and np.all(np.isfinite(scale) & (scale > 0))
        values = scale.astype(float)
    sizes = {name: a.nbytes for name, a in parts.items()}
    hashes = {name: v.digest(a) for name, a in parts.items()}
    return dict(bytes=sizes, total_bytes=sum(sizes.values()), hashes=dict(**hashes, **common),
                scale_percentiles=np.percentile(values, [0, 25, 50, 75, 100]).tolist(),
                zero_scales=int((scale == 0).sum()))


def check_prior(rows, old):
    diffs = {}
    for r in rows:
        if r["method"] not in ("A", "B"):
            continue
        key = (r["index"], r["scope"], r["scene"], r["method"])
        ref = old[key]
        for field in ("block", "stem", "group", "rows", "cols", "k", "nonfinite"):
            assert str(r[field]) == ref[field], (key, field)
        for field in ("abs_l2", "ref_l2", "rel_l2", "cosine", "max_abs"):
            val = float(ref[field])
            np.testing.assert_allclose(r[field], val, rtol=1e-12, atol=1e-12, err_msg=str((key, field)))
            diffs[field] = max(diffs.get(field, 0.), abs(val - r[field]))
    return diffs


def measure(v, doc, prior, old, rms, count):
    start = time.perf_counter()
    i, stem = doc["index"], doc["stem"]
    inputs = v.arrays(i)
    info = v.provenance(i, rms, count, inputs)
    assert all(doc[key] == val for key, val in info.items()), i
    items = {s: v.tensor(v.packed, stem + "." + s) for s in v.parts}
    hashes = v.check(i, items)
    assert hashes == doc["outputs"] == prior["outputs"]["A"]
    common = {s: hashes[s] for s in v.parts[2:]}
    w, scales, _ = inputs
    n, k = w.shape
    torch.cuda.reset_peak_memory_stats()
    packed, g, peak, counts = quantize(residual(w, scales, items))
    torch.cuda.synchronize()
    gpu_bytes = torch.cuda.max_memory_allocated()
    for name, a in zip(("q_weight", "w_scale"), packed["A"]):
        if a.tobytes() != items[name].tobytes():
            raise ValueError(f"saved A differs at {i} {name}")
    stats = {m: storage(v, m, code, s, g, common) for m, (code, s) in packed.items()}
    for m in ("A", "B"):
        assert stats[m]["hashes"] == prior["outputs"][m], (i, m)
        assert counts[m] == prior["search"][m]["histogram"]
    fixed = q.fixed_columns(n)
    x = q.samples(i, v.private, v.shapes)
    y, errors, checks = evaluate(x, w, scales, items, packed, g, fixed)
    for m in WIDTH:
        stats[m].update(errors[m])
    a = stats["A"]["weight"]
    np.testing.assert_allclose([a["rel_l2"], a["max_abs"]], [doc["weight"]["rel"], doc["weight"]["max_abs"]],
                               rtol=1e-12, atol=1e-13)
    for m, field in (("A", "initial"), ("B", "selected")):
        np.testing.assert_allclose(stats[m]["residual"]["abs_l2"]**2, prior["search"]["B"][field], rtol=1e-12)
    rows, steps = output_rows(i, stem, k, fixed, y)
    delta = check_prior(rows, old)
    return rows, steps, dict(index=i, stem=stem, shape=[n, k], rms_sha=info["rms_sha"], inputs=info["inputs"],
                             amax=peak, global_scale=float(g[0]), ratio_counts=counts, methods=stats,
                             a_bytes_verified=stats["A"]["total_bytes"], oracle=checks,
                             prior_max_deltas=delta, peak_allocated=gpu_bytes, seconds=time.perf_counter()-start)


def run(out):
    import convert as v

    assert torch.cuda.get_device_capability() == (7, 0)
    if out.is_relative_to(v.private) or out.is_relative_to(v.public.resolve()):
        raise ValueError("read-only experiment assets")
    out.mkdir(mode=0o700)
    evidence = v.public.resolve().parent
    prior = evidence / "phase-0a"
    root = Path(__file__).resolve().parents[3]
    paths = [Path(__file__).resolve(), *[Path(__file__).with_name(s) for s in
             ("w4_quality.py", "w4_screen.py", "convert.py", "inputs.py", "test_w4_nvfp4_quality.py")],
             evidence / "phase-4f.1a/oracle.py", evidence / "phase-4f.1b/schema.py",
             root / "docs/volta/ref2va/evidence/phase-3b.3-5/locked.py", prior / "results.csv", prior / "summary.json"]
    code_sha = {p.relative_to(root).as_posix(): v.sha(p) for p in paths}
    ledger = json.loads((v.public / "ledger.json").read_text())
    before = json.loads((prior / "summary.json").read_text())
    old = {(int(r["index"]), r["scope"], r["scene"], r["method"]): r for r in read_csv(prior / "results.csv")}
    assert len(old) == 96
    history = {(int(r["index"]), r["scope"]): r for r in read_csv(v.public / "projections.csv")}
    q.selection(history)
    provenance = q.validate_inputs(v, ledger)
    rms, count = v.moments()
    provenance.update(rows=count, split=v.sha(v.public / "split.json"), ledger=v.sha(v.public / "ledger.json"),
                      projections=v.sha(v.public / "projections.csv"))
    assert count == 10416 and all(before["inputs"][k] == val for k, val in provenance.items())
    for i in q.INDICES:
        assert v.digest(rms[i]) == ledger["projections"][i]["rms_sha"]
    print("verified inputs and RMS", count, flush=True)
    data, steps, records = [], [], []
    start = time.perf_counter()
    assert q.INDICES[:2] == (153, 191)
    for j, i in enumerate(q.INDICES):
        prev = before["projections"][j]
        doc = ledger["projections"][i]
        assert prev["index"] == i == doc["index"]
        rows, parts, rec = measure(v, doc, prev, old, rms[i], count)
        data.extend(rows)
        steps.extend(parts)
        records.append(rec)
        print(i, rec["stem"], "A bytes, A/B hashes, prior rows, FP64 OK", rec["seconds"], flush=True)
        if j == 1:
            print("Both pilots verified, continuing with six projections", flush=True)
    elapsed = time.perf_counter() - start
    assert len(data) == 192 and len(steps) == 512
    scores = {s: {t + "_vs_" + d: score(data, t, d, s) for t, d in PAIRS} for s in ("fixed", "all")}
    for s in scores:
        np.testing.assert_allclose(scores[s]["B_vs_A"]["median_pct"], before["scores"][s]["B"]["median_pct"],
                                   rtol=1e-12, atol=1e-12)
    for key, val in q.validate_inputs(v, ledger).items():
        assert provenance[key] == val, key
    assert all(v.sha(root / name) == digest for name, digest in code_sha.items())
    save_csv(out / "results.csv", data)
    save_csv(out / "steps.csv", steps)
    save_json(out / "summary.json", dict(base=BASE, files_sha256=code_sha, inputs=provenance,
              environment=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                               gpu=torch.cuda.get_device_name(), sm=list(torch.cuda.get_device_capability())),
              saved_rows=ROWS, ratios=q.RATIOS, chunk=q.CHUNK, inputs_rechecked=True, prior_rows=len(old),
              measurement_seconds=elapsed, projections=records, scores=scores,
              csv_sha256={name: v.sha(out / name) for name in ("results.csv", "steps.csv")}))
    for s in scores:
        print(s, scores[s]["N16_vs_B"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new directory outside the read-only inputs")
    run(parser.parse_args().out.resolve())
