"""Phase 0A. Offline scale search on eight fixed Eros projections. No model writer."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch
from oracle import C, G, H, decode, real, reference, rotate

if not __debug__:
    raise RuntimeError("Run without -O")

RATIOS = (1., .975, .95, .925, .90, .85, .80)
EXTENDED = RATIOS + (.775, .750, .700)
MAXIMUM = (153, 191, 36, 134)
MIDDLE = (104, 85, 22, 103)
INDICES = MAXIMUM + MIDDLE
SCENES = ("boat", "mug")
CHUNK = 512


def pack(q):
    v = q.to(torch.int8).flatten(1)
    return ((v[:, 0::2] & 15) | (v[:, 1::2] << 4)).byte()


def activation_groups(x, smooth, h):
    return ((x / smooth).reshape(-1, G) @ h).view(len(x), -1, G).transpose(0, 1)


def loss(delta, z):
    if z is None:
        return delta.square().sum(-1)
    # [groups, calibration rows, 256] x [groups, 256, outputs]
    return torch.bmm(z, delta.permute(1, 2, 0)).square().sum(1).T


def candidate(raw, base, ratio):
    scale = (base * ratio).clamp(2.**-24, 65504).half()
    rounded = (raw / scale.unsqueeze(-1)).round()
    q = rounded.clamp(-8, 7)
    return scale, q, rounded.ne(q).sum(-1)


def search(raw, z=None, *, extended=False):
    """One output tile, one multiplier at a time. Never use evaluation rows here."""
    if not torch.isfinite(raw).all() or (z is not None and not torch.isfinite(z).all()):
        raise ValueError("non-finite search input")
    base = torch.maximum(raw.amax(-1) / 7, -raw.amin(-1) / 8)
    methods = {"B": None}
    if z is not None:
        methods["C"] = z
    winners = {}
    grid = EXTENDED if extended else RATIOS
    for j, ratio in enumerate(grid):
        if j == len(RATIOS):
            # Freeze the seven-candidate result. Updates below use out-of-place where().
            winners["X"] = winners["B"]
            methods = {"X": None}
        scale, q, clipped = candidate(raw, base, ratio)
        delta = q * scale.unsqueeze(-1) - raw
        if not j:
            yield "A", pack(q), scale, torch.zeros_like(scale, dtype=torch.long), clipped, None
        for method, cal in methods.items():
            score = loss(delta, cal)
            if not torch.isfinite(score).all():
                raise ValueError("non-finite objective")
            if not j:
                winners[method] = score, score, torch.zeros_like(scale, dtype=torch.long)
            else:
                initial, best, choice = winners[method]
                better = score < best  # ordered nearest to 1.0, keep the earlier tie
                winners[method] = initial, torch.where(better, score, best), torch.where(better, j, choice)

    ratios = raw.new_tensor(grid)
    for method, (initial, best, choice) in winners.items():
        scale, q, clipped = candidate(raw, base, ratios[choice])
        actual = loss(q * scale.unsqueeze(-1) - raw, z if method == "C" else None)
        if method == "X":
            assert (actual <= winners["B"][1]).all()
        assert torch.equal(best, actual) and (actual <= initial).all()
        yield method, pack(q), scale, choice, clipped, (initial.sum().item(), actual.sum().item())


def quantize(w, row_scale, items, calibration, *, extended=False):
    """Return packed CPU arrays and per-method counters, without saving weights."""
    def gpu(x):
        return torch.tensor(x, dtype=torch.float64, device="cuda")

    n, k = w.shape
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    h, inverse = gpu(H), gpu(C.T)
    smooth, down, up = (gpu(real(items[s])) for s in ("smooth_scale", "lora_down", "lora_up"))
    z = None if calibration is None else activation_groups(gpu(calibration), smooth, h)
    results, counters = {}, {}
    bins = len(EXTENDED if extended else RATIOS)
    for lo in range(0, n, CHUNK):
        sl = slice(lo, lo + CHUNK)
        target = ((gpu(w[sl]) * gpu(row_scale[sl])).view(-1, G) @ inverse).view(-1, k)
        residual = target * smooth - up[sl] @ down
        raw = (residual.view(-1, G) @ h).view(len(target), -1, G)
        for method, code, scale, choice, clipped, scores in search(raw, z, extended=extended):
            if method not in results:
                results[method] = np.empty_like(items["q_weight"], subok=False), np.empty_like(
                    items["w_scale"], subok=False)
                counters[method] = dict(clipped=0, histogram=np.zeros(bins, dtype=int),
                                        initial=0., selected=0.)
            out_q, out_s = results[method]
            out_q[sl], out_s[sl] = code.cpu().numpy(), scale.cpu().numpy()
            if method == "A":
                for a, key in ((out_q, "q_weight"), (out_s, "w_scale")):
                    if a[sl].tobytes() != items[key][sl].tobytes():
                        raise ValueError(f"baseline mismatch {key} rows {sl}")
            c = counters[method]
            c["clipped"] += clipped.sum().item()
            c["histogram"] += np.bincount(choice.cpu().numpy().ravel(), minlength=bins)
            if scores:
                c["initial"] += scores[0]
                c["selected"] += scores[1]
    torch.cuda.synchronize()
    stats = dict(seconds=time.perf_counter() - start, peak_bytes=torch.cuda.max_memory_allocated(),
                 reserved_bytes=torch.cuda.max_memory_reserved())
    for c in counters.values():
        assert c["histogram"].sum() == n * k // G
        c["histogram"] = c["histogram"].tolist()
    return results, counters, stats


def metrics(y, base):
    if not np.isfinite(y).all() or not np.isfinite(base).all():
        raise ValueError("non-finite projection")
    diff = y - base
    num, den, norm = (float(np.linalg.norm(a)) for a in (diff, base, y))
    return dict(rel_l2=num / den if den else None, abs_l2=num, ref_l2=den,
                cosine=float((base * y).sum() / (den * norm)) if den and norm else None,
                max_abs=float(np.abs(diff).max()), nonfinite=0)


def improvement(rel, baseline):
    return 100 * (1 - rel / baseline) if baseline and rel is not None else None


def evaluate(x, w, scales, items, results, fixed):
    """CPU FP64, all columns, all input dimensions. Cross-check the independent oracle."""
    n, k = w.shape
    rows = np.arange(len(x))
    sm, d, u = (items[key] for key in ("smooth_scale", "lora_down", "lora_up"))
    original = (x, w, scales[:, 0], None, None, None, None)
    outputs = {m: np.empty((len(x), n)) for m in ("W8", *results)}
    smooth, down, up = real(sm), real(d), real(u)
    # Restore in original coordinates, including all groups and rank-32 correction.
    sq_ref, sq_err, worst = 0., 0., 0.
    for lo in range(0, n, CHUNK):
        sl = slice(lo, lo + CHUNK)
        target = rotate(w[sl] * scales[sl].astype(float), C.T)
        outputs["W8"][:, sl] = x @ target.T
        low = up[sl] @ down
        sq_ref += np.square(target).sum()
        for method, (code, s) in results.items():
            restored = (rotate(decode(code[sl], s[sl]), H.T) + low) / smooth
            outputs[method][:, sl] = x @ restored.T
            if method == "A":
                diff = restored - target
                sq_err += np.square(diff).sum()
                worst = max(worst, float(np.abs(diff).max()))
    checks = {}
    for method, y in outputs.items():
        if method == "W8":
            tensors = original
        else:
            q, s = results[method]
            tensors = (x, q, s, sm, d, u, None)
        expected = reference(tensors, rows, fixed)[0]
        checks[method] = float(np.abs(y[:, fixed] - expected).max())
        np.testing.assert_allclose(y[:, fixed], expected, atol=1e-9, rtol=1e-11)
    return outputs, dict(weight_rel=float(np.sqrt(sq_err / sq_ref)), weight_max=worst,
                         oracle_max_abs=checks)


def selection(history):
    for family in range(4):
        ranked = sorted((i for i, scene in history if scene == "both" and i % 4 == family),
                        key=lambda i: float(history[i, "both"]["requant_rel"]))
        assert len(ranked) == 50 and ranked[-1] in MAXIMUM and ranked[24] in MIDDLE


def samples(i, root, shapes):
    k = shapes[i][1]
    widths = [8 * width for _, width in shapes]
    start = sum(widths[:i])
    values = []
    for scene in SCENES:
        folder = root / f"short_{scene}_w8"
        data = np.memmap(folder / "samples.f32", "<f4", "r").reshape(8, sum(widths))
        values.append(data[:, start:start + widths[i]].reshape(64, k))
    x = np.concatenate(values).astype(np.float64)
    assert np.isfinite(x).all()
    return x


def validate_inputs(v, ledger):
    assert v.split["calibration"] == ["cal_t", "cal_r"]
    assert v.split["seeds"] == dict(cal_t=704100, cal_r=704101, boat=702026, mug=703033, alt=703034)
    assert v.sha(v.source) == v.expected == ledger["source"]
    assert v.sha(v.packed) == ledger["checkpoint"] and v.packed.stat().st_size == ledger["size"]
    provenance = dict(w8=ledger["source"], w4=ledger["checkpoint"], inputs={})
    requests = []
    for name, m in (("cal_t", 587), ("cal_r", 715), ("short_boat_w8", 585), ("short_mug_w8", 734)):
        folder = v.private / name
        cal = name.startswith("cal")
        file = "sums.f64" if cal else "samples.f32"
        stats = (folder / "stats.txt").read_text().splitlines()
        fields = [s.split() for s in stats if len(s.split()) == 3]
        assert f"rows {m}" in stats and "forwards 8" in stats and len(fields) == 21
        if cal:
            assert v.sha(folder / "ops.csv") == v.sha(v.public / (name + ".csv"))
        else:
            ref = json.loads((v.public / (name[:-3] + "-stats.json")).read_text())
            assert fields == ref["w8"]["inputs"]
        request = hashlib.sha256(("\n".join(stats[:21]) + "\n").encode()).hexdigest()
        requests.append(request)
        provenance["inputs"][name] = dict(request_fields_sha256=request, rows=m, file=file,
                                           sha256=v.sha(folder / file), ops=v.sha(folder / "ops.csv"))
    assert len(set(requests)) == 4
    for key in ("cal.txt", "boat.png"):
        assert v.sha(v.private / key) == v.split["inputs"][key]
    return provenance


def calibration_rows(root, i, k, inputs):
    """Optional short prefix captures only. Check the Request identity before reading rows."""
    blocks, hashes = [], {}
    for tag in ("cal_t", "cal_r"):
        folder = root / tag
        lines = (folder / "stats.txt").read_text().splitlines()[:21]
        digest = hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()
        if digest != inputs[tag]["request_fields_sha256"]:
            raise ValueError(f"{tag}: wrong calibration Request")
        # Two steps, 32 equally spaced rows per step, little-endian FP32.
        path = folder / f"{i:03}.f32"
        if path.stat().st_size != 2 * 32 * k * 4:
            raise ValueError(f"{tag}: wrong sample size")
        rows = np.fromfile(path, "<f4").reshape(64, k)
        if not np.isfinite(rows).all():
            raise ValueError(f"{tag}: non-finite calibration input")
        hashes[tag] = hashlib.sha256(rows).hexdigest()
        blocks.append(rows)
    if hashes["cal_t"] == hashes["cal_r"]:
        raise ValueError("duplicate calibration input")
    return np.concatenate(blocks), hashes


def fixed_columns(n):
    # Phase 4F.1c projections.py: 255 also occurs in the grid for n=5376.
    return np.unique(np.r_[0, 1, 7, 8, 31, 32, 255, 256, np.linspace(0, n-1, 64, dtype=int)])


def measure(v, i, doc, history, rms, count, calibration, *, extended=False):
    inputs = v.arrays(i)
    info = v.provenance(i, rms, count, inputs)
    assert all(doc[key] == value for key, value in info.items()), i
    stem = v.stems[i]
    items = {s: v.tensor(v.packed, stem + "." + s) for s in v.parts}
    assert v.check(i, items) == doc["outputs"]
    w, scales, _ = inputs
    n, k = w.shape
    fixed = fixed_columns(n)
    assert len(fixed) == int(history[i, "both"]["cols"])
    start = time.perf_counter()
    results, counters, timing = quantize(w, scales, items, calibration, extended=extended)
    hashes = {m: v.check(i, dict(items, q_weight=q, w_scale=s)) for m, (q, s) in results.items()}
    assert hashes["A"] == doc["outputs"]
    for h in hashes.values():
        assert all(h[s] == doc["outputs"][s] for s in v.parts[2:])
    x = samples(i, v.private, v.shapes)
    y, checks = evaluate(x, w, scales, items, results, fixed)
    np.testing.assert_allclose([checks["weight_rel"], checks["weight_max"]],
                               [doc["weight"]["rel"], doc["weight"]["max_abs"]], rtol=1e-12, atol=1e-13)
    rows = []
    for scope, cols in (("fixed", fixed), ("all", np.arange(n))):
        for scene, sl in zip((*SCENES, "both"), (slice(0, 64), slice(64, 128), slice(None))):
            base = y["W8"][sl][:, cols]
            a = metrics(y["A"][sl][:, cols], base)
            if scope == "fixed" and a["rel_l2"] is not None and a["cosine"] is not None:
                old = history[i, scene]
                assert old["stem"] == stem and int(old["cols"]) == len(cols)
                np.testing.assert_allclose([a["rel_l2"], a["cosine"], a["max_abs"]],
                                           [float(old["requant_" + s]) for s in ("rel", "cos", "abs")],
                                           atol=1e-10, rtol=1e-11)
            for method in results:
                c = counters[method]
                stats = metrics(y[method][sl][:, cols], base)
                rows.append(dict(index=i, block=i//4, stem=stem, group="max" if i in MAXIMUM else "middle",
                                 scene=scene, method=method, scope=scope, rows=len(base), cols=len(cols), k=k,
                                 **stats, improvement_pct=improvement(stats["rel_l2"], a["rel_l2"]),
                                 clip_rate=c["clipped"]/(n*k),
                                 **{f"groups_{r:.3f}": num for r, num in zip(EXTENDED, c["histogram"])}))
    timing["wall_seconds"] = time.perf_counter() - start
    return rows, dict(index=i, stem=stem, **timing, **checks, search=counters, outputs=hashes)


def judge(rows, method, scope):
    data = {(r["index"], r["scene"]): r for r in rows
            if r["method"] == method and r["scope"] == scope and r["scene"] in SCENES}
    if len(data) != len(INDICES) * 2 or any(r["improvement_pct"] is None for r in data.values()):
        return dict(status="incomplete")
    if any(r["nonfinite"] for r in data.values()):
        return dict(status="fail")
    gains = {k: r["improvement_pct"] for k, r in data.items()}
    means = {i: sum(gains[i, s] for s in SCENES) / 2 for i in INDICES}
    scenes = {s: median(gains[i, s] for i in INDICES) for s in SCENES}
    mid = median(means.values())
    wins = sum(a > 0 for a in means.values())
    worst = min(gains, key=gains.get)
    passed = mid >= 5 and wins >= 6 and min(scenes.values()) >= 0 and gains[worst] >= -5
    return dict(status="pass" if passed else "fail", median_pct=mid, wins=wins, scene_medians_pct=scenes,
                worst_index=worst[0], worst_scene=worst[1], worst_pct=gains[worst], means_pct=means,
                max_median_pct=median(means[i] for i in MAXIMUM), middle_median_pct=median(means[i] for i in MIDDLE))


def decision(scores):
    b, c = scores["B"], scores["C"]
    if b["status"] == "pass" and (c["status"] != "pass" or b["median_pct"] >= c["median_pct"] - 1):
        return "0B (B)"
    if c["status"] == "pass":
        return "0B (C)"
    return "hold" if b["status"] == c["status"] == "fail" else "incomplete"


def run(out, calibration_dir=None):
    import convert as v

    assert torch.cuda.get_device_capability() == (7, 0)
    out.mkdir()
    ledger = json.loads((v.public / "ledger.json").read_text())
    with (v.public / "projections.csv").open() as f:
        history = {(int(r["index"]), r["scope"]): r for r in csv.DictReader(f)}
    selection(history)
    provenance = validate_inputs(v, ledger)
    rms, count = v.moments()
    provenance.update(rows=count, torch=torch.__version__, numpy=np.__version__, gpu=torch.cuda.get_device_name(),
                      split=v.sha(v.public / "split.json"), ledger=v.sha(v.public / "ledger.json"),
                      projections=v.sha(v.public / "projections.csv"))
    print("verified inputs", count, flush=True)
    data, runs = [], []
    start = time.perf_counter()
    for i in INDICES:
        calibration = None
        if calibration_dir is not None:
            calibration, hashes = calibration_rows(calibration_dir, i, v.shapes[i][1], provenance["inputs"])
            provenance.setdefault("calibration_samples", {})[i] = hashes
        rows, record = measure(v, i, ledger["projections"][i], history, rms[i], count, calibration)
        data.extend(rows)
        runs.append(record)
        print(i, record["stem"], "A byte + FP64 checks passed", record["seconds"], record["peak_bytes"],
              record["wall_seconds"], flush=True)
        if i == 191:
            print("Both pilots passed, continuing with six remaining projections", flush=True)
    elapsed = time.perf_counter() - start
    scores = {s: {m: judge(data, m, s) for m in ("B", "C")} for s in ("fixed", "all")}
    summary = dict(decision=decision(scores["fixed"]), scores=scores, measurement_seconds=elapsed,
                   inputs=provenance, projections=runs)
    with (out / "results.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    (out / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    print(summary["decision"], scores, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="fresh directory outside the original experiment")
    parser.add_argument("--calibration-dir", type=Path, help="optional verified cal_t and cal_r prefix samples for C")
    args = parser.parse_args()
    run(args.out.resolve(), args.calibration_dir)
