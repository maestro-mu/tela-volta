"""Read native results, compare by head and modality. Never impute sparse LSE."""
import csv
import json
from pathlib import Path
import numpy as np
from fixtures import CASES, D, T, DATA, SEED, masks, shape
import oracle as o


def sample_rows(name, tags, sparse):
    if name != "full":
        return np.arange(len(tags))
    rng = np.random.default_rng(SEED)
    rows = [0, T-1, T, sparse//T*T-1, sparse//T*T, sparse-1, sparse, len(tags)-1]
    for tag in np.unique(tags):
        where = np.flatnonzero(tags == tag)
        rows.extend([where.min(), where.max(), *rng.choice(where, 3, replace=False)])
    return np.unique(rows)


def measure(a, ref, lse=None, expected=None):
    a, ref = a.astype(float), ref.astype(float)
    o.require(np.isfinite(a).all() and np.isfinite(ref).all(), "nonfinite output")
    norm, actual = np.linalg.norm(ref), np.linalg.norm(a)
    diff = a - ref
    rel = float(np.linalg.norm(diff) / norm) if norm else None
    cos = float(np.vdot(a, ref) / (actual * norm)) if actual and norm else None
    maximum, peak = float(abs(diff).max()), float(abs(ref).max())
    logerr = float(np.max(abs(lse - expected))) if lse is not None else None
    if not norm:
        passed = maximum == 0
    else:
        passed = rel <= .002 and cos is not None and cos >= .99999 and maximum <= .01 * max(1., peak)
    return rel, cos, maximum, peak, logerr, passed and (logerr is None or logerr <= .01)


def grouped(q, k, v, ids, mask, operation, *extra):
    out = np.empty((len(ids), D))
    lse = np.empty(len(ids))
    for t in np.unique(ids // T):
        where = ids // T == t
        args = [x[t] if isinstance(x, np.ndarray) else x for x in extra]
        out[where], _, _, lse[where] = operation(q[ids[where]], k, v, mask[t], *args)
    return out, lse


def check_case(name, writer):
    n, h, tiles = shape(name)
    root = DATA / name
    tags, engine, _, sparse = o.layout(CASES[name][1])
    logical = np.load(root / "logical.npy")
    def read(file, dtype, dims):
        o.require((root / file).stat().st_size == np.prod(dims) * np.dtype(dtype).itemsize, file)
        return np.memmap(root / file, dtype, "r", shape=dims)
    raw = read("raw", np.float32, (h, 3, n, D))
    packed = read("qkv", np.float16, (3, tiles*T, h, D))
    dense = read("dense.out", np.float32, (n, h, D))
    lse = read("dense.lse", np.float32, (h, n))
    modes = (root / "description").read_text().split()[2:]
    gpu = {m: read(m+".out", np.float16, (tiles*T, h, D)) for m in modes}
    blocks = {m: read(m, np.uint8, (h, tiles, tiles)) for m in modes}
    for a in [dense, lse, *gpu.values()]:
        o.require(np.isfinite(a).all(), "nonfinite GPU output")
    for a in gpu.values():
        o.require((a[n:] == 0).all(), "padding output")
    max_mass = max_value = max_anchor_lse = 0.
    rows_checked = 0
    for head in range(h):
        q, k, v = raw[head].astype(float)
        x, y, z = np.ascontiguousarray(packed[:, :n, head], dtype=np.float32)
        stream = tags[logical[head]]
        ids = sample_rows(name, stream, sparse)
        rows_checked += len(ids)
        def record(test, mode, got, ref, ls=None, target=None, gate=True):
            for tag in np.unique(stream[ids]):
                group = stream[ids] == tag
                stats = measure(got[group], ref[group], ls[group] if ls is not None else None,
                                target[group] if ls is not None else None)
                label = ("pass" if stats[-1] else "fail") if gate else "observe"
                if name == "zero" and gate:
                    label = "zero_" + label
                writer.writerow([name, head, tag, group.sum(), test, mode, *stats[:-1], label])

        # Restore engine order for A, including sink and mixed queries.
        back = engine[logical[head]]
        inv = np.argsort(back)
        original, _, _, orig_lse = o.dense(q[ids], k[inv], v[inv])
        reference, _, _, ref_lse = o.dense(x[ids], y, z)
        record("operand", "dense", reference, original, ref_lse, orig_lse, False)
        record("dense_gpu", "dense", dense[ids, head], reference, lse[head, ids], ref_lse)
        record("all_vs_dense_gpu", "all", gpu["all"][ids, head], dense[ids, head])
        anchor, scores = o.routing(q, k, sparse)
        summary = o.summarize(anchor, k, v)
        sk, sv, bias, _ = summary
        tile_log = np.logaddexp.reduceat(k @ anchor / np.sqrt(D), np.arange(0, n, T))
        mass = np.max(np.abs(np.expm1(sk @ anchor / np.sqrt(D) + bias - tile_log)))
        max_mass = max(max_mass, float(mass))
        anchor_ref = o.dense(anchor[None], k, v)
        for mode, mask in masks(name, scores, sparse).items():
            o.require(np.array_equal(mask, blocks[mode][head]), "mask mismatch")
            if mode == "all":
                ref = reference
            else:
                ref, masked_lse = grouped(x, y, z, ids, mask, o.masked)
            got = gpu[mode][ids, head]
            record("mask_gpu", mode, got, ref)
            record("gpu_vs_rounded", mode, got, ref.astype(np.float16))
            record("round_only", mode, ref.astype(np.float16), ref, gate=False)
            if mode != "p20":
                continue
            skipped = o.complement(mask)
            approx, approx_lse = grouped(q, k, v, ids, mask, o.spark, skipped, summary)
            unrounded, original_mask_lse = grouped(q, k, v, ids, mask, o.masked)
            fp32, fp32_lse = grouped(x, y, z, ids, mask, o.accumulated)
            record("spark_vs_A", mode, approx, original, approx_lse, orig_lse, False)
            record("B_vs_A", mode, unrounded, original, original_mask_lse, orig_lse, False)
            record("operand", mode, ref, unrounded, masked_lse, original_mask_lse, False)
            record("fp32_control", mode, fp32, ref, fp32_lse, masked_lse)
            sink = ids >= sparse//T*T
            o.require(np.allclose(approx[sink], original[sink], atol=1e-12, rtol=0), "sink output")
            exact_anchor = o.spark(anchor[None], k, v, mask[0], skipped[0], summary)
            max_value = max(max_value, float(abs(exact_anchor[0]-anchor_ref[0]).max()))
            max_anchor_lse = max(max_anchor_lse, float(abs(exact_anchor[3]-anchor_ref[3]).max()))
    o.require(max(max_mass, max_value, max_anchor_lse) < 1e-11, "anchor identity")
    return dict(case=name, sampled_queries=rows_checked, tile_count=h*tiles,
                mass_max_relative=max_mass, p20_anchor_max_abs=max_value if "p20" in modes else None,
                p20_anchor_max_lse=max_anchor_lse if "p20" in modes else None)


def extrema(records):
    def reduce_field(key, fun=max):
        return fun((float(r[key]) for r in records if r[key]), default=None)
    return dict(groups=len(records), failed=sum(r["status"].endswith("fail") for r in records),
                max_rel=reduce_field("rel"), min_cos=reduce_field("cos", min),
                max_abs=reduce_field("abs"), max_lse=reduce_field("lse"))


if __name__ == "__main__":
    with open("numeric.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("case head modality rows test mode rel cos abs peak lse status".split())
        identity = []
        for name in CASES:
            identity.append(check_case(name, writer))
            print(identity[-1], flush=True)
    with open("numeric.csv") as f:
        measurements = list(csv.DictReader(f))
    results = {test: extrema([r for r in measurements if r["test"] == test])
               for test in sorted({r["test"] for r in measurements})}
    print(json.dumps(results, indent=2))
    Path("numeric.json").write_text(json.dumps(dict(summary=results, anchors=identity),
                                              allow_nan=False, indent=2) + "\n")
    o.require(not any(v["failed"] for v in results.values()), "numerical gate failed")
