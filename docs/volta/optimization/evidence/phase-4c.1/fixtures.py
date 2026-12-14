"""Generate disk-only synthetic FP32 fixtures and padded native inputs."""
import hashlib
import json
from pathlib import Path
import numpy as np
import oracle as o

D, T = 128, o.T
SEED = 703033
DATA = Path("data")
CASES = {
    "hand": (1, [("video", 3)]),
    **{str(n): (2, [("video", n)]) for n in (63, 64, 65, 127, 128, 129)},
    "zero": (1, [("video", 65)]),
    "short": (4, [("text", 180), ("sheet", 60), ("audio", 74), ("video", 420)]),
    "forced": (3, [("text", 11), ("guide", 65), ("audio", 8), ("video", 1056)]),
    "full": (56, [("text", 180), ("sheet", 60), ("audio", 470), ("video", 30240)]),
}


def shape(name):
    h, segments = CASES[name]
    rows = sum(n for _, n in segments)
    return rows, h, (rows + T - 1) // T


def masks(name, scores, sparse):
    n = len(scores)
    result = {"all": np.ones((n, n), bool)}
    if n > 1:
        # Control with no sink semantics, independent of the Spark cases.
        result["single"] = np.eye(n, dtype=bool)
    if name in ("short", "forced", "full"):
        s = sparse // T
        for mode, fraction in (("one_sink", 0.), ("p10", .1), ("p20", .2), ("p50", .5)):
            keep = max(1, min(s - 1, round(float(np.float32(fraction)) * s)))
            result[mode] = o.select(scores, s, keep)
        if name == "forced":
            result["ties"] = o.select(np.zeros_like(scores), s, 3)
    return result


def source(name, head, n):
    rng = np.random.default_rng([SEED, n, head])
    raw = rng.standard_normal((3, n, D), dtype=np.float32)
    if name in ("zero", "hand"):
        raw.fill(0)
        if name == "hand":
            raw[2, :, 0] = [1, 2, 6]
    return raw


def generate(name):
    n, h, tiles = shape(name)
    tags, engine, order, sparse = o.layout(CASES[name][1])
    path = DATA / name
    path.mkdir(parents=True, exist_ok=True)
    raw = np.memmap(path / "raw", np.float32, "w+", shape=(h, 3, n, D))
    gpu = np.memmap(path / "qkv", np.float16, "w+", shape=(3, tiles*T, h, D))
    gpu[:, n:] = 19  # Nonzero poison must not affect valid rows.
    tables = np.empty((h, n), np.int32)
    files = {}
    max_residual = 0.
    for head in range(h):
        x = source(name, head, n)
        base = engine[order]
        perm, residual = o.reblock(x[0, base[:sparse]], x[1, base[:sparse]])
        max_residual = max(max_residual, residual)
        logical = order.copy()
        logical[:sparse] = order[perm]
        mapped = engine[logical]
        tables[head] = logical
        raw[head] = x[:, mapped]
        o.require(np.array_equal(raw[head][:, np.argsort(mapped)], x), "engine inverse")
        for i in range(3):
            half, shift, _ = o.operand(raw[head, i], i != 2)
            o.require(not shift.any(), "1Cat cannot restore exponents")
            gpu[i, :n, head] = half
        _, scores = o.routing(raw[head, 0], raw[head, 1], sparse)
        for mode, mask in masks(name, scores, sparse).items():
            if mode not in files:
                files[mode] = np.memmap(path / mode, np.uint8, "w+", shape=(h, tiles, tiles))
            o.complement(mask)
            o.require(mask.any(1).all(), "empty key set")
            files[mode][head] = mask
    np.save(path / "logical.npy", tables)
    (path / "description").write_text(f"{n} {h} " + " ".join(files) + "\n")
    def digest(x):
        return hashlib.sha256(memoryview(x)).hexdigest()
    return dict(name=name, rows=n, heads=h, sparse=sparse, padded=tiles*T, source_seed=SEED,
                logical_sha256=digest(tables), qkv_sha256=digest(gpu), cholesky_max=max_residual,
                masks={m: dict(tiles=int(f.sum()), sha256=digest(f)) for m, f in files.items()})


if __name__ == "__main__":
    records = []
    print("numpy", np.__version__, "seed", SEED)
    for case in CASES:
        records.append(generate(case))
        print(case, shape(case), "ready", flush=True)
    Path("fixtures.json").write_text(json.dumps(records, indent=2) + "\n")
