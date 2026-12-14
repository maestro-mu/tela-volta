"""4C.2A. Import the unmodified 4C.1 oracle, masks, sample rows and gates via PYTHONPATH."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import oracle as o
from compare import extrema, grouped, measure, sample_rows
from fixtures import CASES, D, DATA, T, masks, shape, source


def check_case(fixture, writer):
    name = fixture["name"]
    n, h, tiles = shape(name)
    root = DATA / name
    tags, engine, order, sparse = o.layout(CASES[name][1])
    logical = np.load(root / "logical.npy")
    o.require(sha256(memoryview(logical)).hexdigest() == fixture["logical_sha256"], "logical")

    def read(file, dtype, dims, digest=None):
        o.require((root / file).stat().st_size == np.prod(dims) * np.dtype(dtype).itemsize, file)
        a = np.memmap(root / file, dtype, "r", shape=dims)
        if digest:
            o.require(sha256(memoryview(a)).hexdigest() == digest, file)
        return a

    def output(file, dtype=np.float32):
        a = read(file + ".out", dtype, (tiles*T, h, D))
        o.require((a[n:].view(np.uint8) == 255).all(), "padding overwritten")
        o.require(np.isfinite(a[:n]).all(), "nonfinite or unwritten output")
        return a[:n]

    def logsum(file):
        a = read(file + ".lse", np.float32, (h, n))
        o.require(np.isfinite(a).all(), "nonfinite or unwritten LSE")
        return a

    raw = read("raw", np.float32, (h, 3, n, D))
    x = read("qkv", np.float16, (3, tiles*T, h, D), fixture["qkv_sha256"])
    o.require((x[:, n:] == 19).all(), "missing poison")
    dense, dense_lse = output("dense.A"), logsum("dense.A")
    modes = fixture["masks"]
    blocks = {m: read(m, np.uint8, (h, tiles, tiles), info["sha256"]) for m, info in modes.items()}
    results, counts = {}, {}
    for m in modes:
        b, f, c = output(m+".B", np.float16), output(m+".F"), output(m+".C")
        lse = logsum(m+".C")
        different = rounding = 0
        for start in range(0, n, 256):
            sl = slice(start, start+256)
            different += int(np.count_nonzero(f[sl].view("u4") != c[sl].view("u4")))
            rounding += int(np.count_nonzero(b[sl].view("u2") != c[sl].astype("f2").view("u2")))
        o.require(different == 0, "LSE changed output")
        results[m] = b, c, lse
        counts[m] = dict(valid_elements=n*h*D, lse_rows=n*h, F_C_bitdiff=different,
                         rounded_C_B_bitdiff=rounding, B_squared_error=0., C_squared_error=0.,
                         rounding_squared_error=0., reference_squared_norm=0.)

    sampled = 0
    noncontiguous = 0
    for head in range(h):
        table = logical[head]
        o.require(np.array_equal(np.sort(table), np.arange(n)), "permutation")
        o.require(np.array_equal(table[sparse:], order[sparse:]), "sink order")
        o.require(np.array_equal(raw[head], source(name, head, n)[:, engine[table]]), "engine mapping")
        for i in range(3):
            expected, shifts, _ = o.operand(raw[head, i], i != 2)
            o.require(not shifts.any() and np.array_equal(expected, x[i, :n, head]), "operand")
        q, k, v = np.ascontiguousarray(x[:, :n, head], dtype=np.float64)
        stream = tags[table]
        ids = sample_rows(name, stream, sparse)
        sampled += len(ids)

        def record(test, mode, got, ref, ls=None, target=None):
            for tag in np.unique(stream[ids]):
                g = stream[ids] == tag
                stats = measure(got[g], ref[g], ls[g] if ls is not None else None,
                                target[g] if ls is not None else None)
                label = ("zero_" if name == "zero" else "") + ("pass" if stats[-1] else "fail")
                writer.writerow([name, head, tag, g.sum(), test, mode, *stats[:-1], label])

        _, scores = o.routing(*raw[head, :2], sparse)
        route = masks(name, scores, sparse)
        o.require(route.keys() == modes.keys(), "missing mask")
        for m, mask in route.items():
            o.require(np.array_equal(mask, blocks[m][head]), "route")
            if m not in ("single", "all"):
                sink = sparse // T
                o.require(mask[sink:].all() and mask[:, sink:].all(), "sink")
                starts = mask[:, :1].ravel() + np.sum(np.diff(mask.astype(int), axis=1) == 1, axis=1)
                noncontiguous += int(np.count_nonzero(starts > 1))
            ref, expected = grouped(q, k, v, ids, mask, o.masked)
            b, c, lse = results[m]
            a16, a32, logs = b[ids, head], c[ids, head], lse[head, ids]
            record("C_D", m, a32, ref, logs, expected)
            record("B_D", m, a16, ref)
            record("roundC_B", m, a32.astype(np.float16), a16)
            if m == "all":
                record("A_D", m, dense[ids, head], ref, dense_lse[head, ids], expected)
                record("C_A", m, a32, dense[ids, head], logs, dense_lse[head, ids])
            r = counts[m]
            r["B_squared_error"] += float(np.sum((a16-ref)**2))
            r["C_squared_error"] += float(np.sum((a32-ref)**2))
            r["rounding_squared_error"] += float(np.sum((a32.astype(float)-a16)**2))
            r["reference_squared_norm"] += float(np.sum(ref**2))
    if "p20" in modes:
        o.require(noncontiguous > 0, "no disjoint selections")
    for r in counts.values():
        b, c = r["B_squared_error"], r["C_squared_error"]
        r["error_norm_reduction"] = 1 - (c/b)**.5 if b else None
    return dict(case=name, sampled_queries=sampled, disjoint_rows=noncontiguous, modes=counts,
                all_lse_max_C_A=float(np.max(abs(results["all"][2]-dense_lse))))


if __name__ == "__main__":
    with open("numeric.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("case head modality rows test mode rel cos abs peak lse status".split())
        cases = []
        for fixture in json.loads(Path("fixtures.json").read_text()):
            cases.append(check_case(fixture, writer))
            print(fixture["name"], cases[-1]["sampled_queries"], flush=True)
    with open("numeric.csv") as f:
        records = list(csv.DictReader(f))
    results = {test: extrema([r for r in records if r["test"] == test])
               for test in sorted({r["test"] for r in records})}
    print(json.dumps(results, indent=2))
    Path("numeric.json").write_text(json.dumps(dict(summary=results, cases=cases),
                                              allow_nan=False, indent=2) + "\n")
    o.require(not any(v["failed"] for v in results.values()), "numerical gate failed")
