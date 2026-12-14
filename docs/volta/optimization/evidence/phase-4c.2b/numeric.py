"""Local gates use the exact same on-disk operands, FP64 one-shot softmax, and no P rounding."""
import csv
import json
from pathlib import Path

import numpy as np
import oracle as o
from compare import extrema, grouped, measure, sample_rows
from pack import CASES, DATA, D, T, array_hash, open_array, routes, shape


def check_case(info, writer):
    name = info["case"]
    n, h, t = shape(name)
    root = DATA/name
    w = info["width"]
    def read(file, dtype, dims):
        return open_array(root/file, dtype, dims)
    def gpu(mode, kind):
        out = read(f"{mode}.{kind}.out", "<f4", (t*T, h, D))
        ls = read(f"{mode}.{kind}.lse", "<f4", (h, n))
        o.require(np.isfinite(out[:n]).all() and np.isfinite(ls).all(), "nonfinite output")
        o.require((out[n:].view(np.uint32) == 0xffffffff).all(), "padding store")
        return out, ls
    raw = read("raw", "<f4", (h, 3, n, D))
    packed = read("qkv", "<f2", (3, t*T, h, D))
    kv = read("kv", "<f2", (2, h, w, D))
    bias = read("bias", "<f4", (h, w))
    o.require(array_hash(kv) == info["kv_sha256"] and array_hash(bias) == info["bias_sha256"],
              "summary changed")
    tags, engine, _, sparse = o.layout(CASES[name][1])
    logical = np.load(root/"logical.npy")
    dense = gpu("dense", "A")
    maps, native = {}, {}
    unchanged = 0
    for mode, digest in info["bitmap_sha256"].items():
        maps[mode] = read(mode, "u1", (h, t, t))
        bits = read(mode+".bits", "<u4", (h, t, (t+31)//32))
        o.require(digest == array_hash(bits), "bitmap changed")
        m, s = gpu(mode, "M"), gpu(mode, "S")
        native[mode] = m, s
        # Compare every complete row, including mixed and partial sink tiles.
        for head in range(h):
            live = np.repeat(maps[mode][head].all(1), T)[:n]
            unchanged += int(live.sum())
            for x, y in ((m[0][:n, head], s[0][:n, head]), (m[1][head], s[1][head])):
                if live.any():
                    o.require(np.array_equal(x.view("<u4")[live], y.view("<u4")[live]), "full row bits")
    sampled = 0
    for head in range(h):
        q, k, v = raw[head].astype(float)
        x, y, z = np.ascontiguousarray(packed[:, :n, head], dtype=float)
        stream = tags[logical[head]]
        ids = sample_rows(name, stream, sparse)
        sampled += len(ids)
        def record(test, mode, got, ref, gate):
            for tag in np.unique(stream[ids]):
                g = stream[ids] == tag
                stats = measure(got[0][g], ref[0][g], got[1][g], ref[1][g])
                status = ("pass" if stats[-1] else "fail") if gate else "observe"
                if gate and name == "zero":
                    status = "zero_" + status
                writer.writerow([name, head, tag, int(g.sum()), test, mode, *stats[:-1], status])
        def pick(arr):
            return arr[0][ids, head], arr[1][head, ids]
        inv = np.argsort(engine[logical[head]])
        a = o.dense(q[ids], k[inv], v[inv])[::3]
        da = o.dense(x[ids], y, z)[::3]
        record("dense_gpu", "dense", pick(dense), da, True)
        anchor, scores = o.routing(q, k, sparse)
        s64 = o.summarize(anchor, k, v)
        s16 = (*kv[:, head, :t].astype(float), bias[head, :t].astype(float), None)
        for mode, mask in routes(name, scores, sparse).items():
            o.require(np.array_equal(mask, maps[mode][head]), "mask changed")
            skip = o.complement(mask)
            m, s = native[mode]
            mask_ref = grouped(x, y, z, ids, mask, o.masked)
            operand = grouped(x, y, z, ids, mask, o.spark, skip, s16)
            record("mask_gpu", mode, pick(m), mask_ref, True)
            record("spark_gpu", mode, pick(s), operand, True)
            if mode == "all":
                record("all_vs_dense", mode, pick(s), pick(dense), True)
            if mode != "p20" and name != "anchor":
                continue
            b = grouped(q, k, v, ids, mask, o.masked)
            c = grouped(q, k, v, ids, mask, o.spark, skip, s64)
            inter = grouped(x, y, z, ids, mask, o.spark, skip, s64)
            record("B_vs_A", mode, b, a, False)
            record("C_vs_A", mode, c, a, False)
            record("qkv_round", mode, inter, c, False)
            record("summary_round", mode, operand, inter, False)
            if name == "anchor":
                np.testing.assert_allclose(c[0], a[0], rtol=0, atol=1e-11)
                np.testing.assert_allclose(c[1], a[1], rtol=0, atol=1e-11)
        if name == "full":
            print("full", head, flush=True)
    return dict(case=name, sampled=sampled, finite_lse=(2*len(native)+1)*n*h,
                finite_output=(2*len(native)+1)*n*h*D, bit_equal_rows=unchanged,
                untouched_pad_rows=(2*len(native)+1)*(t*T-n)*h)


if __name__ == "__main__":
    with open("numeric.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("case head modality rows test mode rel cos abs peak lse status".split())
        counts = []
        for record in json.loads(Path("packed.json").read_text()):
            counts.append(check_case(record, writer))
            print(counts[-1], flush=True)
    with open("numeric.csv") as f:
        data = list(csv.DictReader(f))
    summary = {k: extrema([r for r in data if r["test"] == k]) for k in sorted({r["test"] for r in data})}
    Path("numeric.json").write_text(json.dumps(dict(summary=summary, coverage=counts), indent=2,
                                              allow_nan=False)+"\n")
    print(json.dumps(summary, indent=2))
    o.require(not any(s["failed"] for s in summary.values()), "local gate")
