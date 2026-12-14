"""Full p20 control: isolate half rounding of PV weights, keeping logits and sums FP64."""
import csv
import numpy as np
import oracle as o
from compare import sample_rows
from pack import CASES, DATA, D, T, open_array, shape


def compare():
    n, h, t = shape("full")
    w = (t+15)//16*16
    root = DATA/"full"
    def read(file, dtype, dims):
        return open_array(root/file, dtype, dims)
    tags, _, _, sparse = o.layout(CASES["full"][1])
    logical = np.load(root/"logical.npy")
    qkv = read("qkv", "<f2", (3, t*T, h, D))
    kv = read("kv", "<f2", (2, h, w, D))
    bias = read("bias", "<f4", (h, w))
    mask = read("p20", "u1", (h, t, t))
    result = read("p20.S.out", "<f4", (t*T, h, D))
    for head in range(h):
        ids = sample_rows("full", tags[logical[head]], sparse)
        take = mask[head, ids//T].astype(bool)
        q = qkv[0, ids, head].astype(float)
        k, v = qkv[1:, :n, head].astype(float)
        sk, sv = kv[:, head, :t].astype(float)
        z = np.where(np.repeat(take, T, axis=1)[:, :n], q @ k.T/np.sqrt(D), -np.inf)
        zs = np.where(~take, q @ sk.T/np.sqrt(D)+bias[head, :t], -np.inf)
        # Exact PV sees a new maximum after every selected tile. Later rescaling
        # cancels the reference maximum only before rounding.
        peak = np.maximum.accumulate(np.maximum.reduceat(z, np.arange(0, n, T), axis=1), axis=1)
        peak = np.repeat(np.where(np.isfinite(peak), peak, 0.), T, axis=1)[:, :n]
        exact = np.logaddexp.reduce(z, axis=1, keepdims=True)
        top = np.maximum(exact, zs.max(axis=1, keepdims=True))
        lse = np.logaddexp(exact, np.logaddexp.reduce(zs, axis=1, keepdims=True))
        ref = np.exp(z-lse) @ v + np.exp(zs-lse) @ sv
        def delta(score, base, values):
            p = np.exp(score-base)
            return ((p.astype(np.float16).astype(float)-p)*np.exp(base-lse)) @ values
        de = delta(z, peak, v)
        ds = delta(zs, top, sv)
        error = result[ids, head].astype(float)-ref
        yield [head, len(ids), *(float(np.vdot(x, x)) for x in
                                  (ref, de, ds, de+ds, error, error-de-ds))]


if __name__ == "__main__":
    rows = list(compare())
    with open("rounding.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("head rows reference_sq exact_sq summary_sq both_sq gpu_sq residual_sq".split())
        writer.writerows(rows)
    total = np.sum(rows, axis=0)
    print("relative L2: exact P16, summary P16, both, GPU, GPU vs P16 (same denominator)")
    print(np.sqrt(total[3:]/total[2]))
