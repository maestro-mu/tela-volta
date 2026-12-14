"""Independent structure checks on post-run dumps. No decisions feed the measured GPU partition."""
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import oracle as o
import tests as t
from fixtures_scaled import TARGETS
from compare_scaled import bits
from compare import measure

OUT = Path("export")
structure, groups, dense_groups = [], [], []


def relative(a, b):
    return float(np.linalg.norm(a-b)/max(1.e-300, np.linalg.norm(b)))


def replay(norm, scores):
    n = len(norm)
    tail = np.sort(np.argsort(-norm, kind="stable")[:n%64])
    active = np.delete(np.arange(n), tail)

    def split(a, depth, pos):
        if len(a) == 64:
            return a
        values = scores[depth, pos:pos+len(a)]
        assert np.isfinite(values).all()
        left = (len(a)//64+1)//2*64
        take = np.zeros(len(a), bool)
        take[np.lexsort((a, values))[:left]] = True
        return np.r_[split(a[take], depth+1, pos), split(a[~take], depth+1, pos+left)]

    return np.r_[split(active, 0, 0), tail]


def invoke(name, precision=64, mode="off", policy="normal", select="p20"):
    os.environ.update(PROJECTION=str(precision), CACHE=mode)
    row, = t.invoke("rb", [f"{name} {select} {policy} dump D 1"])
    if policy != "strict":
        assert row["admission"] == "0", row
    return row


def check(name, precision, real=False):
    root = Path("data")/name
    n, h, s = map(int, (root/"description").read_text().split())
    count, tiles = s//64, (n+63)//64
    mode = "p20" if count >= 2 else "all"
    invoke(name, precision, select=mode)

    def read(key, dtype, *shape):
        return np.fromfile(root/key, dtype).reshape(shape)

    table = read("table", "i4", n)
    raw = read("fp", "f4", 3, n, h, 128)
    gathered = read("gathered", "f4", 3, n, h, 128)
    sample = read("sample", "i4", count)
    assert np.array_equal(sample, o.samples((1, 1, s)))
    perm = read("perm", "i4", h, s)
    engine = read("map", "i4", h, n)
    inverse = read("inverse", "i4", h, n)
    y, ls = [a.copy() for a in t.read_gpu(root, "D."+mode, n, h, tiles)]
    y_engine = read("engine_y", "f4", n, h, 128)
    ls_engine = read("engine_lse", "f4", h, n)
    assert np.isfinite(y).all() and np.isfinite(ls).all()
    grams = read("gram", "f8", h, 128, 128)
    factors = read("factor", "f8", h, 128, 128)
    ridges = read("ridge", "f8", h)
    p = read("projected", "f8" if precision == 64 else "f4", h, s, 128)
    norm = read("norm", "f8", h, s)
    scores = read("score", "f8", -1, h, s)
    prefix = f"D.{mode}.normal."
    shifts = read(prefix+"shifts", "i4", 2*n*h+h)
    actual = read(prefix+"actual", "f2", 3, tiles*64, h, 128)
    for head in range(h):
        a = perm[head]
        assert np.array_equal(np.sort(a), np.arange(s))
        assert np.array_equal(a, replay(norm[head], scores[:, head]))
        e = engine[head]
        assert np.array_equal(e, np.r_[table[a], table[s:]])
        assert np.array_equal(inverse[head, e], np.arange(n))
        bits(raw[:, e, head], gathered[:, :, head])
        bits(y_engine[e, head], y[:, head])
        bits(ls_engine[head, e], ls[head])
        for i in range(3):
            half, ex, _ = o.operand(raw[i, :, head], i < 2)
            bits(half[e], actual[i, :n, head])
            if i < 2:
                assert np.array_equal(shifts[i*n*h+head:(i+1)*n*h:h], ex[e, 0])
            else:
                assert shifts[2*n*h+head] == int(ex.item())

        q, k = raw[:2, table[:s], head].astype(float)
        x = q[sample]
        x -= x.mean(0)
        g = x.T @ x/count
        lam = max(1.e-6, .001*g.trace()/128)
        regular = g+lam*np.eye(128)
        l = np.linalg.cholesky(regular)
        ref = k @ l
        cpu = o.partition(ref)
        factor = factors[head]
        residual = relative(factor @ factor.T, regular)
        symmetry = abs(grams[head]-grams[head].T).max()
        assert np.isfinite(factor).all() and np.all(factor.diagonal() > 0)
        assert not np.triu(factor, 1).any()
        assert symmetry <= 1.e-13*max(1., abs(g).max())
        assert residual < 1.e-11 and abs(ridges[head]/lam-1) < 1.e-11
        assert relative(grams[head], g) < 1.e-11
        diff = relative(p[head].astype(float), ref)
        length_error = relative(norm[head], np.linalg.norm(ref, axis=1))
        assert diff < (2.e-11 if precision == 64 else 1.e-5)
        assert np.allclose(np.linalg.norm(p[head].astype(float),axis=1), norm[head], rtol=2.e-14, atol=0)
        moved = int(np.count_nonzero(np.argsort(a)//64 != np.argsort(cpu)//64))
        if real:
            prior = t.D/"data"/name[3:]
            old = np.load(prior/"logical.npy")[0]
            tags, eng, order, _ = o.layout(t.CASES["full"][1])
            assert np.array_equal(order[cpu], old[:s])
            assert np.array_equal(table, eng[order])
        structure.append(dict(case=name, head=head, precision=precision, sparse=s, samples=count,
                              gram_relative=relative(grams[head], g), symmetry=symmetry,
                              ridge=ridges[head], ridge_relative=abs(ridges[head]/lam-1),
                              min_diagonal=factor.diagonal().min(), residual=residual,
                              factor_relative=relative(factor,l), projection_relative=diff,
                              norm_relative=length_error, position_changes=int((a != cpu).sum()),
                              tile_changes=moved, structure_errors=0))
        keep = min(count-1, max(1, round(.2*count))) if count >= 2 else count
        data, mask, reps = t.operands(root, mode, n, h, head, keep, s)
        if real:
            ids = t.sample_rows("full", tags[old], s)
            queries = eng[old[ids]]
            idx = inverse[head, queries]
            stream = tags[old[ids]]
            partitions = {tag: stream == tag for tag in np.unique(stream)}
            partitions["pure_video"] = (stream == "video") & (ids < count*64)
            partitions["mixed_video"] = (stream == "video") & (ids >= count*64)
            assert len(idx) == 24 and partitions["pure_video"].sum() == 7
        else:
            idx = np.arange(n)
            partitions = {"all": np.ones(n, bool)}
        ref_y, ref_ls = t.grouped(*data, idx, mask, o.spark, o.complement(mask), reps)
        if real:
            original = raw[:, :, head].astype(float)
            dense = o.dense(original[0, queries], *original[1:])[0]
            width = (tiles+15)//16*16
            sk, sv = read(prefix+"raw","f8",2,h,width,128)[:,head,:tiles]
            sb = read(prefix+"offset","f8",h,width)[head,:tiles]
            # Separate the mathematical approximation from finite operand and kernel error.
            full_precision = t.grouped(*original[:,e], idx, mask, o.spark, ~mask, (sk,sv,sb,None))[0]
            prev = t.DATA/name[3:]
            old_y, old_ls = t.read_gpu(prev, "D.p20", n, h, tiles)
            old_mask = o.select(np.fromfile(prior/"D.p20.normal.scores", "f4").reshape(tiles, tiles),
                                count, keep)
            weights = original[0, queries] @ original[1].T / np.sqrt(128.)
            weights = np.exp(weights-weights.max(1, keepdims=True))
            weights /= weights.sum(1, keepdims=True)
            cpu_keys = old_mask[ids[:, None]//64, np.argsort(eng[old])[None, :]//64]
            gpu_keys = mask[idx[:, None]//64, inverse[head, None, :]//64]
            restored = np.fromfile(prior/"dense","f4")
            assert np.array_equal(tags[np.argsort(eng)[e[idx]]], stream)
            if not moved and np.array_equal(a,cpu):
                assert np.array_equal(mask,old_mask)
                bits(y,old_y)
                bits(ls,old_ls)
        for tag, pick in partitions.items():
            metrics = t.evaluate(y[idx[pick], head], ls[head, idx[pick]], (ref_y[pick], ref_ls[pick]))
            extra = {}
            if real:
                fixed = t.reference(f"{name[3:]}.0.{tag}.dense_oracle")
                check_dense = t.evaluate(restored[:n*128].reshape(n,128)[ids[pick]],
                                         restored[n*128:][ids[pick]], fixed)
                if precision == 64:
                    dense_groups.append(dict(case=name, tag=tag, **check_dense))
                extra = dict(stats_dense=measure(full_precision[pick], dense[pick])[0],
                             cpu_dense=measure(old_y[ids[pick],0], dense[pick])[0],
                             gpu_dense=measure(y[idx[pick],0], dense[pick])[0],
                             cpu_mass=(weights*cpu_keys).sum(1)[pick].mean(),
                             gpu_mass=(weights*gpu_keys).sum(1)[pick].mean(),
                             changed_keys=int((cpu_keys[pick] != gpu_keys[pick]).sum()),
                             changed_queries=int(np.any(cpu_keys[pick] != gpu_keys[pick], axis=1).sum()),
                             sparse_to_mixed=int(((ids[pick] < count*64) & (idx[pick] >= count*64)).sum()),
                             mixed_to_sparse=int(((ids[pick] >= count*64) & (idx[pick] < count*64)).sum()))
            groups.append(dict(case=name, head=head, precision=precision, tag=tag, rows=int(pick.sum()),
                               **metrics, **extra))

    # Replay the exact GPU permutation via the independent fixed-input path.
    if precision == 64:
        perm.tofile(root/"fixed")
        invoke(name, precision, "fixed", select=mode)
        bits(read("engine_y","f4",n,h,128), y_engine)
        bits(read("engine_lse","f4",h,n), ls_engine)
        bits(read(prefix+"actual","f2",3,tiles*64,h,128), actual)
        bits(read(prefix+"shifts","i4",-1), shifts)
        if real:
            for policy in ("diagnostic", "strict"):
                report = invoke(name, 64, "off", policy)
                r = t.read_gpu(root, "D.p20", n, h, tiles, policy)
                if policy == "strict":
                    assert int(report["admission"]) and all(np.isnan(z).all() for z in r)
                else:
                    assert int(report["warnings"]) == 80
                    bits(r[0], y)
                    bits(r[1], ls)
            structure[-1].update(strict_accepted=0, diagnostic_warning=80)
    print(name, precision, moved, flush=True)


if __name__ == "__main__":
    real = sys.argv[1] == "real"
    names = ["rb_"+"-".join(map(str,t)) for t in TARGETS] if real else [
        x+"_rb" for x in ("zero","const","low","span","odd","tie","one")]
    for name in names:
        for precision in (32, 64):
            check(name, precision, real)
    if real:
        for row in structure:
            row.setdefault("strict_accepted","")
            row.setdefault("diagnostic_warning","")
        t.write(OUT/"dense.csv", dense_groups)
    else:
        os.environ["CACHE"] = "off"
        for bad in ("bad_rb","inf_rb"):
            result = subprocess.run(["./rb"], input=bad+" p20 normal dump D 1\n", text=True, capture_output=True)
            assert result.returncode == 1 and "invalid Reblock" in result.stderr
            print(bad, "rejected")
    t.write(OUT/(sys.argv[1]+"-structure.csv"), structure)
    t.write(OUT/(sys.argv[1]+"-groups.csv"), groups)
    assert all(r["new"] == "pass" for r in groups+dense_groups)
