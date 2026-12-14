"""Independent one-softmax A/B/C references. Read GPU bytes, never infer C from GPU O."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
import oracle as o
from compare import grouped, measure, sample_rows
from fixtures_scaled import CASES, DATA, D, OLD, PREV, TARGETS, T, open_array, routes

CASES_META = json.loads(Path("cases.json").read_text())
OLD_REAL = json.loads((OLD/"quality.json").read_text())["heads"]


def rounding(q, k, v, summary, mask, ids, ref, got):
    """4C.2B rounding.py generalized to restored coordinates and arbitrary tile masks."""
    sk, sv, b, _ = summary
    take = mask[ids//T]
    z = np.where(np.repeat(take, T, axis=1)[:, :len(k)], q[ids] @ k.T/np.sqrt(D), -np.inf)
    zs = np.where(~take, q[ids] @ sk.T/np.sqrt(D)+b, -np.inf)
    peak = np.maximum.accumulate(np.maximum.reduceat(z, np.arange(0, len(k), T), axis=1), axis=1)
    peak = np.repeat(np.where(np.isfinite(peak), peak, 0.), T, axis=1)[:, :len(k)]
    exact = np.logaddexp.reduce(z, axis=1, keepdims=True)
    top = np.maximum(exact, zs.max(axis=1, keepdims=True))
    lse = ref[1][:, None]
    def delta(score, base, values):
        p = np.exp(score-base)
        return ((p.astype(np.float16).astype(float)-p)*np.exp(base-lse)) @ values
    de, ds = delta(z, peak, v), delta(zs, top, sv)
    error = got[0].astype(float)-ref[0]
    return [float(np.vdot(x, x)) for x in (ref[0], de, ds, de+ds, error, error-de-ds)]


def read_gpu(root, mode, n, h, t, policy="normal"):
    prefix = mode+"."+policy
    out = open_array(root/(prefix+".out"), "<f4", (t*T, h, D))
    ls = open_array(root/(prefix+".lse"), "<f4", (h, n))
    o.require((out[n:].view("u4") == 0xffffffff).all(), "padding store")
    return out[:n], ls


def bits(x, y):
    o.require(x.shape == y.shape and x.dtype == y.dtype and
              np.array_equal(x.view("u"+str(x.itemsize)), y.view("u"+str(y.itemsize))), "bit mismatch")


def check(c, numeric, quality, split, coverage):
    name, n, h, modes = (c[k] for k in ("name", "rows", "heads", "modes"))
    real = "-" in name
    root = DATA/name
    t = (n+63)//64
    w = (t+15)//16*16
    tags, engine, _, sparse = o.layout(CASES[c["base"]][1])
    logical = np.load(root/"logical.npy")
    def read(file, dtype, dims):
        return open_array(root/file, dtype, dims)
    fp = read("fp", "<f4", (3, n, h, D))
    half = read("actual", "<f2", (3, t*T, h, D))
    ex = read("shifts", "<i4", (2*n*h+h,))
    bits(ex, read("expected", "<i4", (len(ex)+w*h,))[:len(ex)])
    owners = read("owners", "<u4", (2, h))
    kv = read("kv", "<f2", (2,h,w,D)) if (root/"kv").exists() else None
    if kv is None:
        o.require(modes == ["all"], "missing converted representatives")
    if kv is not None:
        ks = read("ks", "<i4", (h,w))
        bias = read("bias", "<f4", (h,w))
        o.require(not kv[:, :, t:].any() and not ks[:, t:].any() and not bias[:, t:].any(), "summary padding")
    o.require(not half[:, n:].any(), "half padding")
    output = {}
    exact_rows = 0
    for m in modes:
        out, ls = output[m] = read_gpu(root, m, n, h, t)
        o.require(np.isfinite(out).all() and np.isfinite(ls).all(), "nonfinite")
        if name in CASES:
            for ext, x in (("out", out), ("lse", ls)):
                dims = (t*T,h,D) if ext == "out" else (h,n)
                old = open_array(PREV/"data"/name/(m+".S."+ext), "<f4", dims)
                bits(x, old[:n] if ext == "out" else old)
            exact_rows += n*h
        if real or name in ("boundary","ks_only","dominance","positive"):
            for policy in ("diagnostic", "strict"):
                y = read_gpu(root, m, n, h, t, policy)
                status_file = "controls.csv" if name in ("ks_only","dominance","positive") else "numeric.csv"
                with open(status_file) as events:
                    code, = [int(r["admission"]) for r in csv.DictReader(events)
                             if (r["case"],r["mode"],r["policy"]) == (name,m,policy)]
                if code:
                    o.require(policy == "strict" and np.isnan(y[0]).all(), "failed policy output")
                    o.require(np.isnan(y[1]).all(), "strict lse")
                else:
                    for left, right in zip((out, ls), y):
                        bits(left, right)
    coverage.writerow([name,n,h,len(modes),n*h*len(modes),exact_rows,(t*T-n)*h*len(modes)])
    for head in range(h):
        x = np.ascontiguousarray(fp[:, :, head])
        restored = []
        shifts = []
        for i in range(3):
            data = np.ascontiguousarray(half[i,:n,head])
            shift = ex[i*n*h+head:(i+1)*n*h:h, None]
            expected, power, _ = o.operand(x[i], i != 2)
            bits(data, expected)
            o.require(np.array_equal(shift, power), "row/head exponent")
            restored.append(np.ldexp(data.astype(float), shift))
            shifts.append(shift)
        semantic = int(shifts[0].any() or shifts[1].any())
        o.require(owners[semantic,head] == t and owners[1-semantic,head] == 0, "mixed dispatch")
        q,k,v = x.astype(float)
        a, scores = o.routing(q,k,sparse)
        s64 = o.summarize(a,k,v)
        if kv is not None:
            sk, sv, b, _ = s64
            kh, ep, _ = o.operand(sk, True)
            vh = np.ldexp(sv, -shifts[2]).astype("f2")
            bits(kv[0,head,:t], kh)
            bits(kv[1,head,:t], vh)
            bits(bias[head,:t], b.astype("f4"))
            bits(ks[head,:t], ep.ravel().astype("i4"))
            operand = (np.ldexp(kv[0,head,:t].astype(float), ks[head,:t,None]),
                       np.ldexp(kv[1,head,:t].astype(float), shifts[2]),
                       bias[head,:t].astype(float), None)
        else:
            operand = s64  # No representative accessed by all-selected queries.
        stream = tags[logical[head]]
        ids = sample_rows(c["base"], stream, sparse)
        inv = np.argsort(engine[logical[head]])
        if real:
            capture = OLD_REAL[TARGETS.index(tuple(map(int,name.split("-"))))]
            o.require(ids.tolist() == capture["sample"], "sample mismatch")
        dense = o.dense(q[ids], k[inv], v[inv])[::3]
        for mode, mask in routes(c["base"], scores, sparse).items():
            if mode not in modes:
                continue
            bits(mask, read(mode, "?", (h,t,t))[head])
            skip = o.complement(mask)
            bits(o.complement_words(mask), read(mode+".bits","<u4",(h,t,(t+31)//32))[head])
            out, ls = output[mode]
            got = out[ids,head], ls[head,ids]
            def spark(data, reps):
                return grouped(*data, ids, mask, o.spark, skip, reps)
            ref = spark(restored, operand)
            groups = {tag:stream[ids] == tag for tag in np.unique(stream[ids])}
            def compare(step, result, reference, gate=False):
                for tag, g in groups.items():
                    stats = measure(result[0][g], reference[0][g], result[1][g], reference[1][g])
                    kind = "real" if real else "synthetic"
                    if name == "zero" or (name == "boundary" and head == 7):
                        kind = "zero" if name == "zero" else "subnormal"
                    status = ("pass" if stats[-1] else "fail") if gate else "observe"
                    numeric.writerow([name,head,mode,kind,tag,g.sum(),step,*stats[:-1],status])
            compare("GPU_vs_C", got, ref, True)
            if name == "ks_only" and mode == "single":
                o.require(not semantic and not shifts[2].any() and ks[head,:t].any(), "isolated KS")
                wrong = (kv[0,head,:t].astype(float), *operand[1:])
                _, wrong_lse = spark(restored, wrong)
                gap = np.max(abs(wrong_lse-ref[1]))
                print("KS omission maximum LSE error", gap)
                o.require(gap > .01, "ineffective KS control")
            if mode != "p20" and name not in ("boundary","anchor","ks_only","dominance"):
                continue
            original = spark((q,k,v), s64)
            middle = spark(restored, s64)
            compare("B_vs_A", original, dense)
            compare("QKV_round", middle, original)
            compare("Summary_round", ref, middle)
            if name == "anchor":
                for left,right in zip(original,dense):
                    np.testing.assert_allclose(left,right,atol=1e-11,rtol=0)
            if mode == "p20" or name == "boundary":
                split.writerow([name,head,mode,len(ids),*rounding(*restored,operand,mask,ids,ref,got)])
            if real:
                masked = grouped(q,k,v,ids,mask,o.masked)
                video = groups["video"]
                sink = ids >= sparse//T*T
                groups["pure_video"] = video & ~sink
                groups["mixed_video"] = video & sink
                o.require([g.sum() for g in (video,groups["pure_video"],groups["mixed_video"])] == [9,7,2],
                          "video split")
                for tag,g in groups.items():
                    def metric(z):
                        return measure(z[0][g], dense[0][g], z[1][g], dense[1][g])[:5]
                    mask_metrics, spark_metrics = metric(masked), metric(original)
                    mass = np.exp(np.minimum(0., masked[1][g]-dense[1][g])).mean()
                    quality.writerow([*name.split("-"),tag,g.sum(),*mask_metrics,*spark_metrics,mass])
                compare("GPU_strata", got, ref, True)
    print("checked",name,flush=True)


if __name__ == "__main__":
    batch = sys.argv[1]
    files = []
    def writer(name, fields):
        f = open(f"{batch}-{name}.csv","w",newline="")
        files.append(f)
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields.split())
        return w
    writers = [writer("error","case head mode kind tag rows step rel cos abs peak lse status"),
               writer("quality","step block head tag rows mask_rel mask_cos mask_abs mask_peak mask_lse "
                                "spark_rel spark_cos spark_abs spark_peak spark_lse selected"),
               writer("rounding","case head mode rows ref exact summary both gpu residual"),
               writer("coverage","case n h modes checked bit_equal padding")]
    cases = json.loads(Path(batch+".json").read_text()) if batch in ("controls","pair") else CASES_META
    for case in cases:
        if ("-" in case["name"]) == (batch == "real"):
            check(case,*writers)
    for f in files:
        f.close()
