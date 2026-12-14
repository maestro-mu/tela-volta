"""Reconstruct groups on sweet. Only export aggregate rows and small synthetic outputs."""
import csv
import json
import os
from pathlib import Path

import numpy as np
import oracle as o
from compare import grouped, sample_rows
from compare_scaled import bits, read_gpu, rounding
from fixtures_scaled import CASES, open_array

from acceptance import assess
from boundaries import as_float, rn_bits
import controls


PRIOR = Path(os.environ["D"])
PRIVATE = Path("references")


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, records):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def evaluate(key, got, ref, details):
    actual, lse = got
    output, expected = ref
    # All structural checks precede acceptance. Any violation aborts the run.
    result, rounded = assess(actual, output, lse, expected, structure_ok=True)
    o.require(result["kind"] != "E", key)
    o.require(as_float(rn_bits(result["peak"])) == result["rn_peak"], "peak RN32")
    o.require((np.abs(output) > 2.**-150).sum() == result["rn_nz"], "RN zero count")
    np.savez(PRIVATE/(key+".npz"), reference=output, rounded=rounded, expected=expected)
    if key.startswith(("edge.2.", "zero.", "tiny.", "unit.", "control.")):
        # Store the complete synthetic R and RN32 in a lossless compact form.
        o.require(not output[:, 1:].view("u8").any(), "nonzero tail")
        first = output[:, 0]
        starts = np.r_[0, np.flatnonzero(first[1:].view("u8") != first[:-1].view("u8"))+1]
        details[key] = [dict(rows=int(stop-start), reference_hex=float(first[start]).hex(),
                             rn32_bits=int(rounded[start, 0].view("u4")))
                        for start, stop in zip(starts, [*starts[1:], len(first)])]
    return result


def operands(root, mode, n, h, head, keep, sparse, policy="normal"):
    t = (n+63)//64
    w = (t+15)//16*16
    prefix = f"D.{mode}.{policy}."

    def load(key, dtype, *shape):
        return open_array(root/(prefix+key), dtype, shape)

    scores = load("scores", "f4", h, t, t)[head]
    mask = o.select(scores, sparse//64, keep)
    count = load("count", "i4", h, t)[head]
    ids = load("ids", "i4", h, t, t)[head]
    bits(count, mask.sum(1).astype("i4"))
    bits(ids[np.arange(t) < count[:, None]], np.nonzero(mask)[1].astype("i4"))
    bits(load("bits", "u4", h, t, (t+31)//32)[head], o.complement_words(mask))

    half = load("actual", "f2", 3, t*64, h, 128)
    ex = load("shifts", "i4", 2*n*h+h)
    owner = int(ex[head:2*n*h:h].any())
    bits(load("owners", "u4", 2, h)[:, head], np.array([1-owner, owner], "u4")*t)
    data = []
    for i in range(3):
        shift = ex[i*n*h+head:(i+1)*n*h:h, None]
        data.append(np.ldexp(half[i, :n, head].astype(float), shift))
    kh, vh = load("kv", "f2", 2, h, w, 128)[:, head, :t]
    ks = load("ks", "i4", h, w)[head, :t, None]
    bias = load("bias", "f4", h, w)[head, :t]
    reps = (np.ldexp(kh.astype(float), ks), np.ldexp(vh.astype(float), ex[2*n*h+head]),
            bias.astype(float), None)
    return data, mask, reps


def retained(c, details):
    name, n, h, sparse, base = (c[k] for k in ("name", "n", "h", "sparse", "base"))
    root = PRIOR/"data"/name
    real = "-" in name
    t, sink = (n+63)//64, sparse//64
    mode = "p20" if sink >= 2 else "all"
    keep = min(sink-1, max(1, round(float(np.float32(.2))*sink))) if sink >= 2 else sink
    logical = np.load(root/"logical.npy")
    tags = o.layout(CASES[base][1])[0] if base else np.repeat("video", n)
    out, ls = read_gpu(root, "D."+mode, n, h, t)
    for head in range(h):
        stream = tags[logical[head]]
        ids = sample_rows(base, stream, sparse)
        groups = {tag: stream[ids] == tag for tag in np.unique(stream[ids])}
        data, mask, reps = operands(root, mode, n, h, head, keep, sparse)
        ref = grouped(*data, ids, mask, o.spark, o.complement(mask), reps)
        pairs = {"D_oracle": ((out[ids, head], ls[head, ids]), ref)}
        if real:
            groups["pure_video"] = groups["video"] & (ids < sink*64)
            groups["mixed_video"] = groups["video"] & (ids >= sink*64)
            full = o.dense(data[0][ids], *data[1:])[::3]
            a, b = read_gpu(root, "D.all", n, h, t)
            y = open_array(root/"dense", "f4", (n*129,))
            pairs["all_oracle"] = ((a[ids, head], b[head, ids]), full)
            pairs["dense_oracle"] = ((y[:n*128].reshape(n, 128)[ids], y[n*128:][ids]), full)
        for step, (got, ref) in pairs.items():
            for tag, group in groups.items():
                key = f"{name}.{head}.{tag}.{step}"
                values = [tuple(x[group] for x in pair) for pair in (got, ref)]
                yield dict(case=name, head=head, tag=tag, rows=int(group.sum()), step=step,
                           **evaluate(key, *values, details))


def limits(details):
    for name in ("tiny", "unit"):
        root = PRIOR/"data"/name
        q, k, v = open_array(root/"fp", "f4", (3, 129, 128)).astype(float)
        anchor, scores = o.routing(q, k, 129)
        sk, sv, bias, _ = o.summarize(anchor, k, v)
        for path, mode in [("A", "p20"), ("D", "p20"), ("D", "all")]:
            mask = o.select(scores, 2, 1 if mode == "p20" else 2)
            ref = grouped(q, k, v, np.arange(129), mask, o.spark, o.complement(mask),
                          (sk, sv, bias.astype("f4"), None))
            y, lse = read_gpu(root, path+"."+mode, 129, 1, 3)
            key = f"{name}.{path}.{mode}"
            yield dict(case=name, path=path, mode=mode,
                       **evaluate(key, (y[:, 0], lse[0]), ref, details))


def control(name, mode, details):
    root = Path("data")/name
    keep = 1 if mode == "p20" else 2
    data, mask, reps = operands(root, mode, 129, 1, 0, keep, 129)
    x = controls.fixture(name)
    bits(open_array(root/"fp", "f4", x.shape), x)
    bits(np.stack(data), x.astype(float))
    anchor, scores = o.routing(*data[:2], 129)
    bits(mask, o.select(scores, 2, keep))
    sk, sv, b, _ = o.summarize(anchor, *data[1:])
    # The only representative consumed by p20 is the second, constant tile.
    used = (~mask).any(0)
    for actual, expected in zip(reps[:3], (sk, sv, b.astype("f4").astype(float))):
        bits(actual[used], expected[used])
    ids = np.arange(129)
    ref = grouped(*data, ids, mask, o.spark, o.complement(mask), reps)
    y, lse = read_gpu(root, "D."+mode, 129, 1, 3)
    got = y[:, 0], lse[0]
    key = f"control.{name}.{mode}"
    metrics = evaluate(key, got, ref, details)
    terms = rounding(*data, reps, mask, ids, ref, got)
    exact, summary, both, gpu, residual = np.sqrt(np.array(terms[1:])/terms[0])
    return dict(case=name, mode=mode, **metrics, exact_p16=exact, summary_p16=summary,
                both_p16=both, gpu_rel=gpu, residual=residual)


def policies():
    for action, base in [("dump", Path(".")), ("check", Path("plain"))]:
        for row in table(base/"numeric.csv"):
            name, mode, policy = (row[k] for k in ("case", "mode", "policy"))
            root = base/"data"/name
            bits(open_array(root/"fp", "f4", (3, 129, 128)), controls.fixture(name))
            got = read_gpu(root, "D."+mode, 129, 1, 3, policy)
            normal = read_gpu(Path("data")/name, "D."+mode, 129, 1, 3)
            if int(row["admission"]):
                o.require(all(np.isnan(x).all() for x in got), "rejected output")
                outcome = "invalidated"
            else:
                for actual, expected in zip(got, normal):
                    bits(actual, expected)
                outcome = "bit_exact"
            yield dict(action=action, **{k: v for k, v in row.items() if not k.endswith("_ms")},
                       output=outcome)


if __name__ == "__main__":
    o.require(not Path.cwd().resolve().is_relative_to(PRIOR.resolve())
              and not Path("data").is_symlink(), "use a private E-0 working directory")
    PRIVATE.mkdir(exist_ok=True)
    details = {}
    write("policy.csv", list(policies()))
    write("attention.csv", [control(n, m, details) for n in controls.CASES for m in controls.MODES])
    write("limits.csv", list(limits(details)))
    records = []
    for case in json.loads((PRIOR/"manifest.json").read_text()):
        if not case.get("stats"):
            records.extend(retained(case, details))
            print(case["name"], len(records), flush=True)
    write("reassessment.csv", records)
    Path("references.json").write_text(json.dumps(details, indent=2, allow_nan=False)+"\n")
