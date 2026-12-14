"""Run with run.sh under the common lock. Export aggregates only."""
import csv
import filecmp
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import controls
import oracle as o
from acceptance import assess
from compare import grouped, sample_rows
from compare_scaled import bits, read_gpu
from fixtures_scaled import CASES
from reassess import operands, write

D, A = [Path(os.environ[k]) for k in ("D", "A")]
DATA = Path("data")
OUT = Path("export")
ALL = ("k0", "k8", "k12", "k14", "k15", "fp32")
MAIN = ("k0", "k14", "k15", "fp32")
POLICY = controls.POLICIES
COLS = "case path mode policy admission warnings fast semantic qk_budget conversion ks_budget exact merge".split()


def invoke(variant, jobs):
    result = subprocess.run(["./"+variant], input="".join(x+"\n" for x in jobs),
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        raise RuntimeError((variant, result.stderr[-500:]))
    rows = list(csv.DictReader(result.stdout.splitlines()))
    assert len(rows) == len(jobs)*(3 if variant == "dense" else 1)
    return rows


def identical(x, y):
    if not filecmp.cmp(x, y, shallow=False):
        raise AssertionError((x, y))


def same(x, y):
    return x.shape == y.shape and np.array_equal(x.view("u4"), y.view("u4"))


def reference(key):
    with np.load(A/"references"/(key+".npz")) as raw:
        return raw["reference"], raw["expected"]


def evaluate(y, ls, ref):
    d, _ = assess(y, *ref[:1], ls, ref[1], structure_ok=True)
    assert d["kind"] != "E"
    return d


def policy(variant, row, got, baseline, action):
    rejected = int(row["admission"]) != 0
    if rejected:
        assert all(np.isnan(v).all() for v in got)
    else:
        for v, normal in zip(got, baseline):
            bits(v, normal)
    return dict(variant=variant, action=action, **{c: row.get(c, "") for c in COLS},
                result="invalidated" if rejected else "bit_exact")


def files(name, extra=()):
    root = DATA/name
    root.mkdir(exist_ok=True)
    for key in ("description", "fp", *extra):
        source = D/"data"/name/key
        if (root/key).exists():
            identical(root/key, source)
        else:
            (root/key).symlink_to(source)
    return root


def check_dump(root, prior, prefix, variant):
    # All fields used by the oracle, including the sparse partition and ownership.
    for field in "actual shifts owners kv ks bias scores count ids bits raw offset".split():
        identical(root/(prefix+field), prior/(prefix+field))
    identical(root/(prefix+"lse"), prior/(prefix+"lse"))
    if variant == "k0":
        identical(root/(prefix+"out"), prior/(prefix+"out"))


def controls_and_limits():
    metrics, decisions, limits = [], [], []
    for name in controls.CASES:
        root = DATA/name
        root.mkdir(exist_ok=True)
        (root/"description").write_text("129 1 129\n")
        controls.fixture(name).tofile(root/"fp")
        identical(root/"fp", A/root/"fp")
    for row in invoke("dense", list(controls.CASES)):
        name, pol = row["case"], row["policy"]
        row.update(path="Dense", mode="all")

        def dense(p):
            x = np.fromfile(DATA/name/("dense."+p), "<f4")
            return x[:129*128].reshape(129, 128), x[129*128:]

        got = dense(pol)
        decisions.append(policy("dense", row, got, dense("normal"), "check"))
        if pol == "normal":
            x = controls.fixture(name).astype(float)
            ref = o.dense(*x)[::3]
            metrics.append(control_row("dense", name, "all", got, ref))

    for variant in ALL:
        for action in ("dump", "check"):
            jobs = [f"{n} {m} {p} {action} D 1" for n in controls.CASES
                    for m in controls.MODES for p in POLICY]
            for row in invoke(variant, jobs):
                name, mode, pol = (row[k] for k in ("case", "mode", "policy"))
                root = DATA/name
                prior = (A if action == "dump" else A/"plain")/root
                key = "D."+mode
                got = read_gpu(root, key, 129, 1, 3, pol)
                baseline = read_gpu(root, key, 129, 1, 3)
                decisions.append(policy(variant, row, got, baseline, action))
                prefix = key+"."+pol+"."
                if action == "dump":
                    for field in "actual shifts owners kv ks bias scores count ids bits".split():
                        identical(root/(prefix+field), prior/(prefix+field))
                if variant == "k0":
                    for field in ("out", "lse"):
                        identical(root/(prefix+field), prior/(prefix+field))
                if pol == "normal":
                    identical(root/(prefix+"lse"), prior/(prefix+"lse"))
                    if action == "check":
                        ref = reference(f"control.{name}.{mode}")
                        metrics.append(control_row(variant, name, mode, (got[0][:, 0], got[1][0]), ref))
        for name in ("tiny", "unit"):
            files(name, ("kv64", "bias64", "p20", "p20.bits"))
        for row in invoke(variant, (D/"limits.jobs").read_text().splitlines()):
            name, path, mode, pol = (row[k] for k in ("case", "path", "mode", "policy"))
            key = path+"."+mode
            root = DATA/name
            got = read_gpu(root, key, 129, 1, 3, pol)
            baseline = read_gpu(root, key, 129, 1, 3)
            decisions.append(policy(variant, row, got, baseline, "limit"))
            if pol == "normal":
                prefix = key+".normal."
                identical(root/(prefix+"lse"), D/root/(prefix+"lse"))
                if variant == "k0":
                    identical(root/(prefix+"out"), D/root/(prefix+"out"))
                limits.append(dict(variant=variant, case=name, path=path, mode=mode,
                                   **evaluate(got[0][:, 0], got[1][0], reference(name+"."+key))))
        print(variant, "controls and limits", flush=True)
    write(OUT/"attention.csv", metrics)
    write(OUT/"policy.csv", decisions)
    write(OUT/"limits.csv", limits)


def control_row(variant, name, mode, got, ref):
    y, ls = got
    assert not y[:, 1:].any()
    return dict(variant=variant, case=name, mode=mode, y0=y[0, 0], y128=y[-1, 0],
                ln0=ls[0], ln128=ls[-1], ref0=ref[0][0, 0], ref128=ref[0][-1, 0],
                **evaluate(y, ls, ref))


def corpus():
    records = json.loads((D/"manifest.json").read_text())
    metrics, decisions = [], []
    for variant in MAIN:
        for c in records:
            name, n, h, sparse, base = (c[k] for k in ("name", "n", "h", "sparse", "base"))
            root = files(name)
            prior = D/root
            if c.get("stats"):
                invoke(variant, [f"{name} p20 normal stats D 1"])
                for f in ("raw", "offset", "means", "pool", "anchor"):
                    identical(root/("D.p20.normal."+f), prior/("D.p20.normal."+f))
                continue
            real = "-" in name
            t, sink = (n+63)//64, sparse//64
            logical = np.load(prior/"logical.npy")
            tags = o.layout(CASES[base][1])[0] if base else np.repeat("video", n)
            modes = ("p20", "all") if real else ("p20" if sink >= 2 else "all",)
            jobs = [f"{name} {m} "+p+(" dump" if p == "normal" and m == modes[0] else " check")+" D 1"
                    for m in modes for p in (POLICY if real or h < 56 else ("normal",))]
            for row in invoke(variant, jobs):
                m, pol = row["mode"], row["policy"]
                key = "D."+m
                got = read_gpu(root, key, n, h, t, pol)
                if pol != "normal":
                    decisions.append(policy(variant, row, got, read_gpu(root, key, n, h, t), "corpus"))
                    if real and variant == "k0":
                        for x, y in zip(got, read_gpu(prior, key, n, h, t, pol)):
                            bits(x, y)
                    continue
                assert row["admission"] == "0"
                if m == modes[0]:
                    check_dump(root, prior, key+".normal.", variant)
                previous = read_gpu(prior, key, n, h, t)
                bits(got[1], previous[1])
                unchanged = same(got[0], previous[0])
                assert variant != "k0" or unchanged
                for head in range(h):
                    stream = tags[logical[head]]
                    ids = sample_rows(base, stream, sparse)
                    groups = {tag: stream[ids] == tag for tag in np.unique(stream[ids])}
                    if real:
                        groups["pure_video"] = groups["video"] & (ids < sink*64)
                        groups["mixed_video"] = groups["video"] & (ids >= sink*64)
                    step = "all_oracle" if real and m == "all" else "D_oracle"
                    for tag, mask in groups.items():
                        idx = ids[mask]
                        ref = reference(f"{name}.{head}.{tag}.{step}")
                        y = got[0][idx, head]
                        metrics.append(dict(variant=variant, case=name, head=head, tag=tag, step=step,
                                            rows=len(idx), all_bits=int(unchanged),
                                            changed=int(np.count_nonzero(y.view("u4") != previous[0][idx, head].view("u4"))),
                                            **evaluate(y, got[1][head, idx], ref)))
                del got, previous
            print(variant, name, len(metrics), flush=True)
        write(OUT/"corpus.csv", metrics)
        write(OUT/"corpus-policy.csv", decisions)


if __name__ == "__main__":
    assert not DATA.is_symlink() and Path.cwd() not in (A, D)
    if sys.argv[1] == "numeric":
        controls_and_limits()
    elif sys.argv[1] == "corpus":
        corpus()
    elif sys.argv[1] == "sweep":
        from sweep import run
        run()
    else:
        raise ValueError(sys.argv)
