"""Freeze all synthetic status expectations before launching the bench."""
import csv
import json
from pathlib import Path
import numpy as np
import oracle as o
from fixtures_scaled import DATA, D, PERF, representative_shift

POLICIES = ("normal", "diagnostic", "strict")
# name: (fatal bits, quality bits). Bound overflow becomes fatal in strict.
EXPECT = {
    "ok": (0, 0), "bad_exp": (1, 0), "bad_ks": (1, 0),
    "nan_q": (4, 0), "inf_k": (4, 0), "neg_inf_v": (4, 0),
    "inf_sk": (4, 0), "nan_sv": (4, 0), "inf_bias": (4, 0),
    "bias_range": (32, 0), "v_tiny": (0, 16), "sv_tiny": (0, 16),
    "v_round": (0, 64), "sv_round": (0, 64), "sk_round": (0, 64),
    "p_exact": (0, 64), "p_summary": (0, 64), "score": (32, 64),
    "summary_score": (32, 64), "restore": (32, 0), "pv": (32, 0),
    "lse": (32, 0), "nanlse": (32, 0), "retry": (4, 64),
}


def expected(name, policy, rep):
    fatal, quality = EXPECT[name] if rep == 0 else (0, 0)
    if policy == "strict":
        return fatal | (0 if name in ("score", "summary_score") else quality), 0
    return fatal, quality if policy == "diagnostic" else 0


def fault(name):
    root = DATA/("test_"+name)
    root.mkdir(exist_ok=True)
    use_summary = name in ("bad_ks", "inf_sk", "nan_sv", "inf_bias", "bias_range",
                           "sv_tiny", "sv_round", "sk_round", "p_summary", "summary_score")
    n = 129 if use_summary else 2
    t = (n+63)//64
    x = np.zeros((3, n, D), "<f4")
    q, k, v = x
    v[:, 0] = .25
    if name == "nan_q" or name == "retry":
        q[0, 0] = np.nan
    if name == "inf_k":
        k[0, 0] = np.inf
    if name == "neg_inf_v":
        v[0, 0] = -np.inf
    if name == "v_tiny":
        v[0, 1] = 2**-30
    if name in ("v_round", "retry"):
        v[0, 0] = 1024.1
    if name == "restore":
        v[0, 0] = 64
    if name == "p_exact":
        q[:, 0], k[0, 0], v[:, 0] = 2**-9, 32, (16384, -16384)
    if name == "p_summary":
        v[:, 0] = 16384
    if name == "score":
        q[:, 0] = k[:, 0] = 2.**70
    if name == "summary_score":
        q[:, 0] = 2.**70
    if name == "sk_round":
        q[:, 0] = 1
    mask = np.ones((t, t), bool)
    if use_summary:
        mask[:, 1] = False
    mask.tofile(root/"test")
    o.complement_words(mask).tofile(root/"test.bits")
    (root/"description").write_text(f"{n} 1 test\n")
    x.tofile(root/"fp")
    clean = np.where(np.isfinite(x), x, 0.)
    exp = np.zeros(2*n+1+16, "<i4")
    exp[:2*n+1] = np.concatenate([o.operand(z, i < 2)[1].ravel() for i, z in enumerate(clean)])
    if use_summary:
        sk, sv, b, _ = o.summarize(q.mean(0), k, v)
        if name == "inf_sk":
            sk[1, 0] = np.inf
        if name == "nan_sv":
            sv[1, 0] = np.nan
        if name == "inf_bias":
            b[1] = -np.inf
        if name == "bias_range":
            b[1] = 1e100
        if name == "sv_tiny":
            sv[1, 0] = 2**-30
        if name == "sv_round":
            sv[1, 0] = 64.01
        if name == "sk_round":
            sk[1, 0] = 1024.4
        if name == "summary_score":
            sk[1, 0] = 2.**70
        exp[2*n+1:][:t] = representative_shift(np.where(np.isfinite(sk), sk, 0.))
        np.pad(np.stack((sk, sv)), ((0, 0), (0, 16-t), (0, 0)), constant_values=np.nan).tofile(root/"kv64")
        np.pad(b, (0, 16-t), constant_values=np.nan).tofile(root/"bias64")
    if name == "bad_ks":
        exp[2*n+2] = 2000000000
    if name == "bad_exp":
        exp[0] = -2147483648
    exp.tofile(root/"expected")
    if name == "retry":
        clean[2, :, 0] = .25
        clean.tofile(root/"retry")
        np.zeros_like(exp).tofile(root/"retry_exp")
    return name if name in ("restore", "pv", "lse", "nanlse", "retry") else "check"


def jobs():
    with open("policy.jobs", "w") as f, open("sanitize.jobs", "w") as san:
        print("boundary single normal check 1\nboundary single diagnostic check 1\n65 single normal check 1", file=san)
        for name in EXPECT:
            action = fault(name)
            for p in POLICIES:
                line = f"test_{name} test {p} {action} 1"
                print(line, file=f)
                if p == "diagnostic" and name in ("retry", "score", "bad_exp"):
                    print(line, file=san)
    with open("numeric.jobs", "w") as f:
        for c in json.loads(Path("cases.json").read_text()):
            name = c["name"]
            real = "-" in name
            modes = c["modes"]
            for i, mode in enumerate(modes):
                dump = i == next((j for j, x in enumerate(modes) if x != "all"), 0)
                print(name, mode, "normal", "dump" if dump else "check", 1, file=f)
                if real or name == "boundary":
                    for p in POLICIES[1:]:
                        print(name, mode, p, "check", 1, file=f)
    with open("bench.jobs", "w") as f:
        for name in PERF:
            for p in POLICIES if name in ("mixed", "clean") else ["normal"]:
                print(name, "p20", p, "time", 11, file=f)


def check():
    records = list(csv.DictReader(open("policy.csv")))
    need = {(k, p, r) for k in EXPECT for p in POLICIES for r in range(1+(k == "retry"))}
    bad = []
    for row in records:
        name, policy, rep = row["case"][5:], row["policy"], int(row["rep"])
        need.remove((name, policy, rep))
        want = expected(name, policy, rep)
        got = int(row["admission"]), int(row["warnings"])
        if want != got:
            bad.append((name, policy, rep, want, got))
        root = DATA/row["case"]
        n = int((root/"description").read_text().split()[0])
        prefix = str(root/("test."+policy+(".repeat" if rep else "")))
        out = np.fromfile(prefix+".out", "<f4").reshape(-1, D)
        lse = np.fromfile(prefix+".lse", "<f4")
        o.require((out[n:].view("u4") == 0xffffffff).all(), "padding")
        pred = np.isnan if got[0] else np.isfinite
        o.require(pred(out[:n]).all() and pred(lse).all(), "poison")
        if rep:
            o.require((out[:n, 0] == .25).all() and not out[:n, 1:].any(), "retry output")
    print("policy comparisons", len(records), "missing", need, "mismatch", bad)
    o.require(not need and not bad, "policy gate")


if __name__ == "__main__":
    import sys
    check() if "check" in sys.argv else jobs()
