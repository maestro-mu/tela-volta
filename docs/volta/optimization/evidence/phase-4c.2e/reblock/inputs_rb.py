"""Reconstruct engine order without changing any retained input."""
from pathlib import Path
import os
import numpy as np
from fixtures_scaled import CASES, real, TARGETS
from compare_scaled import bits
import oracle as o

D = Path(os.environ["D"])
PREV = Path(os.environ["PREV"])


def save(name, a, sparse, table):
    root = Path("data")/name
    root.mkdir(exist_ok=True)
    assert not root.is_symlink() and not (root/"fp").is_symlink()
    _, n, h, d = a.shape
    assert d == 128 and len(table) == n and a.dtype == np.float32
    (root/"description").write_text(f"{n} {h} {sparse}\n")
    np.asarray(table, "i4").tofile(root/"table")
    a.tofile(root/"fp")
    return root


def prepare():
    rng = np.random.default_rng(7042)
    for name, s, h in [("zero_rb", 133, 2), ("const_rb", 257, 1), ("low_rb", 1025, 2),
                       ("span_rb", 511, 2), ("odd_rb", 1121, 3), ("tie_rb", 192, 1),
                       ("bad_rb", 129, 1), ("inf_rb", 129, 1), ("one_rb", 65, 1)]:
        x = rng.normal(0, .3, (3, s+19, h, 128)).astype('f')
        if name.startswith("zero"):
            x.fill(0.)
        elif name.startswith("const"):
            x.fill(.75)
        elif name.startswith("low"):
            x[:2, :, :, 4:] = 0
        elif name.startswith("tie"):
            x[1] = np.arange(s+19)[:, None, None] % 3
        elif name.startswith("span"):
            x[0, :, 1] *= 2.**30
            x[1, :, 1] *= 2.**-30
            x[2, :, 1] *= 2.**10
        elif name.startswith("bad"):
            x[0] = np.nan
        elif name.startswith("inf"):
            x[1] = np.inf
        save(name, x, s, rng.permutation(s+19))

    for target in TARGETS:
        name, staged, logical = real(target)
        tags, engine, order, s = o.layout(CASES["full"][1])
        n = len(tags)
        raw = np.fromfile(PREV/"private"/(name+".fp32"), "f4").reshape(3, n, 1, 128)
        bits(raw[:, engine[logical[0]], 0], staged[0])
        prior = D/"data"/name
        bits(np.fromfile(prior/"fp", "f4").reshape(3, n, 128), staged[0])
        assert np.array_equal(logical, np.load(prior/"logical.npy"))
        assert np.array_equal(logical[0, s:], order[s:])
        save("rb_"+name, raw, s, engine[order])

    prior = D/"data/full"
    n, h, s = map(int, (prior/"description").read_text().split())
    staged = np.memmap(prior/"fp", "f4", "r", shape=(3, n, h, 128))
    logical = np.load(prior/"logical.npy")
    tags, engine, order, _ = o.layout(CASES["full"][1])
    raw = np.empty_like(staged, subok=False)
    for i in range(h):
        assert np.array_equal(np.sort(logical[i]), np.arange(n))
        raw[:, engine[logical[i]], i] = staged[:, :, i]
    root = save("bench", raw, s, engine[order])
    np.argsort(order)[logical[:, :s]].astype("i4").tofile(root/"fixed")
    # The inherited profiler expects these synthetic filenames.
    for name in ("full", "forced"):
        path = Path("data")/name
        n = int((path/"description").read_text().split()[0])
        np.arange(n, dtype="i4").tofile(path/"table")


if __name__ == "__main__":
    prepare()
