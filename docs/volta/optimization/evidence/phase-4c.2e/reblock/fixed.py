"""Run immutable k15 on retained inputs. Only scalar metrics cross the export boundary."""
import csv
from decimal import localcontext
import os
from pathlib import Path
import numpy as np
import tests as t
import sweep
import challenge
from precision import fill

hp = Path(os.environ["HP"])
b = Path(os.environ["B"])
t.MAIN = t.ALL = ("k15",)


def prior(file):
    with (hp/"export"/(file+".csv")).open() as f:
        return list(csv.DictReader(f))


def wide():
    jobs = []
    for i, (kind, e, v, m) in enumerate(sweep.cases()):
        root = t.DATA/f"sweep_{i}"
        root.mkdir(exist_ok=True)
        (root/"description").write_text("129 1 129\n")
        sweep.fixture(kind, e, v).tofile(root/"fp")
        t.identical(root/"fp", b/root/"fp")
        jobs.append(f"sweep_{i} {m} normal dump D 1")
    oracle = prior("oracle")
    base = {r["name"]: r for r in prior("wide") if r["variant"] == "k15"}
    results = []
    for i, row in enumerate(t.invoke("k15", jobs)):
        name, m = row["case"], row["mode"]
        assert row["admission"] == row["warnings"] == "0"
        root, prefix = t.DATA/name, f"D.{m}.normal."
        for field in "actual shifts owners kv ks bias scores count ids bits lse".split():
            t.identical(root/(prefix+field), b/root/(prefix+field))
        t.identical(root/(prefix+"out"), b/root/"probe.out")
        y, ls = t.read_gpu(root, "D."+m, 129, 1, 3)
        rows = sorted((r for r in oracle if r["name"] == name), key=lambda r: int(r["row"]))
        assert [int(r["row"]) for r in rows] == [0, 64, 128]

        def ref(a, l):
            return fill([float(r[a]) for r in rows]), np.repeat([float(r[l]) for r in rows], [64, 64, 1])

        got = t.evaluate(y[:, 0], ls[0], ref("reference", "lse"))
        fixed = t.evaluate(y[:, 0], ls[0], ref("fixed", "fixed_lse"))
        if i < 334:
            old = base[name]
            results.append(dict(name=name, previous=old["new"], current=got["new"],
                                fixed=fixed["new"], floor=old["floor"], fixed_floor=old["fixed_floor"],
                                classification=old["codes"], bit_exact=1))
            assert got["new"] == old["new"] and fixed["new"] == old["fixed"]
    assert len(results) == 334 and sum(x["current"] == "fail" for x in results) == 123
    t.write(t.OUT/"wide.csv", results)


def extra():
    results = []
    for r in prior("challenge"):
        if r["method"] != "k15":
            continue
        root, m, path, ref, ln = challenge.fixture(r["case"], int(r["exp"]))
        for field in (["fp"] if path == "D" else ["fp", m, m+".bits", "kv64", "bias64"]):
            t.identical(root/field, hp/root/field)
        row, = t.invoke("k15", [f"{root.name} {m} normal check {path} 1"])
        assert row["admission"] == "0"
        y, ls = t.read_gpu(root, path+"."+m, len(ref), 1, (len(ref)+63)//64)
        result = t.evaluate(y[:, 0], ls[0], (ref, ln))
        assert result["new"] == r["new"] and float(r["y"]) == float(y[0, 0, 0])
        assert float(r["y1"]) == float(y[0, 0, 1])
        for key in ("kind","out_nz","absolute","lse","rel","cos"):
            assert ("" if result[key] is None else str(result[key])) == r[key], (key, r)
        results.append(dict(case=root.name, previous=r["new"], floor=r["floor"], **result))
    assert len(results) == 14
    t.write(t.OUT/"extra.csv", results)


if __name__ == "__main__":
    with localcontext() as ctx:
        ctx.prec = 150
        wide()
        extra()
    t.controls_and_limits()
    t.corpus()
