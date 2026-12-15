"""Read-only audit of published Phase 4C.3 measurements. Python 3.10+."""
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "phase-4c.2f"


def rows(name, base=HERE):
    with (base / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load(name):
    return json.loads((HERE / (name + ".json")).read_text(encoding="utf-8"))


def same(rows1, rows2):
    for a, b in zip(rows1, rows2, strict=True):
        assert all(a[k] == b[k] for k in a), (a, b)


def numerical():
    fixed = rows("numeric")
    same(fixed, rows("corpus", PREV))
    assert len(fixed) == 2060 and all(r["new"] == "pass" for r in fixed)
    assert len({(r["case"],r["head"],r["tag"],r["step"]) for r in fixed}) == len(fixed)
    real = [r for r in fixed if "-" in r["case"]]
    assert len(fixed) - len(real) == 1628
    for step in ("D_oracle","all_oracle"):
        assert sum(r["step"] == step for r in real) == 216
    projected = rows("project")
    dense = rows("dense")
    assert len(projected) == len(dense) == 216
    assert all(r["new"] == "pass" for r in projected + dense)
    same(dense, rows("dense", PREV))
    same([{**r, "case":"rb_"+r["case"]} for r in projected],
         [{**r, "step":"D_oracle"} for r in rows("real-groups", PREV) if r["precision"]=="64"])
    fixed_policy = rows("numeric-policy")
    same(fixed_policy, rows("corpus-policy", PREV))
    assert len(fixed_policy) == 176
    policy = rows("project-policy")
    assert len(policy) == 72
    assert {r["case"] for r in policy} == {r["case"] for r in real}
    for case in {r["case"] for r in real}:
        assert {(r["policy"],r["admission"],r["warnings"],r["result"]) for r in policy if r["case"]==case} == {
            ("diagnostic","0","80","bit_exact"), ("strict","80","0","invalidated")}
    controls = rows("controls")
    ref = [{**r, "mode":"dense" if r["variant"]=="dense" else r["mode"]} for r in rows("attention", PREV)]
    same(controls, ref + [r for r in rows("limits", PREV) if r["path"]=="D"])
    assert len(controls)==22 and sum(r["new"]=="fail" for r in controls)==4
    assert all(r["new"]=="pass" for r in controls if r["mode"]!="dense")
    wide = rows("wide")
    same(wide, rows("wide", PREV))
    assert len(wide)==334 and all(r["bit_exact"]=="1" for r in wide)
    assert [sum(r[k]=="fail" for r in wide) for k in ("current","fixed")]==[123,124]
    extra = rows("extra")
    assert len(extra)==14 and sum(r["scope"]=="product-bits" for r in extra)==8
    for r, prev in zip(extra, rows("extra", PREV), strict=True):
        assert r["case"]==prev["case"] and r["result"]==prev["new"]=="fail"
    print("FP64 synthetic 1628, real 216 x 4, controls, policy and known failures match")


def timings():
    samples = rows("samples")
    assert len(samples)==88
    for mode in ("bench","rms"):
        group = [r for r in samples if r["mode"]==mode]
        assert [int(r["index"]) for r in group]==list(range(44))
        assert [int(r["hit"]) for r in group]==[0,0,1,1]*11
        fields = [k for k in group[0] if k.endswith("_ms")]
        for r in group:
            assert all(math.isfinite(float(r[k])) and float(r[k]) >= 0 for k in fields)
            assert abs(sum(float(r[k]) for k in fields[:7])-float(r["total_ms"])) < .003
        for hit in ("0","1","both"):
            subset = [r for r in group if hit=="both" or r["hit"]==hit]
            means = {k:statistics.mean(float(r[k]) for r in subset) for k in fields}
            p = 6987475582976 / means["attention_ms"] / 1e9
            print(mode, hit, " ".join(f"{k}={v:.4f}" for k,v in means.items()), f"P={p:.2f}")


def gates():
    mem = load("memory")
    assert mem["passed"] and len(mem["runs"])==2
    for r in mem["runs"]:
        assert r["exit_code"]==0 and not r["oom_killed"] and not r["orphan_count"]
        assert r["peak_swap_mb"]==0 and r["write_mb"] <= 2
    assert load("spills")["hot_spill_count"]==0
    obj = load("sparse-spills")
    assert len(obj["all"])==36 and not obj["spills"]
    assert all(not any(r[k] for k in ("stack","local","stl","ldl")) for r in obj["all"])
    checks = (HERE / "checks.log").read_text(encoding="utf-8")
    for x in ["100% tests passed, 0 tests failed out of 13","100% tests passed, 0 tests failed out of 5",
              "dense=100 miss=150 hit=150","spark_misses=150 spark_hits=150","reason=min_rows",
              "RMS and matrix RoPE, V bitwise ok","Dense both buffers bitwise equal",
              "permutation, map, O, LSE all bits identical","fixed-mask baseline identical"]:
        assert x in checks, x
    for x in ["memcheck","racecheck","synccheck","initcheck"]:
        assert x in checks
    assert checks.count("ERROR SUMMARY: 0 errors")>=3 and "RACECHECK SUMMARY: 0 hazards" in checks
    assert checks.count("e60092db71d5b92160b7b56f49738c7cbf7fc859480284dc9fd4f0467f50504f")==3
    assert "f97b7f3ced4a50563c93bc1fd0b4fa6373a9c4b81597c3f9533be41556c53d9e" in checks
    print("CPU, GPU, smoke, memory and static gates match")


def hashes():
    for line in (HERE / "evidence.sha256").read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((HERE/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()==digest, name
    print("LF-normalized manifest matches")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    numerical()
    timings()
    gates()
    hashes()
