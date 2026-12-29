"""Validate the full-length Eros controls and freeze all arguments before generation."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp

import numpy as np

import inputs
from analysis import stats, distance
from inputs import sha

HOME = Path.home()
OLD = HOME/"tela-phase4f1c"
BASE = HOME/"tela-phase0b-i16e.gm4RnLjo"
RED = HOME/"red-mug-20261218-145653.qF2l7JxN"
ORIG = OLD/"review/20261216-175225.RGf2UQ"
E = Path("source/docs/volta/optimization/evidence")
REF = E/"phase-4f.1c"
LAB = Path(__file__).resolve().parent
OUT = Path("evidence")
REVIEW = Path("review").resolve()
DATA = Path("data").resolve()
CASES = ("mug_dense", "mug_spark_cache", "boat_dense")
WEIGHTS = dict(W8=inputs.source, A=inputs.packed,
               B=HOME/"tela-phase0b.Xp4EBwjs/work/eros-v1-orthfix-w4-r32-phase0b.safetensors",
               I16E=BASE/"read/work/eros-v1-orthfix-i16e-r32.safetensors")
BOAT = OLD/"source/native/tests/fixtures/volta_t2va.txt"
TITLES = ["01_dense_w8", "02_dense_w4", "03_spark_cache_w8", "04_spark_cache_w4"]
B_FILE = "05_spark_cache_w4_phase0b"


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def arguments(case, method):
    assert case in CASES
    spark = case == CASES[1]
    scene = case.split("_")[0]
    a = inputs.args(scene, 8 if method == "W8" else 4, spark, False)
    a[a.index("--checkpoint")+1] = str(WEIGHTS[method])
    if scene == "boat":
        a[a.index("--prompt")+1] = "@"+str(BOAT)
    else:
        assert a[a.index("--prompt")+1].encode() == (inputs.fixture/"prompt.txt").read_bytes()
    return a


def sanitized(a):
    a = list(a)
    p = a.index("--prompt")+1
    if not a[p].startswith("@"):
        a[p] = "<UTF8 bytes from fixture/prompt.txt including final newline>"
    return a


def old_paths(case, method):
    if method == "B":
        assert case == CASES[1]
        return RED/(B_FILE+".mp4"), None
    name = TITLES[2*(case == CASES[1])+(method == "A")]
    scene = case.split("_")[0]
    movie = ORIG if scene == "mug" else ORIG/"boat/observed"
    return movie/(name+".mp4"), OLD/"private"/(scene+"_observed_"+name)


def check_run(folder, case):
    st, flags = stats(folder)
    a = st["inputs"]
    ref = read(REF/(case+"-stats.json"))["w8"]
    assert a == ref["inputs"] and len(a) == 21
    assert [x[0] for x in a] == ["text"]+["step_video"]*7+["step_audio"]*7+[
        "video", "audio", "cond_video", "noise_video", "noise_audio", "sigmas"]
    v, sound = int(a[15][1]), int(a[16][1])
    assert (v, sound) == (2903040, 15040)
    m = st["metrics"]
    rows = 30801 if case == CASES[2] else 30950
    assert m["rows"] == rows and m["audio_scale"] == 4
    assert m["spark_hits"] == m["spark_misses"] == (150 if case == CASES[1] else 0)
    post = folder/"post.f32"
    assert post.stat().st_size == 8*4*(v+sound) == 93378560
    data = np.memmap(post, "<f4", "r", shape=(8, v+sound))
    assert np.isfinite(data).all()
    ops = records(folder/"ops.csv")
    assert len(ops) == len(flags) == 7611
    for (step, block, name, chunk), row in zip(flags, ops, strict=True):
        assert (step, block, name) == (int(row["step"]), int(row["block"]), row["operation"])
        if name in ("fc1", "fc2"):
            want = int(a[0][1])//5120 if step < 0 else min(4096, rows-4096*chunk)
            assert int(row["rows"]) == want > 0
    return st, flags, data


def old_check(case):
    ref = read(REF/(case+"-stats.json"))
    y = []
    result = {}
    for method, key in (("W8", "w8"), ("A", "w4")):
        movie, folder = old_paths(case, method)
        st, flags, values = check_run(folder, case)
        assert st == ref[key]
        y.append(values)
        past = read(REF/(folder.name+".json"))
        assert sha(movie) == past["sha256"] == sha(ORIG/past["path"])
        result[method] = dict(movie=str(movie), folder=str(folder), binary=past["binary"],
            sha256=sha(movie), ops=sha(folder/"ops.csv"), post=st["post"], request=st["inputs"])
    rows = records(REF/(case+"-latent.csv"))
    assert len(rows) == 16
    for r in rows:
        sl = slice(2903040) if r["modality"] == "video" else slice(2903040, None)
        d = distance(y[1][int(r["step"]),sl], y[0][int(r["step"]),sl])
        for k in d:
            np.testing.assert_allclose(d[k], float(r[k]), rtol=1e-12, atol=1e-14)
    return result


def main():
    split = read(REF/"split.json")
    tests = read(E/"phase-0b-i16e/tests.json")
    build = read(OUT/"build.json")
    for key in ("build/tela", "build/libtela.so"):
        assert tests["binaries"][key] == build["hashes"][key] == sha(Path(key))
    sp.run(["diff", "--strip-trailing-cr", "-qr", "source/native", BASE/"repo/native"], check=True)
    for name, rev in tests["dependencies"].items():
        git = ["git", "-C", HOME/("tela-phase2c-"+name)]
        assert not sp.check_output(git+["status","--porcelain"])
        assert sp.check_output(git+["rev-parse","HEAD"], text=True).strip() == rev
    frozen = {}
    for f in ("models", "inputs"):
        for line in Path("log",f+".sha256").read_text().splitlines():
            digest, path = line.split("  ", 1)
            frozen[Path(path).name] = digest
    for k, d in split["expected_4e"].items():
        assert frozen[k] == d
    assert sha(BOAT) == frozen[BOAT.name] == split["inputs"][BOAT.name]
    assert inputs.knots == split["knots"]
    meta = {}
    for name, p in WEIGHTS.items():
        with p.open("rb") as f:
            h = json.loads(f.read(int.from_bytes(f.read(8),"little")))
        meta[name] = dict(path=str(p), size=p.stat().st_size, sha256=frozen[p.name],
                          mtime_ns=p.stat().st_mtime_ns, format=h.get("__metadata__",{}).get("format"))
    assert meta["I16E"]["format"] == "tela_w4_i16e_v1" and meta["I16E"]["size"] == 12057087128
    assert meta["I16E"]["sha256"] == read(E/"phase-0b-i16e/model.json")["sha256"]
    assert meta["A"]["sha256"] == read(REF/"ledger.json")["checkpoint"]
    assert meta["B"]["sha256"] == read(E/"phase-0b/model.json")["sha256"]
    controls, commands = {}, {}
    movies = {r["path"]: r["sha256"] for r in records(REF/"movies.csv")}
    for case in CASES:
        controls[case] = old_check(case)
        commands[case] = {}
        for method in ("W8", "A", "I16E"):
            a = arguments(case, method)
            ref = arguments(case, "A")
            assert [j for j in range(len(a)) if a[j]!=ref[j]] == (
                [2,ref.index("dit=w4a16")] if method=="W8" else [] if method=="A" else [2])
            commands[case][method] = sanitized(a)
        for info in controls[case].values():
            assert movies[str(Path(info["movie"]).relative_to(ORIG))] == info["sha256"]
        print(case, "old controls verified", flush=True)
    cmd, result = [read(RED/n) for n in ("command.json","run-summary.json")]
    assert result["exit"] == 0 and result["same"] and result["weight_sha256"] == meta["B"]["sha256"]
    assert cmd["seed"] == 703033 and cmd["knots"] == inputs.knots
    assert cmd["argv"][1:-1] == arguments(CASES[1], "B")
    assert cmd["prior_argv"][1:-1] == arguments(CASES[1], "A")
    for path, digest in cmd["checked"].items():
        assert (meta["B"]["sha256"] if path == str(WEIGHTS["B"]) else sha(Path(path))) == digest
    movie, _ = old_paths(CASES[1],"B")
    assert sha(movie) == read(RED/(B_FILE+"-media.json"))["sha256"] == (RED/"SHA256SUMS").read_text().split()[0]
    assert str(movie) == cmd["argv"][-1]
    commands[CASES[1]]["B"] = sanitized(cmd["argv"][1:-1])
    controls[CASES[1]]["B"] = dict(movie=str(movie), sha256=sha(movie), settings=result["settings"],
        base=cmd["base_commit"], command_sha=sha(RED/"command.json"), summary_sha=sha(RED/"run-summary.json"),
        binary=cmd["checked"][str(OLD/"build/tela")], post=None)
    save(OUT/"inputs.json",dict(base="7012c2d35ff22e6970fe23322f8fa42b7dcdcdf2", assets=frozen, models=meta, commands=commands,
        controls=controls, deps=tests["dependencies"], git_source_matches_native_ignoring_crlf=True))
    print("B verified", sha(movie))


if __name__ == "__main__":
    main()
