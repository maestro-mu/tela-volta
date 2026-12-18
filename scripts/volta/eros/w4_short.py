"""Validate the saved short trajectory and instrument one copy of the 4F.1c observer."""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess as sp

import numpy as np

import inputs
from inputs import private, public, sha
from analysis import stats, distance
from w4_all import WORK, FINAL
from w4_screen import OUT, read_csv, save_json

OLD = private.parent
OBS = Path("observer").resolve()
SHORT = WORK/"short_boat_new"
PRE = OUT/"preflight.json"
PROMPT = OLD/"source/native/tests/fixtures/volta_t2va.txt"
PAST = [private/f"short_boat_w{bits}" for bits in (8, 4)]
SHAPE = (8, 50, 585, 5376)
SPLIT = {"video": slice(0, 40320), "audio": slice(40320, 42688)}


def check_baseline():
    previous = json.loads((public/"short_boat-stats.json").read_text())
    movies = {r["path"]: r["sha256"] for r in read_csv(public/"movies.csv")}
    saved = {}
    for folder, key in zip(PAST, ("w8", "w4")):
        info, _ = stats(folder)
        assert info == previous[key] and info["metrics"]["rows"] == 585
        assert info["inputs"] == previous["w8"]["inputs"]
        assert (folder/"hidden.f32").stat().st_size == np.prod(SHAPE)*4
        files = {p: sha(folder/p) for p in ("ops.csv", "short.mp4", "samples.f32", "hidden.f32")}
        assert files["ops.csv"] == sha(public/(folder.name+"-ops.csv"))
        assert files["short.mp4"] == movies[folder.name+"/short.mp4"]
        saved[key] = dict(post=info["post"], **files)
    latent = [np.fromfile(f/"post.f32", "<f4").reshape(8, 42688) for f in PAST]
    baseline = read_csv(public/"short_boat-latent.csv")
    assert len(baseline) == 16
    for r in baseline:
        a, b = (x[int(r["step"]), SPLIT[r["modality"]]] for x in latent)
        for key, val in distance(b, a).items():
            np.testing.assert_allclose(val, float(r[key]), atol=1e-14, rtol=1e-13)
    return saved


def preflight():
    saved = check_baseline()
    split = json.loads((public/"split.json").read_text())
    assert sha(PROMPT) == split["inputs"]["volta_t2va.txt"]
    assert inputs.seeds["boat"] == split["seeds"]["boat"] == 702026 and inputs.knots == split["knots"]
    assert sha(OLD/"observed/tela")+"  observed/tela" in (public/"after.sha256").read_text().splitlines()
    models = Path(os.environ["MODELS"])
    assets = {}
    for name, digest in split["expected_4e"].items():
        if name in ("prompt.txt", "reference.png", inputs.source.name):
            continue
        if name.endswith(".safetensors"):
            path = models/("text_encoders" if name.startswith("qwen3vl_") else "vae")/name
        else:
            path = Path("assets/qwen2-tokenizer")/name
        assets[name] = sha(path)
        assert assets[name] == digest, name
    save_json(PRE, dict(old=saved, assets=assets, prompt=sha(PROMPT), seed=inputs.seeds["boat"],
                        knots=inputs.knots, old_binary=sha(OLD/"observed/tela")))
    print("verified 16 latent comparisons and both saved trajectories")


def instrument():
    # Reuse the original observer's ABI and Release objects, never write into its build.
    build = OLD/"build"
    prior = OLD/"observed"
    lab = Path(__file__).resolve().parent
    assert sha(lab/"observe.h") == sha(OLD/"lab/observe.h")
    OBS.mkdir()
    text = (prior/"dense.cpp").read_text()
    # Keep filenames addressable for the preflight check even with g++ -O3.
    text = """#include "observe.h"
namespace {
[[gnu::noipa]] void capture38(const char* name, const float* src, std::size_t n, cudaStream_t stream) {
  std::ofstream capture;
  capture.exceptions(std::ios::badbit | std::ios::failbit);
  capture.open(record::root / name, std::ios::binary | std::ios::app);
  record::save(capture, src, n, stream);
  capture.close();
}
}
""" + text
    for slot, tensor, label in ((4, "y", "out38"), (3, "h", "gate38")):
        marker = f"if (!c.is_measuring()) snapshot(trace.values[{slot}], {tensor}, c.stream);"
        assert text.count(marker) == 1
        text = text.replace(marker, marker + f"""
    if (!c.is_measuring() && record::step >= 0 && record::block == 38 && record::detailed) {{
      capture38("{label}.f32", {tensor}.data, std::size_t(s.rows)*s.hidden, c.stream);
    }}""")
    src = OBS/"dense.cpp"
    src.write_text(text)
    flags = (build/"CMakeFiles/tela_h3_dit.dir/flags.make").read_text().splitlines()
    opts = [s for line in flags if line.startswith("CXX_") for s in shlex.split(line.split("=", 1)[1])]
    sp.run(["ccache", "g++-14", *opts, "-I", lab, "-I", OLD/"source/native/src/models/h3",
            "-c", src, "-o", OBS/"dense.o"], check=True)
    objects = [(OBS if name == "dense" else prior)/(name+".o")
               for name in ("linear", "dense", "dit_render_fp32", "dit_fp32", "volta", "codecs_fp32")]
    link = shlex.split((build/"CMakeFiles/tela-cli.dir/link.txt").read_text())
    link = [x.replace("\\$ORIGIN", "$ORIGIN") for x in link if "--dependency-file" not in x]
    link[link.index("-o")+1] = OBS/"tela"
    sp.run(link[:1]+objects+link[1:], cwd=build, check=True)
    assert "not found" not in sp.check_output(["ldd", OBS/"tela"], text=True)
    exe = (OBS/"tela").read_bytes()
    for name in ("out38.f32", "gate38.f32", "hidden.f32", "post.f32", "samples.f32", "ops.csv"):
        assert name.encode() in exe, name
    save_json(OUT/"observer.json", dict(prior_source=sha(prior/"dense.cpp"), observer_source=sha(src),
                                       binary=sha(OBS/"tela"), objects={p.name: sha(p) for p in objects}))
    print("verified observer markers and dynamic libraries")


def render():
    from run import monitor

    pre = json.loads(PRE.read_text())
    model = json.loads((OUT/"model.json").read_text())
    observer = json.loads((OUT/"observer.json").read_text())
    assert not SHORT.exists() and not (WORK/"render.started").exists()
    assert model["name"] == FINAL.name and model["sha256"] == sha(FINAL)
    assert model["unchanged"] == 948 and model["changed"] == 400
    assert observer["binary"] == sha(OBS/"tela") and sha(PROMPT) == pre["prompt"]
    for folder, name in zip(PAST, ("w8", "w4")):
        assert sha(folder/"post.f32") == pre["old"][name]["post"]
    assert shutil.disk_usage(WORK).free > 7*1024**3
    assert inputs.knots == pre["knots"] and inputs.seeds["boat"] == pre["seed"]
    args = inputs.args("boat", 4, False, True)
    args[args.index("--checkpoint")+1] = str(FINAL.resolve())
    args[args.index("--prompt")+1] = "@"+str(PROMPT)
    assert args[-1] == "-o" and "--ref" not in args
    os.environ.pop("CALIBRATION", None)
    os.environ.update(CAPTURE=str(SHORT.resolve()), DETAIL="1")
    SHORT.mkdir()
    cmd = [str(OBS/"tela"), *args, str((SHORT/"short.mp4").resolve())]
    with (WORK/"render.started").open("x") as f:
        json.dump(cmd, f)
    wall = monitor(cmd, SHORT)
    save_json(OUT/"wall.json", wall)
    print("rendered once", wall)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("preflight", "instrument", "render"))
    {"preflight": preflight, "instrument": instrument, "render": render}[parser.parse_args().step]()
