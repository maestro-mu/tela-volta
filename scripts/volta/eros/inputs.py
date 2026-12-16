"""Freeze the split before observing any activation. Only hashes and settings leave sweet."""
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp

if not __debug__:
    raise RuntimeError("run without Python optimization")
old = Path("source/docs/volta/optimization/evidence/phase-4e")
private = Path("private").resolve()
public = Path("public")
source = Path(os.environ["CHECKPOINT"])
packed = private / "eros-v1-orthfix-w4-r32.safetensors"
fixture = Path(os.environ["FIXTURE"])
toy = Path("source/native/tests/fixtures/volta_t2va.txt").resolve()
reference = private / "boat.png"
seeds = dict(cal_t=704100, cal_r=704101, mug=703033, alt=703034, boat=702026)
knots = ("1,0.9882352948188782,0.9729729890823364,0.9523809552192688,0.9230769276618958,"
         "0.8780487775802612,0.800000011920929,0.6315789222717285,0")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def args(scene, bits, spark, short):
    assert bits in (4, 8) and scene in seeds
    c = ["render", "--checkpoint", str(source if bits == 8 else packed), "--models", os.environ["MODELS"],
         "--sampler", "lcm", "--knots", knots, "--cfg", "1", "--shift", "12/3", "--spark", "on" if spark else "off",
         "--reuse", "off", "--audio", "generate", "--lora", "none", "--quant",
         "dit=int8" if bits == 8 else "dit=w4a16", "--quant", "text=int8", "--quant", "vae-video-dec=fp16",
         "--cuda-graph", "off", "--encode-cache", "off", "--prompt"]
    if scene.startswith("cal"):
        assert short and bits == 8 and not spark
        c += ["@" + str(private / "cal.txt")]
        if scene == "cal_r":
            c += ["--ref", str(reference) + ":320x192"]
    elif scene == "boat":
        c += ["@" + str(toy)]
    else:
        c += [(fixture / "prompt.txt").read_text(), "--ref", str(fixture / "reference.png") + ":320x192"]
    c += ["--seed", str(seeds[scene]), "--size", "320x192" if short else "640x1152",
          "--frames", "22" if short else "141"]
    if spark:
        c += "--spark-reblock-reuse on --spark-warmup 0.2 --spark-topk 0.2 --spark-min-rows 12288 --spark-tau 1".split()
    return c + ["-o"]


def freeze():
    prior = Path(os.environ["TOY"])
    assert sha(prior) == "616809fb4f50028897688a4bbef116862402276e7c1415b4e20119fff2e7db92"
    assert sha(toy) == "b6ea131695fd5a8d35926d607b6a4722c114230acf9c8722e4fd31bbaa3b1990"
    sp.run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-i", prior, "-frames:v", "1",
            "-vf", "scale=320:192:force_original_aspect_ratio=increase,crop=320:192", reference], check=True)
    prompt = private / "cal.txt"
    prompt.write_text(toy.read_text().replace("A fixed camera shows the whole basin",
                                              "A close shot shows ripples near the boat"))
    frozen = json.loads((old / "identity.json").read_text())["inputs"]
    for p in [fixture / "prompt.txt", fixture / "reference.png", *Path("source/native/assets/qwen2-tokenizer").iterdir()]:
        assert sha(p) == frozen[p.name]
    data = dict(calibration=["cal_t", "cal_r"], evaluation=["mug", "alt", "boat"], seeds=seeds, knots=knots,
                inputs={p.name: sha(p) for p in [toy, prior, reference, prompt]}, expected_4e=frozen,
                rows="floor((M-1)*i/7), i=0..7 at all 8 steps", columns="4F.1A; extra all columns",
                projection_rel_limit=0.001, bound="0.002*mag + 1e-6*abs(ref) + 1e-40")
    with (public / "split.json").open("x") as f:
        json.dump(data, f, indent=2)


def observe_short(scene, bits=8):
    cal = scene.startswith("cal")
    folder = private / (scene if cal else f"short_{scene}_w{bits}")
    folder.mkdir()
    env = dict(os.environ, CAPTURE=str(folder))
    env["CALIBRATION" if cal else "DETAIL"] = "1"
    sp.run(["observed/tela", *args(scene, bits, False, True), folder / "short.mp4"], check=True, env=env)


if __name__ == "__main__":
    freeze()
    for scene in ("cal_t", "cal_r"):
        observe_short(scene)
