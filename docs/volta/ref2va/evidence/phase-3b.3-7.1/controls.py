"""Build only the two supplementary requests, holding the sampler and schedule fixed."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from safetensors.numpy import load_file, save_file

prev = Path("../tela-phase3b3-7/run")
comfy = Path("../tela-mug-sampler-20261213")
hybrid = Path("../tela-phase3b3-3/fixture/full-request.safetensors")
run = Path("run")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def diff(x, y):
    assert x.keys() == y.keys()
    return sorted(k for k in x if x[k].shape != y[k].shape or x[k].dtype != y[k].dtype or x[k].tobytes() != y[k].tobytes())


def main():
    a = load_file(prev / "full/request.safetensors")
    h = load_file(hybrid)
    assert diff(a, h) == ["cond_video", "text"]
    spec, simple = [json.loads((comfy / name / "spec.json").read_text()) for name in ("B", "C")]
    assert {k for k in spec if spec[k] != simple[k]} == {"case", "scheduler"}
    assert spec["sampler"] == "res_multistep" and spec["steps"] == 8 and spec["cfg"] == 1 and spec["seed"] == 703033
    assert spec["shift"] == [12, 3]
    for s in (spec, simple):
        assert np.asarray(s["actual"], dtype="<f4").tobytes() == a["sigmas"].tobytes()
    noise = load_file(comfy / "comfy-initial.safetensors")
    assert [sha(noise[k].tobytes()) for k in ("video", "audio")] == spec["initial_video_audio"]
    b = dict(a, sampler=np.frombuffer(b"res_multistep", np.uint8))
    for k in ("video", "audio"):
        assert np.array_equal(a[k], a["noise_" + k]) and len(a["step_noise_" + k]) == 7
        b["step_noise_" + k] = a["step_noise_" + k][:0]
    e = b.copy()
    for k in ("video", "audio"):
        assert noise[k].shape == (1, *a[k].shape)
        e["noise_" + k] = e[k] = noise[k][0].copy()
    f = dict(e, text=h["text"], cond_video=h["cond_video"])
    if sys.argv[1] == "prepare":
        for label, x in (("E", e), ("F", f)):
            path = run / (label + ".safetensors")
            assert not path.exists()
            save_file(x, path)
            assert not diff(x, load_file(path))
        return

    assert sys.argv[1] == "verify"
    report = dict(comfy_B=spec, comfy_C=simple, changes=dict(AB=diff(a,b), BE=diff(b,e), EF=diff(e,f)), requests={})
    for label, x in (("A", a), ("B", b), ("E", e), ("F", f)):
        if label != "A":
            assert not diff(b, load_file(run / label / "packed.safetensors"))
            assert not diff(x, load_file(run / label / "request.safetensors"))
        report["requests"][label] = {k: dict(shape=v.shape, bytes=v.nbytes, sha256=sha(v.tobytes())) for k,v in x.items()}
    Path("logs/controls.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["changes"])


if __name__ == "__main__":
    main()
