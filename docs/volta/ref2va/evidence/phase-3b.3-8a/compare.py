"""Check the four short runs on sweet. Only metadata and digests leave the host."""
from hashlib import sha256
import json
from pathlib import Path
import re


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def tensors(path):
    with path.open("rb") as fp:
        info = json.loads(fp.read(int.from_bytes(fp.read(8), "little")))
        payload = fp.read()
    data = {}
    for name, meta in info.items():
        start, end = meta["data_offsets"]
        data[name] = payload[start:end]
    return info, data


def saved(path):
    return {str(p.relative_to(path)): digest(p) for p in sorted(path.rglob("*.safetensors"))}


def compare(label, baseline, log):
    here = Path("run") / label
    files = saved(here)
    assert files and files == saved(baseline)
    mp4 = digest(here.with_suffix(".mp4"))
    assert mp4 == digest(baseline.with_suffix(".mp4")) == digest(Path(f"run/{label}-cli.mp4"))
    lines = Path(f"logs/{label}.log").read_text()
    info, request = tensors(here / "request.safetensors")
    sampler = request["sampler"].decode()
    assert sampler in ("res_multistep", "lcm")
    assert info["text"]["dtype"] == "F32" and info["sigmas"]["shape"] == [9]
    rgb, pcm = re.search(r"^raw rgb=(\w+) pcm=(\w+)$", lines, re.M).groups()
    assert f"raw rgb={rgb} pcm={pcm}" in log.read_text()
    assert f"sha256={sha256(request['text']).hexdigest()}" in lines
    for part in ("video", "audio"):
        assert info["step_noise_" + part]["shape"][0] == (7 if sampler == "lcm" else 0)
        assert request["noise_" + part] == request[part]
        _, latent = tensors(here / "result" / f"{part}.safetensors")
        assert part + "=" + sha256(latent["latent"]).hexdigest() in lines
    steps = {}
    for kind in ("latent", "prediction", "history", "reference"):
        series = []
        for i in range(8):
            file = here / "result" / f"{kind}-{i}.safetensors"
            if file.exists():
                _, values = tensors(file)
                value, = values.values()
                series.append(sha256(value).hexdigest())
        steps[kind] = series
    assert len(steps["latent"]) == len(steps["prediction"]) == 8
    assert steps["prediction"][-1] == steps["latent"][-1]
    expected = steps["prediction"][:7] + steps["prediction"][6:7] if sampler == "res_multistep" else []
    assert steps["history"] == expected
    if request["cond_video"]:
        _, ref = tensors(here / "result/reference.safetensors")
        assert ref["rows"] == request["cond_video"]
    assert steps["reference"] == ([sha256(request["cond_video"]).hexdigest()] * 8
                                  if request["cond_video"] and sampler == "res_multistep" else [])
    return dict(sampler=sampler, baseline=str(baseline), matched_files=len(files),
                file_list_sha256=sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
                mp4=mp4, rgb24=rgb, pcm=pcm, request=files["request.safetensors"],
                inputs={k: dict(shape=info[k]["shape"], dtype=info[k]["dtype"], sha256=sha256(request[k]).hexdigest())
                        for k in ("text", "cond_video", "noise_video", "noise_audio", "step_noise_video",
                                  "step_noise_audio", "sigmas")}, steps=steps)


old = Path.home() / "tela-phase3b3-7.1"
assert digest(old / "observed/tela") == "39ff841dd3ec6734f021acfb4855e047245eafa9b83b3d0fb5ca50ab1eb2f316"
results = {}
for label in ("lcm", "res1", "toy-lcm", "toy-res"):
    root, name = (Path("."), "base-" + label) if label.startswith("toy-") else (old, label)
    results[label] = compare(label, root / "run" / name, root / "logs" / (name + ".log"))
assert results["toy-res"]["mp4"] == digest(old / "run/t2va.mp4")
print(json.dumps(results, indent=2))
