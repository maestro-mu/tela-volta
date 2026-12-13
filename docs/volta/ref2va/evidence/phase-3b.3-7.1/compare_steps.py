"""CPU integrators consume the same frozen model predictions as the SM70 run."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.numpy import load_file

sys.path.insert(0, str(Path.home() / "ComfyUI"))
import comfy.cli_args
comfy.cli_args.args.cpu = True
comfy.cli_args.args.disable_all_custom_nodes = True
from comfy.k_diffusion.sampling import sample_res_multistep


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and digest(a) == digest(b)


def check_inputs(a, b):
    changes = sorted(k for k in b if not same(a[k], b[k]))
    assert a.keys() == b.keys() and changes == ["sampler", "step_noise_audio", "step_noise_video"]
    assert b["sampler"].tobytes() == b"res_multistep" and a["sampler"].tobytes() == b"lcm"
    for key in ("video", "audio"):
        assert same(b[key], b["noise_" + key])
        assert b["step_noise_" + key].shape == (0, *b[key].shape)
        assert a["step_noise_" + key].shape == (7, *a[key].shape)
    assert b["audio_scale"] == 4 and b["shift_video"] == 12 and b["shift_audio"] == 3
    return {k: dict(shape=list(x.shape), bytes=x.nbytes, sha256=digest(x)) for k, x in b.items()}


def main():
    run = Path("run/res1")
    old = Path("../tela-phase3b3-7/run/short-cli")
    r = load_file(run / "request.safetensors")
    report = dict(inputs=check_inputs(load_file(old / "request.safetensors"), r), steps=[])
    sigmas = r["sigmas"]
    assert len(sigmas) == 9
    initial = np.concatenate([r[k].ravel() for k in ("video", "audio")])
    nv = r["video"].size

    def fetch(name, field="packed"):
        x = load_file(run / "result" / (name + ".safetensors"))[field]
        assert x.dtype == np.float32 and np.isfinite(x).all()
        return x

    predictions = [fetch(f"prediction-{i}") for i in range(8)]
    assert same(predictions[0], load_file(old / "result/prediction-0.safetensors")["packed"])
    unit = 2 ** int(np.ceil(np.log2(max(np.abs(x).max() for x in [initial, *predictions]))))
    states = []

    class Frozen:
        inner_model = SimpleNamespace(model_patcher=SimpleNamespace(get_model_object=lambda _: SimpleNamespace(noise_scale=1.)))

        def __call__(self, x, sigma):
            i = len(states)
            assert sigma.item() == sigmas[i]
            states.append(x.numpy().ravel().copy())
            return torch.from_numpy(predictions[i] / unit)[None]

    def forbidden(*args):
        raise AssertionError("unexpected step noise")

    out = sample_res_multistep(Frozen(), torch.from_numpy(initial / unit)[None],
                               torch.from_numpy(sigmas), noise_sampler=forbidden, disable=True)
    assert len(states) == 8
    states.append(out.numpy().ravel())
    report.update(nfe=8, unit=unit, torch=torch.__version__)
    x = initial.astype(np.float64)
    scale = np.maximum(1., np.abs(x))
    for i, pred in enumerate(predictions):
        actual = fetch(f"latent-{i}")
        hist = fetch(f"history-{i}")
        ref = fetch(f"reference-{i}", "rows")
        assert same(ref, r["cond_video"]) and same(hist, predictions[min(i, 6)])
        assert actual.shape == pred.shape == initial.shape
        ratio = float(sigmas[i+1]) / sigmas[i].item()
        value = pred.astype(np.float64)
        x = ratio * x + (1 - ratio) * value
        if 0 < i < 7:
            h = -np.log(ratio)
            x += (h + np.expm1(-h)) * (value - predictions[i-1]) / np.log(sigmas[i-1].item() / sigmas[i].item())
        scale = np.maximum(scale, np.abs(value))
        fp64 = np.abs(x - actual) / scale
        comfy = np.abs(states[i+1] - actual / unit)
        assert fp64.max() <= 2e-6 and comfy.max() <= 5e-6
        record = dict(step=i, sigma=float(sigmas[i]), ref=digest(ref), history_source=min(i, 6))
        for key, part in (("video", slice(nv)), ("audio", slice(nv, None))):
            record[key] = dict(prediction=digest(pred[part]), history=digest(hist[part]), state=digest(actual[part]),
                               max_scaled_fp64=float(fp64[part].max()), max_scaled_comfy=float(comfy[part].max()))
        report["steps"].append(record)
    assert same(actual, predictions[-1])
    assert same(fetch("video", "latent").ravel(), actual[:nv])
    assert same(fetch("audio", "latent").ravel(), actual[nv:] / 4)
    for name in ("res1", "res2", "lcm", "short"):
        report[name] = hashlib.sha256(Path(f"run/{name}.mp4").read_bytes()).hexdigest()
    assert report["res1"] == report["res2"] == report["short"]
    Path("logs/steps.json").write_text(json.dumps(report, indent=2) + "\n")
    print("8 predictions, states, history and reference rows verified in both modalities")


if __name__ == "__main__":
    main()
