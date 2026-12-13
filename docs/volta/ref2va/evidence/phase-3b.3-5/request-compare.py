"""Compare short DiT traces and decoded media against the frozen red mug run."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from safetensors.numpy import load_file

from compare import digest, metrics, sha


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def difference(native, fixed):
    require(native.dtype == fixed.dtype and native.shape == fixed.shape, "different array layouts")
    scores = metrics(native, fixed)
    require(scores["nonfinite"] == 0, "nonfinite candidate")
    return dict(**scores, changed_elements=int(np.count_nonzero(native != fixed)), elements=int(native.size))


def requests(root, saved, expected):
    control = root / "fixed-request.safetensors"
    candidate = root / "native-request.safetensors"
    require(sha(control) == sha(saved / "fixture/short-request.safetensors") ==
            expected["files"]["short-request.safetensors"], "frozen Request changed")
    fixed, native = load_file(control), load_file(candidate)
    require(fixed.keys() == native.keys(), "unexpected Request fields")
    for key in fixed.keys() - {"cond_video"}:
        a, b = fixed[key], native[key]
        require(a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(), key)
    left, right = fixed["cond_video"], native["cond_video"]
    require(digest(left) == expected["cond_video_sha256"], "changed fixed reference")
    summary = dict(fixed_sha256=sha(control), native_sha256=sha(candidate),
                   unchanged_fields=sorted(fixed.keys() - {"cond_video"}),
                   segments=fixed["segments"].tolist(), vision_tags=int(np.count_nonzero(fixed["tags"] == 0)),
                   sigmas=fixed["sigmas"].tolist(), cond_video=difference(right, left))
    return summary, {"fixed": left, "native": right}


def trace(root, name, expected, conditioning):
    files = {p.name: p for p in (root / name / "result").glob("*.safetensors")}
    require(files.keys() == expected.keys(), f"{name} trace file set")
    hashes = {key: sha(path) for key, path in sorted(files.items())}
    values = {}
    for path in files.values():
        tensors = load_file(path)
        require(len(tensors) == 1, path)
        x = next(iter(tensors.values()))
        require(np.isfinite(x).all(), path)
        values[path.stem] = x
    rows = values["reference"]
    require(rows.shape == conditioning.shape and rows.dtype == conditioning.dtype and
            rows.tobytes() == conditioning.tobytes(), f"{name} device conditioning changed")
    return hashes, values


def trajectories(root, saved, expected, conditioning):
    comparisons, first = {}, {}
    for mode, steps in (("one", 1), ("eight", 8)):
        known = expected[mode]
        require(len(known) == 9 + 2 * steps, mode)
        historical, _ = trace(saved, "byte-check-" + mode, known, conditioning["fixed"])
        control, fixed = trace(root, "fixed-" + mode, known, conditioning["fixed"])
        require(historical == known == control, f"{mode} fixed Request regression")
        hashes, native = trace(root, "native-" + mode, known, conditioning["native"])
        require(hashes["refined.safetensors"] == control["refined.safetensors"], "text refiner changed")
        for key, a in native.items():
            require(a.shape == fixed[key].shape and a.dtype == fixed[key].dtype, key)
            if key in ("video", "audio"):
                continue
            if steps == 1:
                first[key] = a
            else:
                prefix = a[:1] if key in ("head-inputs", "head-values", "block-samples", "attention-scales") else a
                if key in first:
                    require(prefix.shape == first[key].shape and prefix.tobytes() == first[key].tobytes(),
                            f"one/eight step zero mismatch in {key}")
        video = fixed["video"].size
        modalities = {"video": slice(None, video), "audio": slice(video, None)}
        per_step = {}
        for i in range(steps):
            for key in (f"prediction-{i}", f"latent-{i}"):
                require(native[key].shape == (video + fixed["audio"].size,), key)
                per_step[key] = {m: difference(native[key][s], fixed[key][s]) for m, s in modalities.items()}
        final = {key: difference(native[key], fixed[key]) for key in modalities}
        comparisons[mode] = dict(fixed_files_bit_exact=len(known), native_file_sha256=hashes,
                                 per_step=per_step, output_latents=final)
    return comparisons


def decode(path):
    probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", path]))
    streams = {s["codec_type"]: s for s in probe["streams"]}
    video, audio = streams["video"], streams["audio"]
    require((video["width"], video["height"], audio["sample_rate"], audio["channels"]) ==
            (320, 192, "32000", 2), path)

    def read(*options):
        return subprocess.check_output(["ffmpeg", "-v", "error", "-threads", "2", "-i", path, *options, "pipe:1"])

    rgb = np.frombuffer(read("-map", "0:v:0", "-pix_fmt", "rgb24", "-f", "rawvideo"), "u1").reshape(22, 192, 320, 3)
    pcm = np.frombuffer(read("-map", "0:a:0", "-f", "f32le"), "<f4").reshape(-1, 2)
    require(pcm.size and np.isfinite(pcm).all(), path)
    record = dict(file_sha256=sha(path), frame_count=len(rgb), frame_sha256=[digest(frame) for frame in rgb],
                  rgb24_sha256=digest(rgb), pcm_f32le_sha256=digest(pcm), pcm_floats=int(pcm.size))
    return record, rgb, pcm


def media(root, saved, expected):
    previous = decode(saved / "short-final.mp4")[0]
    control, rgb, pcm = decode(root / "fixed.mp4")
    require(previous == expected == control, "fixed MP4, RGB24 or PCM regression")
    native, frames, samples = decode(root / "native.mp4")
    video = difference(frames, rgb)
    video["psnr_db"] = float(20 * np.log10(255 / video["rms"])) if video["rms"] else None
    video["different_frames"] = sum(a != b for a, b in zip(control["frame_sha256"], native["frame_sha256"]))
    video["frame_rms"] = np.sqrt(np.mean((frames.astype(np.float64) - rgb) ** 2, axis=(1, 2, 3))).tolist()
    return dict(fixed_mp4_rgb24_pcm_bit_exact=True, fixed=control, native=native,
                rgb24=video, decoded_stereo_f32le_32000_hz=difference(samples, pcm))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--saved", type=Path, default=Path.home() / "tela-phase3b3-3")
    parser.add_argument("--prior", type=Path, default=Path(__file__).resolve().parents[1] / "phase-3b.3-4/short.json")
    args = parser.parse_args()
    prior = json.loads(args.prior.read_text())
    old = prior["candidate_short_vs_saved"]
    request, conditioning = requests(args.run, args.saved, prior["fixed_inputs"])
    report = dict(prior_sha256=sha(args.prior), saved=str(args.saved), request=request,
                  cond_video_sha256={k: digest(v) for k, v in conditioning.items()},
                  trajectory=trajectories(args.run, args.saved, old, conditioning),
                  media=media(args.run, args.saved, old["eight_step_native_decode"]),
                  device_conditioning_bit_exact=True, step_zero_bit_exact=True,
                  numeric_scope="Native vs fixed ComfyUI latent with identical text, seed and schedule. "
                                "Step audio is packed, output audio is rescaled. Media is decoded from MP4.",
                  playback_approval="pending")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
