"""Compare the approved full-length fixtures. Run from sweet's private validation directory."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
from safetensors.numpy import load_file

run = Path("run")
prior = Path("../tela-phase3b3-3")
saved = prior / "reference-native-1"
evidence = Path(__file__).resolve().parent.parent / "phase-3b.3-3"
fields = ["file_sha256", "rgb24_sha256", "frame_count", "frame_sha256", "pcm_f32le_sha256", "pcm_floats"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    return sha(path.read_bytes())


def store(name, data):
    Path("logs", name + ".json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def rel(a, ref):
    d = a.astype(np.float64).ravel() - ref.astype(np.float64).ravel()
    return float(np.linalg.norm(d) / np.linalg.norm(ref.astype(np.float64).ravel()))


def decode(path, label):
    info = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
        "stream=codec_name,codec_type,width,height,nb_frames,r_frame_rate,start_time,duration,sample_rate,channels",
        "-of", "json", path])
    v, a = json.loads(info)["streams"]
    assert v["codec_type"] == "video" and a["codec_type"] == "audio"
    assert (v["width"], v["height"], v["nb_frames"], v["r_frame_rate"]) == (640, 1152, "141", "24/1")
    assert (a["sample_rate"], a["channels"]) == ("32000", 2)
    assert float(v["duration"]) == float(a["duration"]) == 141/24
    assert float(v["start_time"]) == float(a["start_time"]) == 0
    frames = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-threads", "1", "-show_frames",
        "-show_entries", "frame=media_type,best_effort_timestamp_time,nb_samples", "-of", "json", path]))["frames"]
    positions = {"video": 0, "audio": 0}
    max_error = {"video": 0., "audio": 0.}
    for frame in frames:
        kind = frame["media_type"]
        expected = positions[kind] / (24 if kind == "video" else 32000)
        max_error[kind] = max(max_error[kind], abs(expected - float(frame["best_effort_timestamp_time"])))
        positions[kind] += 1 if kind == "video" else frame["nb_samples"]
    assert positions["video"] == 141 and max(max_error.values()) < 1e-6
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "1", "-i", path, "-map"]
    pixels = subprocess.check_output([*cmd, "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    audio = subprocess.check_output([*cmd, "0:a:0", "-f", "f32le", "-acodec", "pcm_f32le", "-"])
    rgb = np.frombuffer(pixels, np.uint8).reshape(141, 1152, 640, 3)
    pcm = np.frombuffer(audio, "<f4").astype(np.float64)
    assert np.isfinite(pcm).all() and pcm.size >= 376000 and np.max(np.abs(pcm)) > 0
    assert positions["audio"] * 2 == pcm.size
    per_frame = [sha(frame) for frame in rgb]
    means = rgb.mean(axis=(1, 2))
    deviations = [float(frame.std()) for frame in rgb]
    mad = [float(np.abs(x.astype(np.int16) - y).mean()) for x, y in zip(rgb, rgb[1:])]
    assert min(deviations) > 0 and len(set(per_frame)) > 1
    blocks = np.array_split(pcm[:376000], 59)
    record = dict(path=str(path), bytes=path.stat().st_size, file_sha256=digest(path), streams=[v, a],
                  max_pts_error_s=max_error, extra_decoded_samples_per_channel=positions["audio"]-188000,
                  rgb24_sha256=sha(pixels), frame_count=len(rgb), frame_sha256=per_frame,
                  unique_frames=len(set(per_frame)), min_frame_std=min(deviations),
                  rgb_means_range=[means.min(axis=0).tolist(), means.max(axis=0).tolist()],
                  adjacent_rgb_mad_min_mean_max=[min(mad), float(np.mean(mad)), max(mad)],
                  pcm_f32le_sha256=sha(audio), pcm_floats=pcm.size, pcm_finite=True,
                  pcm_peak=float(np.abs(pcm).max()), pcm_rms=float(np.mean(pcm**2)**0.5),
                  pcm_abs_ge_1=int((np.abs(pcm) >= 1).sum()),
                  min_window_rms_59_windows=float(min(np.mean(b**2)**0.5 for b in blocks)))
    if label:
        indices = [0, 35, 70, 105, 140]
        strip = Image.new("RGB", (1200, 432))
        for i, frame in enumerate(indices):
            strip.paste(Image.fromarray(rgb[frame]).resize((240, 432), Image.Resampling.LANCZOS), (240*i, 0))
        strip.save(run / (label + "-strip.png"))
        Image.fromarray(rgb[70, 416:736, 160:480]).save(run / (label + "-crop.png"))
    return record, rgb, pcm


def compare_rgb(x, y):
    # SSIM for each channel independently. Uniform 7x7 population moments, valid centers only.
    from scipy.ndimage import uniform_filter
    def mean(array):
        return uniform_filter(array, 7)
    sums = []
    sse = 0.0
    for frame, ref in zip(x, y):
        for a, b in zip(frame.transpose(2, 0, 1), ref.transpose(2, 0, 1)):
            a, b = a.astype(np.float64), b.astype(np.float64)
            sse += np.sum((a-b)**2)
            u, v = mean(a), mean(b)
            vu, vv, cov = mean(a*a)-u*u, mean(b*b)-v*v, mean(a*b)-u*v
            c1, c2 = 2.55**2, 7.65**2
            s = (2*u*v+c1)*(2*cov+c2) / ((u*u+v*v+c1)*(vu+vv+c2))
            sums.append(s[3:-3, 3:-3].mean())
    return dict(psnr_db=10*math.log10(255**2 * x.size / sse), ssim=float(np.mean(sums)))


def baseline(record, label):
    old = json.loads((evidence / (label + "-media-comparison.json")).read_text())["media"][0]
    for k in fields:
        assert record[k] == old[k], (k, label)


def main():
    mode = sys.argv[1]
    if mode == "toy":
        a, _, _ = decode(run / "toy.mp4", "toy")
        baseline(a, "t2va")
        assert a["file_sha256"] == digest(run / "toy-observed.mp4")
        expected = json.loads((evidence / "t2va-tensor-comparison.json").read_text())
        log = Path("logs/toy-observed.log").read_text()
        for name in ("video", "audio"):
            key = expected[name]["a"]["tensors"]["latent"]["sha256"]
            assert name + "=" + key in log
            a[name + "_latent_sha256"] = key
        store("toy-media", a)
    elif mode == "media":
        a, x, u = decode(run / "release.mp4", "release")
        b, _, _ = decode(run / "release_00001.mp4", "")
        for key in fields:
            assert a[key] == b[key], key
        ref, y, v = decode(saved / "native.mp4", "fixed")
        baseline(ref, "ref2va")
        assert u.shape == v.shape
        result = dict(native=a, repeat=b, fixed=ref, equal_native_fields=fields,
                      rgb=compare_rgb(x, y), pcm_relative_l2=rel(u, v),
                      pcm_pearson=float(np.corrcoef(u, v)[0, 1]), owner_approval="pending")
        store("media", result)
    elif mode == "request":
        path = run / "full/request.safetensors"
        other = prior / "fixture/full-request.safetensors"
        r, f = load_file(path), load_file(other)
        assert set(r) == set(f)
        diff = []
        rows = {}
        for name in r:
            x, y = r[name], f[name]
            assert x.dtype == y.dtype and x.shape == y.shape and np.isfinite(x).all()
            rows[name] = dict(shape=x.shape, dtype=str(x.dtype), native=sha(x.tobytes()), fixed=sha(y.tobytes()))
            if x.tobytes() != y.tobytes():
                diff.append(name)
        assert set(diff) == {"text", "cond_video"}, diff
        short = load_file(run / "short-api/request.safetensors")
        for name in ("text", "tags", "cond_video", "sigmas", "shift_video", "shift_audio"):
            assert r[name].tobytes() == short[name].tobytes(), name
        latents = {}
        for name in ("video", "audio"):
            output = run / ("full/" + name + ".f32")
            fixed = load_file(saved / ("result/" + name + ".safetensors"))["latent"]
            native = np.fromfile(output, "<f4").reshape(fixed.shape)
            assert np.isfinite(native).all() and np.isfinite(fixed).all()
            assert Path("logs/native.log").read_text().count(name + "=" + digest(output)) == 2
            latents[name] = dict(relative_l2=rel(native, fixed), shape=fixed.shape,
                                 native_sha256=digest(output), fixed_sha256=sha(fixed.tobytes()))
        files = {p: digest(run / (p + ".mp4")) for p in
                 ("release", "release_00001", "switch", "native", "native_00001")}
        assert len(set(files.values())) == 1
        store("request", dict(native=digest(path), fixed=digest(other), different=diff,
                              segments=r["segments"].tolist(), sigmas=r["sigmas"].tolist(),
                              fields=rows, latent=latents, mp4=files))
    else:
        raise ValueError(mode)
    print(mode, "comparison complete")


if __name__ == "__main__":
    main()
