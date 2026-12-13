"""Offline comparison of the five approved mug variants on sweet."""
import base64
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np
import soundfile as sf
from safetensors.numpy import load_file

comfy = Path("../tela-mug-sampler-20261213")
prior = Path("../tela-phase3b3-7/run")
here = Path(__file__).resolve().parent
sys.path[:0] = [str(here.parent / "phase-3b.3-7"), str(comfy.resolve())]
from compare import decode, digest, rel, sha
from signals import audio_file, full, inspect_audio, rms_db, spec, dump
import charts

folder = Path("review")
labels = {
    "A": ("A　Native・LCM", "Tela の初期 Noise、途中 Noise 7回"),
    "B": ("B　Native・res_multistep", "A と同じ初期 Noise"),
    "C": ("C　ComfyUI・res_multistep", "前回の B ＝ C、ComfyUI の初期 Noise"),
    "E": ("E　Native・Noise 共有", "B の初期 Noise を C と共通に変更"),
    "F": ("F　ComfyUI Encoder ＋ Tela", "E の文章・画像条件を ComfyUI 版に変更"),
}
sources = dict(A=(prior / "release.mp4", comfy / "N/tela.f32"),
               C=(comfy / "review/B.mp4", comfy / "B/audio.f32"))
for key in "BEF":
    sources[key] = (Path("run", key + ".mp4"), Path("run", key, "pcm.f32"))


def stats(x):
    summary = inspect_audio(x)
    t, f, p = spec(x)
    tail = p[t >= 3.5][:, f >= 8000].sum(1)
    summary.update(tail_top30_percent=100*np.sort(tail)[-30:].sum()/tail.sum(),
                   tail_rms_dbfs=rms_db(x[112000:]), finite=bool(np.isfinite(x).all()))
    return {k:summary[k] for k in ("raw_sha256", "rms_dbfs", "peak", "peak_at", "clipped_floats", "finite",
                                  "exact_silence_max_samples", "below_minus80_20ms", "tail_rms_dbfs",
                                  "tail_top30_percent", "bands")}


def package(tracks):
    def b64(data):
        return base64.b64encode(data).decode()

    audio = {}
    peak = 0.
    target = -38.
    for k, x in tracks.items():
        title, note = labels[k]
        peak = max(peak, abs(x).max())
        target = min(target, rms_db(x), rms_db(x)+20*np.log10(.85/abs(x).max()))
        audio[k] = dict(title=title, note=note, rms=rms_db(x), pcm=b64(x.astype("<f4").tobytes()),
                        mp4=b64((folder / (k+".mp4")).read_bytes()))
    template = (comfy / "listen-template.html").read_text()
    template = template.replace("PHASE 3B.3-7 ", "PHASE 3B.3-7.1 ").replace("次に B と D", "次に B と C")
    template = template.replace("D の原音は A より 24.6 dB 大きくなります。", "原音には音量差があります。")
    i, j = template.index("<p>A と B では"), template.index('<p class="note">640')
    template = template[:i] + """<p>A と B は Native のサンプラー比較です。B、C、E、F はすべて res_multistep です。</p>
<p>同じ seed でも A・B と C の初期 Noise は異なります。B → E で初期 Noise、E → F で Encoder、F → C で残る実装差を確認できます。</p>
<p>中央の響きと減衰、後半の雨音の連続性、意図しない音楽や電子音の有無を聴いてください。</p>
""" + template[j:]
    data = dict(tracks=audio, scale=100/peak, target=math.floor(target*10)/10,
                plot=b64((folder/"spectrogram.png").read_bytes()))
    path = folder / "listen.html"
    path.write_text(template.replace("__DATA__", json.dumps(data, ensure_ascii=False, allow_nan=False)))
    embedded = json.loads(path.read_text().split("const data=", 1)[1].split(";\nconst $=", 1)[0])
    for k in tracks:
        assert base64.b64decode(embedded["tracks"][k]["mp4"]) == sources[k][0].read_bytes()
        assert base64.b64decode(embedded["tracks"][k]["pcm"]) == sources[k][1].read_bytes()
    return dict(sha256=digest(path), rms_target_dbfs=data["target"])


def main():
    tracks, aac, movies, latents = {}, {}, {}, {}
    report = dict(media={}, pairs={})
    for k in labels:
        src, pcm = sources[k]
        dest = folder / (k+".mp4")
        shutil.copyfile(src, dest)
        assert digest(dest) == digest(src)
        record, rgb, decoded = decode(dest, k)
        movies[k] = rgb
        record.pop("frame_sha256")
        tracks[k] = audio_file(pcm)
        aac[k] = decoded[:376000].reshape(188000, 2)
        for kind, x in (("raw", tracks[k]), ("aac", aac[k])):
            sf.write(folder / f"{k}-{kind}.wav", x, 32000, subtype="FLOAT")
            record[kind] = stats(x)
        for name in ("crop", "strip"):
            shutil.copyfile(Path("run", f"{k}-{name}.png"), folder / f"{k}-{name}.png")
        if k == "C":
            latents[k] = load_file(comfy / "B/av.safetensors")
        else:
            root = prior / "full" if k == "A" else Path("run", k)
            latents[k] = {name:np.fromfile(root / (name+".f32"), "<f4") for name in ("audio", "video")}
        for name, x in latents[k].items():
            assert x.size == (15040 if name == "audio" else 2903040) and np.isfinite(x).all()
            record[name+"_sha256"] = sha(x.tobytes())
        report["media"][k] = record
        print(k, record["file_sha256"], record["raw"]["rms_dbfs"], flush=True)
    for a, b in ("AB", "CB", "BE", "CE", "EF", "CF"):
        mse = np.mean([np.mean(np.square(i.astype(np.float64) - j)) for i,j in zip(movies[b], movies[a])])
        report["pairs"][b+"/"+a] = dict(raw=full(tracks[b], tracks[a]), aac=full(aac[b], aac[a]),
            rgb_psnr_db=10*np.log10(255**2/mse),
            **{name+"_relative_l2":rel(latents[b][name], latents[a][name]) for name in ("video", "audio")})
    charts.titles.update({k:title.removeprefix(k+"　") for k,(title,_) in labels.items()})
    charts.colors.update(C="#634bac", E="#3868ad", F="#1a8663")
    charts.panels("ABCEF", "raw", folder / "spectrogram.png")
    charts.detail("ABCEF", "raw")
    report["listen"] = package(tracks)
    dump("logs/media.json", report)


if __name__ == "__main__":
    main()
