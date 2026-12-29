"""CPU only. Analyse each original in isolation. Keep pictures on sweet."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

from i16e_full_inputs import CASES, OUT, REVIEW, DATA, old_paths, read, save, sha
from i16e_stripes import THRESHOLD, WIDTH, HEIGHT, CHANNELS, opponent, ridge, signals, spans
from media import ff

FRAMES = (0, 35, 70, 105, 140)


def audio(path):
    doc = json.loads(sp.check_output(["ffprobe", "-v", "error", "-show_streams", "-show_frames", "-of", "json", path]))
    video, sound = doc["streams"]
    assert (video["codec_name"], video["width"], video["height"], video["avg_frame_rate"]) == ("h264",640,1152,"24/1")
    assert (sound["codec_name"], int(sound["sample_rate"]), sound["channels"]) == ("aac",32000,2)
    pts = {k: [] for k in ("video", "audio")}
    samples = 0
    for frame in doc["frames"]:
        kind = frame["media_type"]
        pos = float(frame["best_effort_timestamp_time"])
        assert abs(pos-(len(pts[kind])/24 if kind=="video" else samples/32000)) < .000001
        pts[kind].append(frame["pts"])
        if kind=="audio":
            samples += frame["nb_samples"]
    assert len(pts["video"]) == 141
    pcm = ff("-i", path, "-map", "0:a", "-f", "f32le", "-")
    wave = np.frombuffer(pcm, "<f4").reshape(-1,2).astype(np.float64)
    assert len(wave)==samples and np.isfinite(wave).all()
    channels = []
    for a in wave.T:
        windows = a[:len(a)//3200*3200].reshape(-1,3200)
        levels = np.sqrt((windows**2).mean(1))
        channels.append(dict(rms=float(np.mean(a*a)**.5), peak=float(abs(a).max()),
                        first100=float(abs(a[:3200]).max()), clips=int((abs(a)>=1).sum()),
                        silent=np.where(levels==0)[0].tolist(), low=np.where((levels>0)&(levels<.001))[0].tolist()))
    start = [float(f["start_time"]) for f in (video,sound)]
    duration = [float(f["duration"]) for f in (video,sound)]
    assert duration[0] == 5.875 and abs(duration[1]-duration[0]) < 1/24
    return dict(samples=samples, channels=channels, pcm=hashlib.sha256(pcm).hexdigest(), start=start, duration=duration,
                start_delta_ms=1000*(start[1]-start[0]), end_delta_ms=1000*(start[1]-start[0]+duration[1]-duration[0]),
                pcm_end_delta_ms=1000*(samples/32000-duration[0]), pts_sha=hashlib.sha256(json.dumps(pts).encode()).hexdigest(),
                time_base=[f["time_base"] for f in (video,sound)], pts_count=[len(a) for a in pts.values()],
                video="h264", fps=24, audio="aac", rate=32000, width=640, height=1152)


def frames(path):
    with sp.Popen(["ffmpeg","-nostdin","-v","error","-xerror","-i",path,"-map","0:v","-f","rawvideo",
                   "-pix_fmt","rgb24","-"], stdout=sp.PIPE) as p:
        for _ in range(141):
            yield np.frombuffer(p.stdout.read(WIDTH*HEIGHT*3),np.uint8).reshape(HEIGHT, WIDTH, 3)
        assert not p.stdout.read(1) and p.wait()==0


def traces(rgb, t):
    # Resolve the true stroke width within the steam ROI, before any x expansion.
    y = opponent(rgb[120:528,160:480])[:, :, 0]
    edges = np.maximum(ridge(y, 5), ridge(y, 12))
    labels, _ = ndimage.label(edges >= 24, np.ones((3,3)))
    out = []
    for n,(ys,xs) in enumerate(ndimage.find_objects(labels),1):
        h,w = ys.stop-ys.start, xs.stop-xs.start
        if h < 30 or w > 60:
            continue
        mask = labels[ys,xs]==n
        width = float(np.median(mask.sum(1)))
        if not 1 <= width <= 12:
            continue
        yy, xx = np.nonzero(mask)
        out.append(dict(frame=t,x=int(np.median(xx))+xs.start+160,
                        x0=xs.start+160,x1=xs.stop+159,y0=ys.start+120,y1=ys.stop+119,
                        width=width, contrast=float(np.median(edges[ys,xs][mask]))))
    return out


def heatmap(a, path):
    # Identical 0..48 scale, blue is dark, orange is bright.
    vals = np.clip(abs(a)/48,0,1)[:,:,None]
    ink = np.where((a>0)[:,:,None], np.array([255,156,48]), np.array([60,189,255]))
    Image.fromarray((vals*ink+(1-vals)*np.array([9,16,27])).astype("u1")).save(path)


def scan(case,method,movie,expected):
    key = case+"_"+method
    print("start", key, flush=True)
    assert sha(movie)==expected["sha256"]
    review = REVIEW/case
    review.mkdir(exist_ok=True)
    folder = DATA/key
    folder.mkdir(exist_ok=True)
    info = audio(movie)
    rgb = hashlib.sha256()
    series = {k:[] for k in THRESHOLD}
    strokes = []
    motion = []
    prev = None
    for t, frame in enumerate(frames(movie)):
        rgb.update(frame)
        if prev is not None:
            motion.append(float(abs(frame.astype(np.int16)-prev).mean()))
        prev = frame
        for k, a in signals(frame).items():
            series[k].append(a)
        if case.startswith("mug"):
            strokes.extend(traces(frame,t))
    info.update(sha256=sha(movie), path=str(movie), rgb=rgb.hexdigest(), frame_mad_mean=float(np.mean(motion)),
                frame_mad_max=max(motion), motion_peak_frame=int(np.argmax(motion))+1)
    assert all(info[k]==expected[k] for k in ("rgb","pcm","sha256"))
    for k, items in series.items():
        a = np.stack(items)
        assert a.shape==(141,6,640)
        np.save(folder/(k+".npy"), a)
        heatmap(a[:,0],review/(method+"_"+k+".png"))
    save(folder/"traces.json",strokes)
    save(folder/"media.json",info)
    print("checked", key, len(strokes), flush=True)


def run(case, method):
    assert read(OUT/"detector.json")["detector_sha256"] == sha(Path(__file__).with_name("i16e_stripes.py"))
    if method == "I16E":
        doc = read(OUT/(case+"_I16E_observed.json"))
        movie, expected = Path(doc["path"]), doc["media"]
    else:
        movie = old_paths(case,method)[0]
        expected = read(OUT/"old_decode.json")[case][method]
    scan(case,method,movie,expected)


if __name__ == "__main__":
    if sys.argv[1:] == ["controls"]:
        for i in (1, 0, 2):
            for m in (("B","A","W8") if i==1 else ("A","W8")):
                run(CASES[i], m)
    else:
        run(*sys.argv[1:])
