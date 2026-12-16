"""Full decode, timeline, levels and paired views. Never overwrite media."""
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys

import numpy as np
from inputs import private, public, sha

base = Path(os.environ["REVIEW"])


def ff(*args):
    return sp.check_output(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-n", *args])


def inspect(path, short=False, paired=False):
    w,h,count = (320,192,22) if short else (640,1152,141)
    if paired:
        w, h = w*2, h+48
    doc = json.loads(sp.check_output(["ffprobe","-v","error","-show_streams","-show_frames",
                                      "-of","json",path]))
    v,a = doc["streams"]
    assert (v["codec_name"], v["width"], v["height"], v["avg_frame_rate"], v["nb_frames"]) == (
        "h264",w,h,"24/1",str(count))
    assert (a["codec_name"], a["sample_rate"], a["channels"]) == ("aac","32000",2)
    vs, au = ([r for r in doc["frames"] if r["media_type"] == kind] for kind in ("video","audio"))
    assert len(vs)==count
    assert abs(float(v["duration"])-count/24)<1e-5
    skew = float(a["duration"])-count/24
    assert abs(skew) < 1/24
    for j,f in enumerate(vs):
        assert abs(float(f["best_effort_timestamp_time"])-j/24)<1e-5
    pos=0
    for f in au:
        assert abs(float(f["best_effort_timestamp_time"])-pos/32000)<1e-5
        pos += f["nb_samples"]
    sound = ff("-i",path,"-map","0:a","-f","f32le","-")
    y = np.frombuffer(sound, "<f4").reshape(-1,2)
    assert len(y)==pos and abs(pos/32000-count/24)<1/24 and np.isfinite(y).all()
    rms = np.sqrt(np.mean(y.astype(float)**2, axis=0))
    assert np.all(rms>0)
    clips = int((abs(y)>=1).sum())
    rgb = ff("-i",path,"-map","0:v","-f","rawvideo","-pix_fmt","rgb24","-")
    frames = np.frombuffer(rgb,np.uint8).reshape(count,h,w,3)
    std, motion = [], []
    for j, frame in enumerate(frames):
        std.append(float(frame.std()))
        if j:
            motion.append(float(abs(frame.astype(np.int16)-frames[j-1]).mean()))
    assert min(std)>0 and max(motion)>0
    d = dict(sha256=sha(path), rgb=hashlib.sha256(rgb).hexdigest(), pcm=hashlib.sha256(sound).hexdigest(),
             video="h264",audio="aac",size=[w,h],frames=count,fps=24,seconds=float(v["duration"]),
             audio_s=float(a["duration"]),skew_ms=1000*skew,samples=pos,rate=32000,channels=2,
             rms=rms.tolist(),peak=float(abs(y).max()),clips=clips,
             silent_blocks=sum(not np.any(y[i:i+3200]) for i in range(0,len(y)-3199,3200)),
             std_min=min(std), frame_mad_mean=float(np.mean(motion)),frame_mad_max=max(motion))
    print(path.name, d["frames"], d["peak"], clips, d["rms"], d["std_min"],flush=True)
    return d


if __name__=="__main__":
    if sys.argv[1]=="short":
        data = {d.name: inspect(d/"short.mp4",True) for d in sorted(private.glob("short_*_w?"))}
        assert len(data)==4
        (public/"short.json").write_text(json.dumps(data, indent=2))
    else:
        for key in sys.argv[1:]:
            path = base/key
            info = inspect(path)
            (private/(path.stem+".media")).write_text(json.dumps(info))
